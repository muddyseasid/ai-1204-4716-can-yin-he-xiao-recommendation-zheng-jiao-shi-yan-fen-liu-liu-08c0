"""Service facade for circuit breaker state persistence and optimistic locking."""

from __future__ import annotations

from typing import Any

from coupon_ab_breaker.breaker_controller.circuit import (
    DEFAULT_MIN_PROBE_SAMPLE,
    DEFAULT_PROBE_RATIO,
    DEFAULT_PROBE_WINDOW_SECONDS,
    build_fresh_probe_window,
    build_probe_plan,
    decide_breaker_action,
    probe_plan_fields,
    validate_state_transition,
)
from coupon_ab_breaker.breaker_controller.contracts import (
    BreakerEvaluationInput,
    BreakerSnapshot,
    BreakerTransitionDecision,
    HalfOpenProbePlan,
)
from coupon_ab_breaker.core.exp_store import (
    ExperimentStore,
    iso_to_timestamp,
    load_policy,
    timestamp_to_iso,
    utc_now_iso,
)
from coupon_ab_breaker.cuped_estimator.contracts import CupedEstimateReport
from coupon_ab_breaker.layer_topology.contracts import LayerDefinition
from coupon_ab_breaker.srm_watchdog.contracts import SRMReport


def _now_epoch() -> int:
    parsed = iso_to_timestamp(utc_now_iso())
    return int(parsed) if parsed is not None else 0


class BreakerControllerService:
    """Controls circuit breaker states with optimistic locks and SQLite WAL writeback."""

    def __init__(
        self,
        store: ExperimentStore,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._policy = policy if policy is not None else load_policy()

    def get_snapshot(self, layer_id: str) -> BreakerSnapshot:
        return BreakerSnapshot.from_store_row(self._store.get_breaker_state(layer_id))

    def probe_config(self) -> dict[str, Any]:
        """Return the configured cooldown, probe share, observation window, and sample floor."""
        return {
            "cooldown_seconds": int(self._policy.get("breaker_cooldown_seconds", 1800)),
            "probe_ratio": float(self._policy.get("breaker_probe_ratio", DEFAULT_PROBE_RATIO)),
            "probe_window_seconds": int(
                self._policy.get("breaker_probe_window_seconds", DEFAULT_PROBE_WINDOW_SECONDS)
            ),
            "min_probe_sample": int(
                self._policy.get("breaker_min_probe_sample", DEFAULT_MIN_PROBE_SAMPLE)
            ),
        }

    def _resolve_fallback_variant(self, layer_id: str, explicit_fallback: str | None) -> str:
        if explicit_fallback:
            return explicit_fallback
        row = self._store.get_layer(layer_id)
        if row is not None:
            layer = LayerDefinition.from_store_row(row)
            return layer.control_variant_for()
        return str(self._policy.get("default_control_variant", "control"))

    def evaluate_and_enforce(
        self,
        *,
        layer_id: str,
        srm_report: SRMReport | None = None,
        cuped_report: CupedEstimateReport | None = None,
        fallback_variant: str | None = None,
        max_redemption_drop_relative: float | None = None,
        expected_version: int | None = None,
        probe_sample_count: int | None = None,
        now_ts: int | None = None,
        probe_ratio: float | None = None,
        probe_window_seconds: int | None = None,
        enter_half_open: bool = False,
    ) -> BreakerTransitionDecision:
        """Inspect SRM & CUPED/IPS signals; trip to OPEN and persist to SQLite WAL on breach.

        HALF_OPEN is evaluated only against probe-window-scoped reports: the caller
        supplies ``probe_sample_count`` and reports built from probe-period events.
        Insufficient probe samples keep the circuit HALF_OPEN, never optimistically CLOSED.
        """
        current = self.get_snapshot(layer_id)
        eff_fallback = self._resolve_fallback_variant(layer_id, fallback_variant)
        drop_limit = (
            float(self._policy.get("max_redemption_drop_relative", 0.05))
            if max_redemption_drop_relative is None
            else float(max_redemption_drop_relative)
        )
        eval_ts = int(now_ts) if now_ts is not None else _now_epoch()
        config = self.probe_config()
        eff_probe_ratio = (
            config["probe_ratio"] if probe_ratio is None else float(probe_ratio)
        )
        eff_window = (
            config["probe_window_seconds"]
            if probe_window_seconds is None
            else int(probe_window_seconds)
        )
        plan: HalfOpenProbePlan | None = None
        if current.state == "OPEN":
            plan = build_probe_plan(
                current,
                now_ts=eval_ts,
                cooldown_seconds=config["cooldown_seconds"],
                probe_ratio=eff_probe_ratio,
                probe_window_seconds=eff_window,
            )
        elif current.state == "HALF_OPEN":
            plan = HalfOpenProbePlan(
                probe_ratio=(
                    current.probe_ratio
                    if current.probe_ratio is not None
                    else eff_probe_ratio
                ),
                probe_start_ts=(
                    current.probe_start_ts
                    if current.probe_start_ts is not None
                    else eval_ts
                ),
                probe_end_ts=(
                    current.probe_end_ts
                    if current.probe_end_ts is not None
                    else eval_ts + eff_window
                ),
                evaluated_at=eval_ts,
                observation_ts=eval_ts,
                cooldown_seconds=config["cooldown_seconds"],
                cooldown_satisfied=True,
                status_code="PROBE_OBSERVING",
            )

        signal = BreakerEvaluationInput(
            layer_id=layer_id,
            fallback_variant=eff_fallback,
            srm_report=srm_report,
            cuped_report=cuped_report,
            max_redemption_drop_relative=drop_limit,
            probe_sample_count=probe_sample_count,
            min_probe_sample=config["min_probe_sample"],
        )
        srm_p = srm_report.p_value if srm_report is not None else None
        uplift_delta: float | None = None
        if cuped_report is not None:
            uplift_delta = (
                cuped_report.relative_uplift
                if cuped_report.relative_uplift is not None
                else cuped_report.cuped_uplift
            )

        if (
            current.state == "OPEN"
            and enter_half_open
            and plan is not None
            and plan.cooldown_satisfied
        ):
            # Cooldown elapsed and an explicit probe was requested: admit only the
            # small probe bucket, never the full traffic stream.
            target_state = "HALF_OPEN"
            reason_code = "HALF_OPEN_PROBE_STARTED"
            reason_detail = (
                f"cooldown elapsed; releasing probe_ratio={plan.probe_ratio:.4f} "
                f"for window [{plan.probe_start_ts}, {plan.probe_end_ts})"
            )
        else:
            target_state, reason_code, reason_detail, srm_p, uplift_delta = decide_breaker_action(
                current, signal
            )
        validate_state_transition(current.state, target_state)

        if (
            target_state == "HALF_OPEN"
            and current.state == "HALF_OPEN"
            and reason_code == "HALF_OPEN_PROBE_INSUFFICIENT_SAMPLE"
            and plan is not None
            and eval_ts >= plan.probe_end_ts
        ):
            # Sample-starved probe: open a fresh adjacent window so probe traffic keeps
            # being collected instead of being stranded in a permanently expired window.
            refreshed = build_fresh_probe_window(
                now_ts=eval_ts,
                probe_ratio=plan.probe_ratio,
                probe_window_seconds=eff_window,
            )
            plan = refreshed
            reason_detail = (
                f"probe sample {probe_sample_count} < required "
                f"{config['min_probe_sample']}; rolled probe window forward to "
                f"[{refreshed.probe_start_ts}, {refreshed.probe_end_ts})"
            )
            fields = probe_plan_fields(plan)
        elif target_state == "HALF_OPEN" and plan is not None:
            fields = probe_plan_fields(plan)
        else:
            fields = {}

        should_write = (
            target_state != current.state
            or reason_code != current.reason_code
            or expected_version is not None
            or bool(fields)
        )
        if not should_write:
            return BreakerTransitionDecision(
                layer_id=layer_id,
                previous_state=current.state,
                new_state=current.state,
                transitioned=False,
                triggered_by=reason_code,
                reason_detail=reason_detail,
                snapshot=current,
                probe=plan,
            )

        version_to_check = current.version if expected_version is None else expected_version
        saved = self._store.save_breaker_state(
            layer_id=layer_id,
            state=target_state,
            fallback_variant=eff_fallback,
            reason_code=reason_code,
            reason_detail=reason_detail,
            srm_p_value=srm_p,
            uplift_delta=uplift_delta,
            expected_version=version_to_check,
            now_iso=timestamp_to_iso(eval_ts),
            **fields,
        )
        updated = BreakerSnapshot.from_store_row(saved)
        return BreakerTransitionDecision(
            layer_id=layer_id,
            previous_state=current.state,
            new_state=updated.state,
            transitioned=(updated.state != current.state),
            triggered_by=reason_code,
            reason_detail=reason_detail,
            snapshot=updated,
            probe=plan,
        )

    def manual_transition(
        self,
        *,
        layer_id: str,
        target_state: str,
        reason_code: str,
        reason_detail: str,
        expected_version: int,
        fallback_variant: str | None = None,
        now_ts: int | None = None,
    ) -> BreakerTransitionDecision:
        """Manually trip, move to HALF_OPEN, or reset breaker with optimistic lock (TRAP-26).

        Entering HALF_OPEN from OPEN is refused until the cooldown has elapsed; the caller
        must retry after ``probe_plan_fields`` reports COOLDOWN_SATISFIED.
        """
        current = self.get_snapshot(layer_id)
        normalized = target_state.upper()
        validate_state_transition(current.state, normalized)
        eff_fallback = self._resolve_fallback_variant(layer_id, fallback_variant)
        config = self.probe_config()
        eval_ts = int(now_ts) if now_ts is not None else _now_epoch()

        fields: dict[str, Any] = {}
        if current.state == "OPEN" and normalized == "HALF_OPEN":
            plan = build_probe_plan(
                current,
                now_ts=eval_ts,
                cooldown_seconds=config["cooldown_seconds"],
                probe_ratio=config["probe_ratio"],
                probe_window_seconds=config["probe_window_seconds"],
            )
            if not plan.cooldown_satisfied:
                raise ValueError(
                    f"cooldown not elapsed for {layer_id}: earliest HALF_OPEN probe at "
                    f"{plan.probe_start_ts} (now={eval_ts}, "
                    f"cooldown={plan.cooldown_seconds}s)"
                )
            fields = probe_plan_fields(plan)

        saved = self._store.save_breaker_state(
            layer_id=layer_id,
            state=normalized,
            fallback_variant=eff_fallback,
            reason_code=reason_code,
            reason_detail=reason_detail,
            srm_p_value=current.srm_p_value,
            uplift_delta=current.uplift_delta,
            expected_version=expected_version,
            now_iso=timestamp_to_iso(eval_ts),
            **fields,
        )
        updated = BreakerSnapshot.from_store_row(saved)
        return BreakerTransitionDecision(
            layer_id=layer_id,
            previous_state=current.state,
            new_state=updated.state,
            transitioned=(updated.state != current.state),
            triggered_by=reason_code,
            reason_detail=reason_detail,
            snapshot=updated,
        )
