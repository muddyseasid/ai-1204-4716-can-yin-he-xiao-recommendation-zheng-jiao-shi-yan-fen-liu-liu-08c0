"""Service facade orchestrating end-to-end evaluation, breaker enforcement, and verdicts."""

from __future__ import annotations

from typing import Any

from coupon_ab_breaker.breaker_controller.service import BreakerControllerService
from coupon_ab_breaker.core.exp_store import ExperimentStore, iso_to_timestamp, load_policy
from coupon_ab_breaker.cuped_estimator.contracts import RedemptionEventRecord
from coupon_ab_breaker.cuped_estimator.service import CupedEstimatorService
from coupon_ab_breaker.exp_verdict.contracts import ExperimentVerdict
from coupon_ab_breaker.exp_verdict.reconciler import (
    reconcile_layer_state,
    synthesize_verdict,
)
from coupon_ab_breaker.layer_topology.service import LayerTopologyService
from coupon_ab_breaker.mutex_arbiter.contracts import TrafficContext
from coupon_ab_breaker.mutex_arbiter.service import MutexArbiterService
from coupon_ab_breaker.ortho_hasher.hash_router import compute_probe_selection
from coupon_ab_breaker.ortho_hasher.service import OrthoHasherService
from coupon_ab_breaker.srm_watchdog.contracts import ArmTrafficObservation
from coupon_ab_breaker.srm_watchdog.service import SRMWatchdogService


def _iso_to_epoch(value: str | None, fallback: int) -> int:
    parsed = iso_to_timestamp(value or "")
    return int(parsed) if parsed is not None else int(fallback)


class ExpVerdictService:
    """Produces auditable experiment verdicts and verifies breaker propagation end-to-end."""

    def __init__(
        self,
        store: ExperimentStore,
        policy: dict[str, Any] | None = None,
        topology_service: LayerTopologyService | None = None,
        hasher_service: OrthoHasherService | None = None,
        arbiter_service: MutexArbiterService | None = None,
        srm_service: SRMWatchdogService | None = None,
        cuped_service: CupedEstimatorService | None = None,
        breaker_service: BreakerControllerService | None = None,
    ) -> None:
        self._store = store
        self._policy = policy if policy is not None else load_policy()
        self._topology = topology_service or LayerTopologyService(store, self._policy)
        self._hasher = hasher_service or OrthoHasherService(store, self._topology)
        self._arbiter = arbiter_service or MutexArbiterService(store, self._hasher, self._policy)
        self._srm = srm_service or SRMWatchdogService(store, self._policy)
        self._cuped = cuped_service or CupedEstimatorService(store, self._policy)
        self._breaker = breaker_service or BreakerControllerService(store, self._policy)

    def evaluate_and_issue_verdict(
        self,
        *,
        layer_id: str,
        experiment_id: str | None = None,
        auto_enforce_breaker: bool = True,
        probe_user_ids: list[str] | None = None,
        probe_ts: int | None = None,
        now_ts: int | None = None,
        request_half_open_probe: bool = False,
        persist_verdict: bool = True,
    ) -> ExperimentVerdict:
        """Run SRM + PIT CUPED/IPS, enforce circuit breaker, probe half-open routing, reconcile.

        State-machine semantics enforced here:

        * OPEN never releases full traffic. Once ``breaker_cooldown_seconds`` elapses a
          probe window opens; before then the layer simply stays on the control fallback.
        * HALF_OPEN assessment uses only probe-window events (``event_ts`` inside
          ``[probe_start_ts, probe_end_ts)``) and ignores pre-trip degraded history.
          Too few probe samples keep HALF_OPEN instead of promoting to CLOSED.
        * A probe that re-detects SRM/degradation re-trips the circuit back to OPEN.
        * Only probe-bucket users may see treatment during HALF_OPEN; all other traffic
          stays on the control fallback, so degradation cannot spread layer-wide.
        """
        layer = self._topology.get_layer(layer_id)
        if layer is None:
            raise KeyError(f"unknown layer_id: {layer_id}")
        target_exp = experiment_id or (
            layer.allocations[0].experiment_id if layer.allocations else "unknown"
        )

        current_snap = self._breaker.get_snapshot(layer_id)
        if current_snap.state == "HALF_OPEN":
            return self._evaluate_half_open(
                layer=layer,
                target_exp=target_exp,
                current_snap=current_snap,
                auto_enforce_breaker=auto_enforce_breaker,
                probe_user_ids=probe_user_ids,
                probe_ts=probe_ts,
                now_ts=now_ts,
                persist_verdict=persist_verdict,
            )

        srm_report = self._srm.evaluate_layer_from_store(layer_id=layer_id, experiment_id=target_exp)
        cuped_report = self._cuped.evaluate_layer_from_store(
            layer_id=layer_id, experiment_id=target_exp
        )

        if auto_enforce_breaker:
            transition = self._breaker.evaluate_and_enforce(
                layer_id=layer_id,
                srm_report=srm_report,
                cuped_report=cuped_report,
                now_ts=now_ts,
                enter_half_open=request_half_open_probe,
            )
            breaker_snap = transition.snapshot
        else:
            breaker_snap = self._breaker.get_snapshot(layer_id)

        if (
            current_snap.state == "OPEN"
            and breaker_snap.state == "HALF_OPEN"
            and request_half_open_probe
            and auto_enforce_breaker
        ):
            # Cooldown elapsed and the caller asked for an explicit probe: evaluate only
            # the fresh probe window and keep OPEN unless enough fresh samples exist.
            return self._evaluate_half_open(
                layer=layer,
                target_exp=target_exp,
                current_snap=breaker_snap,
                auto_enforce_breaker=True,
                probe_user_ids=probe_user_ids,
                probe_ts=probe_ts,
                now_ts=now_ts,
                persist_verdict=persist_verdict,
            )

        self._emit_probe_receipts(layer_id, breaker_snap, probe_user_ids, probe_ts, layer)

        receipts = self._store.list_assignment_receipts(layer_id=layer_id)
        reconciliation = reconcile_layer_state(
            layer=layer,
            experiment_id=target_exp,
            breaker=breaker_snap,
            receipts=receipts,
        )
        verdict = synthesize_verdict(
            layer=layer,
            experiment_id=target_exp,
            breaker=breaker_snap,
            srm_report=srm_report,
            cuped_report=cuped_report,
            reconciliation=reconciliation,
        )
        if persist_verdict:
            self._store.save_verdict_ledger(verdict.to_dict())
        return verdict

    def _emit_probe_receipts(
        self,
        layer_id: str,
        breaker_snap: Any,
        probe_user_ids: list[str] | None,
        probe_ts: int | None,
        layer: Any,
    ) -> None:
        if not probe_user_ids:
            return
        ts = probe_ts if probe_ts is not None else (layer.experiment_start_ts + 3600)
        for idx, uid in enumerate(probe_user_ids):
            ctx = TrafficContext(
                request_id=f"probe_{layer_id}_{breaker_snap.version}_{idx}",
                user_id=uid,
                layer_id=layer_id,
                request_ts=ts,
            )
            self._arbiter.assign_traffic(ctx, persist_receipt=True)

    def _evaluate_half_open(
        self,
        *,
        layer: Any,
        target_exp: str,
        current_snap: Any,
        auto_enforce_breaker: bool,
        probe_user_ids: list[str] | None,
        probe_ts: int | None,
        now_ts: int | None,
        persist_verdict: bool,
    ) -> ExperimentVerdict:
        layer_id = layer.layer_id
        eval_ts = int(now_ts) if now_ts is not None else _iso_to_epoch(
            current_snap.half_open_at, layer.experiment_start_ts
        )
        probe_start = (
            current_snap.probe_start_ts
            if current_snap.probe_start_ts is not None
            else eval_ts
        )
        probe_end = (
            current_snap.probe_end_ts
            if current_snap.probe_end_ts is not None
            else probe_start + int(self._breaker.probe_config()["probe_window_seconds"])
        )

        self._emit_probe_receipts(layer_id, current_snap, probe_user_ids, probe_ts, layer)

        # Assess the probe only on probe-bucket users. Forced-control traffic (everyone
        # outside the probe bucket) is deliberately skewed and would otherwise false-trip
        # SRM/CUPED for a healthy circuit.
        probe_user_ids_set = self._probe_receipt_user_ids(layer_id, current_snap.version, probe_start, probe_end)
        probe_events = [
            RedemptionEventRecord.from_dict(ev)
            for ev in self._store.list_redemption_events(
                layer_id=layer_id,
                experiment_id=target_exp,
                since_ts=probe_start,
                before_ts=probe_end,
            )
            if str(ev["user_id"]) in probe_user_ids_set
        ]
        srm_probe = self._evaluate_probe_srm(layer, target_exp, probe_events)
        cuped_probe = self._cuped.evaluate_events(
            layer_id=layer_id,
            experiment_id=target_exp,
            experiment_start_ts=layer.experiment_start_ts,
            events=probe_events,
            control_variant=layer.control_variant_for(target_exp),
            treatment_variant=self._treatment_variant(layer, target_exp),
        )
        probe_sample = len(probe_events)

        if auto_enforce_breaker:
            transition = self._breaker.evaluate_and_enforce(
                layer_id=layer_id,
                srm_report=srm_probe,
                cuped_report=cuped_probe,
                probe_sample_count=probe_sample,
                now_ts=eval_ts,
            )
            breaker_snap = transition.snapshot
        else:
            breaker_snap = self._breaker.get_snapshot(layer_id)

        receipts = self._store.list_assignment_receipts(layer_id=layer_id)
        reconciliation = reconcile_layer_state(
            layer=layer,
            experiment_id=target_exp,
            breaker=breaker_snap,
            receipts=receipts,
        )
        verdict = synthesize_verdict(
            layer=layer,
            experiment_id=target_exp,
            breaker=breaker_snap,
            srm_report=srm_probe,
            cuped_report=cuped_probe,
            reconciliation=reconciliation,
            probe_sample_count=probe_sample,
        )
        if persist_verdict:
            self._store.save_verdict_ledger(verdict.to_dict())
        return verdict

    def list_verdicts(self, layer_id: str | None = None) -> list[dict[str, Any]]:
        return self._store.list_verdict_ledgers(layer_id=layer_id)

    def _probe_receipt_user_ids(
        self,
        layer_id: str,
        breaker_version_start: int,
        probe_start: int,
        probe_end: int,
    ) -> set[str]:
        """Users in the deterministic HALF_OPEN probe bucket.

        The probe population is defined by the same hash selector M2 uses for routing,
        so probe assessment stays balanced even for forced-control traffic that never
        produced a probe receipt. Receipts are only used for reconciliation.
        """
        ratio = self._store.get_breaker_state(layer_id).get("probe_ratio")
        ratio = 0.05 if ratio is None else float(ratio)
        layer = self._topology.get_layer(layer_id)
        if layer is None:
            return set()
        window_events = self._store.list_redemption_events(
            layer_id=layer_id, since_ts=probe_start, before_ts=probe_end
        )
        return {
            str(ev["user_id"])
            for ev in window_events
            if compute_probe_selection(
                user_id=str(ev["user_id"]),
                layer_id=layer_id,
                salt=layer.salt,
                probe_ratio=ratio,
            )
        }

    def _treatment_variant(self, layer: Any, experiment_id: str) -> str:
        control = layer.control_variant_for(experiment_id)
        for alloc in layer.allocations:
            if alloc.experiment_id == experiment_id and alloc.variant_id != control:
                return alloc.variant_id
        return "treatment"

    def _evaluate_probe_srm(
        self, layer: Any, experiment_id: str, probe_events: list
    ) -> Any:
        expected_ratios = layer.expected_ratios(experiment_id)
        exposures: dict[str, int] = {v: 0 for v in expected_ratios}
        redemptions: dict[str, int] = {v: 0 for v in expected_ratios}
        for ev in probe_events:
            variant = str(ev.variant_id)
            exposures[variant] = exposures.get(variant, 0) + 1
            if ev.redeemed:
                redemptions[variant] = redemptions.get(variant, 0) + 1
            if variant not in expected_ratios:
                expected_ratios[variant] = 0.0
        observations = [
            ArmTrafficObservation(
                variant_id=variant,
                expected_ratio=ratio,
                observed_exposures=exposures.get(variant, 0),
                observed_redemptions=redemptions.get(variant, 0),
            )
            for variant, ratio in sorted(expected_ratios.items())
        ]
        return self._srm.evaluate_observations(
            layer_id=layer.layer_id,
            experiment_id=experiment_id,
            observations=observations,
        )
