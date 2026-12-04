"""Circuit breaker transition rules for SRM imbalance, metric degradation, and half-open probes."""

from __future__ import annotations

from coupon_ab_breaker.breaker_controller.contracts import (
    BreakerEvaluationInput,
    BreakerSnapshot,
    HalfOpenProbePlan,
    VALID_BREAKER_STATES,
)
from coupon_ab_breaker.core.exp_store import iso_to_timestamp, timestamp_to_iso

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "CLOSED": {"CLOSED", "OPEN"},
    "OPEN": {"OPEN", "HALF_OPEN"},
    "HALF_OPEN": {"OPEN", "CLOSED", "HALF_OPEN"},
}

DEFAULT_PROBE_RATIO = 0.05
DEFAULT_PROBE_WINDOW_SECONDS = 900
DEFAULT_MIN_PROBE_SAMPLE = 30


def validate_state_transition(current_state: str, target_state: str) -> None:
    """Verify circuit state transition adheres to CLOSED <-> OPEN -> HALF_OPEN rules."""
    if current_state not in VALID_BREAKER_STATES:
        raise ValueError(f"invalid current breaker state: {current_state}")
    if target_state not in VALID_BREAKER_STATES:
        raise ValueError(f"invalid target breaker state: {target_state}")
    if target_state not in ALLOWED_TRANSITIONS[current_state]:
        raise ValueError(
            f"illegal breaker state transition: {current_state} -> {target_state}"
        )


def cooldown_elapsed_at(snapshot: BreakerSnapshot, now_ts: int, cooldown_seconds: int) -> int:
    """Return the epoch second at which a fresh HALF_OPEN probe may begin.

    While the breaker is OPEN the earliest probe start is ``tripped_at + cooldown``.
    While already HALF_OPEN (manual or automatic entry) the probe start is the
    recorded ``half_open_at`` value.
    """
    cooldown = max(0, int(cooldown_seconds))
    if snapshot.state == "HALF_OPEN" and snapshot.half_open_at:
        anchor = iso_to_timestamp(snapshot.half_open_at)
        if anchor is not None:
            return int(anchor)
    tripped = iso_to_timestamp(snapshot.tripped_at or "")
    if tripped is None:
        tripped = int(now_ts)
    return int(tripped) + cooldown


def build_probe_plan(
    snapshot: BreakerSnapshot,
    *,
    now_ts: int,
    cooldown_seconds: int,
    probe_ratio: float,
    probe_window_seconds: int,
) -> HalfOpenProbePlan:
    """Resolve the canonical HALF_OPEN probe window without ever skipping cooldown."""
    cooldown = max(0, int(cooldown_seconds))
    start_ts = cooldown_elapsed_at(snapshot, now_ts, cooldown)
    probe_ratio = min(1.0, max(0.0, float(probe_ratio)))
    window = max(1, int(probe_window_seconds))
    end_ts = start_ts + window
    satisfied = int(now_ts) >= start_ts
    return HalfOpenProbePlan(
        probe_ratio=probe_ratio,
        probe_start_ts=start_ts,
        probe_end_ts=end_ts,
        evaluated_at=int(now_ts),
        observation_ts=int(now_ts),
        cooldown_seconds=cooldown,
        cooldown_satisfied=satisfied,
        status_code="COOLDOWN_SATISFIED" if satisfied else "COOLDOWN_ACTIVE",
    )


def build_fresh_probe_window(
    *,
    now_ts: int,
    probe_ratio: float,
    probe_window_seconds: int,
) -> HalfOpenProbePlan:
    """Open a new probe window starting now (used when a sample-starved probe expires)."""
    ratio = min(1.0, max(0.0, float(probe_ratio)))
    window = max(1, int(probe_window_seconds))
    return HalfOpenProbePlan(
        probe_ratio=ratio,
        probe_start_ts=int(now_ts),
        probe_end_ts=int(now_ts) + window,
        evaluated_at=int(now_ts),
        observation_ts=int(now_ts),
        cooldown_seconds=0,
        cooldown_satisfied=True,
        status_code="PROBE_WINDOW_ROLLED_FORWARD",
    )


def probe_window_active(snapshot: BreakerSnapshot, ts: int | None) -> bool:
    """Return True when ts falls inside the persisted half-open probe observation window."""
    if snapshot.state != "HALF_OPEN":
        return False
    if snapshot.probe_start_ts is None or snapshot.probe_end_ts is None:
        return True
    if ts is None:
        return True
    return int(snapshot.probe_start_ts) <= int(ts) < int(snapshot.probe_end_ts)


def probe_plan_fields(plan: HalfOpenProbePlan) -> dict[str, object]:
    return {
        "half_open_at": timestamp_to_iso(plan.probe_start_ts),
        "probe_ratio": plan.probe_ratio,
        "probe_start_ts": plan.probe_start_ts,
        "probe_end_ts": plan.probe_end_ts,
    }


def decide_breaker_action(
    current: BreakerSnapshot,
    signal: BreakerEvaluationInput,
) -> tuple[str, str, str, float | None, float | None]:
    """Evaluate SRM and CUPED/IPS signals to determine target breaker state and reason.

    Returns (target_state, reason_code, reason_detail, srm_p_value, uplift_delta).

    When the breaker is HALF_OPEN the caller must pass probe-window-scoped reports
    plus ``probe_sample_count``; insufficient fresh samples keep the circuit HALF_OPEN
    rather than optimistically closing it on stale pre-trip data.
    """
    srm = signal.srm_report
    cuped = signal.cuped_report
    srm_p = srm.p_value if srm is not None else None
    uplift_delta: float | None = None
    if cuped is not None:
        uplift_delta = (
            cuped.relative_uplift if cuped.relative_uplift is not None else cuped.cuped_uplift
        )

    if current.state == "HALF_OPEN":
        # A caller that cannot scope reports to the probe window supplies no count;
        # treat that as zero fresh samples so stale pre-trip data never closes the circuit.
        sample = 0 if signal.probe_sample_count is None else int(signal.probe_sample_count)
        minimum = max(1, int(signal.min_probe_sample))
        if sample < minimum:
            return (
                "HALF_OPEN",
                "HALF_OPEN_PROBE_INSUFFICIENT_SAMPLE",
                f"probe sample {sample} < required {minimum}; half-open pending more traffic",
                srm_p,
                uplift_delta,
            )

    srm_breach = srm is not None and srm.srm_detected
    degradation_code: str | None = None
    degradation_detail: str | None = None

    drop_limit = abs(signal.max_redemption_drop_relative)
    if cuped is not None and cuped.cuped_status != "EMPTY_VARIANT_GROUP":
        if cuped.relative_uplift is not None and cuped.relative_uplift < -drop_limit:
            degradation_code = "REDEMPTION_DEGRADATION_TRIP"
            degradation_detail = (
                f"CUPED relative uplift regressed ({cuped.relative_uplift:.4f} < "
                f"-{drop_limit:.4f}, p={cuped.p_value:.6f})"
            )
        else:
            ips = cuped.ips_report
            if ips.status_code == "IPS_OK" and ips.control_ips_rate > 1e-9:
                ips_rel = ips.ips_uplift / ips.control_ips_rate
                if ips_rel < -drop_limit:
                    degradation_code = "IPS_DEGRADATION_TRIP"
                    degradation_detail = (
                        f"IPS position-debiased uplift regressed ({ips_rel:.4f} < "
                        f"-{drop_limit:.4f}, naive_uplift={ips.naive_uplift:.4f}, "
                        f"ips_uplift={ips.ips_uplift:.4f})"
                    )
                    uplift_delta = round(ips_rel, 8)

    if current.state == "HALF_OPEN":
        if srm_breach:
            detail = (
                f"probe window SRM breach (status={srm.status_code}, "
                f"chi2={srm.chi_square_stat}, p={srm.p_value} < alpha={srm.alpha}); "
                f"probe failed, circuit re-tripped open"
            )
            return "OPEN", "HALF_OPEN_PROBE_FAILED", detail, srm_p, uplift_delta
        if degradation_code is not None:
            return (
                "OPEN",
                "HALF_OPEN_PROBE_FAILED",
                f"probe window degradation ({degradation_code}): {degradation_detail}",
                srm_p,
                uplift_delta,
            )
        return (
            "CLOSED",
            "HALF_OPEN_PROBE_PASSED",
            "guardrail checks healthy on fresh HALF_OPEN probe samples; circuit restored to CLOSED",
            srm_p,
            uplift_delta,
        )

    if current.state == "OPEN":
        # Keep the original trip reason; re-evaluating stale data must not churn versions.
        return (
            "OPEN",
            current.reason_code,
            "breaker remains OPEN pending explicit HALF_OPEN probe after cooldown",
            srm_p,
            uplift_delta,
        )

    if srm_breach:
        detail = (
            f"SRM breach detected (status={srm.status_code}, "
            f"chi2={srm.chi_square_stat}, p={srm.p_value} < alpha={srm.alpha})"
        )
        return "OPEN", "SRM_BREACH_TRIP", detail, srm_p, uplift_delta

    if degradation_code is not None:
        return "OPEN", degradation_code, degradation_detail or "", srm_p, uplift_delta

    return (
        "CLOSED",
        "HEALTHY",
        "SRM and redemption guardrails within policy limits",
        srm_p,
        uplift_delta,
    )
