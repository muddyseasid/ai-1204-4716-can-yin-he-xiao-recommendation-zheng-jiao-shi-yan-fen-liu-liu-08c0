"""Contracts for circuit breaker snapshots and automated trip transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from coupon_ab_breaker.cuped_estimator.contracts import CupedEstimateReport
from coupon_ab_breaker.srm_watchdog.contracts import SRMReport

VALID_BREAKER_STATES = ("CLOSED", "OPEN", "HALF_OPEN")


@dataclass(frozen=True)
class BreakerSnapshot:
    """Persisted circuit breaker state for one orthogonal layer."""

    layer_id: str
    state: str
    fallback_variant: str
    reason_code: str
    reason_detail: str
    srm_p_value: float | None
    uplift_delta: float | None
    version: int
    tripped_at: str | None
    updated_at: str
    half_open_at: str | None = None
    probe_ratio: float | None = None
    probe_start_ts: int | None = None
    probe_end_ts: int | None = None

    def is_open(self) -> bool:
        return self.state == "OPEN"

    def is_half_open(self) -> bool:
        return self.state == "HALF_OPEN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "state": self.state,
            "fallback_variant": self.fallback_variant,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "srm_p_value": self.srm_p_value,
            "uplift_delta": self.uplift_delta,
            "version": self.version,
            "tripped_at": self.tripped_at,
            "updated_at": self.updated_at,
            "half_open_at": self.half_open_at,
            "probe_ratio": self.probe_ratio,
            "probe_start_ts": self.probe_start_ts,
            "probe_end_ts": self.probe_end_ts,
        }

    @classmethod
    def from_store_row(cls, row: dict[str, Any]) -> BreakerSnapshot:
        return cls(
            layer_id=str(row["layer_id"]),
            state=str(row["state"]),
            fallback_variant=str(row["fallback_variant"]),
            reason_code=str(row["reason_code"]),
            reason_detail=str(row["reason_detail"]),
            srm_p_value=(
                float(row["srm_p_value"]) if row.get("srm_p_value") is not None else None
            ),
            uplift_delta=(
                float(row["uplift_delta"]) if row.get("uplift_delta") is not None else None
            ),
            version=int(row["version"]),
            tripped_at=row.get("tripped_at"),
            updated_at=str(row.get("updated_at", "")),
            half_open_at=row.get("half_open_at"),
            probe_ratio=(
                float(row["probe_ratio"]) if row.get("probe_ratio") is not None else None
            ),
            probe_start_ts=(
                int(row["probe_start_ts"]) if row.get("probe_start_ts") is not None else None
            ),
            probe_end_ts=(
                int(row["probe_end_ts"]) if row.get("probe_end_ts") is not None else None
            ),
        )


@dataclass(frozen=True)
class HalfOpenProbePlan:
    """Resolved HALF_OPEN probe window and the traffic share it may release."""

    probe_ratio: float
    probe_start_ts: int
    probe_end_ts: int
    evaluated_at: int
    observation_ts: int
    cooldown_seconds: int
    cooldown_satisfied: bool
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_ratio": self.probe_ratio,
            "probe_start_ts": self.probe_start_ts,
            "probe_end_ts": self.probe_end_ts,
            "evaluated_at": self.evaluated_at,
            "observation_ts": self.observation_ts,
            "cooldown_seconds": self.cooldown_seconds,
            "cooldown_satisfied": self.cooldown_satisfied,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class BreakerEvaluationInput:
    """Signal bundle evaluated by the circuit breaker engine."""

    layer_id: str
    fallback_variant: str
    srm_report: SRMReport | None = None
    cuped_report: CupedEstimateReport | None = None
    max_redemption_drop_relative: float = 0.05
    probe_sample_count: int | None = None
    min_probe_sample: int = 30
    probe_ratio: float = 0.05
    probe_start_ts: int | None = None
    probe_end_ts: int | None = None
    observation_ts: int | None = None


@dataclass(frozen=True)
class BreakerTransitionDecision:
    """Outcome of evaluating breaker signals and applying any state writeback."""

    layer_id: str
    previous_state: str
    new_state: str
    transitioned: bool
    triggered_by: str
    reason_detail: str
    snapshot: BreakerSnapshot
    probe: HalfOpenProbePlan | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "previous_state": self.previous_state,
            "new_state": self.new_state,
            "transitioned": self.transitioned,
            "triggered_by": self.triggered_by,
            "reason_detail": self.reason_detail,
            "snapshot": self.snapshot.to_dict(),
            "probe": self.probe.to_dict() if self.probe is not None else None,
        }
