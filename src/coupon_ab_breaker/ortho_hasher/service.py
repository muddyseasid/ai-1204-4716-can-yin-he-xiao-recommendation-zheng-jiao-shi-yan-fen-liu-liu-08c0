"""Service facade for deterministic orthogonal layer routing."""

from __future__ import annotations

from typing import Iterable

from coupon_ab_breaker.core.exp_store import ExperimentStore
from coupon_ab_breaker.layer_topology.contracts import LayerDefinition
from coupon_ab_breaker.layer_topology.service import LayerTopologyService
from coupon_ab_breaker.ortho_hasher.contracts import (
    HashRouteDecision,
    OrthogonalityAudit,
    RoutingCacheStats,
)
from coupon_ab_breaker.ortho_hasher.hash_router import (
    VersionedRouteCache,
    compute_probe_selection,
    compute_sha256_bucket,
    evaluate_cross_layer_independence,
    locate_allocation,
)

# M2 keeps its own hard fallback; the authoritative probe share is persisted with the
# breaker state by M6 so routing never has to read M6 policy internals.
DEFAULT_PROBE_RATIO = 0.05


class OrthoHasherService:
    """Routes users across orthogonal experiment layers with automatic version invalidation."""

    def __init__(
        self,
        store: ExperimentStore,
        topology_service: LayerTopologyService | None = None,
    ) -> None:
        self._store = store
        self._topology = topology_service or LayerTopologyService(store)
        self._cache = VersionedRouteCache()

    def route_user(
        self,
        user_id: str,
        layer_id: str,
        request_ts: int | None = None,
    ) -> HashRouteDecision:
        """Compute or retrieve a version-safe route decision for one user on one layer.

        OPEN forces every user to the control fallback. HALF_OPEN admits only the small
        deterministic probe bucket back onto the real experiment variant; all remaining
        traffic is kept on the control fallback so degradation cannot spread layer-wide.
        """
        layer = self._topology.get_layer(layer_id)
        if layer is None:
            raise KeyError(f"unknown layer_id: {layer_id}")
        breaker = self._store.get_breaker_state(layer_id)
        breaker_state = str(breaker["state"])
        breaker_version = int(breaker["version"])

        cached = self._cache.get(
            layer_id=layer.layer_id,
            user_id=user_id,
            topology_hash=layer.topology_hash,
            breaker_version=breaker_version,
        )
        if cached is not None:
            return cached

        bucket_id = compute_sha256_bucket(
            user_id=user_id,
            layer_id=layer.layer_id,
            salt=layer.salt,
            total_buckets=layer.total_buckets,
        )
        alloc = locate_allocation(layer, bucket_id)
        fallback_variant = str(
            breaker.get("fallback_variant") or layer.control_variant_for(alloc.experiment_id)
        )

        forced_fallback = False
        probe_traffic = False
        if breaker_state == "OPEN":
            variant_id = fallback_variant
            forced_fallback = True
            reason_code = "CIRCUIT_BREAKER_OPEN"
        elif breaker_state == "HALF_OPEN":
            probe_ratio = _probe_ratio_from_row(breaker)
            in_probe = self._within_probe_window(breaker, request_ts) and compute_probe_selection(
                user_id=user_id,
                layer_id=layer.layer_id,
                salt=layer.salt,
                probe_ratio=probe_ratio,
            )
            if in_probe:
                # Probe-bucket users keep their natural arm (control or treatment) so the
                # probe population stays balanced and SRM-scorable against expected ratios.
                variant_id = alloc.variant_id
                probe_traffic = True
                forced_fallback = False
                reason_code = "HALF_OPEN_PROBE_BUCKET"
            else:
                variant_id = fallback_variant
                forced_fallback = True
                reason_code = "HALF_OPEN_CONTROL_FALLBACK"
        else:
            variant_id = alloc.variant_id
            reason_code = "HASH_BUCKET_ASSIGNED"

        decision = HashRouteDecision(
            user_id=user_id,
            layer_id=layer.layer_id,
            experiment_id=alloc.experiment_id,
            variant_id=variant_id,
            bucket_id=bucket_id,
            topology_version=layer.version,
            topology_hash=layer.topology_hash,
            breaker_state=breaker_state,
            breaker_version=breaker_version,
            forced_control_fallback=forced_fallback,
            cache_hit=False,
            reason_code=reason_code,
            probe_traffic=probe_traffic,
        )

        self._cache.put(decision)
        return decision

    def _within_probe_window(self, breaker: dict, request_ts: int | None) -> bool:
        if request_ts is None:
            return True
        start = breaker.get("probe_start_ts")
        end = breaker.get("probe_end_ts")
        if start is None or end is None:
            return True
        return int(start) <= int(request_ts) < int(end)

    def route_all_layers(self, user_id: str) -> list[HashRouteDecision]:
        """Assign a single user across every registered orthogonal layer."""
        layers = self._topology.list_layers()
        return [self.route_user(user_id=user_id, layer_id=layer.layer_id) for layer in layers]

    def audit_orthogonality(
        self, layer_a_id: str, layer_b_id: str, user_ids: Iterable[str]
    ) -> OrthogonalityAudit:
        layer_a = self._require_layer(layer_a_id)
        layer_b = self._require_layer(layer_b_id)
        return evaluate_cross_layer_independence(layer_a, layer_b, user_ids)

    def cache_stats(self) -> RoutingCacheStats:
        return self._cache.stats()

    def _require_layer(self, layer_id: str) -> LayerDefinition:
        layer = self._topology.get_layer(layer_id)
        if layer is None:
            raise KeyError(f"unknown layer_id: {layer_id}")
        return layer


def _probe_ratio_from_row(breaker: dict) -> float:
    ratio = breaker.get("probe_ratio")
    if ratio is None:
        return float(DEFAULT_PROBE_RATIO)
    return float(ratio)
