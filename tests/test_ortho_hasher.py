"""Unit tests for M2 ortho_hasher (TRAP-54 and cross-layer orthogonality)."""

from __future__ import annotations

import unittest

from coupon_ab_breaker.core.exp_store import ExperimentStore
from coupon_ab_breaker.layer_topology import (
    LayerTopologyService,
    LayerUpdateRequest,
    VariantWeightSpec,
)
from coupon_ab_breaker.ortho_hasher import OrthoHasherService


class TestOrthoHasher(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ExperimentStore(":memory:")
        self.topology = LayerTopologyService(self.store)
        self.hasher = OrthoHasherService(self.store, self.topology)
        self.topology.register_or_update_layer(
            LayerUpdateRequest(
                layer_id="layer_recall",
                layer_name="recall_layer",
                domain_id="dining_home",
                salt="salt_recall_unique_1",
                experiment_start_ts=1735689600,
                variants=(
                    VariantWeightSpec("exp_recall", "control", 0.5, is_control=True),
                    VariantWeightSpec("exp_recall", "dense_v1", 0.5),
                ),
            )
        )
        self.topology.register_or_update_layer(
            LayerUpdateRequest(
                layer_id="layer_rank",
                layer_name="rank_layer",
                domain_id="dining_home",
                salt="salt_rank_unique_2",
                experiment_start_ts=1735689600,
                variants=(
                    VariantWeightSpec("exp_rank", "control", 0.5, is_control=True),
                    VariantWeightSpec("exp_rank", "rerank_v2", 0.5),
                ),
            )
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_deterministic_hashing_and_cache_hit_behavior(self) -> None:
        first = self.hasher.route_user("diner_1001", "layer_recall")
        second = self.hasher.route_user("diner_1001", "layer_recall")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.bucket_id, second.bucket_id)
        self.assertEqual(first.variant_id, second.variant_id)
        self.assertEqual(self.hasher.cache_stats().hits, 1)

    def test_trap54_salt_change_invalidates_stale_route_cache_automatically(self) -> None:
        """TRAP-54: updating layer salt must invalidate stale cached routes and recompute."""
        users = [f"cache_diner_{i:03d}" for i in range(40)]
        before = {u: self.hasher.route_user(u, "layer_recall") for u in users}
        self.assertEqual(self.hasher.cache_stats().invalidations, 0)

        self.topology.register_or_update_layer(
            LayerUpdateRequest(
                layer_id="layer_recall",
                layer_name="recall_layer",
                domain_id="dining_home",
                salt="salt_recall_rotated_v2",
                experiment_start_ts=1735689600,
                expected_version=1,
                variants=(
                    VariantWeightSpec("exp_recall", "control", 0.5, is_control=True),
                    VariantWeightSpec("exp_recall", "dense_v1", 0.5),
                ),
            )
        )

        after = {u: self.hasher.route_user(u, "layer_recall") for u in users}
        self.assertGreater(self.hasher.cache_stats().invalidations, 0)
        changed_buckets = sum(1 for u in users if before[u].bucket_id != after[u].bucket_id)
        self.assertGreater(changed_buckets, 25)
        for u in users:
            self.assertFalse(after[u].cache_hit)
            self.assertEqual(after[u].topology_version, 2)
            self.assertNotEqual(after[u].topology_hash, before[u].topology_hash)

    def test_trap54_breaker_state_change_invalidates_cache_and_forces_control(self) -> None:
        """TRAP-54: tripping circuit breaker in SQLite immediately invalidates route cache."""
        target_user = next(
            f"u_{i}"
            for i in range(200)
            if self.hasher.route_user(f"u_{i}", "layer_rank").variant_id == "rerank_v2"
        )
        warm = self.hasher.route_user(target_user, "layer_rank")
        self.assertTrue(warm.cache_hit)
        self.assertEqual(warm.variant_id, "rerank_v2")

        self.store.save_breaker_state(
            layer_id="layer_rank",
            state="OPEN",
            fallback_variant="control",
            reason_code="SRM_BREACH_TRIP",
            reason_detail="simulated trip",
            srm_p_value=1e-7,
            uplift_delta=-0.09,
            expected_version=1,
        )

        after_trip = self.hasher.route_user(target_user, "layer_rank")
        self.assertFalse(after_trip.cache_hit)
        self.assertTrue(after_trip.forced_control_fallback)
        self.assertEqual(after_trip.variant_id, "control")
        self.assertEqual(after_trip.breaker_state, "OPEN")
        self.assertEqual(after_trip.breaker_version, 2)

    def test_half_open_routes_only_probe_bucket_to_treatment_and_rest_to_control(self) -> None:
        """HALF_OPEN releases only the small probe bucket; all other traffic stays on fallback."""
        self.store.save_breaker_state(
            layer_id="layer_rank",
            state="HALF_OPEN",
            fallback_variant="control",
            reason_code="MANUAL_HALF_OPEN",
            reason_detail="probe window",
            srm_p_value=None,
            uplift_delta=None,
            expected_version=1,
            half_open_at="2020-01-01T00:00:00Z",
            probe_ratio=0.1,
            probe_start_ts=1735689600,
            probe_end_ts=1735689600 + 3600,
        )
        users = [f"half_u_{i}" for i in range(400)]
        decisions = [self.hasher.route_user(u, "layer_rank", request_ts=1735689600 + 10) for u in users]
        probe_users = [d for d in decisions if d.probe_traffic]
        fallback_users = [d for d in decisions if not d.probe_traffic]
        self.assertGreater(len(probe_users), 0)
        self.assertGreater(len(fallback_users), 0)
        self.assertLess(len(probe_users) / len(decisions), 0.2)
        for d in fallback_users:
            self.assertEqual(d.variant_id, "control")
            self.assertTrue(d.forced_control_fallback)
            self.assertEqual(d.reason_code, "HALF_OPEN_CONTROL_FALLBACK")
        for d in probe_users:
            self.assertFalse(d.forced_control_fallback)
            self.assertIn(d.variant_id, ("control", "rerank_v2"))
            self.assertEqual(d.breaker_state, "HALF_OPEN")
            self.assertEqual(d.reason_code, "HALF_OPEN_PROBE_BUCKET")

    def test_half_open_outside_probe_window_falls_back_to_control(self) -> None:
        self.store.save_breaker_state(
            layer_id="layer_rank",
            state="HALF_OPEN",
            fallback_variant="control",
            reason_code="MANUAL_HALF_OPEN",
            reason_detail="probe window",
            srm_p_value=None,
            uplift_delta=None,
            expected_version=1,
            half_open_at="2020-01-01T00:00:00Z",
            probe_ratio=0.5,
            probe_start_ts=1735689600,
            probe_end_ts=1735689600 + 3600,
        )
        decisions = [
            self.hasher.route_user(f"window_u_{i}", "layer_rank", request_ts=1735689600 + 7200)
            for i in range(20)
        ]
        for d in decisions:
            self.assertEqual(d.variant_id, "control")
            self.assertTrue(d.forced_control_fallback)
            self.assertFalse(d.probe_traffic)

    def test_cross_layer_orthogonality_passes_chi_square_independence(self) -> None:
        users = [f"ortho_user_{i:05d}" for i in range(1200)]
        audit = self.hasher.audit_orthogonality("layer_recall", "layer_rank", users)
        self.assertEqual(audit.status_code, "ORTHOGONAL_OK")
        self.assertTrue(audit.is_orthogonal)
        self.assertEqual(audit.degrees_of_freedom, 1)
        self.assertLess(audit.chi_square, audit.critical_value)

    def test_route_all_layers_covers_every_registered_layer(self) -> None:
        decisions = self.hasher.route_all_layers("diner_multi_01")
        layer_ids = [d.layer_id for d in decisions]
        self.assertEqual(layer_ids, ["layer_rank", "layer_recall"])

    def test_unknown_layer_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.hasher.route_user("diner_x", "nonexistent_layer")


if __name__ == "__main__":
    unittest.main()
