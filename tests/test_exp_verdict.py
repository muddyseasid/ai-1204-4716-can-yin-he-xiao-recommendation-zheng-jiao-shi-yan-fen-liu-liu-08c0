"""Unit tests for M7 exp_verdict (reconciliation, propagation audit, and verdict ledger)."""

from __future__ import annotations

import unittest

from coupon_ab_breaker.core.exp_store import ExperimentStore, iso_to_timestamp
from coupon_ab_breaker.cuped_estimator import CupedEstimatorService
from coupon_ab_breaker.exp_verdict import ExpVerdictService
from coupon_ab_breaker.layer_topology import (
    LayerTopologyService,
    LayerUpdateRequest,
    VariantWeightSpec,
)


class TestExpVerdict(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ExperimentStore(":memory:")
        self.start_ts = 1735689600
        self.topology = LayerTopologyService(self.store)
        self.cuped = CupedEstimatorService(self.store)
        self.verdict_svc = ExpVerdictService(self.store)
        self.topology.register_or_update_layer(
            LayerUpdateRequest(
                layer_id="layer_verdict",
                layer_name="verdict_layer",
                domain_id="dining_home",
                salt="salt_verdict_01",
                experiment_start_ts=self.start_ts,
                variants=(
                    VariantWeightSpec("exp_v", "control", 0.5, is_control=True),
                    VariantWeightSpec("exp_v", "treatment_v", 0.5),
                ),
            )
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_healthy_positive_experiment_issues_release_approved_verdict(self) -> None:
        events = []
        for i in range(1, 141):
            uid = f"ok_u_{i}"
            var = "control" if i % 2 == 0 else "treatment_v"
            base = 1000.0 + (i % 10) * 100.0
            events.append(
                {
                    "event_id": f"pre_{i}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": uid,
                    "variant_id": "control",
                    "event_ts": self.start_ts - 3600,
                    "redeemed": True,
                    "gmv_cents": base,
                    "slot_position": 1,
                    "propensity": 0.7,
                    "phase": "pre",
                }
            )
            redeemed = (i % 4 != 0) if var == "treatment_v" else (i % 2 == 0)
            events.append(
                {
                    "event_id": f"exp_{i}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": uid,
                    "variant_id": var,
                    "event_ts": self.start_ts + 1000 + i,
                    "redeemed": redeemed,
                    "gmv_cents": (base + 300.0) if (var == "treatment_v" and redeemed) else (base if redeemed else 0.0),
                    "slot_position": 1,
                    "propensity": 0.7,
                    "phase": "exp",
                }
            )
        self.cuped.ingest_events(events)

        verdict = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            probe_user_ids=["probe_1", "probe_2", "probe_3"],
        )
        self.assertEqual(verdict.decision, "RELEASE_APPROVED")
        self.assertEqual(verdict.breaker_state, "CLOSED")
        self.assertTrue(verdict.reconciliation_ok)
        self.assertEqual(len(verdict.audit_checksum), 24)
        self.assertEqual(len(self.verdict_svc.list_verdicts("layer_verdict")), 1)

    def test_srm_breach_verdict_trips_breaker_and_proves_probe_fallback(self) -> None:
        events = []
        for i in range(1, 161):
            var = "control" if i <= 125 else "treatment_v"
            events.append(
                {
                    "event_id": f"srm_e_{i}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": f"srm_u_{i}",
                    "variant_id": var,
                    "event_ts": self.start_ts + 500 + i,
                    "redeemed": (i % 3 == 0),
                    "gmv_cents": 1500.0 if (i % 3 == 0) else 0.0,
                    "slot_position": 1,
                    "propensity": 0.8,
                    "phase": "exp",
                }
            )
        self.cuped.ingest_events(events)

        verdict = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            probe_user_ids=[f"post_trip_{i}" for i in range(15)],
        )
        self.assertEqual(verdict.decision, "CIRCUIT_TRIPPED_FALLBACK")
        self.assertEqual(verdict.breaker_state, "OPEN")
        self.assertTrue(verdict.reconciliation_ok)
        self.assertTrue(verdict.reconciliation.breaker_propagation_ok)
        self.assertEqual(verdict.reconciliation.open_breaker_violations, 0)
        self.assertEqual(verdict.reconciliation.receipt_count, 15)

    def test_reconciliation_catches_open_breaker_propagation_violation(self) -> None:
        self.store.save_breaker_state(
            layer_id="layer_verdict",
            state="OPEN",
            fallback_variant="control",
            reason_code="MANUAL_TRIP",
            reason_detail="open breaker",
            srm_p_value=0.0001,
            uplift_delta=-0.1,
            expected_version=1,
        )
        # Inject a rogue receipt that routed to treatment_v AFTER breaker_version=2 OPEN
        self.store.record_assignment_receipt(
            {
                "receipt_id": "rogue_rcpt_01",
                "request_id": "req_rogue",
                "user_id": "u_rogue",
                "layer_id": "layer_verdict",
                "experiment_id": "exp_v",
                "variant_id": "treatment_v",
                "bucket_id": 7500,
                "topology_version": 1,
                "topology_hash": self.topology.get_layer("layer_verdict").topology_hash,  # type: ignore[union-attr]
                "breaker_state": "OPEN",
                "breaker_version": 2,
                "forced_control_fallback": False,
                "matched_rule_id": None,
                "reason_code": "ROGUE_BYPASS",
            }
        )
        verdict = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            auto_enforce_breaker=False,
        )
        self.assertFalse(verdict.reconciliation_ok)
        self.assertEqual(verdict.reconciliation.open_breaker_violations, 1)
        self.assertEqual(verdict.decision, "AUDIT_RECONCILIATION_FAILED")

    def test_empty_traffic_layer_issues_degraded_empty_state_verdict(self) -> None:
        verdict = self.verdict_svc.evaluate_and_issue_verdict(layer_id="layer_verdict")
        self.assertEqual(verdict.decision, "DEGRADED_EMPTY_STATE")
        self.assertEqual(verdict.srm_status, "EMPTY_TRAFFIC")
        self.assertTrue(verdict.reconciliation_ok)

    def test_verdict_checksum_is_deterministic_for_identical_state(self) -> None:
        v1 = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict", persist_verdict=False
        )
        v2 = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict", persist_verdict=False
        )
        self.assertEqual(v1.verdict_id, v2.verdict_id)
        self.assertEqual(v1.audit_checksum, v2.audit_checksum)

    def test_unknown_layer_raises_key_error_on_verdict(self) -> None:
        with self.assertRaises(KeyError):
            self.verdict_svc.evaluate_and_issue_verdict(layer_id="missing_layer")

    def _open_verdict(self) -> object:
        events = []
        for i in range(1, 161):
            var = "control" if i <= 125 else "treatment_v"
            events.append(
                {
                    "event_id": f"ho_e_{i}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": f"ho_u_{i}",
                    "variant_id": var,
                    "event_ts": self.start_ts + 500 + i,
                    "redeemed": (i % 3 == 0),
                    "gmv_cents": 1500.0 if (i % 3 == 0) else 0.0,
                    "slot_position": 1,
                    "propensity": 0.8,
                    "phase": "exp",
                }
            )
        self.cuped.ingest_events(events)
        return self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            probe_user_ids=[f"post_trip_{i}" for i in range(15)],
        )

    def test_half_open_not_entered_before_cooldown_remains_open(self) -> None:
        verdict = self._open_verdict()
        self.assertEqual(verdict.breaker_state, "OPEN")
        trip_ts = iso_to_timestamp(verdict.to_dict()["reconciliation"] and "2024-12-31T00:00:00Z")
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        probed = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=iso_to_timestamp(snap.tripped_at) + 60,
        )
        self.assertEqual(probed.breaker_state, "OPEN")
        self.assertEqual(probed.decision, "CIRCUIT_TRIPPED_FALLBACK")
        self.assertIsNone(self.verdict_svc._breaker.get_snapshot("layer_verdict").probe_start_ts)

    def test_half_open_entered_after_cooldown_and_insufficient_probe_holds(self) -> None:
        verdict = self._open_verdict()
        self.assertEqual(verdict.breaker_state, "OPEN")
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        cool = self.verdict_svc._breaker.probe_config()["cooldown_seconds"]
        started = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=iso_to_timestamp(snap.tripped_at) + cool + 1,
        )
        self.assertEqual(started.breaker_state, "HALF_OPEN")
        self.assertEqual(started.decision, "HALF_OPEN_PROBE_PENDING")
        held = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            now_ts=iso_to_timestamp(snap.tripped_at) + cool + 200,
        )
        self.assertEqual(held.breaker_state, "HALF_OPEN")
        self.assertEqual(held.decision, "HALF_OPEN_PROBE_PENDING")
        self.assertEqual(held.srm_status, "EMPTY_TRAFFIC")

    def test_half_open_probe_srm_ignores_forced_control_skew(self) -> None:
        """Forced-control traffic outside the probe bucket must not false-trip probe SRM."""
        from coupon_ab_breaker.ortho_hasher.hash_router import compute_probe_selection

        self._open_verdict()
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        cool = self.verdict_svc._breaker.probe_config()["cooldown_seconds"]
        probe_start = iso_to_timestamp(snap.tripped_at) + cool + 1
        self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=probe_start,
        )
        probe_end = self.verdict_svc._breaker.get_snapshot("layer_verdict").probe_end_ts
        # Balanced healthy probe users (both arms) inside the probe bucket.
        probe_ids = [
            f"skew_probe_{i}"
            for i in range(4000)
            if compute_probe_selection(
                f"skew_probe_{i}", "layer_verdict", "salt_verdict_01", 0.05
            )
        ][:260]
        probe_events = []
        for idx, uid in enumerate(probe_ids):
            var = "control" if idx < len(probe_ids) // 2 else "treatment_v"
            probe_events.append(
                {
                    "event_id": f"skew_probe_evt_{idx}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": uid,
                    "variant_id": var,
                    "event_ts": probe_start + 10 + idx,
                    "redeemed": (idx % 2 == 0),
                    "gmv_cents": 1000.0 if (idx % 2 == 0) else 0.0,
                    "slot_position": 1,
                    "propensity": 0.8,
                    "phase": "exp",
                }
            )
        self.cuped.ingest_events(probe_events)
        # Heavy forced-control traffic from users outside the probe bucket.
        skew = [
            {
                "event_id": f"skew_evt_{i}",
                "layer_id": "layer_verdict",
                "experiment_id": "exp_v",
                "user_id": f"skew_forced_control_{i}",
                "variant_id": "control",
                "event_ts": probe_start + 10 + i,
                "redeemed": False,
                "gmv_cents": 0.0,
                "slot_position": 1,
                "propensity": 0.8,
                "phase": "exp",
            }
            for i in range(600)
            if not compute_probe_selection(
                f"skew_forced_control_{i}", "layer_verdict", "salt_verdict_01", 0.05
            )
        ]
        self.cuped.ingest_events(skew)
        held = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            now_ts=probe_start + 400,
        )
        # The skewed forced-control traffic is excluded from probe scoring, so a balanced
        # healthy probe batch restores CLOSED rather than false-tripping SRM.
        self.assertEqual(held.breaker_state, "CLOSED")
        self.assertNotEqual(held.srm_status, "SRM_DETECTED")

    def test_half_open_probe_uses_only_probe_window_samples(self) -> None:
        """Pre-trip degraded history must not be reused to close the circuit."""
        self._open_verdict()
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        cool = self.verdict_svc._breaker.probe_config()["cooldown_seconds"]
        probe_start = iso_to_timestamp(snap.tripped_at) + cool + 1
        started = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=probe_start,
        )
        self.assertEqual(started.breaker_state, "HALF_OPEN")
        probe_end = started.to_dict() and self.verdict_svc._breaker.get_snapshot(
            "layer_verdict"
        ).probe_end_ts

        # Inject a healthy probe-window batch from users that are actually in the probe bucket.
        from coupon_ab_breaker.ortho_hasher.hash_router import compute_probe_selection

        probe_ids = [
            f"probe_candidate_{i}"
            for i in range(4000)
            if compute_probe_selection(
                f"probe_candidate_{i}", "layer_verdict", "salt_verdict_01", 0.05
            )
        ][:260]
        batch = []
        for idx, uid in enumerate(probe_ids):
            var = "control" if idx < len(probe_ids) // 2 else "treatment_v"
            redeemed = (idx % 2 == 0) if var == "control" else True
            batch.append(
                {
                    "event_id": f"probe_evt_{idx}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": uid,
                    "variant_id": var,
                    "event_ts": probe_start + 10 + idx,
                    "redeemed": redeemed,
                    "gmv_cents": 1200.0 if redeemed else 0.0,
                    "slot_position": 1,
                    "propensity": 0.8,
                    "phase": "exp",
                }
            )
        self.cuped.ingest_events(batch)
        closed = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            now_ts=probe_end,
        )
        self.assertEqual(closed.breaker_state, "CLOSED")
        self.assertGreater(closed.cuped_uplift, 0.0)
        self.assertTrue(closed.reconciliation_ok)
        self.assertEqual(closed.decision, "RELEASE_APPROVED")


    def test_half_open_probe_failure_re_trips_open(self) -> None:
        """A failing probe with enough samples must restore OPEN, never CLOSED."""
        self._open_verdict()
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        cool = self.verdict_svc._breaker.probe_config()["cooldown_seconds"]
        probe_start = iso_to_timestamp(snap.tripped_at) + cool + 1
        self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=probe_start,
        )
        probe_end = self.verdict_svc._breaker.get_snapshot("layer_verdict").probe_end_ts
        from coupon_ab_breaker.ortho_hasher.hash_router import compute_probe_selection

        probe_ids = [
            f"bad_probe_cand_{i}"
            for i in range(4000)
            if compute_probe_selection(
                f"bad_probe_cand_{i}", "layer_verdict", "salt_verdict_01", 0.05
            )
        ][:260]
        batch = []
        for idx, uid in enumerate(probe_ids):
            var = "control" if idx < 200 else "treatment_v"
            batch.append(
                {
                    "event_id": f"bad_probe_{idx}",
                    "layer_id": "layer_verdict",
                    "experiment_id": "exp_v",
                    "user_id": uid,
                    "variant_id": var,
                    "event_ts": probe_start + 10 + idx,
                    "redeemed": (idx % 3 == 0),
                    "gmv_cents": 1500.0 if (idx % 3 == 0) else 0.0,
                    "slot_position": 1,
                    "propensity": 0.8,
                    "phase": "exp",
                }
            )
        self.cuped.ingest_events(batch)
        failed = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            now_ts=probe_end,
        )
        self.assertEqual(failed.breaker_state, "OPEN")
        self.assertEqual(failed.decision, "CIRCUIT_TRIPPED_FALLBACK")
        self.assertIsNone(self.verdict_svc._breaker.get_snapshot("layer_verdict").probe_start_ts)


    def test_half_open_probe_rolls_window_forward_when_samples_insufficient(self) -> None:
        """Expired sample-starved probe must extend its window, not strand HALF_OPEN."""
        self._open_verdict()
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        cool = self.verdict_svc._breaker.probe_config()["cooldown_seconds"]
        probe_start = iso_to_timestamp(snap.tripped_at) + cool + 1
        started = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=probe_start,
        )
        self.assertEqual(started.breaker_state, "HALF_OPEN")
        old_end = self.verdict_svc._breaker.get_snapshot("layer_verdict").probe_end_ts
        later = old_end + 100
        rolled = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            now_ts=later,
        )
        self.assertEqual(rolled.breaker_state, "HALF_OPEN")
        self.assertEqual(rolled.decision, "HALF_OPEN_PROBE_PENDING")
        new_snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        self.assertEqual(new_snap.probe_start_ts, later)
        self.assertGreater(new_snap.probe_end_ts, old_end)

    def test_half_open_probe_only_traffic_receipts_reconcile_without_violation(self) -> None:
        """HALF_OPEN receipts split between probe (treatment) and control fallback must reconcile."""
        self._open_verdict()
        snap = self.verdict_svc._breaker.get_snapshot("layer_verdict")
        cool = self.verdict_svc._breaker.probe_config()["cooldown_seconds"]
        probe_start = iso_to_timestamp(snap.tripped_at) + cool + 1
        self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            request_half_open_probe=True,
            now_ts=probe_start,
        )
        probe_end = self.verdict_svc._breaker.get_snapshot("layer_verdict").probe_end_ts
        self.assertIsNotNone(probe_end)
        held = self.verdict_svc.evaluate_and_issue_verdict(
            layer_id="layer_verdict",
            probe_user_ids=[f"half_traffic_{i}" for i in range(100)],
            probe_ts=probe_start + 10,
            now_ts=probe_start + 20,
        )
        self.assertEqual(held.breaker_state, "HALF_OPEN")
        self.assertTrue(held.reconciliation_ok)
        self.assertEqual(held.reconciliation.open_breaker_violations, 0)
        self.assertGreaterEqual(held.reconciliation.half_open_probe_receipt_count, 0)


if __name__ == "__main__":
    unittest.main()
