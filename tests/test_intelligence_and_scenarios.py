"""Comprehensive unit & integration test suite for `backend/intelligence/` and Scenario replays.

Covers:
1. All 4 distinct roles (`role_temporal`, `role_hydraulic`, `role_nlp`, `role_ranker`) on Baseline.
2. `role_temporal`: physical leak vs `billing_batch` negative apparent loss vs pure `heat_demand_surge`.
3. `role_nlp`: Bangla/English/Banglish gazetteer mapping, `'Mirpur'` ambiguity (`needs_review=True`),
   and 6h TF-IDF + cosine similarity deduplication.
4. `role_ranker`: critical site proximity (`<400m` clinic) and `crews.csv` constraint (only `CREW-N1` free).
5. `fusion_policy`: Scenario B report flood (`verification_first=True`, lowered hydraulic confidence),
   Scenario C stale/offline (`degraded_mode=True` per-DMA, preserved timestamps, `confidence_level='low'`),
   Scenario B+C combined tie-breaker, Bangla alert generation, and anti-theft / no-auto-shutoff guardrails.
6. `fallback`: single-role outage graceful degradation and fallback heuristic ranker.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import get_db
from backend.ingest.loader import DEFAULT_DATA_PACK_DIR, DataPackLoader
from backend.ingest.scenario_runner import ScenarioRunner
from backend.intelligence import sanitize_safe_language
from backend.intelligence.fusion_policy import FusionPolicyEngine
from backend.intelligence.role_nlp import map_landmark_or_text_to_dma
from backend.intelligence.role_temporal import TemporalNRWRole


class TestIntelligenceAndScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = str(Path(cls._tmp_dir.name) / "test_nrw.db")
        cls.snap_path = str(Path(cls._tmp_dir.name) / "test_snapshot.db")

        cls.loader = DataPackLoader(db_path=cls.db_path, data_pack_dir=DEFAULT_DATA_PACK_DIR)
        cls.loader.load_all_baseline_samples(
            reset_db=True,
            generate_synthetic_history=True,
            synthetic_days=28,
            save_snapshot=False,
        )
        from backend.database import save_baseline_snapshot

        save_baseline_snapshot(cls.db_path, cls.snap_path)
        cls.runner = ScenarioRunner(db_path=cls.db_path, data_pack_dir=DEFAULT_DATA_PACK_DIR)
        cls.engine = FusionPolicyEngine()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def _reset(self) -> None:
        self.runner.reset_to_baseline(self.snap_path)

    def test_01_baseline_ranking_crews_bangla_and_4_roles(self) -> None:
        self._reset()
        outcomes = self.engine.evaluate_all(self.db_path)
        self.assertEqual(len(outcomes), 8)

        by_dma = {o.dma_id: o for o in outcomes}
        top_two_ids = {outcomes[0].dma_id, outcomes[1].dma_id}
        self.assertEqual(top_two_ids, {"DMA-GUL-014", "DMA-MDP-007"})

        gul = by_dma["DMA-GUL-014"]
        self.assertEqual(gul.pattern_code, "corroborated_physical_leak")
        self.assertEqual(gul.confidence_level, "high")
        self.assertFalse(gul.degraded_mode)
        self.assertFalse(gul.auto_dispatch)
        self.assertEqual(gul.assigned_crew_suggestion, "CREW-N1")

        # Verify all 4 distinct intelligence roles contributed to DMA-GUL-014
        for role_key in ("temporal_nrw", "hydraulic_stress", "citizen_nlp", "impact_ranker"):
            self.assertIn(role_key, gul.ranking_factors)
            self.assertGreater(gul.ranking_factors[role_key], 0.0, f"{role_key} must contribute > 0")
            self.assertEqual(gul.role_outputs[role_key]["status"], "ok")

        # Verify Role 4 crew constraint: only CREW-N1 available on 2025-12-01 night shift
        ranker_metrics = gul.role_outputs["impact_ranker"]["metrics"]
        self.assertEqual(ranker_metrics["available_crew_ids"], ["CREW-N1"])
        self.assertIn("CREW-N2", ranker_metrics["busy_crew_ids"])
        self.assertLessEqual(ranker_metrics["nearest_critical_site"]["distance_m"], 400)

        # Verify Bangla alert contains DMA ID, Bangla script, and safe acoustic step
        self.assertIn("DMA-GUL-014", gul.alert_bn)
        self.assertIn("শব্দ শনাক্তকারী যন্ত্র", gul.alert_bn)
        self.assertIn("১৮%", gul.alert_bn)

    def test_02_temporal_role_disentangles_leak_vs_billing_batch_vs_heat_surge(self) -> None:
        self._reset()
        t_role = TemporalNRWRole()
        with get_db(self.db_path) as conn:
            # 1. Pure heat surge on DMA-MDP-007 at 2025-11-29T00:00:00Z
            heat_res = t_role.evaluate_dma(conn, "DMA-MDP-007", eval_ts="2025-11-29T00:00:00Z")
            self.assertEqual(heat_res.pattern_hint, "heat_demand_surge")
            self.assertLess(heat_res.score, 0.25)

            # 2. Billing batch negative apparent loss on DMA-DHN-003 at 2025-11-30T00:00:00Z
            bill_res = t_role.evaluate_dma(conn, "DMA-DHN-003", eval_ts="2025-11-30T00:00:00Z")
            self.assertEqual(bill_res.pattern_hint, "billing_batch_artifact")
            self.assertLess(bill_res.metrics["current_apparent_loss_kl"], 0.0)
            self.assertLess(bill_res.score, 0.15)

            # 3. Physical leak onset on DMA-GUL-014 at 2025-12-01T00:00:00Z
            leak_res = t_role.evaluate_dma(conn, "DMA-GUL-014", eval_ts="2025-12-01T00:00:00Z")
            self.assertEqual(leak_res.pattern_hint, "physical_leak_suspected")
            self.assertGreater(leak_res.score, 0.55)

        # Also verify Scenario A (billing spike overlay on DMA-JTR-002)
        self.runner.replay_scenario("A")
        outcomes_a = {o.dma_id: o for o in self.engine.evaluate_all(self.db_path)}
        jtr_a = outcomes_a["DMA-JTR-002"]
        self.assertEqual(jtr_a.pattern_code, "billing_batch_artifact")
        self.assertIn("CREW-D3", jtr_a.recommended_next_step)

    def test_03_nlp_gazetteer_multilingual_and_mirpur_ambiguity(self) -> None:
        self._reset()
        with get_db(self.db_path) as conn:
            # Bangla landmark -> DMA-GUL-014
            m_bn = map_landmark_or_text_to_dma(
                conn, landmark=None, text="বেড়িবাঁধ এলাকায় পানির চাপ খুব কম"
            )
            self.assertEqual(m_bn["dma_id"], "DMA-GUL-014")
            self.assertFalse(m_bn["needs_review"])

            # Banglish text with Mirpur 10 -> DMA-MDP-007
            m_banglish = map_landmark_or_text_to_dma(
                conn, landmark=None, text="Mirpur 10 e shower e pani kom"
            )
            self.assertEqual(m_banglish["dma_id"], "DMA-MDP-007")
            self.assertFalse(m_banglish["needs_review"])

            # Ambiguous 'Mirpur' alone -> must flag needs_review=True and NOT guess DMA
            m_ambig_en = map_landmark_or_text_to_dma(
                conn, landmark="Mirpur", text="Water pressure very low in Mirpur"
            )
            self.assertIsNone(m_ambig_en["dma_id"])
            self.assertTrue(m_ambig_en["needs_review"])

            m_ambig_bn = map_landmark_or_text_to_dma(
                conn, landmark=None, text="মিরপুর এলাকায় পানি নেই"
            )
            self.assertIsNone(m_ambig_bn["dma_id"])
            self.assertTrue(m_ambig_bn["needs_review"])

    def test_04_scenario_b_report_flood_dedup_and_verification_first_conflict(self) -> None:
        self._reset()
        base_dhn = {o.dma_id: o for o in self.engine.evaluate_all(self.db_path)}["DMA-DHN-003"]
        base_hyd_conf = base_dhn.role_outputs["hydraulic_stress"]["confidence"]

        self.runner.replay_scenario("B")
        outcomes_b = self.engine.evaluate_all(self.db_path)
        by_dma = {o.dma_id: o for o in outcomes_b}
        dhn = by_dma["DMA-DHN-003"]

        # 1. All 10 burst reports (including 3 without dma_id_hint) mapped & deduplicated within 6h
        nlp_metrics = dhn.role_outputs["citizen_nlp"]["metrics"]
        self.assertEqual(nlp_metrics["raw_reports_6h"], 10)
        self.assertLessEqual(nlp_metrics["unique_clusters_6h"], 3)
        self.assertGreaterEqual(nlp_metrics["duplicates_suppressed_6h"], 7)

        # 2. Conflict policy: verification_first=True, review_required=True, lowered hydraulic confidence
        self.assertEqual(dhn.pattern_code, "report_surge_uncorroborated")
        self.assertTrue(dhn.verification_first)
        self.assertTrue(dhn.review_required)
        self.assertLess(dhn.role_outputs["hydraulic_stress"]["confidence"], base_hyd_conf)
        self.assertNotEqual(dhn.confidence_level, "high")
        self.assertGreaterEqual(len(dhn.signal_disagreements), 1)

        # 3. Corroborated physical leaks still outrank uncorroborated viral burst
        self.assertEqual({outcomes_b[0].dma_id, outcomes_b[1].dma_id}, {"DMA-GUL-014", "DMA-MDP-007"})
        self.assertLessEqual(dhn.rank, 4)

    def test_05_scenario_c_stale_offline_per_dma_degraded_and_bc_combined(self) -> None:
        self._reset()
        self.runner.replay_scenario("C")
        outcomes_c = {o.dma_id: o for o in self.engine.evaluate_all(self.db_path)}

        gul = outcomes_c["DMA-GUL-014"]
        mdp = outcomes_c["DMA-MDP-007"]
        dhn = outcomes_c["DMA-DHN-003"]

        # DMA-GUL-014: stale sensor since 14:32Z, last metric 00:00Z preserved, overlay 18:00Z, LOW confidence
        self.assertTrue(gul.degraded_mode)
        self.assertEqual(gul.confidence_level, "low")
        self.assertTrue(gul.review_required)
        self.assertEqual(gul.telemetry_timestamps["feed_status"], "stale")
        self.assertEqual(gul.telemetry_timestamps["sensor_last_live_at"], "2025-12-01T14:32:00Z")
        self.assertEqual(gul.telemetry_timestamps["flag_overlay_ts"], "2025-12-01T18:00:00Z")
        self.assertEqual(gul.telemetry_timestamps["last_metric_ts"], "2025-12-01T00:00:00Z")
        self.assertEqual(gul.telemetry_timestamps["staleness_minutes"], 208)
        self.assertIn("কম", gul.alert_bn)  # Bangla 'low' confidence

        # DMA-MDP-007: offline sensor since 10:05Z -> degraded_mode + LOW confidence
        self.assertTrue(mdp.degraded_mode)
        self.assertEqual(mdp.confidence_level, "low")
        self.assertEqual(mdp.telemetry_timestamps["feed_status"], "offline")
        self.assertEqual(mdp.telemetry_timestamps["sensor_last_live_at"], "2025-12-01T10:05:00Z")

        # DMA-DHN-003: sensor is live -> NOT in degraded mode (proving per-DMA scoping!)
        self.assertFalse(dhn.degraded_mode)
        self.assertEqual(dhn.telemetry_timestamps["feed_status"], "live")

        # Tie-breaker test: Combined B+C on same baseline
        self.runner.replay_scenario("B+C", reset_first=True)
        outcomes_bc = {o.dma_id: o for o in self.engine.evaluate_all(self.db_path)}
        self.assertTrue(outcomes_bc["DMA-GUL-014"].degraded_mode)
        self.assertEqual(outcomes_bc["DMA-DHN-003"].pattern_code, "report_surge_uncorroborated")
        self.assertFalse(outcomes_bc["DMA-DHN-003"].degraded_mode)

    def test_06_fallback_resilience_and_safety_guardrails(self) -> None:
        self._reset()

        # 1. Single role down -> fuses remaining 3 roles, surfaces missing_roles, lowers confidence
        degraded_outcomes = self.engine.evaluate_all(
            self.db_path, disabled_roles={"citizen_nlp"}
        )
        gul_deg = {o.dma_id: o for o in degraded_outcomes}["DMA-GUL-014"]
        self.assertEqual(gul_deg.missing_roles, ["citizen_nlp"])
        self.assertTrue(gul_deg.degraded_mode)
        self.assertTrue(gul_deg.review_required)
        self.assertEqual(gul_deg.confidence_level, "low")
        self.assertEqual(gul_deg.ranking_factors["citizen_nlp"], 0.0)
        self.assertGreater(gul_deg.ranking_factors["temporal_nrw"], 0.0)

        # 2. Fallback heuristic ranker when primary ML/role scoring unavailable
        fb_outcomes = self.engine.evaluate_all(self.db_path, force_fallback_ranker=True)
        self.assertEqual(len(fb_outcomes), 8)
        for item in fb_outcomes:
            self.assertTrue(item.fallback_used)
            self.assertTrue(item.review_required)
            self.assertFalse(item.auto_dispatch)

        # 3. Lexical guardrail: illegal_connection_review WO & prohibited theft/shutoff phrases scrubbed
        scrubbed = sanitize_safe_language(
            "Confirmed theft and pilferage detected; trigger auto-shutoff and shut off valve."
        )
        for banned in ("confirmed theft", "pilferage", "auto-shutoff", "shut off valve"):
            self.assertNotIn(banned, scrubbed.lower())


def print_scenario_comparison() -> None:
    tmp_dir = tempfile.TemporaryDirectory()
    db_p = str(Path(tmp_dir.name) / "demo.db")
    snap_p = str(Path(tmp_dir.name) / "snap.db")
    ldr = DataPackLoader(db_path=db_p, data_pack_dir=DEFAULT_DATA_PACK_DIR)
    ldr.load_all_baseline_samples(reset_db=True, generate_synthetic_history=True, save_snapshot=False)
    from backend.database import save_baseline_snapshot

    save_baseline_snapshot(db_p, snap_p)
    runner = ScenarioRunner(db_path=db_p, data_pack_dir=DEFAULT_DATA_PACK_DIR)
    eng = FusionPolicyEngine()

    for label, sc in [("BASELINE", None), ("SCENARIO B (Report Flood)", "B"), ("SCENARIO C (Stale/Offline)", "C")]:
        runner.reset_to_baseline(snap_p)
        if sc:
            runner.replay_scenario(sc)
        ranked = eng.evaluate_all(db_p)
        print("\n" + "=" * 88)
        print(f"TOP 4 RANKED QUEUE — {label}")
        print("=" * 88)
        for item in ranked[:4]:
            print(
                f"  #{item.rank} {item.dma_id} | score={item.priority_score:5.1f} | "
                f"conf={item.confidence_level.upper():<6} ({item.confidence_score:.2f}) | "
                f"degraded={str(item.degraded_mode):<5} | verif_first={str(item.verification_first):<5} | "
                f"pattern={item.pattern_code}"
            )
        if label == "BASELINE":
            gul = next(x for x in ranked if x.dma_id == "DMA-GUL-014")
            print("\n  Sample Grounded Bangla Alert (DMA-GUL-014):")
            print(f"  {gul.alert_bn}")
    tmp_dir.cleanup()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestIntelligenceAndScenarios)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    print_scenario_comparison()
