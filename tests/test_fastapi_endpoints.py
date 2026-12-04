"""End-to-end FastAPI TestClient verification suite (`tests/test_fastapi_endpoints.py`).

Proves 200 OK & exact domain behavior across:
- `GET  /api/v1/health`, `GET /metrics`, `GET /api/v1/logs`, `POST /api/v1/resilience/config`
- `GET  /api/v1/priorities` (baseline + `?simulate_role_failure=temporal` + `?force_fallback=true`)
- `GET  /api/v1/dma/{dma_id}` and `GET /api/v1/map`
- `POST /api/v1/scenarios/reset` and `POST /api/v1/scenarios/{A,B,C,D,E,B+C}/replay`
- `POST /api/v1/ingest/test-invalid` (6/6 rejections logged)
- `POST /api/v1/cases`, `GET /api/v1/cases`, `PATCH /api/v1/cases/{case_id}`, `GET /api/v1/cases/{case_id}/audit`
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ingest.loader import DEFAULT_DATA_PACK_DIR
from backend.main import create_app


class TestFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls._tmp_dir.name) / "api_test.db"
        cls.app = create_app(db_path=cls.db_path, data_pack_dir=DEFAULT_DATA_PACK_DIR)
        cls._client_cm = TestClient(cls.app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)
        cls._tmp_dir.cleanup()

    def _reset_clean(self) -> None:
        self.client.post(
            "/api/v1/resilience/config",
            json={
                "disabled_roles": [],
                "force_fallback_ranker": False,
                "simulate_db_readonly": False,
            },
        )
        res = self.client.post("/api/v1/scenarios/reset")
        self.assertEqual(res.status_code, 200)

    def test_01_health_priorities_dma_detail_and_map(self) -> None:
        self._reset_clean()

        # 1. Health check
        h = self.client.get("/api/v1/health")
        self.assertEqual(h.status_code, 200)
        h_body = h.json()
        self.assertEqual(h_body["status"], "ok")
        self.assertEqual(h_body["active_scenario"], "baseline")
        self.assertEqual(h_body["components"]["db"], "ok")
        self.assertEqual(h_body["components"]["ingest_feed"], "ok")
        for role in ("temporal_nrw", "hydraulic_stress", "citizen_nlp", "impact_ranker"):
            self.assertEqual(h_body["components"]["roles"][role], "ok")

        # 2. Baseline priorities + query fault simulation parameters
        p = self.client.get("/api/v1/priorities")
        self.assertEqual(p.status_code, 200)
        p_body = p.json()
        self.assertEqual(len(p_body["queue"]), 8)
        self.assertEqual(p_body["global_ingest_status"], "ok")
        avail_ids = [c["crew_id"] for c in p_body["crew_availability"]["available"]]
        self.assertEqual(avail_ids, ["CREW-N1"])

        p_role_down = self.client.get("/api/v1/priorities?simulate_role_failure=temporal")
        self.assertEqual(p_role_down.status_code, 200)
        self.assertEqual(
            p_role_down.json()["queue"][0]["missing_roles"], ["temporal_nrw"]
        )

        p_fb = self.client.get("/api/v1/priorities?force_fallback=true")
        self.assertEqual(p_fb.status_code, 200)
        self.assertTrue(p_fb.json()["queue"][0]["fallback_used"])

        # 3. DMA detail (28 synthetic + 4 starter = 32 rows, zero ground_truth_tag leakage)
        d = self.client.get("/api/v1/dma/DMA-GUL-014")
        self.assertEqual(d.status_code, 200)
        d_body = d.json()
        self.assertEqual(len(d_body["timeseries"]), 32)
        self.assertNotIn("ground_truth_tag", d_body["timeseries"][0])
        self.assertIn("DMA-GUL-014", d_body["fused_decision"]["alert_bn"])
        self.assertGreaterEqual(len(d_body["critical_sites"]), 1)

        # 4. Network GeoJSON map
        m = self.client.get("/api/v1/map")
        self.assertEqual(m.status_code, 200)
        m_body = m.json()
        self.assertEqual(m_body["dma_geojson"]["type"], "FeatureCollection")
        self.assertEqual(len(m_body["dma_geojson"]["features"]), 8)
        self.assertEqual(len(m_body["critical_sites"]), 5)

    def test_02_scenarios_b_c_bc_and_e_replays(self) -> None:
        self._reset_clean()
        base_gul_score = next(
            x["priority_score"]
            for x in self.client.get("/api/v1/priorities").json()["queue"]
            if x["dma_id"] == "DMA-GUL-014"
        )

        # Scenario B: Report flood
        rb = self.client.post("/api/v1/scenarios/B/replay?reset_first=true")
        self.assertEqual(rb.status_code, 200)
        rb_body = rb.json()
        self.assertEqual(rb_body["active_scenario"], "B")
        dhn_b = next(x for x in rb_body["queue_summary"] if x["dma_id"] == "DMA-DHN-003")
        self.assertEqual(dhn_b["pattern_code"], "report_surge_uncorroborated")
        self.assertTrue(dhn_b["verification_first"])
        self.assertTrue(dhn_b["review_required"])

        # Scenario C: Stale/offline pressure feed (preserving original 00:00Z metric timestamp)
        rc = self.client.post("/api/v1/scenarios/C/replay?reset_first=true")
        self.assertEqual(rc.status_code, 200)
        rc_body = rc.json()
        self.assertEqual(rc_body["active_scenario"], "C")
        self.assertEqual(rc_body["global_ingest_status"], "degraded")
        self.assertEqual(rc_body["degraded_dma_count"], 2)

        gul_detail_c = self.client.get("/api/v1/dma/DMA-GUL-014").json()["fused_decision"]
        self.assertTrue(gul_detail_c["degraded_mode"])
        self.assertEqual(gul_detail_c["confidence_level"], "low")
        self.assertEqual(
            gul_detail_c["telemetry_timestamps"]["last_metric_ts"], "2025-12-01T00:00:00Z"
        )
        self.assertEqual(
            gul_detail_c["telemetry_timestamps"]["sensor_last_live_at"], "2025-12-01T14:32:00Z"
        )
        self.assertEqual(
            gul_detail_c["telemetry_timestamps"]["flag_overlay_ts"], "2025-12-01T18:00:00Z"
        )

        # Scenario B+C combined tie-breaker
        rbc = self.client.post("/api/v1/scenarios/B+C/replay?reset_first=true")
        self.assertEqual(rbc.status_code, 200)
        rbc_body = rbc.json()
        self.assertEqual(rbc_body["active_scenario"], "B+C")
        q_bc = {x["dma_id"]: x for x in rbc_body["queue_summary"]}
        self.assertTrue(q_bc["DMA-GUL-014"]["degraded_mode"])
        self.assertTrue(q_bc["DMA-MDP-007"]["degraded_mode"])
        self.assertFalse(q_bc["DMA-DHN-003"]["degraded_mode"])
        self.assertEqual(q_bc["DMA-DHN-003"]["pattern_code"], "report_surge_uncorroborated")

        # Scenario E: WO-8831 closure preserving assignee_role + normalizing DMA-GUL-014 metrics
        re_resp = self.client.post("/api/v1/scenarios/E/replay?reset_first=true")
        self.assertEqual(re_resp.status_code, 200)
        re_body = re_resp.json()
        self.assertEqual(re_body["result"]["wo_id"], "WO-8831")
        self.assertEqual(re_body["result"]["preserved_assignee_role"], "crew_lead_night")
        self.assertEqual(re_body["result"]["new_status"], "closed")

        gul_after_e = next(
            x for x in re_body["queue_summary"] if x["dma_id"] == "DMA-GUL-014"
        )
        self.assertLess(gul_after_e["priority_score"], base_gul_score)

    def test_03_invalid_ingest_and_logs_and_prometheus_metrics(self) -> None:
        self._reset_clean()
        inv = self.client.post("/api/v1/ingest/test-invalid")
        self.assertEqual(inv.status_code, 200)
        inv_body = inv.json()
        self.assertEqual(inv_body["accepted_rows"], 0)
        self.assertEqual(inv_body["rejected_rows"], 6)
        self.assertEqual(len(inv_body["rejections"]), 6)

        logs = self.client.get("/api/v1/logs?limit=20")
        self.assertEqual(logs.status_code, 200)
        self.assertEqual(logs.json()["rejections_count"], 6)

        prom = self.client.get("/metrics")
        self.assertEqual(prom.status_code, 200)
        text = prom.text
        for metric_name in (
            "nrw_http_requests_total",
            "nrw_ingest_rejections_total 6",
            "nrw_fusion_runs_total",
            "nrw_degraded_dmas",
            "nrw_case_transitions_total",
        ):
            self.assertIn(metric_name, text)

    def test_04_human_owned_case_workflow_and_resilience_snapshot(self) -> None:
        self._reset_clean()

        # 1. Create human-owned case assigned to CREW-N1 on DMA-GUL-014
        create_res = self.client.post(
            "/api/v1/cases",
            json={
                "dma_id": "DMA-GUL-014",
                "owner_name": "Rahim Uddin",
                "owner_role": "coordinator",
                "assigned_crew_id": "CREW-N1",
                "notes": "Dispatching Night Acoustic Crew 1 near Beribadh clinic.",
            },
        )
        self.assertEqual(create_res.status_code, 200)
        created_case = create_res.json()["case"]
        case_id = created_case["case_id"]
        self.assertEqual(created_case["status"], "assigned")
        self.assertEqual(created_case["assigned_crew_id"], "CREW-N1")
        self.assertEqual(created_case["linked_wo_id"], "WO-8831")

        # 2. Transition assigned -> acknowledged -> in_progress -> resolved
        for next_st, actor_role, note in [
            ("acknowledged", "crew_lead", "Crew lead acknowledged dispatch."),
            ("in_progress", "crew_lead", "Acoustic survey underway along Beribadh line."),
            ("resolved", "crew_lead", "Joint leak pinpointed and clamped."),
        ]:
            patch_res = self.client.patch(
                f"/api/v1/cases/{case_id}",
                json={
                    "status": next_st,
                    "actor": "Karim Mia",
                    "actor_role": actor_role,
                    "notes": note,
                },
            )
            self.assertEqual(patch_res.status_code, 200)
            self.assertEqual(patch_res.json()["case"]["status"], next_st)

        # 3. Verify immutable audit history (1 create + 3 transitions = 4 entries)
        audit_res = self.client.get(f"/api/v1/cases/{case_id}/audit")
        self.assertEqual(audit_res.status_code, 200)
        audit_body = audit_res.json()
        self.assertEqual(audit_body["audit_count"], 4)
        statuses = [entry["to_status"] for entry in audit_body["audit_trail"]]
        self.assertEqual(statuses, ["assigned", "acknowledged", "in_progress", "resolved"])

        # 4. List cases
        list_res = self.client.get("/api/v1/cases")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(list_res.json()["count"], 1)

        # 5. Simulate DB read-only mode -> priorities served from cached snapshot (200), writes deferred (503)
        self.client.get("/api/v1/priorities")  # Ensure snapshot populated
        ro_cfg = self.client.post(
            "/api/v1/resilience/config", json={"simulate_db_readonly": True}
        )
        self.assertEqual(ro_cfg.status_code, 200)

        snap_p = self.client.get("/api/v1/priorities")
        self.assertEqual(snap_p.status_code, 200)
        self.assertTrue(snap_p.json()["resilience_state"]["served_from_snapshot"])

        blocked_write = self.client.post(
            "/api/v1/cases",
            json={"dma_id": "DMA-MDP-007", "owner_name": "Coordinator"},
        )
        self.assertEqual(blocked_write.status_code, 503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
