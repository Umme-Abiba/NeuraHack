"""Verification suite and CLI proof for database initialization, baseline loading,
quirk handling, 28-day synthetic baseline generation, and invalid_ingest.csv rejection.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import DEFAULT_DB_PATH, fetch_table_counts, get_db, init_db
from backend.ingest.loader import (
    DEFAULT_DATA_PACK_DIR,
    DataPackLoader,
    SchemaRegistry,
    normalize_csv_row,
    resolve_report_dma_from_gazetteer,
    validate_against_schema_dict,
)
from backend.ingest.synthetic_gen import fetch_dma_metrics_df


class TestBaselineIngestAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        cls.loader = DataPackLoader(db_path=DEFAULT_DB_PATH, data_pack_dir=DEFAULT_DATA_PACK_DIR)
        cls.load_summary = cls.loader.load_all_baseline_samples(
            reset_db=True,
            generate_synthetic_history=True,
            synthetic_days=28,
            save_snapshot=True,
        )
        cls.invalid_result = cls.loader.ingest_invalid_metrics_test()

    def test_all_baseline_files_accepted_with_zero_rejections(self) -> None:
        expected_counts = {
            "dma_master": 8,
            "dma_boundaries": 2,
            "landmark_gazetteer": 8,
            "critical_sites": 5,
            "crews": 5,
            "dma_metrics": 17,
            "pressure_events": 3,
            "work_orders": 4,
            "citizen_reports": 5,
        }
        for key, expected_accepted in expected_counts.items():
            file_stats = self.load_summary["files"][key]
            self.assertEqual(file_stats["accepted_rows"], expected_accepted, f"Mismatch on {key}")
            self.assertEqual(file_stats["rejected_rows"], 0, f"Unexpected rejection on {key}")

    def test_known_quirks_handled_properly(self) -> None:
        # 1. Pipe-separated data_quality_flags normalization -> list[str]
        metrics_schema = SchemaRegistry().get("dma_metrics")
        multi_flag_row = normalize_csv_row(
            {
                "dma_id": "DMA-GUL-014",
                "ts": "2025-12-01T18:00:00Z",
                "metered_consumption_kl": "706.0",
                "night_flow_kl_h": "21.5",
                "inflow_kl": "778.0",
                "data_quality_flags": "stale|estimated",
                "ground_truth_tag": "",
            },
            metrics_schema,
        )
        validate_against_schema_dict(multi_flag_row, metrics_schema)
        self.assertEqual(multi_flag_row["data_quality_flags"], ["stale", "estimated"])
        self.assertIsNone(multi_flag_row["ground_truth_tag"])

        with get_db(DEFAULT_DB_PATH) as conn:
            # 2. Literal 'null' in work_orders.csv -> SQL NULL / Python None
            wo_null_rows = conn.execute(
                "SELECT wo_id, assignee_role FROM work_orders WHERE wo_id IN ('WO-9100', 'WO-9155')"
            ).fetchall()
            self.assertEqual(len(wo_null_rows), 2)
            for r in wo_null_rows:
                self.assertIsNone(r["assignee_role"], f"{r['wo_id']} assignee_role should be None")

            wo_assigned = conn.execute(
                "SELECT assignee_role FROM work_orders WHERE wo_id = 'WO-8831'"
            ).fetchone()
            self.assertEqual(wo_assigned["assignee_role"], "crew_lead_night")

            # 3. Official vs generated GeoJSON boundaries
            official = conn.execute(
                "SELECT dma_id FROM dma_master WHERE has_official_polygon = 1 ORDER BY dma_id"
            ).fetchall()
            self.assertEqual([r["dma_id"] for r in official], ["DMA-GUL-014", "DMA-MDP-007"])

            # 4. Gazetteer resolution: unambiguous Dhanmondi 27 -> DMA-DHN-003; ambiguous 'Mirpur' -> flagged
            known_dmas = {
                r["dma_id"] for r in conn.execute("SELECT dma_id FROM dma_master").fetchall()
            }
            dhn_dma, method, ambig = resolve_report_dma_from_gazetteer(
                conn, None, "Dhanmondi 27", "WASA line dry Dhanmondi 27", known_dmas
            )
            self.assertEqual((dhn_dma, method, ambig), ("DMA-DHN-003", "gazetteer_landmark", 0))

            mirpur_dma, mirpur_method, mirpur_ambig = resolve_report_dma_from_gazetteer(
                conn, None, "Mirpur", "Mirpur water issue", known_dmas
            )
            self.assertIsNone(mirpur_dma)
            self.assertEqual(mirpur_method, "ambiguous_review_required")
            self.assertEqual(mirpur_ambig, 1)

    def test_starter_rows_unchanged_and_28d_synthetic_marked_true(self) -> None:
        with get_db(DEFAULT_DB_PATH) as conn:
            df = fetch_dma_metrics_df(conn, include_quarantined_ground_truth=True)

        # Total rows = 17 starter + (8 DMAs * 28 synthetic days = 224) = 241
        self.assertEqual(len(df), 241)
        starter_df = df[~df["is_synthetic"]].copy()
        synth_df = df[df["is_synthetic"]].copy()
        self.assertEqual(len(starter_df), 17)
        self.assertEqual(len(synth_df), 224)

        # Every DMA has exactly 28 synthetic rows
        per_dma_counts = synth_df.groupby("dma_id")["id"].count().to_dict()
        self.assertEqual(len(per_dma_counts), 8)
        for dma_id, cnt in per_dma_counts.items():
            self.assertEqual(cnt, 28, f"{dma_id} should have 28 synthetic rows")

        # Verify physical invariant: night_flow_kl_h < inflow_kl / 24 in every single row
        self.assertTrue((df["night_flow_kl_h"] < (df["inflow_kl"] / 24.0)).all())

        # Verify all 17 original rows match Data_Pack/samples/dma_metrics.csv exactly
        csv_path = DEFAULT_DATA_PACK_DIR / "samples" / "dma_metrics.csv"
        with csv_path.open("r", encoding="utf-8") as fh:
            raw_starter = list(csv.DictReader(fh))
        self.assertEqual(len(raw_starter), 17)

        for raw in raw_starter:
            match = starter_df[
                (starter_df["dma_id"] == raw["dma_id"]) & (starter_df["ts"] == raw["ts"])
            ]
            self.assertEqual(len(match), 1)
            row = match.iloc[0]
            self.assertAlmostEqual(row["metered_consumption_kl"], float(raw["metered_consumption_kl"]))
            self.assertAlmostEqual(row["night_flow_kl_h"], float(raw["night_flow_kl_h"]))
            self.assertAlmostEqual(row["inflow_kl"], float(raw["inflow_kl"]))
            self.assertEqual(row["data_quality_flags"], raw["data_quality_flags"].split("|"))
            self.assertFalse(bool(row["is_synthetic"]))

        # Verify DMA-GUL-014 Dec 1 (21.5 kL/h) is ~+18% above 28d synthetic baseline mean
        gul_synth_mean = synth_df[synth_df["dma_id"] == "DMA-GUL-014"]["night_flow_kl_h"].mean()
        uplift_pct = ((21.5 - gul_synth_mean) / gul_synth_mean) * 100.0
        self.assertTrue(16.0 <= uplift_pct <= 20.5, f"Expected ~18% uplift, got {uplift_pct:.2f}%")

    def test_invalid_ingest_csv_all_6_rows_rejected_and_logged(self) -> None:
        self.assertEqual(self.invalid_result.total_rows, 6)
        self.assertEqual(self.invalid_result.accepted_rows, 0)
        self.assertEqual(self.invalid_result.rejected_rows, 6)

        codes = [r.error_code for r in self.invalid_result.rejections]
        expected_codes = [
            "SCHEMA_MINIMUM_VIOLATION",  # Row 2: metered_consumption_kl = -50.0
            "INVALID_DATETIME_FORMAT",   # Row 3: ts = 'not-a-timestamp'
            "UNKNOWN_DMA_ID_FK",         # Row 4: dma_id = 'DMA-XXX-999'
            "SCHEMA_ENUM_VIOLATION",     # Row 5: data_quality_flags = 'unknown_flag'
            "NUMERIC_PARSE_ERROR",       # Row 6: metered_consumption_kl = 'abc'
            "REQUIRED_FIELD_MISSING",    # Row 7: dma_id = ''
        ]
        self.assertEqual(codes, expected_codes)

        with get_db(DEFAULT_DB_PATH) as conn:
            db_rejs = conn.execute(
                "SELECT row_number, error_code, error_message FROM ingest_rejections ORDER BY rejection_id ASC"
            ).fetchall()
            self.assertEqual(len(db_rejs), 6)
            self.assertEqual([r["error_code"] for r in db_rejs], expected_codes)
            # Confirm dma_metrics still has exact 241 valid rows (zero invalid pollution)
            total_metrics = conn.execute("SELECT COUNT(*) AS cnt FROM dma_metrics").fetchone()["cnt"]
            self.assertEqual(total_metrics, 241)

    def test_optional_holdout_injection_partial_completion_in_isolated_db(self) -> None:
        """Verify Section 12 optional self-test: holdout_injection.csv partial record completion."""
        mem_conn_loader = DataPackLoader(db_path=":memory:", data_pack_dir=DEFAULT_DATA_PACK_DIR)
        with get_db(":memory:") as conn:
            from backend.database import SCHEMA_SQL

            conn.executescript(SCHEMA_SQL)
            mem_conn_loader.load_dma_master(conn, DEFAULT_DATA_PACK_DIR / "samples" / "dma_master.csv")
            mem_conn_loader.load_dma_metrics(conn, DEFAULT_DATA_PACK_DIR / "samples" / "dma_metrics.csv")
            holdout_res = mem_conn_loader.ingest_holdout_injection(conn)

            self.assertEqual(holdout_res.total_rows, 2)
            self.assertEqual(holdout_res.accepted_rows, 2)
            self.assertEqual(holdout_res.rejected_rows, 0)

            rows = conn.execute(
                """
                SELECT dma_id, night_flow_kl_h, data_quality_flags, is_synthetic, record_source
                FROM dma_metrics
                WHERE record_source = 'holdout_test'
                ORDER BY dma_id ASC
                """
            ).fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["dma_id"], "DMA-BRD-005")
            self.assertAlmostEqual(rows[0]["night_flow_kl_h"], 14.2)
            self.assertEqual(json.loads(rows[0]["data_quality_flags"]), ["estimated"])
            self.assertEqual(rows[1]["dma_id"], "DMA-UTT-011")
            self.assertAlmostEqual(rows[1]["night_flow_kl_h"], 11.1)


def print_verification_report() -> None:
    counts = fetch_table_counts(DEFAULT_DB_PATH)
    print("\n" + "=" * 76)
    print("SQLITE DATABASE TABLE COUNTS AFTER BASELINE SEED + INVALID INGEST TEST")
    print("=" * 76)
    for tbl, cnt in counts.items():
        print(f"  {tbl:<24} : {cnt}")

    with get_db(DEFAULT_DB_PATH) as conn:
        split_counts = conn.execute(
            """
            SELECT is_synthetic, record_source, COUNT(*) AS cnt
            FROM dma_metrics
            GROUP BY is_synthetic, record_source
            ORDER BY is_synthetic ASC
            """
        ).fetchall()
        print("\nDMA_METRICS BREAKDOWN (is_synthetic=0 starter vs is_synthetic=1 28d baseline):")
        for r in split_counts:
            print(
                f"  is_synthetic={bool(r['is_synthetic'])!s:<5} | "
                f"record_source={r['record_source']:<20} | rows={r['cnt']}"
            )

        rejs = conn.execute(
            """
            SELECT row_number, source_file, error_code, error_message
            FROM ingest_rejections
            ORDER BY rejection_id ASC
            """
        ).fetchall()
        print("\nLOGGED REJECTIONS IN `ingest_rejections` TABLE:")
        for r in rejs:
            print(
                f"  Line {r['row_number']} ({r['source_file']}) -> "
                f"[{r['error_code']}] {r['error_message']}"
            )
    print("=" * 76 + "\n")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBaselineIngestAndValidation)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    print_verification_report()
