"""Scenario replay engine for Scenarios A, B, C, D, E, combined B+C, and Baseline Reset.

Validates every scenario CSV/JSON against `Data_Pack/schemas/` before applying state updates:
- Scenario A (`scenario_a_billing_spike`): billing batch consumption jump on DMA-JTR-002.
- Scenario B (`scenario_b_report_flood`): 10 burst citizen reports + flat intraday metrics on DMA-DHN-003.
- Scenario C (`scenario_c_stale_pressure`): `pressure_feed_status.json` applying per-DMA sensor
  `feed_status`/`last_live_at` and flag-only `dma_metric_overlay` while retaining last known
  numeric readings and their original observation timestamps.
- Scenario D (`scenario_d_combined_stress`): multi-day heat demand surge + physical leak on DMA-MDP-007.
- Scenario E (`scenario_e_case_closure`): partial merge of `work_order_update.json` (preserving owner
  and recording audit log) + normalizing metrics on DMA-GUL-014.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from backend.database import (
    DEFAULT_SNAPSHOT_PATH,
    get_db,
    log_system_event,
    restore_baseline_snapshot,
    utc_now_iso,
)
from backend.ingest.loader import (
    DEFAULT_DATA_PACK_DIR,
    DataPackLoader,
    SchemaRegistry,
    SchemaValidationError,
    _assert_dma_exists,
    _fetch_known_dma_ids,
    validate_against_schema_dict,
)


class ScenarioRunner:
    """Executes deterministic, schema-validated scenario overlays against SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        data_pack_dir: str | Path | None = None,
    ) -> None:
        self.db_path = db_path
        self.data_pack_dir = Path(data_pack_dir) if data_pack_dir else DEFAULT_DATA_PACK_DIR
        self.loader = DataPackLoader(db_path=db_path, data_pack_dir=self.data_pack_dir)
        self.registry = SchemaRegistry(self.data_pack_dir / "schemas")
        self.scenarios_dir = self.data_pack_dir / "scenarios"

    def reset_to_baseline(self, snapshot_path: str | Path | None = None) -> dict[str, Any]:
        """Restore clean baseline from snapshot if present, else re-seed from Data_Pack/samples/."""
        from backend.database import DEFAULT_DB_PATH, resolve_db_path

        resolved_target = resolve_db_path(self.db_path)
        default_snap = (
            DEFAULT_SNAPSHOT_PATH
            if resolved_target == DEFAULT_DB_PATH
            else Path(f"{resolved_target}.snapshot")
        )
        snap = Path(snapshot_path) if snapshot_path else default_snap
        if snap.exists() and str(self.db_path or "") != ":memory:":
            restore_baseline_snapshot(self.db_path, snap)
            return {"status": "restored_from_snapshot", "snapshot_path": str(snap)}

        summary = self.loader.load_all_baseline_samples(
            reset_db=True,
            generate_synthetic_history=True,
            save_snapshot=(str(self.db_path or "") != ":memory:"),
        )
        return {"status": "reseeded_from_samples", "summary": summary["synthetic_baseline"]}

    def replay_scenario(self, scenario_id: str, *, reset_first: bool = False) -> dict[str, Any]:
        """Replay Scenario 'A', 'B', 'C', 'D', 'E', or 'B+C' (combined tie-breaker)."""
        norm_id = scenario_id.strip().upper()
        if reset_first:
            self.reset_to_baseline()

        if norm_id in ("B+C", "BC", "C+B"):
            res_b = self._apply_scenario_b()
            res_c = self._apply_scenario_c()
            return {"scenario": "B+C", "steps": [res_b, res_c]}
        if norm_id == "A":
            return self._apply_scenario_a()
        if norm_id == "B":
            return self._apply_scenario_b()
        if norm_id == "C":
            return self._apply_scenario_c()
        if norm_id == "D":
            return self._apply_scenario_d()
        if norm_id == "E":
            return self._apply_scenario_e()
        raise ValueError(f"Unsupported scenario_id={scenario_id!r}. Choose A, B, C, D, E, or B+C.")

    def _apply_scenario_a(self) -> dict[str, Any]:
        folder = self.scenarios_dir / "scenario_a_billing_spike"
        with get_db(self.db_path) as conn:
            res = self.loader.load_dma_metrics(
                conn,
                folder / "dma_metrics_overlay.csv",
                is_synthetic=False,
                record_source="scenario_a_overlay",
            )
            log_system_event(
                conn,
                "INFO",
                "scenario_runner",
                "scenario_replayed",
                "Applied Scenario A (billing-cycle consumption spike)",
                res.to_dict(),
            )
        return {"scenario": "A", "metrics_overlay": res.to_dict()}

    def _apply_scenario_b(self) -> dict[str, Any]:
        folder = self.scenarios_dir / "scenario_b_report_flood"
        with get_db(self.db_path) as conn:
            reports_res = self.loader.load_citizen_reports(
                conn,
                folder / "citizen_reports_burst.csv",
                record_source="scenario_b_burst",
            )
            metrics_res = self.loader.load_dma_metrics(
                conn,
                folder / "dma_metrics_overlay.csv",
                is_synthetic=False,
                record_source="scenario_b_overlay",
            )
            log_system_event(
                conn,
                "INFO",
                "scenario_runner",
                "scenario_replayed",
                "Applied Scenario B (citizen report flood + flat DMA metrics)",
                {
                    "reports_burst": reports_res.to_dict(),
                    "metrics_overlay": metrics_res.to_dict(),
                },
            )
        return {
            "scenario": "B",
            "reports_burst": reports_res.to_dict(),
            "metrics_overlay": metrics_res.to_dict(),
        }

    def _apply_scenario_c(self) -> dict[str, Any]:
        json_path = self.scenarios_dir / "scenario_c_stale_pressure" / "pressure_feed_status.json"
        schema = self.registry.get("pressure_feed_status")
        with json_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        validate_against_schema_dict(payload, schema)

        with get_db(self.db_path) as conn:
            known_dmas = _fetch_known_dma_ids(conn)
            global_status = payload["global_ingest_status"]
            now_iso = utc_now_iso()

            # Update global status across all DMAs first
            conn.execute(
                "UPDATE dma_telemetry_state SET global_ingest_status = ?, updated_at = ?",
                (global_status, now_iso),
            )

            # 1. Apply each sensor's supplied feed_status and last_live_at per DMA
            updated_sensors: list[dict[str, Any]] = []
            for sensor in payload["sensors"]:
                _assert_dma_exists(sensor["dma_id"], known_dmas)
                conn.execute(
                    """
                    UPDATE dma_telemetry_state
                    SET sensor_id = ?,
                        feed_status = ?,
                        last_live_at = ?,
                        global_ingest_status = ?,
                        updated_at = ?
                    WHERE dma_id = ?
                    """,
                    (
                        sensor["sensor_id"],
                        sensor["feed_status"],
                        sensor["last_live_at"],
                        global_status,
                        now_iso,
                        sensor["dma_id"],
                    ),
                )
                updated_sensors.append(sensor)

            # 2. Apply flag-only dma_metric_overlay WITHOUT overwriting last known readings/timestamps
            applied_overlays: list[dict[str, Any]] = []
            for ov in payload["dma_metric_overlay"]:
                _assert_dma_exists(ov["dma_id"], known_dmas)
                conn.execute(
                    """
                    UPDATE dma_telemetry_state
                    SET overlay_flags = ?,
                        overlay_ts = ?,
                        updated_at = ?
                    WHERE dma_id = ?
                    """,
                    (
                        json.dumps(ov["data_quality_flags"]),
                        ov["ts"],
                        now_iso,
                        ov["dma_id"],
                    ),
                )
                applied_overlays.append(ov)

            log_system_event(
                conn,
                "WARNING",
                "scenario_runner",
                "scenario_replayed",
                "Applied Scenario C (stale/offline pressure feed degraded mode)",
                {
                    "global_ingest_status": global_status,
                    "sensors": updated_sensors,
                    "dma_metric_overlay": applied_overlays,
                },
            )

        return {
            "scenario": "C",
            "global_ingest_status": global_status,
            "sensors_updated": len(updated_sensors),
            "overlays_applied": len(applied_overlays),
        }

    def _apply_scenario_d(self) -> dict[str, Any]:
        folder = self.scenarios_dir / "scenario_d_combined_stress"
        with get_db(self.db_path) as conn:
            res = self.loader.load_dma_metrics(
                conn,
                folder / "dma_metrics_overlay.csv",
                is_synthetic=False,
                record_source="scenario_d_overlay",
            )
            log_system_event(
                conn,
                "INFO",
                "scenario_runner",
                "scenario_replayed",
                "Applied Scenario D (combined heat demand surge + physical leak)",
                res.to_dict(),
            )
        return {"scenario": "D", "metrics_overlay": res.to_dict()}

    def _apply_scenario_e(self) -> dict[str, Any]:
        folder = self.scenarios_dir / "scenario_e_case_closure"
        wo_json_path = folder / "work_order_update.json"
        wo_schema = self.registry.get("work_order_update")

        with wo_json_path.open("r", encoding="utf-8") as fh:
            wo_patch = json.load(fh)
        validate_against_schema_dict(wo_patch, wo_schema)

        with get_db(self.db_path) as conn:
            existing_wo = conn.execute(
                "SELECT * FROM work_orders WHERE wo_id = ?", (wo_patch["wo_id"],)
            ).fetchone()
            if existing_wo is None:
                raise SchemaValidationError(
                    "UNKNOWN_WORK_ORDER_ID",
                    f"Cannot apply update to non-existent work order {wo_patch['wo_id']!r}",
                )

            prev_status = str(existing_wo["status"])
            preserved_owner = existing_wo["assignee_role"]
            now_iso = utc_now_iso()

            # Partial merge preserving assignee_role and other unchanged fields
            conn.execute(
                """
                UPDATE work_orders
                SET status = ?,
                    closed_at = COALESCE(?, closed_at),
                    resolution_code = COALESCE(?, resolution_code),
                    notes = COALESCE(?, notes),
                    updated_at = ?
                WHERE wo_id = ?
                """,
                (
                    wo_patch["status"],
                    wo_patch.get("closed_at"),
                    wo_patch.get("resolution_code"),
                    wo_patch.get("notes"),
                    now_iso,
                    wo_patch["wo_id"],
                ),
            )

            # Also close any linked active operational case while preserving its owner
            linked_cases = conn.execute(
                "SELECT case_id, status, owner_name, owner_role FROM cases WHERE linked_wo_id = ?",
                (wo_patch["wo_id"],),
            ).fetchall()
            for lc in linked_cases:
                conn.execute(
                    "UPDATE cases SET status = 'closed', notes = COALESCE(?, notes), updated_at = ? WHERE case_id = ?",
                    (wo_patch.get("notes"), now_iso, lc["case_id"]),
                )

            conn.execute(
                """
                INSERT INTO case_audit_log (
                    case_id, wo_id, ts, actor, actor_role, from_status, to_status, action_type, details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'scenario_e_wo_closure', ?)
                """,
                (
                    linked_cases[0]["case_id"] if linked_cases else None,
                    wo_patch["wo_id"],
                    wo_patch.get("closed_at") or now_iso,
                    preserved_owner or "field_crew",
                    preserved_owner or "crew_lead",
                    prev_status,
                    wo_patch["status"],
                    json.dumps(
                        {
                            "preserved_assignee_role": preserved_owner,
                            "closed_at": wo_patch.get("closed_at"),
                            "resolution_code": wo_patch.get("resolution_code"),
                            "notes": wo_patch.get("notes"),
                        },
                        ensure_ascii=False,
                    ),
                ),
            )

            metrics_res = self.loader.load_dma_metrics(
                conn,
                folder / "dma_metrics_normalize.csv",
                is_synthetic=False,
                record_source="scenario_e_normalize",
            )

            log_system_event(
                conn,
                "INFO",
                "scenario_runner",
                "scenario_replayed",
                f"Applied Scenario E: merged {wo_patch['wo_id']} closure and ingested normalized metrics",
                {"wo_update": wo_patch, "metrics_normalize": metrics_res.to_dict()},
            )

        return {
            "scenario": "E",
            "wo_id": wo_patch["wo_id"],
            "preserved_assignee_role": preserved_owner,
            "new_status": wo_patch["status"],
            "metrics_normalize": metrics_res.to_dict(),
        }
