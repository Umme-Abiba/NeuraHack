"""Role 2: Hydraulic & Operational Stress Analyzer (`role_hydraulic.py`).

Evaluates:
- Active and recent pressure drop events (`pressure_events.csv`) vs nominal DMA pressure.
- Sensor feed freshness (`live`, `stale`, `offline`, `last_live_at` lag in minutes) from
  `dma_telemetry_state` (including Scenario C `pressure_feed_status.json`).
- Open work-order age in days, SLA remaining urgency, and safe administrative handling of
  `illegal_connection_review` (treated strictly as a routine review category, never theft proof).
"""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

from backend.intelligence import RoleResult, clamp01, parse_iso_utc

SEVERITY_WEIGHTS = {"low": 0.28, "medium": 0.68, "high": 1.00}
WO_TYPE_STRESS_WEIGHTS = {
    "suspected_leak": 1.00,
    "pressure_survey": 0.72,
    "meter_audit": 0.25,
    "illegal_connection_review": 0.20,  # Review category only; never a leak/theft finding
}
SAFE_WO_LABELS = {
    "suspected_leak": "suspected leak investigation",
    "pressure_survey": "hydraulic pressure survey",
    "meter_audit": "meter/billing audit",
    "illegal_connection_review": "administrative connection/meter review (category only)",
}


def _logistic_stress(linear_z: float) -> float:
    return 1.0 / (1.0 + math.exp(-linear_z))


class HydraulicStressRole:
    """Role 2: Combines pressure events, sensor telemetry health, and open work-order backlog."""

    ROLE_NAME = "hydraulic_stress"

    def evaluate_dma(
        self,
        conn: sqlite3.Connection,
        dma_id: str,
        eval_ts: str,
    ) -> RoleResult:
        eval_dt = parse_iso_utc(eval_ts)

        # 1. Telemetry & sensor feed freshness state
        tel = conn.execute(
            """
            SELECT sensor_id, feed_status, last_live_at, overlay_flags, overlay_ts, global_ingest_status
            FROM dma_telemetry_state
            WHERE dma_id = ?
            """,
            (dma_id,),
        ).fetchone()

        feed_status = str(tel["feed_status"]) if tel and tel["feed_status"] else "live"
        sensor_id = str(tel["sensor_id"]) if tel and tel["sensor_id"] else None
        last_live_at = str(tel["last_live_at"]) if tel and tel["last_live_at"] else None
        overlay_ts = str(tel["overlay_ts"]) if tel and tel["overlay_ts"] else None
        overlay_flags: list[str] = (
            json.loads(tel["overlay_flags"]) if tel and tel["overlay_flags"] else ["ok"]
        )
        global_ingest_status = str(tel["global_ingest_status"]) if tel else "ok"

        staleness_minutes: int | None = None
        if last_live_at:
            lag_sec = (eval_dt - parse_iso_utc(last_live_at)).total_seconds()
            staleness_minutes = max(0, int(round(lag_sec / 60.0)))

        # 2. Pressure anomaly events within trailing 72h
        pe_rows = conn.execute(
            """
            SELECT event_id, ts_start, ts_end, severity, pressure_kpa, sensor_id, feed_status
            FROM pressure_events
            WHERE dma_id = ? AND ts_start <= ?
            ORDER BY ts_start DESC
            """,
            (dma_id, eval_ts),
        ).fetchall()

        pressure_component = 0.0
        active_pressure_event = False
        pressure_evidence: list[str] = []

        for pe in pe_rows:
            start_dt = parse_iso_utc(str(pe["ts_start"]))
            age_hours = max(0.0, (eval_dt - start_dt).total_seconds() / 3600.0)
            if age_hours > 96.0 and pe["ts_end"] is not None:
                continue

            is_ongoing = pe["ts_end"] is None or parse_iso_utc(str(pe["ts_end"])) >= eval_dt
            sev_w = SEVERITY_WEIGHTS.get(str(pe["severity"]), 0.4)
            p_kpa = float(pe["pressure_kpa"])
            deficit = clamp01((165.0 - p_kpa) / 48.0)

            if is_ongoing:
                active_pressure_event = True
                recency_w = 1.0
            else:
                end_dt = parse_iso_utc(str(pe["ts_end"]))
                hours_since_end = max(0.0, (eval_dt - end_dt).total_seconds() / 3600.0)
                recency_w = math.exp(-hours_since_end / 36.0)

            ev_score = clamp01((0.55 * sev_w + 0.45 * deficit) * recency_w)
            if ev_score > pressure_component:
                pressure_component = ev_score

            state_str = "ongoing" if is_ongoing else f"ended {str(pe['ts_end'])[11:16]}Z"
            pressure_evidence.append(
                f"Pressure event {pe['event_id']} ({pe['severity']}, {p_kpa:.0f} kPa, {state_str})."
            )

        # 3. Open work-order backlog & SLA urgency
        wo_rows = conn.execute(
            """
            SELECT wo_id, opened_at, type, status, priority_hint, sla_hours_remaining, assignee_role
            FROM work_orders
            WHERE dma_id = ? AND status != 'closed'
            ORDER BY sla_hours_remaining ASC, opened_at ASC
            """,
            (dma_id,),
        ).fetchall()

        wo_component = 0.0
        max_wo_age_days = 0.0
        min_sla_hours: float | None = None
        primary_wo_id: str | None = None
        wo_evidence: list[str] = []

        for wo in wo_rows:
            opened_dt = parse_iso_utc(str(wo["opened_at"]))
            age_days = max(0.0, (eval_dt - opened_dt).total_seconds() / 86400.0)
            max_wo_age_days = max(max_wo_age_days, age_days)

            sla_rem = float(wo["sla_hours_remaining"]) if wo["sla_hours_remaining"] is not None else 96.0
            min_sla_hours = sla_rem if min_sla_hours is None else min(min_sla_hours, sla_rem)

            wo_type = str(wo["type"])
            type_w = WO_TYPE_STRESS_WEIGHTS.get(wo_type, 0.35)
            age_norm = clamp01(age_days / 14.0)
            sla_urgency = clamp01(1.0 - (sla_rem / 144.0))

            single_wo_score = clamp01(type_w * (0.50 * age_norm + 0.50 * sla_urgency))
            if single_wo_score >= wo_component:
                wo_component = single_wo_score
                primary_wo_id = str(wo["wo_id"])

            safe_label = SAFE_WO_LABELS.get(wo_type, wo_type)
            wo_evidence.append(
                f"{wo['wo_id']} ({safe_label}, status={wo['status']}) open {age_days:.0f}d, "
                f"SLA {sla_rem:.0f}h remaining."
            )

        # Calibrated hybrid model combining pressure deficit & open work-order aging
        linear_logit = -1.85 + 2.55 * pressure_component + 2.05 * wo_component
        if active_pressure_event and wo_component >= 0.45:
            linear_logit += 0.45
        raw_score = clamp01(_logistic_stress(linear_logit))

        evidence = pressure_evidence + wo_evidence
        if not evidence:
            evidence.append("No active pressure drop events or open leak work orders.")

        # 4. Per-DMA telemetry degradation handling (Scenario C)
        caveats: list[str] = []
        status = "ok"
        needs_review = False
        confidence = 0.88 if (pe_rows or wo_rows) else 0.82

        is_stale_flag = "stale" in overlay_flags
        if feed_status == "offline":
            status = "degraded"
            needs_review = True
            confidence = 0.22
            lag_txt = f"{staleness_minutes} min" if staleness_minutes is not None else "unknown duration"
            caveats.append(
                f"Pressure sensor {sensor_id or 'feed'} is OFFLINE (last live at {last_live_at}, "
                f"lag {lag_txt}; overlay applied at {overlay_ts or eval_ts})."
            )
        elif feed_status == "stale" or is_stale_flag:
            status = "degraded"
            needs_review = True
            confidence = 0.36
            lag_txt = f"{staleness_minutes} min" if staleness_minutes is not None else "delayed"
            caveats.append(
                f"Pressure feed {sensor_id or ''} delayed {lag_txt} (last live {last_live_at}; "
                f"flags {'|'.join(overlay_flags)} applied at {overlay_ts or eval_ts})."
            )

        if pressure_component >= 0.50 and wo_component >= 0.45:
            pattern_hint = "hydraulic_and_backlog_stress"
        elif pressure_component >= 0.45:
            pattern_hint = "pressure_drop_stress"
        elif wo_component >= 0.45:
            pattern_hint = "aging_work_order_stress"
        else:
            pattern_hint = "nominal_hydraulics"

        return RoleResult(
            role_name=self.ROLE_NAME,
            dma_id=dma_id,
            status=status,
            score=round(raw_score, 4),
            confidence=round(confidence, 4),
            pattern_hint=pattern_hint,
            evidence=evidence,
            caveats=caveats,
            needs_review=needs_review,
            metrics={
                "sensor_id": sensor_id,
                "feed_status": feed_status,
                "last_live_at": last_live_at,
                "staleness_minutes": staleness_minutes,
                "overlay_flags": overlay_flags,
                "overlay_ts": overlay_ts,
                "global_ingest_status": global_ingest_status,
                "active_pressure_event": active_pressure_event,
                "pressure_component": round(pressure_component, 3),
                "wo_component": round(wo_component, 3),
                "open_wo_count": len(wo_rows),
                "primary_wo_id": primary_wo_id,
                "max_wo_age_days": round(max_wo_age_days, 1),
                "min_sla_hours_remaining": min_sla_hours,
            },
        )
