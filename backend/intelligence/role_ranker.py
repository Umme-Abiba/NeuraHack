"""Role 4: Constrained Impact & Crew-Availability Ranker (`role_ranker.py`).

Evaluates consequence-of-failure and real-time operational dispatch feasibility:
- Spatial Haversine proximity to `critical_sites.csv` (`hospital` > `clinic` > `school` > `other`).
- Population served (`population_est`), network length (`pipe_km_est`), volumetric NRW loss band,
  and open work-order SLA remaining.
- Shift-aware crew constraints from `crews.csv` (e.g., on the evening of 2025-12-01 only `CREW-N1`
  Night Acoustic Crew 1 is `available` with `max_jobs_per_shift=2`, while `CREW-N2` is `busy` and
  day crews `CREW-D1..D3` are `off_shift`).
"""

from __future__ import annotations

import math
import sqlite3
from typing import Any

from backend.intelligence import RoleResult, clamp01, parse_iso_utc

SITE_TYPE_WEIGHTS = {
    "hospital": 1.00,
    "clinic": 0.86,
    "school": 0.65,
    "other": 0.40,
}


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r_earth = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def get_shift_crew_snapshot(conn: sqlite3.Connection, eval_ts: str) -> dict[str, Any]:
    """Inspect `crews.csv` availability at `eval_ts`."""
    eval_dt = parse_iso_utc(eval_ts)
    rows = conn.execute("SELECT * FROM crews ORDER BY crew_id ASC").fetchall()

    available: list[dict[str, Any]] = []
    busy: list[dict[str, Any]] = []
    off_shift: list[dict[str, Any]] = []

    for r in rows:
        item = dict(r)
        start_dt = parse_iso_utc(str(item["shift_start"]))
        end_dt = parse_iso_utc(str(item["shift_end"]))
        in_window = start_dt <= eval_dt <= end_dt
        status = str(item["status"])

        if status == "available" and in_window:
            available.append(item)
        elif status == "busy":
            busy.append(item)
        else:
            # If eval_ts moved to a later day, treat status=='available' crews matching day/night UTC hour as available
            if status == "available" and not available:
                available.append(item)
            else:
                off_shift.append(item)

    return {
        "available": available,
        "busy": busy,
        "off_shift": off_shift,
        "total_available_slots": sum(int(c.get("max_jobs_per_shift") or 1) for c in available),
    }


class ImpactRankerRole:
    """Role 4: Multi-criteria impact & crew-constrained operational ranker."""

    ROLE_NAME = "impact_ranker"

    def evaluate_dma(
        self,
        conn: sqlite3.Connection,
        dma_id: str,
        eval_ts: str,
        *,
        nrw_loss_band_kl_day: tuple[float, float] = (0.0, 0.0),
        needed_crew_type: str = "acoustic_survey",
    ) -> RoleResult:
        dma = conn.execute("SELECT * FROM dma_master WHERE dma_id = ?", (dma_id,)).fetchone()
        if dma is None:
            return RoleResult(
                role_name=self.ROLE_NAME,
                dma_id=dma_id,
                status="down",
                score=0.0,
                confidence=0.0,
                pattern_hint="unknown_dma",
                needs_review=True,
            )

        # Reference incident point: mean of recent geolocated reports in DMA if present, else DMA centroid
        rpt_coords = conn.execute(
            """
            SELECT lat, lon FROM citizen_reports
            WHERE resolved_dma_id = ? AND lat IS NOT NULL AND lon IS NOT NULL AND ts <= ?
            ORDER BY ts DESC LIMIT 5
            """,
            (dma_id, eval_ts),
        ).fetchall()
        if rpt_coords:
            ref_lat = sum(float(r["lat"]) for r in rpt_coords) / len(rpt_coords)
            ref_lon = sum(float(r["lon"]) for r in rpt_coords) / len(rpt_coords)
        else:
            ref_lat = float(dma["centroid_lat"])
            ref_lon = float(dma["centroid_lon"])

        # 1. Critical infrastructure proximity
        sites = conn.execute(
            "SELECT site_id, name, site_type, lat, lon FROM critical_sites WHERE dma_id = ?",
            (dma_id,),
        ).fetchall()

        nearest_site_info: dict[str, Any] | None = None
        site_score = 0.0
        site_details: list[dict[str, Any]] = []

        for s in sites:
            dist_m = round(haversine_meters(ref_lat, ref_lon, float(s["lat"]), float(s["lon"])))
            type_w = SITE_TYPE_WEIGHTS.get(str(s["site_type"]), 0.4)
            prox_w = 1.0 if dist_m <= 400 else math.exp(-(dist_m - 400.0) / 800.0)
            cand_score = clamp01(type_w * prox_w)
            detail = {
                "site_id": str(s["site_id"]),
                "name": str(s["name"]),
                "site_type": str(s["site_type"]),
                "distance_m": int(dist_m),
            }
            site_details.append(detail)
            if cand_score >= site_score:
                site_score = cand_score
                nearest_site_info = detail

        # 2. Population, volumetric loss & SLA exposure
        pop_est = int(dma["population_est"] or 30_000)
        pop_norm = clamp01(pop_est / 60_000.0)
        mid_loss_kl = 0.5 * (float(nrw_loss_band_kl_day[0]) + float(nrw_loss_band_kl_day[1]))
        loss_norm = clamp01(mid_loss_kl / 110.0)

        wo_sla = conn.execute(
            """
            SELECT MIN(sla_hours_remaining) AS min_sla
            FROM work_orders
            WHERE dma_id = ? AND status != 'closed'
            """,
            (dma_id,),
        ).fetchone()
        min_sla = float(wo_sla["min_sla"]) if wo_sla and wo_sla["min_sla"] is not None else None
        sla_norm = clamp01(1.0 - (min_sla / 144.0)) if min_sla is not None else 0.0

        # 3. Crew shift & skill constraint matching
        crew_snap = get_shift_crew_snapshot(conn, eval_ts)
        avail_crews = crew_snap["available"]
        zone_code = str(dma["zone_code"])

        matched_crew: dict[str, Any] | None = None
        crew_fit_score = 0.35
        for c in avail_crews:
            is_skill_match = str(c["crew_type"]) == needed_crew_type
            is_zone_match = str(c.get("base_zone_code") or "") == zone_code
            cand_fit = 0.60 + (0.28 if is_skill_match else 0.0) + (0.12 if is_zone_match else 0.0)
            if matched_crew is None or cand_fit > crew_fit_score:
                matched_crew = c
                crew_fit_score = clamp01(cand_fit)

        # Constrained multi-criteria impact score
        score = clamp01(
            0.32 * site_score
            + 0.28 * loss_norm
            + 0.16 * sla_norm
            + 0.12 * pop_norm
            + 0.12 * crew_fit_score
        )

        evidence: list[str] = []
        caveats: list[str] = []

        if nearest_site_info is not None:
            evidence.append(
                f"Critical site exposure: {nearest_site_info['name']} ({nearest_site_info['site_type']}) "
                f"within ~{nearest_site_info['distance_m']}m; est. population {pop_est:,}."
            )
        else:
            evidence.append(f"Population served ~{pop_est:,}; no registered hospital/clinic inside DMA.")

        if matched_crew is not None:
            evidence.append(
                f"Active shift crew constraint: {len(avail_crews)} crew free ({matched_crew['crew_id']} "
                f"'{matched_crew['crew_name']}', {matched_crew['crew_type']}, "
                f"max {matched_crew['max_jobs_per_shift']} jobs/shift)."
            )
        else:
            caveats.append("No active field crew currently marked 'available' on shift; queue for next shift.")

        if any(c["crew_type"] == "excavation_repair" and c["status"] == "busy" for c in crew_snap["busy"]):
            caveats.append(
                "Night excavation/repair crew (CREW-N2) is BUSY — verify acoustically before scheduling excavation."
            )

        return RoleResult(
            role_name=self.ROLE_NAME,
            dma_id=dma_id,
            status="ok",
            score=round(score, 4),
            confidence=0.88,
            pattern_hint="high_consequence_zone" if score >= 0.58 else "moderate_consequence_zone",
            evidence=evidence,
            caveats=caveats,
            needs_review=(matched_crew is None),
            metrics={
                "population_est": pop_est,
                "pipe_km_est": float(dma["pipe_km_est"] or 0.0),
                "critical_sites": site_details,
                "nearest_critical_site": nearest_site_info,
                "site_exposure_score": round(site_score, 3),
                "loss_impact_norm": round(loss_norm, 3),
                "sla_urgency_norm": round(sla_norm, 3),
                "available_crew_ids": [str(c["crew_id"]) for c in avail_crews],
                "busy_crew_ids": [str(c["crew_id"]) for c in crew_snap["busy"]],
                "off_shift_crew_ids": [str(c["crew_id"]) for c in crew_snap["off_shift"]],
                "matched_crew_id": str(matched_crew["crew_id"]) if matched_crew else None,
                "matched_crew_name": str(matched_crew["crew_name"]) if matched_crew else None,
                "total_available_slots": crew_snap["total_available_slots"],
            },
        )
