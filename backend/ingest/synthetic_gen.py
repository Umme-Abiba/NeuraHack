"""Deterministic 28-day synthetic baseline history generator per DMA.

Design rules (NeuraHack 2026 Problem Statement Section 12 & Data_Pack/README.md):
1. Keep all original starter rows (`is_synthetic=False`) completely unchanged.
2. Mark every generated row explicitly with `is_synthetic=True` (stored as `1` in SQLite,
   exposed as `bool` `True` in Python/DataFrames) and `record_source='synthetic_baseline'`.
3. Never read or depend on `ground_truth_tag`. Anchor each DMA's 28-day pre-history to its
   earliest clean (`ok`, non-`billing_batch`) starter observation.
4. Preserve all physical and schema invariants on every generated row:
   - `metered_consumption_kl >= 0`, `night_flow_kl_h > 0`, `inflow_kl > metered_consumption_kl`
   - Steady normal apparent loss (`inflow_kl - metered_consumption_kl`)
   - `night_flow_kl_h < inflow_kl / 24.0` in every row
   - Validated against `Data_Pack/schemas/dma_metrics.schema.json` before insertion.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from backend.database import utc_now_iso
from backend.ingest.loader import SchemaRegistry, validate_against_schema_dict


def _parse_utc_day(ts_str: str) -> datetime:
    normalized = ts_str[:-1] + "+00:00" if ts_str.endswith("Z") else ts_str
    dt = datetime.fromisoformat(normalized).astimezone(timezone.utc)
    return datetime(dt.year, dt.month, dt.day, 0, 0, 0, tzinfo=timezone.utc)


def generate_28d_synthetic_baseline(
    conn: sqlite3.Connection,
    registry: SchemaRegistry | None = None,
    *,
    days: int = 28,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate `days` (default 28) of daily pre-history per DMA prior to its earliest starter row."""
    if days < 1:
        raise ValueError("days must be >= 1")

    schema_reg = registry or SchemaRegistry()
    metrics_schema = schema_reg.get("dma_metrics")
    rng = np.random.default_rng(seed)

    # Clear any prior synthetic_baseline rows so regeneration is idempotent while leaving starter rows intact
    conn.execute(
        "DELETE FROM dma_metrics WHERE is_synthetic = 1 AND record_source = 'synthetic_baseline'"
    )

    dma_rows = conn.execute(
        "SELECT dma_id, zone_code FROM dma_master ORDER BY dma_id ASC"
    ).fetchall()

    generated_count = 0
    per_dma_summary: dict[str, dict[str, Any]] = {}

    for dma in dma_rows:
        dma_id = str(dma["dma_id"])
        zone_code = str(dma["zone_code"])

        # Select earliest non-billing_batch starter row strictly by timestamp (no ground_truth_tag read!)
        starter_rows = conn.execute(
            """
            SELECT ts, metered_consumption_kl, night_flow_kl_h, inflow_kl, data_quality_flags
            FROM dma_metrics
            WHERE dma_id = ? AND is_synthetic = 0
            ORDER BY ts ASC
            """,
            (dma_id,),
        ).fetchall()

        if not starter_rows:
            continue

        anchor_row = starter_rows[0]
        for candidate in starter_rows:
            flags = json.loads(candidate["data_quality_flags"])
            if "billing_batch" not in flags:
                anchor_row = candidate
                break

        earliest_dt = _parse_utc_day(str(starter_rows[0]["ts"]))
        anchor_cons = float(anchor_row["metered_consumption_kl"])
        anchor_night = float(anchor_row["night_flow_kl_h"])
        anchor_inflow = (
            float(anchor_row["inflow_kl"])
            if anchor_row["inflow_kl"] is not None
            else round(anchor_cons * 1.04, 2)
        )
        anchor_loss = max(2.0, anchor_inflow - anchor_cons)

        start_dt = earliest_dt - timedelta(days=days)
        end_dt = earliest_dt - timedelta(days=1)

        dma_generated: list[dict[str, Any]] = []
        for day_offset in range(days):
            cur_dt = start_dt + timedelta(days=day_offset)
            ts_iso = cur_dt.strftime("%Y-%m-%dT00:00:00Z")

            # Bangladesh Fri/Sat (weekday 4 & 5) ward demand modulation
            is_bd_weekend = cur_dt.weekday() in (4, 5)
            if zone_code == "MOT":
                # Commercial district (Motijheel): slightly lower weekend daytime demand
                weekend_mult = 0.96 if is_bd_weekend else 1.008
            else:
                # Residential/mixed wards: slightly higher weekend daytime demand
                weekend_mult = 1.02 if is_bd_weekend else 0.995

            cons_noise = rng.normal(loc=0.0, scale=0.012)
            loss_noise = rng.normal(loc=0.0, scale=0.055)
            night_noise = rng.normal(loc=0.0, scale=0.018)

            sim_cons = round(max(10.0, anchor_cons * weekend_mult * (1.0 + cons_noise)), 2)
            sim_loss = round(max(1.5, anchor_loss * (1.0 + loss_noise)), 2)
            sim_inflow = round(sim_cons + sim_loss, 2)

            # Enforce Data_Pack invariant: night_flow_kl_h < inflow_kl / 24 in every row
            raw_night = anchor_night * (1.0 + night_noise)
            max_allowed_night = (sim_inflow / 24.0) * 0.92
            sim_night = round(max(0.5, min(raw_night, max_allowed_night)), 2)

            schema_record = {
                "dma_id": dma_id,
                "ts": ts_iso,
                "metered_consumption_kl": sim_cons,
                "night_flow_kl_h": sim_night,
                "inflow_kl": sim_inflow,
                "data_quality_flags": ["ok"],
                "ground_truth_tag": None,
            }
            validate_against_schema_dict(schema_record, metrics_schema)

            apparent_loss = round(sim_inflow - sim_cons, 4)
            conn.execute(
                """
                INSERT INTO dma_metrics (
                    dma_id, ts, metered_consumption_kl, night_flow_kl_h, inflow_kl,
                    apparent_loss_kl, data_quality_flags, is_synthetic, record_source,
                    ground_truth_tag, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'synthetic_baseline', NULL, ?)
                """,
                (
                    dma_id,
                    ts_iso,
                    sim_cons,
                    sim_night,
                    sim_inflow,
                    apparent_loss,
                    json.dumps(["ok"]),
                    utc_now_iso(),
                ),
            )

            dma_generated.append(
                {
                    **schema_record,
                    "apparent_loss_kl": apparent_loss,
                    "is_synthetic": True,
                    "record_source": "synthetic_baseline",
                }
            )
            generated_count += 1

        per_dma_summary[dma_id] = {
            "days_generated": len(dma_generated),
            "window_start": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
            "window_end": end_dt.strftime("%Y-%m-%dT00:00:00Z"),
            "anchor_night_flow_kl_h": anchor_night,
            "synthetic_mean_night_flow_kl_h": round(
                float(np.mean([r["night_flow_kl_h"] for r in dma_generated])), 3
            ),
        }

    return {
        "generated_rows": generated_count,
        "days_per_dma": days,
        "dma_count": len(per_dma_summary),
        "per_dma": per_dma_summary,
    }


def fetch_dma_metrics_df(
    conn: sqlite3.Connection,
    dma_id: str | None = None,
    *,
    include_quarantined_ground_truth: bool = False,
) -> pd.DataFrame:
    """Return `dma_metrics` as a sorted DataFrame with `is_synthetic` as `bool` (`True`/`False`).

    Note: `ground_truth_tag` is excluded by default so production intelligence roles cannot leak it.
    """
    cols = [
        "id",
        "dma_id",
        "ts",
        "metered_consumption_kl",
        "night_flow_kl_h",
        "inflow_kl",
        "apparent_loss_kl",
        "data_quality_flags",
        "is_synthetic",
        "record_source",
    ]
    if include_quarantined_ground_truth:
        cols.append("ground_truth_tag")

    where_sql = "WHERE dma_id = ?" if dma_id else ""
    params: tuple[Any, ...] = (dma_id,) if dma_id else ()

    query = f"SELECT {', '.join(cols)} FROM dma_metrics {where_sql} ORDER BY dma_id ASC, ts ASC"
    df = pd.read_sql_query(query, conn, params=params)
    if not df.empty:
        df["is_synthetic"] = df["is_synthetic"].astype(bool)
        df["data_quality_flags"] = df["data_quality_flags"].apply(json.loads)
    return df
