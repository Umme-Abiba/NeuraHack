"""Application & intelligence resilience fallbacks (`fallback.py`).

Covers Problem Statement Section 10 resilience behaviors:
1. One (or more) intelligence role down -> catches exceptions or simulated outages, emits a safe
   `status='down'` `RoleResult`, re-normalizes remaining active role weights, surfaces the gap
   in `missing_roles` + `caveats`, lowers confidence, and forces `review_required=True`.
2. Model/ranking service unavailable -> deterministic `compute_fallback_heuristic_score()` directly
   over raw SQLite indicators with `fallback_used=True` and `review_required=True`.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Callable

from backend.database import log_system_event
from backend.intelligence import RoleResult, clamp01

logger = logging.getLogger("nrw.resilience")


def execute_role_safely(
    conn: sqlite3.Connection,
    role_name: str,
    dma_id: str,
    fn: Callable[[], RoleResult],
    *,
    disabled_roles: set[str] | None = None,
) -> RoleResult:
    """Execute an intelligence role with fault isolation and structured fallback emission."""
    try:
        if disabled_roles and role_name in disabled_roles:
            raise RuntimeError(f"Role '{role_name}' disabled via fault-injection toggle")
        return fn()
    except Exception as exc:
        err_msg = f"Role '{role_name}' unavailable for {dma_id}: {exc}"
        logger.warning(err_msg)
        try:
            log_system_event(
                conn,
                level="WARNING",
                component=f"intelligence.{role_name}",
                event_type="role_degraded_fallback",
                message=err_msg,
                details={"dma_id": dma_id, "role_name": role_name, "error": str(exc)},
            )
        except Exception:
            pass

        return RoleResult(
            role_name=role_name,
            dma_id=dma_id,
            status="down",
            score=0.0,
            confidence=0.0,
            pattern_hint="role_unavailable",
            evidence=[],
            caveats=[
                f"Intelligence role '{role_name}' is currently unavailable; ranking fused from remaining active roles."
            ],
            needs_review=True,
            metrics={"error": str(exc)},
        )


def reweight_active_roles(
    base_weights: dict[str, float],
    role_results: dict[str, RoleResult],
) -> tuple[dict[str, float], list[str]]:
    """Re-normalize fusion weights when 1..3 roles are down, returning `(weights, missing_roles)`."""
    missing = [name for name, res in role_results.items() if res.status == "down"]
    active_sum = sum(w for name, w in base_weights.items() if name not in missing)
    if active_sum <= 0.0:
        return {name: 0.0 for name in base_weights}, missing

    adjusted = {
        name: (0.0 if name in missing else round(w / active_sum, 6))
        for name, w in base_weights.items()
    }
    return adjusted, missing


def compute_fallback_heuristic_score(
    conn: sqlite3.Connection,
    dma_id: str,
) -> tuple[float, list[str]]:
    """Deterministic fallback ranker used when primary ML/multi-role scorer is unavailable."""
    dma = conn.execute(
        "SELECT pipe_km_est, population_est FROM dma_master WHERE dma_id = ?", (dma_id,)
    ).fetchone()
    latest_metric = conn.execute(
        """
        SELECT metered_consumption_kl, night_flow_kl_h, inflow_kl, data_quality_flags
        FROM dma_metrics
        WHERE dma_id = ? AND is_synthetic = 0
        ORDER BY ts DESC LIMIT 1
        """,
        (dma_id,),
    ).fetchone()
    open_wos = conn.execute(
        "SELECT COUNT(*) AS cnt, MIN(sla_hours_remaining) AS min_sla FROM work_orders WHERE dma_id = ? AND status != 'closed'",
        (dma_id,),
    ).fetchone()
    crit_sites = conn.execute(
        "SELECT COUNT(*) AS cnt FROM critical_sites WHERE dma_id = ?", (dma_id,)
    ).fetchone()

    reasons: list[str] = ["Fallback heuristic ranker active (manual coordinator review required)."]
    score = 0.15

    if latest_metric is not None:
        flags = json.loads(latest_metric["data_quality_flags"])
        inflow = float(latest_metric["inflow_kl"] or latest_metric["metered_consumption_kl"])
        cons = float(latest_metric["metered_consumption_kl"])
        loss = inflow - cons
        pipe_km = float(dma["pipe_km_est"] if dma and dma["pipe_km_est"] else 15.0)
        night_per_km = float(latest_metric["night_flow_kl_h"]) / max(1.0, pipe_km)

        if "billing_batch" in flags or loss < 0:
            score = 0.10
            reasons.append("Fallback rule detected negative apparent loss / billing_batch flag.")
        else:
            loss_ratio = clamp01(loss / max(20.0, inflow * 0.25))
            density_term = clamp01((night_per_km - 0.8) / 0.8)
            score = 0.20 + 0.35 * loss_ratio + 0.20 * density_term
            reasons.append(
                f"Fallback rule: apparent loss {loss:.1f} kL/day, night-flow density {night_per_km:.2f} kL/h/km."
            )

    if open_wos and int(open_wos["cnt"]) > 0:
        min_sla = float(open_wos["min_sla"] or 96.0)
        score += 0.15 * clamp01(1.0 - min_sla / 144.0)
        reasons.append(f"Fallback rule: {open_wos['cnt']} open work order(s), min SLA {min_sla:.0f}h.")

    if crit_sites and int(crit_sites["cnt"]) > 0:
        score += min(0.10, 0.05 * int(crit_sites["cnt"]))

    return round(clamp01(score), 4), reasons
