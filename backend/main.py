"""FastAPI backend for the NeuraHack 2026 Water Loss & Leak Prioritization Command Platform.

Exposes:
1. System & Observability:
   - `GET  /api/v1/health`
   - `GET  /metrics` (Prometheus text exposition format)
   - `GET  /api/v1/logs`
   - `POST /api/v1/resilience/config`
2. Priorities, DMA Inspector & Map:
   - `GET  /api/v1/priorities`
   - `GET  /api/v1/dma/{dma_id}`
   - `GET  /api/v1/map`
3. Scenario Replay & Ingest Validation:
   - `POST /api/v1/scenarios/reset`
   - `POST /api/v1/scenarios/{scenario_id}/replay`
   - `POST /api/v1/ingest/test-invalid`
4. Human-Owned Case Workflow & Audit:
   - `GET   /api/v1/cases`
   - `POST  /api/v1/cases`
   - `PATCH /api/v1/cases/{case_id}`
   - `GET   /api/v1/cases/{case_id}/audit`
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from backend.cases import CaseNotFoundError, CaseService, CaseValidationError
from backend.database import get_db, log_system_event, resolve_db_path, utc_now_iso
from backend.ingest.loader import redact_pii
from backend.ingest.synthetic_gen import fetch_dma_metrics_df
from backend.intelligence.fusion_policy import (
    BASE_ROLE_WEIGHTS,
    FusionPolicyEngine,
    resolve_default_eval_ts,
)
from backend.intelligence.role_nlp import CitizenNLPRole, deduplicate_reports_within_window
from backend.intelligence.role_ranker import get_shift_crew_snapshot
from backend.scenarios import ScenarioService

ROLE_ALIAS_MAP: dict[str, str] = {
    "temporal": "temporal_nrw",
    "temporal_nrw": "temporal_nrw",
    "role_temporal": "temporal_nrw",
    "hydraulic": "hydraulic_stress",
    "hydraulic_stress": "hydraulic_stress",
    "role_hydraulic": "hydraulic_stress",
    "nlp": "citizen_nlp",
    "citizen_nlp": "citizen_nlp",
    "role_nlp": "citizen_nlp",
    "ranker": "impact_ranker",
    "impact_ranker": "impact_ranker",
    "role_ranker": "impact_ranker",
}


class PiiRedactingJsonFormatter(logging.Formatter):
    """Formats Python log records as single-line PII-scrubbed JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": utc_now_iso(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_pii(record.getMessage()),
        }
        return json.dumps(payload, ensure_ascii=False)


def configure_structured_logging() -> None:
    root = logging.getLogger("nrw")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(PiiRedactingJsonFormatter())
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def normalize_role_names(raw_roles: list[str] | str | None) -> set[str]:
    if not raw_roles:
        return set()
    items = raw_roles.split(",") if isinstance(raw_roles, str) else raw_roles
    resolved: set[str] = set()
    for item in items:
        tok = item.strip().lower()
        if not tok:
            continue
        if tok not in ROLE_ALIAS_MAP:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown intelligence role {item!r}. Valid aliases: {sorted(ROLE_ALIAS_MAP)}",
            )
        resolved.add(ROLE_ALIAS_MAP[tok])
    return resolved


# --- Request / Response Pydantic Schemas ---


class ResilienceConfigRequest(BaseModel):
    disabled_roles: list[str] | None = Field(
        default=None,
        description="List of role names/aliases to disable (e.g. ['temporal'] or []). Omit to keep unchanged.",
    )
    force_fallback_ranker: bool | None = Field(
        default=None,
        description="When true, forces deterministic fallback heuristic ranker.",
    )
    simulate_db_readonly: bool | None = Field(
        default=None,
        description="When true, simulates DB write lock / read-only snapshot mode.",
    )


class ReplayOptionsRequest(BaseModel):
    reset_first: bool = False


class CreateCaseRequest(BaseModel):
    dma_id: str
    owner_name: str
    owner_role: str = "coordinator"
    assigned_crew_id: str | None = None
    linked_wo_id: str | None = None
    status: str | None = None
    pattern_type: str | None = None
    recommended_next_step: str | None = None
    confidence_level: str | None = None
    confidence_score: float | None = None
    notes: str | None = None


class UpdateCaseRequest(BaseModel):
    status: str | None = None
    actor: str | None = None
    actor_role: str | None = None
    owner_name: str | None = None
    owner_role: str | None = None
    assigned_crew_id: str | None = None
    is_false_positive: bool | None = None
    false_positive_reason: str | None = None
    notes: str | None = None


class RuntimeState:
    """Per-app runtime state holding resilience toggles, Prometheus metrics, and last-good snapshot."""

    def __init__(self, db_path: str | Path | None = None, data_pack_dir: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        self.fusion_engine = FusionPolicyEngine()
        self.scenario_service = ScenarioService(db_path=self.db_path, data_pack_dir=data_pack_dir)
        self.case_service = CaseService(db_path=self.db_path, fusion_engine=self.fusion_engine)

        self.disabled_roles: set[str] = set()
        self.force_fallback_ranker: bool = False
        self.simulate_db_readonly: bool = False
        self.last_good_priorities_snapshot: dict[str, Any] | None = None

        # Prometheus metrics accumulators
        self.http_requests_total: Counter[tuple[str, str, int]] = Counter()
        self.http_duration_sum: float = 0.0
        self.http_duration_count: int = 0
        self.fusion_runs_total: int = 0
        self.degraded_dmas_gauge: int = 0


def create_app(
    db_path: str | Path | None = None,
    data_pack_dir: str | Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application instance."""
    configure_structured_logging()
    api_logger = logging.getLogger("nrw.api")
    state = RuntimeState(db_path=db_path, data_pack_dir=data_pack_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_info = state.scenario_service.ensure_initialized()
        api_logger.info("Backend initialized: %s", json.dumps(init_info))
        yield

    app = FastAPI(
        title="NeuraHack 2026 — Water Loss & Leak Prioritization Command Platform API",
        version="1.0.0",
        description=(
            "CPU-only multi-signal NRW & leak decision-support backend with 4 intelligence roles, "
            "dedicated conflict/staleness fusion policy, scenario replay, and human-owned case audit."
        ),
        lifespan=lifespan,
    )
    app.state.runtime = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = max(0.0, time.perf_counter() - t0)

        route_path = request.url.path
        state.http_requests_total[(request.method, route_path, response.status_code)] += 1
        state.http_duration_sum += elapsed
        state.http_duration_count += 1

        api_logger.info(
            "HTTP %s %s -> %d (%.2f ms)",
            request.method,
            route_path,
            response.status_code,
            elapsed * 1000.0,
        )
        return response

    def _guard_writable(operation: str) -> None:
        if state.simulate_db_readonly:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Database is in simulated read-only degraded mode; write operation "
                    f"'{operation}' deferred. Read-only priority queue & cached snapshots remain active."
                ),
            )

    # =========================================================================
    # 1. SYSTEM & OBSERVABILITY
    # =========================================================================

    @app.get("/api/v1/health", tags=["System & Observability"])
    def get_health() -> dict[str, Any]:
        db_status = "read_only_snapshot" if state.simulate_db_readonly else "ok"
        ingest_feed_status = "ok"
        dma_count = 0
        degraded_sensor_dmas: list[str] = []

        try:
            with get_db(state.db_path) as conn:
                dma_count = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM dma_master").fetchone()["cnt"]
                )
                tel_rows = conn.execute(
                    "SELECT dma_id, feed_status, global_ingest_status FROM dma_telemetry_state"
                ).fetchall()
                if tel_rows:
                    statuses = {str(r["global_ingest_status"]) for r in tel_rows}
                    if "down" in statuses:
                        ingest_feed_status = "down"
                    elif "degraded" in statuses:
                        ingest_feed_status = "degraded"
                    degraded_sensor_dmas = sorted(
                        str(r["dma_id"]) for r in tel_rows if str(r["feed_status"]) != "live"
                    )
        except Exception as exc:
            db_status = f"degraded ({exc})"

        role_statuses = {
            role_name: ("down" if role_name in state.disabled_roles else "ok")
            for role_name in BASE_ROLE_WEIGHTS
        }
        overall = (
            "ok"
            if (
                db_status == "ok"
                and ingest_feed_status == "ok"
                and not state.disabled_roles
                and not state.force_fallback_ranker
            )
            else "degraded"
        )

        return {
            "status": overall,
            "ts": utc_now_iso(),
            "active_scenario": state.scenario_service.active_scenario,
            "components": {
                "db": db_status,
                "ingest_feed": ingest_feed_status,
                "roles": role_statuses,
                "ranker_mode": "fallback_heuristic" if state.force_fallback_ranker else "multi_role_fusion",
            },
            "dma_count": dma_count,
            "degraded_sensor_dmas": degraded_sensor_dmas,
            "resilience_config": {
                "disabled_roles": sorted(state.disabled_roles),
                "force_fallback_ranker": state.force_fallback_ranker,
                "simulate_db_readonly": state.simulate_db_readonly,
            },
            "versions": {
                "api": "1.0.0",
                "policy": "fusion-policy-v1.0-cpu",
            },
        }

    @app.get("/metrics", response_class=PlainTextResponse, tags=["System & Observability"])
    def get_prometheus_metrics() -> PlainTextResponse:
        rejections_cnt = 0
        case_transitions_cnt = 0
        try:
            with get_db(state.db_path) as conn:
                rejections_cnt = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM ingest_rejections").fetchone()["cnt"]
                )
                case_transitions_cnt = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM case_audit_log").fetchone()["cnt"]
                )
        except Exception:
            pass

        lines: list[str] = [
            "# HELP nrw_http_requests_total Total HTTP requests handled by FastAPI.",
            "# TYPE nrw_http_requests_total counter",
        ]
        for (method, path, status), count in sorted(state.http_requests_total.items()):
            lines.append(
                f'nrw_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
            )

        lines.extend(
            [
                "# HELP nrw_http_request_duration_seconds_sum Total HTTP request processing time in seconds.",
                "# TYPE nrw_http_request_duration_seconds_sum counter",
                f"nrw_http_request_duration_seconds_sum {state.http_duration_sum:.6f}",
                "# HELP nrw_http_request_duration_seconds_count Total timed HTTP requests.",
                "# TYPE nrw_http_request_duration_seconds_count counter",
                f"nrw_http_request_duration_seconds_count {state.http_duration_count}",
                "# HELP nrw_ingest_rejections_total Total invalid ingest rows rejected and logged.",
                "# TYPE nrw_ingest_rejections_total counter",
                f"nrw_ingest_rejections_total {rejections_cnt}",
                "# HELP nrw_fusion_runs_total Total multi-role fusion & ranking evaluations executed.",
                "# TYPE nrw_fusion_runs_total counter",
                f"nrw_fusion_runs_total {state.fusion_runs_total}",
                "# HELP nrw_degraded_dmas Current number of DMAs operating in degraded telemetry/role mode.",
                "# TYPE nrw_degraded_dmas gauge",
                f"nrw_degraded_dmas {state.degraded_dmas_gauge}",
                "# HELP nrw_case_transitions_total Total human-owned case & work-order audit transitions.",
                "# TYPE nrw_case_transitions_total counter",
                f"nrw_case_transitions_total {case_transitions_cnt}",
            ]
        )
        return PlainTextResponse(
            content="\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/api/v1/logs", tags=["System & Observability"])
    def get_recent_logs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        with get_db(state.db_path) as conn:
            ev_rows = conn.execute(
                """
                SELECT event_id, ts, level, component, event_type, message, details_json
                FROM system_events
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            rej_rows = conn.execute(
                """
                SELECT rejection_id, ts, source_file, schema_name, row_number,
                       raw_row_json, error_code, error_message
                FROM ingest_rejections
                ORDER BY rejection_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        events = []
        for r in ev_rows:
            d = dict(r)
            d["message"] = redact_pii(d["message"])
            d["details"] = redact_pii(json.loads(d.pop("details_json") or "{}"))
            events.append(d)

        rejections = []
        for r in rej_rows:
            d = dict(r)
            d["raw_row"] = redact_pii(json.loads(d.pop("raw_row_json") or "{}"))
            d["error_message"] = redact_pii(d["error_message"])
            rejections.append(d)

        return {
            "events_count": len(events),
            "rejections_count": len(rejections),
            "system_events": events,
            "ingest_rejections": rejections,
        }

    @app.post("/api/v1/resilience/config", tags=["System & Observability"])
    def update_resilience_config(req: ResilienceConfigRequest) -> dict[str, Any]:
        if req.disabled_roles is not None:
            state.disabled_roles = normalize_role_names(req.disabled_roles)
        if req.force_fallback_ranker is not None:
            state.force_fallback_ranker = bool(req.force_fallback_ranker)
        if req.simulate_db_readonly is not None:
            state.simulate_db_readonly = bool(req.simulate_db_readonly)

        if not state.simulate_db_readonly:
            try:
                with get_db(state.db_path) as conn:
                    log_system_event(
                        conn,
                        "WARNING"
                        if (state.disabled_roles or state.force_fallback_ranker)
                        else "INFO",
                        "api.resilience",
                        "resilience_config_updated",
                        "Updated fault-injection resilience settings",
                        {
                            "disabled_roles": sorted(state.disabled_roles),
                            "force_fallback_ranker": state.force_fallback_ranker,
                            "simulate_db_readonly": state.simulate_db_readonly,
                        },
                    )
            except Exception:
                pass

        return {
            "status": "updated",
            "resilience_config": {
                "disabled_roles": sorted(state.disabled_roles),
                "force_fallback_ranker": state.force_fallback_ranker,
                "simulate_db_readonly": state.simulate_db_readonly,
            },
        }

    # =========================================================================
    # 2. PRIORITIES, DMA DETAIL & MAP
    # =========================================================================

    def _compute_priorities_payload(
        *,
        extra_disabled_roles: set[str] | None = None,
        extra_force_fallback: bool = False,
        eval_ts: str | None = None,
    ) -> dict[str, Any]:
        effective_disabled = set(state.disabled_roles) | (extra_disabled_roles or set())
        effective_fallback = bool(state.force_fallback_ranker or extra_force_fallback)

        # In simulated DB read-only snapshot mode, serve cached snapshot when available
        if state.simulate_db_readonly and state.last_good_priorities_snapshot is not None:
            snap = dict(state.last_good_priorities_snapshot)
            snap["resilience_state"] = {
                "disabled_roles": sorted(effective_disabled),
                "force_fallback_ranker": effective_fallback,
                "simulate_db_readonly": True,
                "served_from_snapshot": True,
            }
            return snap

        try:
            outcomes = state.fusion_engine.evaluate_all(
                str(state.db_path),
                eval_ts=eval_ts,
                disabled_roles=effective_disabled,
                force_fallback_ranker=effective_fallback,
            )
            state.fusion_runs_total += 1
            state.degraded_dmas_gauge = sum(1 for o in outcomes if o.degraded_mode)

            with get_db(state.db_path) as conn:
                clock_ts = eval_ts or resolve_default_eval_ts(conn)
                crew_snap = get_shift_crew_snapshot(conn, clock_ts)
                tel_rows = conn.execute(
                    "SELECT global_ingest_status FROM dma_telemetry_state"
                ).fetchall()
                g_statuses = {str(r["global_ingest_status"]) for r in tel_rows}
                global_ingest = (
                    "down"
                    if "down" in g_statuses
                    else ("degraded" if "degraded" in g_statuses else "ok")
                )

                case_rows = conn.execute(
                    """
                    SELECT case_id, dma_id, status, owner_name, owner_role, assigned_crew_id
                    FROM cases
                    ORDER BY updated_at DESC
                    """
                ).fetchall()

            latest_case_by_dma: dict[str, dict[str, Any]] = {}
            for c in case_rows:
                d_id = str(c["dma_id"])
                if d_id not in latest_case_by_dma:
                    latest_case_by_dma[d_id] = dict(c)

            queue_items = []
            for o in outcomes:
                item_dict = o.to_dict()
                item_dict["active_case"] = latest_case_by_dma.get(o.dma_id)
                queue_items.append(item_dict)

            payload = {
                "active_scenario": state.scenario_service.active_scenario,
                "eval_ts": clock_ts,
                "global_ingest_status": global_ingest,
                "degraded_dma_count": state.degraded_dmas_gauge,
                "crew_availability": crew_snap,
                "resilience_state": {
                    "disabled_roles": sorted(effective_disabled),
                    "force_fallback_ranker": effective_fallback,
                    "simulate_db_readonly": state.simulate_db_readonly,
                    "served_from_snapshot": False,
                },
                "queue": queue_items,
            }
            if not extra_disabled_roles and not extra_force_fallback:
                state.last_good_priorities_snapshot = payload
            return payload

        except Exception as exc:
            if state.last_good_priorities_snapshot is not None:
                snap = dict(state.last_good_priorities_snapshot)
                snap["resilience_state"] = {
                    "disabled_roles": sorted(effective_disabled),
                    "force_fallback_ranker": effective_fallback,
                    "simulate_db_readonly": state.simulate_db_readonly,
                    "served_from_snapshot": True,
                    "fallback_error": str(exc),
                }
                return snap
            raise

    @app.get("/api/v1/priorities", tags=["Priorities & Map"])
    def get_priorities(
        simulate_role_failure: str | None = Query(
            default=None,
            description="Optional comma-separated role alias to disable for this request (e.g. 'temporal', 'nlp').",
        ),
        force_fallback: bool = Query(
            default=False,
            description="Force deterministic fallback heuristic ranker for this request.",
        ),
        eval_ts: str | None = Query(default=None),
    ) -> dict[str, Any]:
        extra_disabled = normalize_role_names(simulate_role_failure)
        return _compute_priorities_payload(
            extra_disabled_roles=extra_disabled,
            extra_force_fallback=force_fallback,
            eval_ts=eval_ts,
        )

    @app.get("/api/v1/dma/{dma_id}", tags=["Priorities & Map"])
    def get_dma_detail(dma_id: str, eval_ts: str | None = Query(default=None)) -> dict[str, Any]:
        with get_db(state.db_path) as conn:
            dma_row = conn.execute(
                """
                SELECT dma_id, name, zone_code, centroid_lat, centroid_lon,
                       population_est, pipe_km_est, parent_dma_id, has_official_polygon
                FROM dma_master
                WHERE dma_id = ?
                """,
                (dma_id,),
            ).fetchone()
            if dma_row is None:
                raise HTTPException(status_code=404, detail=f"DMA {dma_id!r} not found")

            metrics_df = fetch_dma_metrics_df(
                conn, dma_id=dma_id, include_quarantined_ground_truth=False
            )
            sites = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM critical_sites WHERE dma_id = ? ORDER BY site_id ASC",
                    (dma_id,),
                ).fetchall()
            ]
            work_orders = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM work_orders WHERE dma_id = ? ORDER BY opened_at DESC",
                    (dma_id,),
                ).fetchall()
            ]
            pressure_events = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM pressure_events WHERE dma_id = ? ORDER BY ts_start DESC",
                    (dma_id,),
                ).fetchall()
            ]
            reports = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT report_id, ts, channel, text, language, landmark,
                           dma_id_hint, resolved_dma_id, location_resolution_method,
                           location_ambiguous, lat, lon, duplicate_of
                    FROM citizen_reports
                    WHERE resolved_dma_id = ?
                    ORDER BY ts DESC
                    """,
                    (dma_id,),
                ).fetchall()
            ]

        priorities = _compute_priorities_payload(eval_ts=eval_ts)
        fused_match = next(
            (item for item in priorities["queue"] if item["dma_id"] == dma_id),
            None,
        )
        dma_cases = state.case_service.list_cases(dma_id=dma_id)

        dma_meta = dict(dma_row)
        dma_meta["has_official_polygon"] = bool(dma_meta["has_official_polygon"])

        return {
            "active_scenario": state.scenario_service.active_scenario,
            "dma": dma_meta,
            "fused_decision": fused_match,
            "timeseries": metrics_df.to_dict(orient="records"),
            "critical_sites": sites,
            "work_orders": work_orders,
            "pressure_events": pressure_events,
            "citizen_reports": reports,
            "cases": dma_cases,
        }

    @app.get("/api/v1/map", tags=["Priorities & Map"])
    def get_network_map(eval_ts: str | None = Query(default=None)) -> dict[str, Any]:
        priorities = _compute_priorities_payload(eval_ts=eval_ts)
        by_dma = {item["dma_id"]: item for item in priorities["queue"]}

        with get_db(state.db_path) as conn:
            dma_rows = conn.execute(
                """
                SELECT dma_id, name, zone_code, centroid_lat, centroid_lon,
                       population_est, pipe_km_est, geometry_json,
                       generated_geometry_json, has_official_polygon
                FROM dma_master
                ORDER BY dma_id ASC
                """
            ).fetchall()

            sites = [
                dict(r)
                for r in conn.execute("SELECT * FROM critical_sites ORDER BY site_id ASC").fetchall()
            ]

            clock_ts = priorities["eval_ts"]
            rpt_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT report_id, ts, channel, text, language, landmark,
                           resolved_dma_id, location_ambiguous, lat, lon, duplicate_of
                    FROM citizen_reports
                    WHERE ts <= ?
                    ORDER BY ts DESC
                    """,
                    (clock_ts,),
                ).fetchall()
            ]

        features: list[dict[str, Any]] = []
        centroid_lookup: dict[str, tuple[float, float]] = {}

        for r in dma_rows:
            d_id = str(r["dma_id"])
            centroid_lookup[d_id] = (float(r["centroid_lat"]), float(r["centroid_lon"]))
            has_official = bool(r["has_official_polygon"])
            raw_geom = r["geometry_json"] if has_official and r["geometry_json"] else r["generated_geometry_json"]
            geom = json.loads(raw_geom) if raw_geom else None
            fused = by_dma.get(d_id, {})

            if geom is not None:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "dma_id": d_id,
                            "name": str(r["name"]),
                            "zone_code": str(r["zone_code"]),
                            "has_official_polygon": has_official,
                            "geometry_note": (
                                "official_data_pack_polygon"
                                if has_official
                                else "approximate_centroid_zone_polygon"
                            ),
                            "rank": fused.get("rank"),
                            "priority_score": fused.get("priority_score"),
                            "confidence_level": fused.get("confidence_level"),
                            "confidence_score": fused.get("confidence_score"),
                            "degraded_mode": fused.get("degraded_mode", False),
                            "review_required": fused.get("review_required", False),
                            "verification_first": fused.get("verification_first", False),
                            "pattern_code": fused.get("pattern_code"),
                            "pattern_label": fused.get("pattern_label"),
                            "feed_status": (fused.get("telemetry_timestamps") or {}).get(
                                "feed_status", "live"
                            ),
                        },
                        "geometry": geom,
                    }
                )

        # Group mapped reports per DMA into deduplicated cluster markers
        reports_by_dma: dict[str, list[dict[str, Any]]] = {}
        ambiguous_reports: list[dict[str, Any]] = []
        for rp in rpt_rows:
            if rp.get("location_ambiguous") or not rp.get("resolved_dma_id"):
                ambiguous_reports.append(rp)
            else:
                reports_by_dma.setdefault(str(rp["resolved_dma_id"]), []).append(rp)

        report_clusters: list[dict[str, Any]] = []
        for d_id, d_reports in reports_by_dma.items():
            dedup = deduplicate_reports_within_window(d_reports, window_hours=6.0)
            coords = [
                (float(x["lat"]), float(x["lon"]))
                for x in d_reports
                if x.get("lat") is not None and x.get("lon") is not None
            ]
            if coords:
                c_lat = round(sum(p[0] for p in coords) / len(coords), 6)
                c_lon = round(sum(p[1] for p in coords) / len(coords), 6)
                approx = False
            else:
                c_lat, c_lon = centroid_lookup.get(d_id, (23.75, 90.38))
                approx = True

            report_clusters.append(
                {
                    "dma_id": d_id,
                    "lat": c_lat,
                    "lon": c_lon,
                    "is_centroid_approx": approx,
                    "raw_report_count": dedup["raw_count"],
                    "unique_cluster_count": dedup["unique_cluster_count"],
                    "duplicates_suppressed": dedup["duplicates_suppressed"],
                    "clusters": dedup["clusters"],
                }
            )

        return {
            "active_scenario": state.scenario_service.active_scenario,
            "eval_ts": priorities["eval_ts"],
            "dma_geojson": {
                "type": "FeatureCollection",
                "features": features,
            },
            "critical_sites": sites,
            "report_clusters": report_clusters,
            "ambiguous_reports": ambiguous_reports,
        }

    # =========================================================================
    # 3. SCENARIO REPLAY & INGEST VALIDATION
    # =========================================================================

    @app.post("/api/v1/scenarios/reset", tags=["Scenario Replay & Ingest"])
    def reset_scenarios() -> dict[str, Any]:
        _guard_writable("scenarios.reset")
        reset_info = state.scenario_service.reset_to_baseline()
        priorities = _compute_priorities_payload()
        return {
            **reset_info,
            "top_priorities": [
                {
                    "rank": q["rank"],
                    "dma_id": q["dma_id"],
                    "priority_score": q["priority_score"],
                    "confidence_level": q["confidence_level"],
                    "pattern_code": q["pattern_code"],
                }
                for q in priorities["queue"][:4]
            ],
        }

    @app.post("/api/v1/scenarios/{scenario_id}/replay", tags=["Scenario Replay & Ingest"])
    def replay_scenario(
        scenario_id: str,
        reset_first: bool = Query(
            default=False,
            description="When true, restores clean baseline snapshot before applying scenario.",
        ),
    ) -> dict[str, Any]:
        _guard_writable(f"scenarios.replay.{scenario_id}")
        # Normalize URL-decoded '+' (which some HTTP clients send as space)
        clean_id = scenario_id.strip().replace(" ", "+")
        try:
            replay_info = state.scenario_service.replay_scenario(
                clean_id, reset_first=reset_first
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        priorities = _compute_priorities_payload()
        return {
            **replay_info,
            "global_ingest_status": priorities["global_ingest_status"],
            "degraded_dma_count": priorities["degraded_dma_count"],
            "queue_summary": [
                {
                    "rank": q["rank"],
                    "dma_id": q["dma_id"],
                    "priority_score": q["priority_score"],
                    "confidence_level": q["confidence_level"],
                    "confidence_score": q["confidence_score"],
                    "degraded_mode": q["degraded_mode"],
                    "verification_first": q["verification_first"],
                    "review_required": q["review_required"],
                    "pattern_code": q["pattern_code"],
                }
                for q in priorities["queue"]
            ],
        }

    @app.post("/api/v1/ingest/test-invalid", tags=["Scenario Replay & Ingest"])
    def run_invalid_ingest_test() -> dict[str, Any]:
        _guard_writable("ingest.test_invalid")
        return state.scenario_service.test_invalid_ingest()

    # =========================================================================
    # 4. HUMAN-OWNED CASE WORKFLOW & AUDIT
    # =========================================================================

    @app.get("/api/v1/cases", tags=["Case Workflow"])
    def list_cases(
        dma_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
    ) -> dict[str, Any]:
        items = state.case_service.list_cases(dma_id=dma_id, status=status)
        return {"count": len(items), "cases": items}

    @app.post("/api/v1/cases", tags=["Case Workflow"])
    def create_case(req: CreateCaseRequest) -> dict[str, Any]:
        _guard_writable("cases.create")
        try:
            created = state.case_service.create_case(
                dma_id=req.dma_id,
                owner_name=req.owner_name,
                owner_role=req.owner_role,
                assigned_crew_id=req.assigned_crew_id,
                linked_wo_id=req.linked_wo_id,
                status=req.status,
                pattern_type=req.pattern_type,
                recommended_next_step=req.recommended_next_step,
                confidence_level=req.confidence_level,
                confidence_score=req.confidence_score,
                notes=req.notes,
            )
            return {"status": "created", "case": created}
        except CaseValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/v1/cases/{case_id}", tags=["Case Workflow"])
    def update_case(case_id: str, req: UpdateCaseRequest) -> dict[str, Any]:
        _guard_writable("cases.update")
        try:
            updated = state.case_service.update_case(
                case_id=case_id,
                status=req.status,
                actor=req.actor,
                actor_role=req.actor_role,
                owner_name=req.owner_name,
                owner_role=req.owner_role,
                assigned_crew_id=req.assigned_crew_id,
                is_false_positive=req.is_false_positive,
                false_positive_reason=req.false_positive_reason,
                notes=req.notes,
            )
            return {"status": "updated", "case": updated}
        except CaseNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CaseValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/cases/{case_id}/audit", tags=["Case Workflow"])
    def get_case_audit(case_id: str) -> dict[str, Any]:
        try:
            return state.case_service.get_case_audit(case_id)
        except CaseNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
