"""SQLite database layer (WAL mode) for the Water Loss & Leak Prioritization Command Platform.

Provides:
- Deterministic DDL initialization across all 8 Data_Pack entity types, GeoJSON DMA geometry,
  per-DMA telemetry state (for Scenario C stale/offline handling), human-owned cases & audit logs,
  and structured `ingest_rejections` logging.
- Concurrency-safe SQLite connections (`WAL` journal mode, `busy_timeout`, `foreign_keys=ON`).
- Atomic SQLite snapshot backup/restore for fast scenario replay resets.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "nrw_platform.db"
DEFAULT_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "nrw_baseline_snapshot.db"


SCHEMA_SQL = """
-- 1. Master DMA registry + official/generated GeoJSON boundaries
CREATE TABLE IF NOT EXISTS dma_master (
    dma_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    zone_code TEXT NOT NULL,
    centroid_lat REAL NOT NULL,
    centroid_lon REAL NOT NULL,
    population_est INTEGER,
    pipe_km_est REAL,
    parent_dma_id TEXT REFERENCES dma_master(dma_id),
    geometry_json TEXT,
    generated_geometry_json TEXT,
    has_official_polygon INTEGER NOT NULL DEFAULT 0
);

-- 2. DMA time-series metrics (starter rows + is_synthetic=1 28-day baseline + overlays)
CREATE TABLE IF NOT EXISTS dma_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    ts TEXT NOT NULL,
    metered_consumption_kl REAL NOT NULL,
    night_flow_kl_h REAL NOT NULL,
    inflow_kl REAL,
    apparent_loss_kl REAL,
    data_quality_flags TEXT NOT NULL, -- JSON array string, e.g. '["ok"]'
    is_synthetic INTEGER NOT NULL DEFAULT 0 CHECK (is_synthetic IN (0, 1)),
    record_source TEXT NOT NULL DEFAULT 'starter_pack',
    ground_truth_tag TEXT, -- Quarantined: strictly for offline validation, never read by inference
    ingested_at TEXT NOT NULL,
    UNIQUE(dma_id, ts, is_synthetic, record_source)
);

CREATE INDEX IF NOT EXISTS idx_dma_metrics_dma_ts
    ON dma_metrics(dma_id, ts);

-- 3. Per-DMA telemetry & overlay state (retains last known metrics while applying Scenario C flags)
CREATE TABLE IF NOT EXISTS dma_telemetry_state (
    dma_id TEXT PRIMARY KEY REFERENCES dma_master(dma_id),
    sensor_id TEXT,
    feed_status TEXT NOT NULL DEFAULT 'live' CHECK (feed_status IN ('live', 'stale', 'offline')),
    last_live_at TEXT,
    overlay_flags TEXT NOT NULL DEFAULT '["ok"]',
    overlay_ts TEXT,
    global_ingest_status TEXT NOT NULL DEFAULT 'ok' CHECK (global_ingest_status IN ('ok', 'degraded', 'down')),
    updated_at TEXT NOT NULL
);

-- 4. Landmark gazetteer (Bangla, English, Banglish pipe-separated aliases -> DMA)
CREATE TABLE IF NOT EXISTS landmark_gazetteer (
    landmark_id TEXT PRIMARY KEY,
    landmark TEXT NOT NULL,
    aliases TEXT NOT NULL,
    aliases_json TEXT NOT NULL,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

-- 5. Critical infrastructure sites (schools, clinics, hospitals)
CREATE TABLE IF NOT EXISTS critical_sites (
    site_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    site_type TEXT NOT NULL CHECK (site_type IN ('school', 'clinic', 'hospital', 'other')),
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

-- 6. Field crews & shift availability
CREATE TABLE IF NOT EXISTS crews (
    crew_id TEXT PRIMARY KEY,
    crew_name TEXT NOT NULL,
    crew_type TEXT NOT NULL CHECK (
        crew_type IN ('acoustic_survey', 'excavation_repair', 'pressure_survey', 'meter_audit')
    ),
    assignee_role TEXT,
    shift TEXT NOT NULL CHECK (shift IN ('day', 'night')),
    shift_start TEXT NOT NULL,
    shift_end TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('available', 'busy', 'off_shift')),
    base_zone_code TEXT,
    max_jobs_per_shift INTEGER CHECK (max_jobs_per_shift IS NULL OR max_jobs_per_shift >= 1)
);

-- 7. Pressure sensor anomaly events
CREATE TABLE IF NOT EXISTS pressure_events (
    event_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    ts_start TEXT NOT NULL,
    ts_end TEXT,
    severity TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high')),
    pressure_kpa REAL NOT NULL,
    sensor_id TEXT,
    feed_status TEXT CHECK (feed_status IS NULL OR feed_status IN ('live', 'stale', 'offline'))
);

CREATE INDEX IF NOT EXISTS idx_pressure_events_dma_ts
    ON pressure_events(dma_id, ts_start);

-- 8. Utility work orders (note: illegal_connection_review is an administrative category only)
CREATE TABLE IF NOT EXISTS work_orders (
    wo_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    opened_at TEXT NOT NULL,
    type TEXT NOT NULL CHECK (
        type IN ('suspected_leak', 'meter_audit', 'pressure_survey', 'illegal_connection_review')
    ),
    status TEXT NOT NULL CHECK (
        status IN ('open', 'assigned', 'in_progress', 'closed', 'escalated')
    ),
    priority_hint TEXT CHECK (priority_hint IS NULL OR priority_hint IN ('low', 'medium', 'high')),
    sla_hours_remaining REAL,
    assignee_role TEXT,
    closed_at TEXT,
    resolution_code TEXT,
    notes TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_work_orders_dma_status
    ON work_orders(dma_id, status);

-- 9. Citizen reports (multilingual BN/EN/Banglish with gazetteer DMA resolution)
CREATE TABLE IF NOT EXISTS citizen_reports (
    report_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    channel TEXT NOT NULL CHECK (channel IN ('app', 'call_center', 'social', 'ward_booth')),
    text TEXT NOT NULL,
    language TEXT NOT NULL CHECK (language IN ('bn', 'en', 'mixed')),
    landmark TEXT,
    dma_id_hint TEXT REFERENCES dma_master(dma_id),
    resolved_dma_id TEXT REFERENCES dma_master(dma_id),
    location_resolution_method TEXT NOT NULL DEFAULT 'explicit_hint',
    location_ambiguous INTEGER NOT NULL DEFAULT 0 CHECK (location_ambiguous IN (0, 1)),
    lat REAL,
    lon REAL,
    duplicate_of TEXT,
    record_source TEXT NOT NULL DEFAULT 'starter_pack',
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_citizen_reports_dma_ts
    ON citizen_reports(resolved_dma_id, ts);

-- 10. Structured audit table for rejected rows (e.g., invalid_ingest.csv)
CREATE TABLE IF NOT EXISTS ingest_rejections (
    rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    source_file TEXT NOT NULL,
    schema_name TEXT NOT NULL,
    row_number INTEGER NOT NULL,
    raw_row_json TEXT NOT NULL,
    error_code TEXT NOT NULL,
    error_message TEXT NOT NULL
);

-- 11. Human-owned operational cases & immutable audit trail
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    linked_wo_id TEXT REFERENCES work_orders(wo_id),
    pattern_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('open', 'assigned', 'acknowledged', 'in_progress', 'resolved', 'closed', 'escalated')
    ),
    owner_name TEXT NOT NULL,
    owner_role TEXT NOT NULL,
    assigned_crew_id TEXT REFERENCES crews(crew_id),
    recommended_next_step TEXT NOT NULL,
    confidence_level TEXT NOT NULL CHECK (confidence_level IN ('low', 'medium', 'high')),
    confidence_score REAL NOT NULL,
    is_false_positive INTEGER NOT NULL DEFAULT 0 CHECK (is_false_positive IN (0, 1)),
    false_positive_reason TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT REFERENCES cases(case_id),
    wo_id TEXT REFERENCES work_orders(wo_id),
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    action_type TEXT NOT NULL,
    details_json TEXT NOT NULL
);

-- 12. System & observability event log
CREATE TABLE IF NOT EXISTS system_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    component TEXT NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT
);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z notation."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve target SQLite database path from explicit arg or `NRW_DB_PATH` env var."""
    if db_path is not None:
        resolved = Path(db_path)
    else:
        env_path = os.environ.get("NRW_DB_PATH")
        resolved = Path(env_path) if env_path else DEFAULT_DB_PATH
    if str(resolved) != ":memory:":
        resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def connect_db(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode, foreign keys, and Row factory."""
    target = resolve_db_path(db_path)
    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if str(target) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def get_db(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Transactional context manager that commits on success and rolls back on exception."""
    conn = connect_db(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None, reset: bool = False) -> Path:
    """Initialize (or cleanly recreate when `reset=True`) all platform tables."""
    target = resolve_db_path(db_path)
    if reset and str(target) != ":memory:":
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{target}{suffix}")
            if candidate.exists():
                candidate.unlink()

    with get_db(target) as conn:
        conn.executescript(SCHEMA_SQL)
    return target


def log_system_event(
    conn: sqlite3.Connection,
    level: str,
    component: str,
    event_type: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Persist an observability event inside the active transaction."""
    conn.execute(
        """
        INSERT INTO system_events (ts, level, component, event_type, message, details_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            utc_now_iso(),
            level.upper(),
            component,
            event_type,
            message,
            json.dumps(details or {}, ensure_ascii=False),
        ),
    )


def save_baseline_snapshot(
    db_path: str | Path | None = None,
    snapshot_path: str | Path | None = None,
) -> Path:
    """Create an atomic SQLite backup snapshot of the clean baseline database."""
    src_path = resolve_db_path(db_path)
    dst_path = Path(snapshot_path) if snapshot_path else DEFAULT_SNAPSHOT_PATH
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()

    src_conn = connect_db(src_path)
    dst_conn = sqlite3.connect(str(dst_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst_path


def restore_baseline_snapshot(
    db_path: str | Path | None = None,
    snapshot_path: str | Path | None = None,
) -> Path:
    """Atomically restore the operational database from the saved baseline snapshot."""
    dst_path = resolve_db_path(db_path)
    src_path = Path(snapshot_path) if snapshot_path else DEFAULT_SNAPSHOT_PATH
    if not src_path.exists():
        raise FileNotFoundError(f"Baseline snapshot not found at {src_path}")

    src_conn = sqlite3.connect(str(src_path))
    dst_conn = connect_db(dst_path)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst_path


def fetch_table_counts(db_path: str | Path | None = None) -> dict[str, int]:
    """Return row counts for all core tables for diagnostics and health checks."""
    tables = [
        "dma_master",
        "dma_metrics",
        "dma_telemetry_state",
        "landmark_gazetteer",
        "critical_sites",
        "crews",
        "pressure_events",
        "work_orders",
        "citizen_reports",
        "ingest_rejections",
        "cases",
        "case_audit_log",
    ]
    counts: dict[str, int] = {}
    with get_db(db_path) as conn:
        for table in tables:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
            counts[table] = int(row["cnt"])
    return counts
