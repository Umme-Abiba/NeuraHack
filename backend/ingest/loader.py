"""Schema-validated Data_Pack loader, CSV quirk normalizer, and rejection logger.

Responsibilities:
- Load and enforce JSON Schemas directly from `Data_Pack/schemas/*.schema.json`
  (plus referential foreign-key validation against `dma_master`).
- Normalize documented CSV quirks:
  * Pipe-separated `data_quality_flags` (`stale|estimated` -> `["stale", "estimated"]`)
  * Literal string `'null'` in nullable columns such as `work_orders.assignee_role` -> `None`
  * Empty optional/nullable CSV cells -> `None` or omitted optional keys
  * Missing `dma_id_hint` in `citizen_reports` -> gazetteer lookup (`landmark_gazetteer.csv`),
    marking ambiguous text (e.g. `'Mirpur'` alone) with `location_ambiguous=1` instead of guessing
- Redact PII in logged payloads and persist every rejected row (including all 6 rows of
  `Data_Pack/samples/invalid_ingest.csv`) into `ingest_rejections` + structured logs.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.database import (
    PROJECT_ROOT,
    get_db,
    init_db,
    log_system_event,
    save_baseline_snapshot,
    utc_now_iso,
)

try:
    import jsonschema as _ext_jsonschema  # Optional third-party cross-check when installed
except ImportError:
    _ext_jsonschema = None

logger = logging.getLogger("nrw.ingest")

DEFAULT_DATA_PACK_DIR = PROJECT_ROOT / "Data_Pack"

ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)
EMAIL_PII_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_OR_ID_PII_RE = re.compile(r"(?:\+?8801\d{9}|\b01[3-9]\d{8}\b|\b\d{13,17}\b)")

# Generic multi-DMA area prefixes that must not be guessed if mentioned without a ward/sector number
AMBIGUOUS_AREA_TOKENS = {"mirpur", "মিরপুর"}


@dataclass
class RejectionRecord:
    source_file: str
    schema_name: str
    row_number: int
    error_code: str
    error_message: str
    raw_row: dict[str, Any]


@dataclass
class IngestResult:
    source_file: str
    schema_name: str
    total_rows: int = 0
    accepted_rows: int = 0
    rejected_rows: int = 0
    rejections: list[RejectionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "schema_name": self.schema_name,
            "total_rows": self.total_rows,
            "accepted_rows": self.accepted_rows,
            "rejected_rows": self.rejected_rows,
            "rejections": [asdict(r) for r in self.rejections],
        }


class SchemaValidationError(Exception):
    """Structured validation failure carrying an explicit error code and field path."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


class SchemaRegistry:
    """Loads and caches JSON Schema definitions from `Data_Pack/schemas/`."""

    def __init__(self, schemas_dir: str | Path | None = None) -> None:
        self.schemas_dir = Path(schemas_dir) if schemas_dir else DEFAULT_DATA_PACK_DIR / "schemas"
        self._cache: dict[str, dict[str, Any]] = {}

    def get(self, schema_name: str) -> dict[str, Any]:
        if schema_name not in self._cache:
            schema_path = self.schemas_dir / f"{schema_name}.schema.json"
            if not schema_path.exists():
                raise FileNotFoundError(f"Schema file not found: {schema_path}")
            with schema_path.open("r", encoding="utf-8") as fh:
                self._cache[schema_name] = json.load(fh)
        return self._cache[schema_name]


def redact_pii(value: Any) -> Any:
    """Redact emails, BD phone numbers, and NID-length numeric strings before logging."""
    if isinstance(value, str):
        scrubbed = EMAIL_PII_RE.sub("[REDACTED_EMAIL]", value)
        scrubbed = PHONE_OR_ID_PII_RE.sub("[REDACTED_ID]", scrubbed)
        return scrubbed
    if isinstance(value, dict):
        return {k: redact_pii(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_pii(v) for v in value]
    return value


def is_valid_iso_datetime(val: str) -> bool:
    """Strictly verify ISO-8601 UTC/offset date-time format and calendar validity."""
    if not isinstance(val, str) or not ISO_DATETIME_RE.match(val):
        return False
    try:
        normalized = val[:-1] + "+00:00" if val.endswith("Z") else val
        datetime.fromisoformat(normalized)
        return True
    except ValueError:
        return False


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        )
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return False


def validate_against_schema_dict(
    instance: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> None:
    """Recursively validate `instance` against a Draft 2020-12 JSON Schema dictionary."""
    expected_types = schema.get("type")
    if expected_types is not None:
        type_list = expected_types if isinstance(expected_types, list) else [expected_types]
        if not any(_matches_json_type(instance, t) for t in type_list):
            raise SchemaValidationError(
                "SCHEMA_TYPE_ERROR",
                f"At '{path}': expected type {type_list}, got {instance!r} ({type(instance).__name__})",
            )

    if instance is None:
        return

    if "enum" in schema and instance not in schema["enum"]:
        raise SchemaValidationError(
            "SCHEMA_ENUM_VIOLATION",
            f"At '{path}': value {instance!r} not in allowed enum {schema['enum']}",
        )

    if isinstance(instance, str):
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            raise SchemaValidationError(
                "SCHEMA_MAX_LENGTH_VIOLATION",
                f"At '{path}': length {len(instance)} exceeds maxLength {schema['maxLength']}",
            )
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            raise SchemaValidationError(
                "SCHEMA_MIN_LENGTH_VIOLATION",
                f"At '{path}': length {len(instance)} is below minLength {schema['minLength']}",
            )
        if "pattern" in schema and not re.match(schema["pattern"], instance):
            raise SchemaValidationError(
                "SCHEMA_PATTERN_VIOLATION",
                f"At '{path}': value {instance!r} does not match pattern {schema['pattern']!r}",
            )
        if schema.get("format") == "date-time" and not is_valid_iso_datetime(instance):
            raise SchemaValidationError(
                "INVALID_DATETIME_FORMAT",
                f"At '{path}': value {instance!r} is not a valid ISO-8601 date-time",
            )

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and float(instance) < float(schema["minimum"]):
            raise SchemaValidationError(
                "SCHEMA_MINIMUM_VIOLATION",
                f"At '{path}': value {instance} is less than minimum {schema['minimum']}",
            )
        if "maximum" in schema and float(instance) > float(schema["maximum"]):
            raise SchemaValidationError(
                "SCHEMA_MAXIMUM_VIOLATION",
                f"At '{path}': value {instance} exceeds maximum {schema['maximum']}",
            )

    if isinstance(instance, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, elem in enumerate(instance):
            validate_against_schema_dict(elem, item_schema, path=f"{path}[{idx}]")

    if isinstance(instance, dict):
        for req_key in schema.get("required", []):
            if req_key not in instance or instance[req_key] is None:
                raise SchemaValidationError(
                    "REQUIRED_FIELD_MISSING",
                    f"Missing required field '{req_key}' at '{path}'",
                )
        props = schema.get("properties", {})
        for key, val in instance.items():
            if key in props:
                validate_against_schema_dict(val, props[key], path=f"{path}.{key}")

    # Optional cross-check with third-party `jsonschema` package if present in environment
    if path == "$" and _ext_jsonschema is not None:
        try:
            _ext_jsonschema.validate(
                instance=instance,
                schema=schema,
                format_checker=_ext_jsonschema.Draft202012Validator.FORMAT_CHECKER,
            )
        except _ext_jsonschema.ValidationError as exc:
            raise SchemaValidationError("JSONSCHEMA_VALIDATION_ERROR", exc.message) from exc


def normalize_csv_row(raw_row: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Convert raw CSV string cells into typed Python objects handling Data_Pack quirks."""
    props = schema.get("properties", {})
    required_fields = set(schema.get("required", []))
    normalized: dict[str, Any] = {}

    for key, raw_val in raw_row.items():
        if key is None:
            continue
        prop_schema = props.get(key)
        val_str = raw_val.strip() if isinstance(raw_val, str) else raw_val

        if prop_schema is None:
            # Extra unschematized columns (e.g. notes_for_team_validation in holdout_injection.csv)
            normalized[key] = None if val_str in ("", "null", "NULL") else val_str
            continue

        prop_type = prop_schema.get("type")
        type_list = prop_type if isinstance(prop_type, list) else [prop_type]
        allows_null = "null" in type_list

        # Quirk 1 & 2: Empty CSV cell or literal string 'null' (e.g., work_orders.assignee_role)
        if val_str is None or val_str == "" or (
            isinstance(val_str, str) and val_str.lower() == "null" and (allows_null or key not in required_fields)
        ):
            if key in required_fields and not allows_null:
                raise SchemaValidationError(
                    "REQUIRED_FIELD_MISSING",
                    f"Required field '{key}' is empty or missing",
                )
            if allows_null:
                normalized[key] = None
            # If optional and does not allow null in JSON schema, omit key so optional check passes
            continue

        # Quirk 3: Pipe-separated tokens in CSV -> JSON array (e.g. data_quality_flags)
        if "array" in type_list:
            if isinstance(val_str, list):
                tokens = val_str
            else:
                tokens = [tok.strip() for tok in str(val_str).split("|") if tok.strip()]
            if not tokens and key in required_fields:
                raise SchemaValidationError(
                    "REQUIRED_FIELD_MISSING",
                    f"Required array field '{key}' has no tokens",
                )
            normalized[key] = tokens
            continue

        # Numeric coercion for 'integer' and 'number'
        if "integer" in type_list:
            try:
                float_v = float(val_str)
                if not math.isfinite(float_v) or not float_v.is_integer():
                    raise ValueError("not an exact integer")
                normalized[key] = int(float_v)
            except (ValueError, TypeError) as exc:
                raise SchemaValidationError(
                    "NUMERIC_PARSE_ERROR",
                    f"Field '{key}' expected integer, got {raw_val!r}",
                ) from exc
            continue

        if "number" in type_list:
            try:
                float_v = float(val_str)
                if not math.isfinite(float_v):
                    raise ValueError("non-finite float")
                normalized[key] = float_v
            except (ValueError, TypeError) as exc:
                raise SchemaValidationError(
                    "NUMERIC_PARSE_ERROR",
                    f"Field '{key}' expected number, got {raw_val!r}",
                ) from exc
            continue

        normalized[key] = val_str

    return normalized


def record_rejection(
    conn: sqlite3.Connection,
    source_file: str,
    schema_name: str,
    row_number: int,
    raw_row: dict[str, Any],
    error_code: str,
    error_message: str,
) -> RejectionRecord:
    """Persist a rejected row in `ingest_rejections` (with PII redaction) and emit structured log."""
    redacted_row = redact_pii(raw_row)
    redacted_msg = redact_pii(error_message)

    conn.execute(
        """
        INSERT INTO ingest_rejections (
            ts, source_file, schema_name, row_number, raw_row_json, error_code, error_message
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            utc_now_iso(),
            source_file,
            schema_name,
            row_number,
            json.dumps(redacted_row, ensure_ascii=False),
            error_code,
            str(redacted_msg),
        ),
    )

    logger.warning(
        "Rejected row %d from %s [%s]: %s | payload=%s",
        row_number,
        source_file,
        error_code,
        redacted_msg,
        json.dumps(redacted_row, ensure_ascii=False),
    )

    return RejectionRecord(
        source_file=source_file,
        schema_name=schema_name,
        row_number=row_number,
        error_code=error_code,
        error_message=str(redacted_msg),
        raw_row=redacted_row,
    )


def _build_approximate_polygon(lat: float, lon: float, pipe_km_est: float | None) -> dict[str, Any]:
    """Generate a clearly labelled approximate octagon zone polygon for DMAs lacking starter GeoJSON."""
    radius_deg = max(0.0022, min(0.0050, (pipe_km_est or 14.0) * 0.00018))
    coords: list[list[float]] = []
    for step in range(8):
        angle = step * (math.pi / 4.0)
        p_lon = round(lon + radius_deg * math.cos(angle), 6)
        p_lat = round(lat + radius_deg * 0.92 * math.sin(angle), 6)
        coords.append([p_lon, p_lat])
    coords.append(coords[0])
    return {"type": "Polygon", "coordinates": [coords]}


def _fetch_known_dma_ids(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT dma_id FROM dma_master").fetchall()
    return {str(r["dma_id"]) for r in rows}


def _assert_dma_exists(dma_id: str | None, known_dmas: set[str], field_name: str = "dma_id") -> None:
    if dma_id is None:
        return
    if dma_id not in known_dmas:
        raise SchemaValidationError(
            "UNKNOWN_DMA_ID_FK",
            f"Foreign key violation: {field_name}={dma_id!r} is absent from dma_master",
        )


def resolve_report_dma_from_gazetteer(
    conn: sqlite3.Connection,
    dma_id_hint: str | None,
    landmark: str | None,
    text: str,
    known_dmas: set[str],
) -> tuple[str | None, str, int]:
    """Resolve `resolved_dma_id`, `location_resolution_method`, and `location_ambiguous` for a report."""
    if dma_id_hint:
        _assert_dma_exists(dma_id_hint, known_dmas, field_name="dma_id_hint")
        return dma_id_hint, "explicit_hint", 0

    gaz_rows = conn.execute(
        "SELECT landmark, aliases_json, dma_id FROM landmark_gazetteer"
    ).fetchall()

    # 1. Match explicit landmark column first (longest alias first to distinguish Mirpur-10 vs Mirpur)
    if landmark and landmark.strip():
        lm_norm = landmark.strip().lower()
        if lm_norm in AMBIGUOUS_AREA_TOKENS:
            return None, "ambiguous_review_required", 1

        matched_dmas: set[str] = set()
        for row in gaz_rows:
            aliases = [str(row["landmark"]).lower()] + [a.lower() for a in json.loads(row["aliases_json"])]
            if any(lm_norm == alias or alias in lm_norm for alias in aliases):
                matched_dmas.add(str(row["dma_id"]))
        if len(matched_dmas) == 1:
            return next(iter(matched_dmas)), "gazetteer_landmark", 0
        if len(matched_dmas) > 1:
            return None, "ambiguous_review_required", 1

    # 2. Fallback to scanning free text against gazetteer aliases
    text_norm = (text or "").lower()
    text_matched_dmas: set[str] = set()
    for row in gaz_rows:
        aliases = sorted(
            [str(row["landmark"]).lower()] + [a.lower() for a in json.loads(row["aliases_json"])],
            key=len,
            reverse=True,
        )
        if any(alias in text_norm for alias in aliases if alias not in AMBIGUOUS_AREA_TOKENS):
            text_matched_dmas.add(str(row["dma_id"]))

    if len(text_matched_dmas) == 1:
        return next(iter(text_matched_dmas)), "gazetteer_text", 0
    if len(text_matched_dmas) > 1 or any(tok in text_norm for tok in AMBIGUOUS_AREA_TOKENS):
        return None, "ambiguous_review_required", 1
    return None, "unresolved", 1


class DataPackLoader:
    """Orchestrates validated ingestion of Data_Pack CSVs, GeoJSON, and scenario/test files."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        data_pack_dir: str | Path | None = None,
    ) -> None:
        self.db_path = db_path
        self.data_pack_dir = Path(data_pack_dir) if data_pack_dir else DEFAULT_DATA_PACK_DIR
        self.registry = SchemaRegistry(self.data_pack_dir / "schemas")

    def _ingest_csv(
        self,
        conn: sqlite3.Connection,
        csv_path: Path,
        schema_name: str,
        insert_fn: Any,
    ) -> IngestResult:
        schema = self.registry.get(schema_name)
        result = IngestResult(source_file=csv_path.name, schema_name=schema_name)

        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, raw_row in enumerate(reader, start=2):  # Line 1 is header; data starts at line 2
                result.total_rows += 1
                try:
                    normalized = normalize_csv_row(raw_row, schema)
                    validate_against_schema_dict(normalized, schema)
                    insert_fn(conn, normalized)
                    result.accepted_rows += 1
                except SchemaValidationError as exc:
                    result.rejected_rows += 1
                    rej = record_rejection(
                        conn=conn,
                        source_file=csv_path.name,
                        schema_name=schema_name,
                        row_number=row_idx,
                        raw_row=dict(raw_row),
                        error_code=exc.error_code,
                        error_message=exc.message,
                    )
                    result.rejections.append(rej)
                except sqlite3.IntegrityError as exc:
                    result.rejected_rows += 1
                    rej = record_rejection(
                        conn=conn,
                        source_file=csv_path.name,
                        schema_name=schema_name,
                        row_number=row_idx,
                        raw_row=dict(raw_row),
                        error_code="DB_INTEGRITY_ERROR",
                        error_message=str(exc),
                    )
                    result.rejections.append(rej)

        return result

    def load_dma_master(self, conn: sqlite3.Connection, csv_path: Path) -> IngestResult:
        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            gen_poly = _build_approximate_polygon(
                float(row["centroid_lat"]),
                float(row["centroid_lon"]),
                row.get("pipe_km_est"),
            )
            c.execute(
                """
                INSERT OR REPLACE INTO dma_master (
                    dma_id, name, zone_code, centroid_lat, centroid_lon,
                    population_est, pipe_km_est, parent_dma_id, generated_geometry_json, has_official_polygon
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(
                    (SELECT has_official_polygon FROM dma_master WHERE dma_id = ?), 0
                ))
                """,
                (
                    row["dma_id"],
                    row["name"],
                    row["zone_code"],
                    row["centroid_lat"],
                    row["centroid_lon"],
                    row.get("population_est"),
                    row.get("pipe_km_est"),
                    row.get("parent_dma_id"),
                    json.dumps(gen_poly),
                    row["dma_id"],
                ),
            )
            # Ensure every DMA gets a baseline telemetry state entry
            c.execute(
                """
                INSERT OR IGNORE INTO dma_telemetry_state (
                    dma_id, sensor_id, feed_status, last_live_at, overlay_flags, global_ingest_status, updated_at
                )
                VALUES (?, NULL, 'live', '2025-12-01T18:00:00Z', '["ok"]', 'ok', ?)
                """,
                (row["dma_id"], utc_now_iso()),
            )

        return self._ingest_csv(conn, csv_path, "dma_master", _insert)

    def load_dma_boundaries(self, conn: sqlite3.Connection, geojson_path: Path) -> IngestResult:
        result = IngestResult(source_file=geojson_path.name, schema_name="geojson_feature_collection")
        known_dmas = _fetch_known_dma_ids(conn)

        with geojson_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        if payload.get("type") != "FeatureCollection" or not isinstance(payload.get("features"), list):
            raise SchemaValidationError(
                "INVALID_GEOJSON",
                f"{geojson_path.name} must be a GeoJSON FeatureCollection",
            )

        for idx, feature in enumerate(payload["features"], start=1):
            result.total_rows += 1
            props = feature.get("properties") or {}
            geom = feature.get("geometry")
            dma_id = props.get("dma_id")
            try:
                if not dma_id or not isinstance(geom, dict) or "coordinates" not in geom:
                    raise SchemaValidationError(
                        "INVALID_GEOJSON_FEATURE",
                        f"Feature #{idx} missing dma_id or valid geometry",
                    )
                _assert_dma_exists(dma_id, known_dmas)
                conn.execute(
                    """
                    UPDATE dma_master
                    SET geometry_json = ?, has_official_polygon = 1
                    WHERE dma_id = ?
                    """,
                    (json.dumps(geom), dma_id),
                )
                result.accepted_rows += 1
            except SchemaValidationError as exc:
                result.rejected_rows += 1
                rej = record_rejection(
                    conn,
                    geojson_path.name,
                    "geojson_feature_collection",
                    idx,
                    feature,
                    exc.error_code,
                    exc.message,
                )
                result.rejections.append(rej)

        return result

    def load_landmark_gazetteer(self, conn: sqlite3.Connection, csv_path: Path) -> IngestResult:
        known_dmas = _fetch_known_dma_ids(conn)

        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            _assert_dma_exists(row["dma_id"], known_dmas)
            aliases_list = [tok.strip() for tok in str(row["aliases"]).split("|") if tok.strip()]
            c.execute(
                """
                INSERT OR REPLACE INTO landmark_gazetteer (
                    landmark_id, landmark, aliases, aliases_json, dma_id, lat, lon
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["landmark_id"],
                    row["landmark"],
                    row["aliases"],
                    json.dumps(aliases_list, ensure_ascii=False),
                    row["dma_id"],
                    row["lat"],
                    row["lon"],
                ),
            )

        return self._ingest_csv(conn, csv_path, "landmark_gazetteer", _insert)

    def load_critical_sites(self, conn: sqlite3.Connection, csv_path: Path) -> IngestResult:
        known_dmas = _fetch_known_dma_ids(conn)

        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            _assert_dma_exists(row["dma_id"], known_dmas)
            c.execute(
                """
                INSERT OR REPLACE INTO critical_sites (site_id, name, site_type, dma_id, lat, lon)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (row["site_id"], row["name"], row["site_type"], row["dma_id"], row["lat"], row["lon"]),
            )

        return self._ingest_csv(conn, csv_path, "critical_sites", _insert)

    def load_crews(self, conn: sqlite3.Connection, csv_path: Path) -> IngestResult:
        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            c.execute(
                """
                INSERT OR REPLACE INTO crews (
                    crew_id, crew_name, crew_type, assignee_role, shift,
                    shift_start, shift_end, status, base_zone_code, max_jobs_per_shift
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["crew_id"],
                    row["crew_name"],
                    row["crew_type"],
                    row.get("assignee_role"),
                    row["shift"],
                    row["shift_start"],
                    row["shift_end"],
                    row["status"],
                    row.get("base_zone_code"),
                    row.get("max_jobs_per_shift"),
                ),
            )

        return self._ingest_csv(conn, csv_path, "crews", _insert)

    def load_dma_metrics(
        self,
        conn: sqlite3.Connection,
        csv_path: Path,
        *,
        is_synthetic: bool = False,
        record_source: str = "starter_pack",
    ) -> IngestResult:
        known_dmas = _fetch_known_dma_ids(conn)

        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            _assert_dma_exists(row["dma_id"], known_dmas)
            inflow = row.get("inflow_kl")
            consumption = float(row["metered_consumption_kl"])
            apparent_loss = round(float(inflow) - consumption, 4) if inflow is not None else None

            c.execute(
                """
                INSERT OR REPLACE INTO dma_metrics (
                    dma_id, ts, metered_consumption_kl, night_flow_kl_h, inflow_kl,
                    apparent_loss_kl, data_quality_flags, is_synthetic, record_source,
                    ground_truth_tag, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["dma_id"],
                    row["ts"],
                    consumption,
                    float(row["night_flow_kl_h"]),
                    float(inflow) if inflow is not None else None,
                    apparent_loss,
                    json.dumps(row["data_quality_flags"]),
                    1 if is_synthetic else 0,
                    record_source,
                    row.get("ground_truth_tag"),
                    utc_now_iso(),
                ),
            )

        return self._ingest_csv(conn, csv_path, "dma_metrics", _insert)

    def load_pressure_events(self, conn: sqlite3.Connection, csv_path: Path) -> IngestResult:
        known_dmas = _fetch_known_dma_ids(conn)

        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            _assert_dma_exists(row["dma_id"], known_dmas)
            c.execute(
                """
                INSERT OR REPLACE INTO pressure_events (
                    event_id, dma_id, ts_start, ts_end, severity, pressure_kpa, sensor_id, feed_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["event_id"],
                    row["dma_id"],
                    row["ts_start"],
                    row.get("ts_end"),
                    row["severity"],
                    row["pressure_kpa"],
                    row.get("sensor_id"),
                    row.get("feed_status"),
                ),
            )
            # Sync sensor_id and feed_status onto dma_telemetry_state
            if row.get("sensor_id") or row.get("feed_status"):
                c.execute(
                    """
                    UPDATE dma_telemetry_state
                    SET sensor_id = COALESCE(?, sensor_id),
                        feed_status = COALESCE(?, feed_status),
                        last_live_at = COALESCE(?, last_live_at),
                        updated_at = ?
                    WHERE dma_id = ?
                    """,
                    (
                        row.get("sensor_id"),
                        row.get("feed_status"),
                        row.get("ts_end") or row["ts_start"],
                        utc_now_iso(),
                        row["dma_id"],
                    ),
                )

        return self._ingest_csv(conn, csv_path, "pressure_events", _insert)

    def load_work_orders(self, conn: sqlite3.Connection, csv_path: Path) -> IngestResult:
        known_dmas = _fetch_known_dma_ids(conn)

        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            _assert_dma_exists(row["dma_id"], known_dmas)
            c.execute(
                """
                INSERT OR REPLACE INTO work_orders (
                    wo_id, dma_id, opened_at, type, status, priority_hint,
                    sla_hours_remaining, assignee_role, closed_at, resolution_code, notes, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["wo_id"],
                    row["dma_id"],
                    row["opened_at"],
                    row["type"],
                    row["status"],
                    row.get("priority_hint"),
                    row.get("sla_hours_remaining"),
                    row.get("assignee_role"),
                    row.get("closed_at"),
                    row.get("resolution_code"),
                    row.get("notes"),
                    utc_now_iso(),
                ),
            )

        return self._ingest_csv(conn, csv_path, "work_orders", _insert)

    def load_citizen_reports(
        self,
        conn: sqlite3.Connection,
        csv_path: Path,
        *,
        record_source: str = "starter_pack",
    ) -> IngestResult:
        known_dmas = _fetch_known_dma_ids(conn)

        def _insert(c: sqlite3.Connection, row: dict[str, Any]) -> None:
            resolved_dma, method, is_ambiguous = resolve_report_dma_from_gazetteer(
                conn=c,
                dma_id_hint=row.get("dma_id_hint"),
                landmark=row.get("landmark"),
                text=str(row["text"]),
                known_dmas=known_dmas,
            )
            c.execute(
                """
                INSERT OR REPLACE INTO citizen_reports (
                    report_id, ts, channel, text, language, landmark, dma_id_hint,
                    resolved_dma_id, location_resolution_method, location_ambiguous,
                    lat, lon, duplicate_of, record_source, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["report_id"],
                    row["ts"],
                    row["channel"],
                    row["text"],
                    row["language"],
                    row.get("landmark"),
                    row.get("dma_id_hint"),
                    resolved_dma,
                    method,
                    is_ambiguous,
                    row.get("lat"),
                    row.get("lon"),
                    row.get("duplicate_of"),
                    record_source,
                    utc_now_iso(),
                ),
            )

        return self._ingest_csv(conn, csv_path, "citizen_reports", _insert)

    def ingest_holdout_injection(
        self,
        conn: sqlite3.Connection,
        csv_path: Path | None = None,
    ) -> IngestResult:
        """Apply partial `samples/holdout_injection.csv` rows for offline self-test validation.

        Supplies missing required metric fields (`metered_consumption_kl`, `inflow_kl`,
        `data_quality_flags=['estimated']`) from each DMA's clean baseline anchor, validates
        against `dma_metrics.schema.json`, and inserts with `record_source='holdout_test'`.
        """
        target_csv = csv_path or (self.data_pack_dir / "samples" / "holdout_injection.csv")
        schema = self.registry.get("dma_metrics")
        known_dmas = _fetch_known_dma_ids(conn)
        result = IngestResult(source_file=target_csv.name, schema_name="dma_metrics")

        with target_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, raw_row in enumerate(reader, start=2):
                result.total_rows += 1
                try:
                    dma_id = (raw_row.get("dma_id") or "").strip()
                    if not dma_id:
                        raise SchemaValidationError(
                            "REQUIRED_FIELD_MISSING", "Required field 'dma_id' is empty or missing"
                        )
                    _assert_dma_exists(dma_id, known_dmas)

                    # Fetch DMA's clean baseline anchor to complete omitted metric columns
                    anchor = conn.execute(
                        """
                        SELECT metered_consumption_kl, night_flow_kl_h, inflow_kl
                        FROM dma_metrics
                        WHERE dma_id = ? AND is_synthetic = 0
                        ORDER BY ts ASC
                        LIMIT 1
                        """,
                        (dma_id,),
                    ).fetchone()
                    if anchor is None:
                        raise SchemaValidationError(
                            "MISSING_BASELINE_ANCHOR",
                            f"No starter baseline row found to complete holdout record for {dma_id}",
                        )

                    night_val = float((raw_row.get("night_flow_kl_h") or "").strip())
                    anchor_cons = float(anchor["metered_consumption_kl"])
                    anchor_night = float(anchor["night_flow_kl_h"])
                    anchor_inflow = float(anchor["inflow_kl"])
                    excess_daily_kl = max(0.0, (night_val - anchor_night) * 24.0)
                    est_inflow = round(max(anchor_inflow + excess_daily_kl, night_val * 24.5), 2)

                    completed_raw = {
                        "dma_id": dma_id,
                        "ts": raw_row.get("ts", ""),
                        "metered_consumption_kl": str(anchor_cons),
                        "night_flow_kl_h": str(night_val),
                        "inflow_kl": str(est_inflow),
                        "data_quality_flags": raw_row.get("data_quality_flags") or "estimated",
                        "ground_truth_tag": raw_row.get("ground_truth_tag") or "",
                    }
                    normalized = normalize_csv_row(completed_raw, schema)
                    validate_against_schema_dict(normalized, schema)

                    apparent_loss = round(
                        float(normalized["inflow_kl"]) - float(normalized["metered_consumption_kl"]),
                        4,
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO dma_metrics (
                            dma_id, ts, metered_consumption_kl, night_flow_kl_h, inflow_kl,
                            apparent_loss_kl, data_quality_flags, is_synthetic, record_source,
                            ground_truth_tag, ingested_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'holdout_test', ?, ?)
                        """,
                        (
                            normalized["dma_id"],
                            normalized["ts"],
                            normalized["metered_consumption_kl"],
                            normalized["night_flow_kl_h"],
                            normalized["inflow_kl"],
                            apparent_loss,
                            json.dumps(normalized["data_quality_flags"]),
                            normalized.get("ground_truth_tag"),
                            utc_now_iso(),
                        ),
                    )
                    result.accepted_rows += 1
                except (SchemaValidationError, ValueError) as exc:
                    result.rejected_rows += 1
                    code = exc.error_code if isinstance(exc, SchemaValidationError) else "NUMERIC_PARSE_ERROR"
                    rej = record_rejection(
                        conn, target_csv.name, "dma_metrics", row_idx, dict(raw_row), code, str(exc)
                    )
                    result.rejections.append(rej)

        return result

    def ingest_invalid_metrics_test(self, csv_path: Path | None = None) -> IngestResult:
        """Run `samples/invalid_ingest.csv` through the production `dma_metrics` ingest path."""
        target_csv = csv_path or (self.data_pack_dir / "samples" / "invalid_ingest.csv")
        with get_db(self.db_path) as conn:
            res = self.load_dma_metrics(
                conn,
                target_csv,
                is_synthetic=False,
                record_source="invalid_ingest_test",
            )
            log_system_event(
                conn,
                level="WARNING" if res.rejected_rows > 0 else "INFO",
                component="ingest.loader",
                event_type="invalid_ingest_test_completed",
                message=(
                    f"Processed {target_csv.name}: accepted={res.accepted_rows}, "
                    f"rejected={res.rejected_rows}"
                ),
                details=res.to_dict(),
            )
        return res

    def load_all_baseline_samples(
        self,
        *,
        reset_db: bool = True,
        generate_synthetic_history: bool = True,
        synthetic_days: int = 28,
        save_snapshot: bool = True,
    ) -> dict[str, Any]:
        """Initialize DB, load all 8 baseline CSVs + GeoJSON, and optionally extend 28-day history."""
        from backend.ingest.synthetic_gen import generate_28d_synthetic_baseline

        init_db(self.db_path, reset=reset_db)
        samples_dir = self.data_pack_dir / "samples"

        results: dict[str, IngestResult] = {}
        with get_db(self.db_path) as conn:
            results["dma_master"] = self.load_dma_master(conn, samples_dir / "dma_master.csv")
            results["dma_boundaries"] = self.load_dma_boundaries(
                conn, samples_dir / "dma_boundaries.geojson"
            )
            results["landmark_gazetteer"] = self.load_landmark_gazetteer(
                conn, samples_dir / "landmark_gazetteer.csv"
            )
            results["critical_sites"] = self.load_critical_sites(
                conn, samples_dir / "critical_sites.csv"
            )
            results["crews"] = self.load_crews(conn, samples_dir / "crews.csv")
            results["dma_metrics"] = self.load_dma_metrics(
                conn,
                samples_dir / "dma_metrics.csv",
                is_synthetic=False,
                record_source="starter_pack",
            )
            results["pressure_events"] = self.load_pressure_events(
                conn, samples_dir / "pressure_events.csv"
            )
            results["work_orders"] = self.load_work_orders(conn, samples_dir / "work_orders.csv")
            results["citizen_reports"] = self.load_citizen_reports(
                conn, samples_dir / "citizen_reports.csv"
            )

            synthetic_summary: dict[str, Any] = {"generated_rows": 0, "days_per_dma": 0}
            if generate_synthetic_history:
                synthetic_summary = generate_28d_synthetic_baseline(
                    conn=conn,
                    registry=self.registry,
                    days=synthetic_days,
                )

            log_system_event(
                conn,
                level="INFO",
                component="ingest.loader",
                event_type="baseline_seed_completed",
                message="Loaded all starter samples and generated synthetic 28d baseline",
                details={
                    "files": {k: v.to_dict() for k, v in results.items()},
                    "synthetic_baseline": synthetic_summary,
                },
            )

        if save_snapshot and str(self.db_path or "") != ":memory:":
            from backend.database import DEFAULT_DB_PATH, DEFAULT_SNAPSHOT_PATH, resolve_db_path

            resolved_target = resolve_db_path(self.db_path)
            snap_target = (
                DEFAULT_SNAPSHOT_PATH
                if resolved_target == DEFAULT_DB_PATH
                else Path(f"{resolved_target}.snapshot")
            )
            save_baseline_snapshot(resolved_target, snap_target)

        return {
            "files": {k: v.to_dict() for k, v in results.items()},
            "synthetic_baseline": synthetic_summary,
        }


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Load NeuraHack 2026 Data_Pack baseline into SQLite.")
    parser.add_argument("--no-synthetic", action="store_true", help="Skip 28-day synthetic baseline generation")
    parser.add_argument("--test-invalid", action="store_true", help="Also run samples/invalid_ingest.csv rejection test")
    args = parser.parse_args()

    ldr = DataPackLoader()
    summary = ldr.load_all_baseline_samples(
        reset_db=True,
        generate_synthetic_history=not args.no_synthetic,
    )
    print(json.dumps(summary["synthetic_baseline"], indent=2))
    if args.test_invalid:
        inv = ldr.ingest_invalid_metrics_test()
        print(json.dumps(inv.to_dict(), indent=2, ensure_ascii=False))

