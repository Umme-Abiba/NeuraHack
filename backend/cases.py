"""Human-owned operational case workflow & immutable audit log (`backend/cases.py`).

Enforces:
- Mandatory human ownership (`owner_name`, `owner_role`) — never autonomous dispatch.
- Full case lifecycle: `open` / `assigned` -> `acknowledged` -> `in_progress` -> `resolved` / `closed` / `escalated`.
- NRW Analyst false-positive documentation (`is_false_positive`, `false_positive_reason`).
- Append-only `case_audit_log` entries (PII-redacted & guardrail-sanitized) queryable via
  `GET /api/v1/cases/{case_id}/audit`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.database import get_db, log_system_event, utc_now_iso
from backend.ingest.loader import redact_pii
from backend.intelligence import sanitize_safe_language
from backend.intelligence.fusion_policy import FusionPolicyEngine

VALID_CASE_STATUSES = {
    "open",
    "assigned",
    "acknowledged",
    "in_progress",
    "resolved",
    "closed",
    "escalated",
}


class CaseNotFoundError(KeyError):
    """Raised when a requested `case_id` does not exist."""


class CaseValidationError(ValueError):
    """Raised on invalid status transitions, unknown DMA/crew/WO IDs, or missing human owner."""


class CaseService:
    """Manages human-owned leak/NRW investigation cases and their immutable audit history."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        fusion_engine: FusionPolicyEngine | None = None,
    ) -> None:
        self.db_path = db_path
        self.fusion_engine = fusion_engine or FusionPolicyEngine()

    def list_cases(
        self,
        *,
        dma_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if dma_id:
            clauses.append("c.dma_id = ?")
            params.append(dma_id)
        if status:
            clauses.append("c.status = ?")
            params.append(status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT c.*,
                   d.name AS dma_name,
                   cr.crew_name AS assigned_crew_name,
                   cr.crew_type AS assigned_crew_type,
                   (SELECT COUNT(*) FROM case_audit_log a
                    WHERE a.case_id = c.case_id
                       OR (c.linked_wo_id IS NOT NULL AND a.wo_id = c.linked_wo_id)
                   ) AS audit_entries_count
            FROM cases c
            JOIN dma_master d ON d.dma_id = c.dma_id
            LEFT JOIN crews cr ON cr.crew_id = c.assigned_crew_id
            {where_sql}
            ORDER BY c.updated_at DESC, c.case_id DESC
        """
        with get_db(self.db_path) as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [self._serialize_case_row(dict(r)) for r in rows]

    def get_case(self, case_id: str) -> dict[str, Any]:
        with get_db(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT c.*,
                       d.name AS dma_name,
                       cr.crew_name AS assigned_crew_name,
                       cr.crew_type AS assigned_crew_type
                FROM cases c
                JOIN dma_master d ON d.dma_id = c.dma_id
                LEFT JOIN crews cr ON cr.crew_id = c.assigned_crew_id
                WHERE c.case_id = ?
                """,
                (case_id,),
            ).fetchone()
            if row is None:
                raise CaseNotFoundError(f"Case {case_id!r} not found")
        return self._serialize_case_row(dict(row))

    def create_case(
        self,
        *,
        dma_id: str,
        owner_name: str,
        owner_role: str = "coordinator",
        assigned_crew_id: str | None = None,
        linked_wo_id: str | None = None,
        status: str | None = None,
        pattern_type: str | None = None,
        recommended_next_step: str | None = None,
        confidence_level: str | None = None,
        confidence_score: float | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        clean_owner = (owner_name or "").strip()
        if not clean_owner:
            raise CaseValidationError("Human owner_name is required (autonomous dispatch is prohibited).")
        clean_role = (owner_role or "coordinator").strip()

        target_status = (status or ("assigned" if assigned_crew_id else "open")).strip().lower()
        if target_status not in VALID_CASE_STATUSES:
            raise CaseValidationError(
                f"Invalid case status {target_status!r}; allowed: {sorted(VALID_CASE_STATUSES)}"
            )

        # Auto-enrich missing recommendation/confidence fields from live Fusion outcome if needed
        if any(v is None for v in (pattern_type, recommended_next_step, confidence_level, confidence_score)):
            outcomes = {
                o.dma_id: o
                for o in self.fusion_engine.evaluate_all(
                    str(self.db_path) if self.db_path else None
                )
            }
            if dma_id in outcomes:
                fused = outcomes[dma_id]
                pattern_type = pattern_type or fused.pattern_code
                recommended_next_step = recommended_next_step or fused.recommended_next_step
                confidence_level = confidence_level or fused.confidence_level
                confidence_score = (
                    confidence_score if confidence_score is not None else fused.confidence_score
                )

        pattern_final = sanitize_safe_language(pattern_type or "suspected_nrw_pattern")
        next_step_final = sanitize_safe_language(
            recommended_next_step or "Verify field pressure and acoustic signals before repair."
        )
        conf_lvl_final = (confidence_level or "medium").lower()
        if conf_lvl_final not in ("low", "medium", "high"):
            conf_lvl_final = "medium"
        conf_sc_final = float(confidence_score if confidence_score is not None else 0.5)
        clean_notes = (
            sanitize_safe_language(str(redact_pii(notes))) if notes is not None else None
        )

        now_iso = utc_now_iso()
        with get_db(self.db_path) as conn:
            dma_exists = conn.execute(
                "SELECT 1 FROM dma_master WHERE dma_id = ?", (dma_id,)
            ).fetchone()
            if dma_exists is None:
                raise CaseValidationError(f"Unknown dma_id {dma_id!r}")

            if assigned_crew_id:
                crew_row = conn.execute(
                    "SELECT crew_id, assignee_role FROM crews WHERE crew_id = ?",
                    (assigned_crew_id,),
                ).fetchone()
                if crew_row is None:
                    raise CaseValidationError(f"Unknown assigned_crew_id {assigned_crew_id!r}")
            else:
                crew_row = None

            # Auto-link primary open work order on this DMA if caller omitted linked_wo_id
            resolved_wo_id = linked_wo_id
            if resolved_wo_id:
                wo_check = conn.execute(
                    "SELECT wo_id FROM work_orders WHERE wo_id = ?", (resolved_wo_id,)
                ).fetchone()
                if wo_check is None:
                    raise CaseValidationError(f"Unknown linked_wo_id {resolved_wo_id!r}")
            else:
                open_wo = conn.execute(
                    """
                    SELECT wo_id FROM work_orders
                    WHERE dma_id = ? AND status != 'closed'
                    ORDER BY sla_hours_remaining ASC, opened_at ASC LIMIT 1
                    """,
                    (dma_id,),
                ).fetchone()
                if open_wo is not None:
                    resolved_wo_id = str(open_wo["wo_id"])

            seq_row = conn.execute("SELECT COUNT(*) AS cnt FROM cases").fetchone()
            next_num = int(seq_row["cnt"]) + 1
            case_id = f"CASE-2025-{next_num:03d}"
            while conn.execute("SELECT 1 FROM cases WHERE case_id = ?", (case_id,)).fetchone():
                next_num += 1
                case_id = f"CASE-2025-{next_num:03d}"

            conn.execute(
                """
                INSERT INTO cases (
                    case_id, dma_id, linked_wo_id, pattern_type, status,
                    owner_name, owner_role, assigned_crew_id, recommended_next_step,
                    confidence_level, confidence_score, is_false_positive,
                    false_positive_reason, notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?)
                """,
                (
                    case_id,
                    dma_id,
                    resolved_wo_id,
                    pattern_final,
                    target_status,
                    clean_owner,
                    clean_role,
                    assigned_crew_id,
                    next_step_final,
                    conf_lvl_final,
                    round(conf_sc_final, 3),
                    clean_notes,
                    now_iso,
                    now_iso,
                ),
            )

            # Sync open work order to 'assigned' when a crew is assigned to this case
            if resolved_wo_id and assigned_crew_id:
                conn.execute(
                    """
                    UPDATE work_orders
                    SET status = CASE WHEN status = 'open' THEN 'assigned' ELSE status END,
                        assignee_role = COALESCE(assignee_role, ?),
                        updated_at = ?
                    WHERE wo_id = ?
                    """,
                    (crew_row["assignee_role"] if crew_row else None, now_iso, resolved_wo_id),
                )

            conn.execute(
                """
                INSERT INTO case_audit_log (
                    case_id, wo_id, ts, actor, actor_role, from_status, to_status, action_type, details_json
                )
                VALUES (?, ?, ?, ?, ?, NULL, ?, 'case_created', ?)
                """,
                (
                    case_id,
                    resolved_wo_id,
                    now_iso,
                    clean_owner,
                    clean_role,
                    target_status,
                    json.dumps(
                        {
                            "dma_id": dma_id,
                            "assigned_crew_id": assigned_crew_id,
                            "linked_wo_id": resolved_wo_id,
                            "pattern_type": pattern_final,
                            "recommended_next_step": next_step_final,
                            "notes": clean_notes,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )

            log_system_event(
                conn,
                "INFO",
                "cases.service",
                "case_created",
                f"Created case {case_id} for {dma_id} (status={target_status}, owner={clean_owner})",
                {"case_id": case_id, "dma_id": dma_id, "assigned_crew_id": assigned_crew_id},
            )

        return self.get_case(case_id)

    def update_case(
        self,
        case_id: str,
        *,
        status: str | None = None,
        actor: str | None = None,
        actor_role: str | None = None,
        owner_name: str | None = None,
        owner_role: str | None = None,
        assigned_crew_id: str | None = None,
        is_false_positive: bool | None = None,
        false_positive_reason: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        now_iso = utc_now_iso()

        with get_db(self.db_path) as conn:
            existing = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if existing is None:
                raise CaseNotFoundError(f"Case {case_id!r} not found")

            prev_status = str(existing["status"])
            new_status = status.strip().lower() if status else prev_status
            if new_status not in VALID_CASE_STATUSES:
                raise CaseValidationError(
                    f"Invalid case status {new_status!r}; allowed: {sorted(VALID_CASE_STATUSES)}"
                )

            if assigned_crew_id is not None:
                crew_chk = conn.execute(
                    "SELECT 1 FROM crews WHERE crew_id = ?", (assigned_crew_id,)
                ).fetchone()
                if crew_chk is None:
                    raise CaseValidationError(f"Unknown assigned_crew_id {assigned_crew_id!r}")

            new_owner = owner_name.strip() if owner_name else str(existing["owner_name"])
            new_owner_role = owner_role.strip() if owner_role else str(existing["owner_role"])
            new_crew = (
                assigned_crew_id if assigned_crew_id is not None else existing["assigned_crew_id"]
            )
            new_fp = (
                (1 if is_false_positive else 0)
                if is_false_positive is not None
                else int(existing["is_false_positive"])
            )
            clean_fp_reason = (
                sanitize_safe_language(str(redact_pii(false_positive_reason)))
                if false_positive_reason is not None
                else existing["false_positive_reason"]
            )
            clean_notes = (
                sanitize_safe_language(str(redact_pii(notes)))
                if notes is not None
                else existing["notes"]
            )

            conn.execute(
                """
                UPDATE cases
                SET status = ?,
                    owner_name = ?,
                    owner_role = ?,
                    assigned_crew_id = ?,
                    is_false_positive = ?,
                    false_positive_reason = ?,
                    notes = ?,
                    updated_at = ?
                WHERE case_id = ?
                """,
                (
                    new_status,
                    new_owner,
                    new_owner_role,
                    new_crew,
                    new_fp,
                    clean_fp_reason,
                    clean_notes,
                    now_iso,
                    case_id,
                ),
            )

            # Sync linked work order status on escalation / closure / in_progress
            linked_wo = existing["linked_wo_id"]
            if linked_wo and new_status in ("in_progress", "escalated", "closed", "resolved"):
                mapped_wo_status = "closed" if new_status in ("closed", "resolved") else new_status
                conn.execute(
                    """
                    UPDATE work_orders
                    SET status = ?,
                        closed_at = CASE WHEN ? = 'closed' THEN COALESCE(closed_at, ?) ELSE closed_at END,
                        notes = COALESCE(?, notes),
                        updated_at = ?
                    WHERE wo_id = ?
                    """,
                    (mapped_wo_status, mapped_wo_status, now_iso, clean_notes, now_iso, linked_wo),
                )

            act_name = (actor or new_owner).strip()
            act_role = (actor_role or new_owner_role).strip()
            if is_false_positive:
                action_type = "false_positive_documented"
            elif new_status != prev_status:
                action_type = "status_transition"
            else:
                action_type = "case_updated"

            conn.execute(
                """
                INSERT INTO case_audit_log (
                    case_id, wo_id, ts, actor, actor_role, from_status, to_status, action_type, details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    linked_wo,
                    now_iso,
                    act_name,
                    act_role,
                    prev_status,
                    new_status,
                    action_type,
                    json.dumps(
                        {
                            "owner_name": new_owner,
                            "assigned_crew_id": new_crew,
                            "is_false_positive": bool(new_fp),
                            "false_positive_reason": clean_fp_reason,
                            "notes": clean_notes,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )

            log_system_event(
                conn,
                "INFO",
                "cases.service",
                "case_updated",
                f"Case {case_id} transitioned {prev_status} -> {new_status} by {act_name}",
                {
                    "case_id": case_id,
                    "from_status": prev_status,
                    "to_status": new_status,
                    "is_false_positive": bool(new_fp),
                },
            )

        return self.get_case(case_id)

    def get_case_audit(self, case_id: str) -> dict[str, Any]:
        case_obj = self.get_case(case_id)
        linked_wo = case_obj.get("linked_wo_id")

        with get_db(self.db_path) as conn:
            if linked_wo:
                rows = conn.execute(
                    """
                    SELECT audit_id, case_id, wo_id, ts, actor, actor_role,
                           from_status, to_status, action_type, details_json
                    FROM case_audit_log
                    WHERE case_id = ? OR wo_id = ?
                    ORDER BY audit_id ASC
                    """,
                    (case_id, linked_wo),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT audit_id, case_id, wo_id, ts, actor, actor_role,
                           from_status, to_status, action_type, details_json
                    FROM case_audit_log
                    WHERE case_id = ?
                    ORDER BY audit_id ASC
                    """,
                    (case_id,),
                ).fetchall()

        audit_trail = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json") or "{}")
            audit_trail.append(d)

        return {
            "case": case_obj,
            "audit_count": len(audit_trail),
            "audit_trail": audit_trail,
        }

    @staticmethod
    def _serialize_case_row(row: dict[str, Any]) -> dict[str, Any]:
        row["is_false_positive"] = bool(row.get("is_false_positive", 0))
        return row
