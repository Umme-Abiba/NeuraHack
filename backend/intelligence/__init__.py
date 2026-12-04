"""Shared contracts, safety guardrails, and timestamp helpers for the 4 Intelligence Roles & Fusion."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

# Prohibited punitive/theft/shutoff phrases (Problem Statement Sections 3 & 15)
PROHIBITED_CLAIM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bconfirmed\s+theft\b", re.IGNORECASE), "unusual consumption pattern requiring review"),
    (re.compile(r"\bwater\s+theft\b", re.IGNORECASE), "suspected non-revenue loss"),
    (re.compile(r"\bstolen\s+water\b", re.IGNORECASE), "unbilled loss pattern"),
    (re.compile(r"\bpilferage\b", re.IGNORECASE), "suspected loss"),
    (re.compile(r"\billegal\s+use\s+proven\b", re.IGNORECASE), "connection audit required"),
    (re.compile(r"\bfraud\s+confirmed\b", re.IGNORECASE), "metering anomaly requiring review"),
    (re.compile(r"\bauto(?:matic)?[- ]shutoff\b", re.IGNORECASE), "manual coordinator review"),
    (re.compile(r"\bshut\s+off\s+valve\b", re.IGNORECASE), "field verification check"),
]


def sanitize_safe_language(text: str) -> str:
    """Enforce responsible-design wording: no theft verdicts, no shutoff/punitive claims."""
    cleaned = text
    for pattern, replacement in PROHIBITED_CLAIM_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def parse_iso_utc(ts_str: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC `datetime`."""
    normalized = ts_str[:-1] + "+00:00" if ts_str.endswith("Z") else ts_str
    return datetime.fromisoformat(normalized).astimezone(timezone.utc)


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


@dataclass
class RoleResult:
    """Standardized output contract emitted by each of the 4 Intelligence Roles."""

    role_name: str
    dma_id: str
    status: str  # 'ok' | 'degraded' | 'down'
    score: float  # 0.0 to 1.0 contribution to prioritization
    confidence: float  # 0.0 to 1.0 internal role certainty
    pattern_hint: str
    evidence: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    needs_review: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FusedDMAOutcome:
    """Final fused prioritization, explainability, and guardrail-checked decision per DMA."""

    dma_id: str
    dma_name: str
    zone_code: str
    rank: int
    priority_score: float  # 0.0 to 100.0 scale for crisp operator readability
    confidence_score: float  # 0.0 to 1.0
    confidence_level: str  # 'low' | 'medium' | 'high'
    review_required: bool
    verification_first: bool
    degraded_mode: bool
    auto_dispatch: bool  # Always False (architectural guardrail)
    fallback_used: bool
    pattern_code: str
    pattern_label: str
    nrw_loss_band_kl_day: tuple[float, float]
    recommended_next_step: str
    assigned_crew_suggestion: str | None
    evidence_list: list[str]
    signal_disagreements: list[str]
    alternatives_considered: list[dict[str, str]]
    human_decision_needed: str
    caveats: list[str]
    explanation_en: str
    alert_bn: str
    telemetry_timestamps: dict[str, str | int | None]
    ranking_factors: dict[str, float]
    role_outputs: dict[str, dict[str, Any]]
    missing_roles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
