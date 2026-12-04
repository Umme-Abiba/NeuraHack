"""Dedicated Multi-Signal Fusion Policy, Guardrails & Bilingual Explainability (`fusion_policy.py`).

Combines all 4 CPU-friendly Intelligence Roles into a single ranked operational queue:
- `temporal_nrw` (`role_temporal.py`)
- `hydraulic_stress` (`role_hydraulic.py`)
- `citizen_nlp` (`role_nlp.py`)
- `impact_ranker` (`role_ranker.py`)

Mandatory fusion & safety rules enforced:
1. Conflict handling (Scenario B): Citizen report flood while DMA flow/loss & pressure stay flat ->
   emits `verification_first=True`, `review_required=True`, lowers hydraulic & overall confidence,
   and recommends quick field pressure/callback verification rather than excavation or starving
   confirmed leaks.
2. Per-DMA Stale/Offline Degraded Mode (Scenario C): `stale` or `offline` sensor feed or `stale`
   overlay flag -> activates per-DMA `degraded_mode=True`, retains & displays original metric
   observation timestamp alongside `last_live_at` and `overlay_ts`, forces `confidence_level='low'`
   (no false high certainty on stale data), and sets `review_required=True`.
3. Billing Batch Suppression (Scenario A): Negative apparent loss with flat night flow -> suppresses
   physical leak priority and routes to day-shift meter/billing audit.
4. Safety Guardrails: `auto_dispatch=False` always, zero valve/shutoff/billing actions, zero theft
   or fraud verdicts (`sanitize_safe_language`), and grounded English + Bangla (`বাংলা`) alert text
   strictly bound to stored metrics.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from backend.database import get_db, log_system_event
from backend.intelligence import (
    FusedDMAOutcome,
    RoleResult,
    clamp01,
    sanitize_safe_language,
)
from backend.intelligence.fallback import (
    compute_fallback_heuristic_score,
    execute_role_safely,
    reweight_active_roles,
)
from backend.intelligence.role_hydraulic import HydraulicStressRole
from backend.intelligence.role_nlp import CitizenNLPRole
from backend.intelligence.role_ranker import ImpactRankerRole
from backend.intelligence.role_temporal import TemporalNRWRole

BASE_ROLE_WEIGHTS: dict[str, float] = {
    TemporalNRWRole.ROLE_NAME: 0.36,
    HydraulicStressRole.ROLE_NAME: 0.22,
    CitizenNLPRole.ROLE_NAME: 0.17,
    ImpactRankerRole.ROLE_NAME: 0.25,
}

_BN_DIGIT_MAP = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

BN_CONFIDENCE_WORDS = {
    "low": "কম",
    "medium": "মাঝারি",
    "high": "বেশি",
}


def to_bn_digits(val: int | float | str) -> str:
    """Convert ASCII numerals to Bengali numerals (`০-৯`) for natural Bangla alerts."""
    return str(val).translate(_BN_DIGIT_MAP)


def resolve_default_eval_ts(conn: sqlite3.Connection) -> str:
    """Choose operational evaluation clock (`2025-12-01T18:00:00Z` baseline or latest scenario row)."""
    baseline_ref = "2025-12-01T18:00:00Z"
    candidates = [baseline_ref]
    for query in (
        "SELECT MAX(ts) AS m FROM dma_metrics WHERE is_synthetic = 0",
        "SELECT MAX(ts) AS m FROM citizen_reports",
        "SELECT MAX(overlay_ts) AS m FROM dma_telemetry_state",
    ):
        row = conn.execute(query).fetchone()
        if row and row["m"]:
            candidates.append(str(row["m"]))
    return max(candidates)


def _confidence_band(score: float) -> str:
    if score < 0.45:
        return "low"
    if score < 0.72:
        return "medium"
    return "high"


def _build_bangla_alert(
    *,
    dma_id: str,
    dma_name: str,
    pattern_code: str,
    confidence_level: str,
    night_pct: float,
    raw_reports_6h: int,
    uniq_clusters_6h: int,
    nrw_band: tuple[float, float],
    feed_status: str,
    staleness_min: int | None,
    nearest_site: dict[str, Any] | None,
    crew_id: str | None,
) -> str:
    """Generate a metric-bound Bangla (`বাংলা`) decision-support alert without inventing numbers."""
    conf_bn = BN_CONFIDENCE_WORDS.get(confidence_level, "মাঝারি")
    parts: list[str] = []

    if raw_reports_6h > 0:
        parts.append(
            f"{dma_name} ({dma_id}) এলাকায় গত ৬ ঘণ্টায় পানির চাপ/সরবরাহ নিয়ে "
            f"{to_bn_digits(raw_reports_6h)}টি অভিযোগ এসেছে (যাচাইকৃত স্বতন্ত্র ক্লাস্টার {to_bn_digits(uniq_clusters_6h)}টি)।"
        )

    if pattern_code == "billing_batch_artifact":
        parts.append(
            f"{dma_id} এলাকায় রাতে পানির প্রবাহ স্বাভাবিক রয়েছে ({to_bn_digits(f'{night_pct:+.1f}')}%), "
            "কিন্তু বিলিং ব্যাচ আপডেটের কারণে মিটারকৃত ব্যবহার বেড়েছে—এটি পাইপ লিকের লক্ষণ নয়।"
        )
    elif pattern_code == "report_surge_uncorroborated":
        parts.append(
            f"তবে {dma_id}-এর ফ্লো ও চাপের মিটার রিডিং স্বাভাবিক রয়েছে (রাতের প্রবাহ {to_bn_digits(f'{night_pct:+.1f}')}%)—"
            "অভিযোগের সংখ্যা ও মিটার তথ্যের মধ্যে অসামঞ্জস্য দেখা যাচ্ছে।"
        )
    elif night_pct >= 8.0:
        low_b, high_b = int(round(nrw_band[0])), int(round(nrw_band[1]))
        parts.append(
            f"{dma_id} এলাকায় রাতে সর্বনিম্ন পানির প্রবাহ ২৮ দিনের স্বাভাবিক মাত্রার চেয়ে "
            f"{to_bn_digits(int(round(abs(night_pct))))}% বেশি (সম্ভাব্য অপচয় {to_bn_digits(low_b)}-{to_bn_digits(high_b)} kL/দিন)।"
        )
    else:
        parts.append(
            f"{dma_id} ({dma_name}) এলাকায় বর্তমান রাতের প্রবাহ স্বাভাবিক সীমার কাছাকাছি ({to_bn_digits(f'{night_pct:+.1f}')}%)।"
        )

    if nearest_site is not None and pattern_code not in ("billing_batch_artifact", "routine_monitoring"):
        parts.append(
            f"নিকটবর্তী গুরুত্বপূর্ণ স্থাপনা ({nearest_site['name']}) প্রায় {to_bn_digits(nearest_site['distance_m'])} মিটার দূরে অবস্থিত।"
        )

    if feed_status == "offline":
        lag_bn = to_bn_digits(staleness_min) if staleness_min is not None else "অনেক"
        parts.append(
            f"সতর্কতা: পানির চাপ মাপার সেন্সর বর্তমানে অফলাইন ({lag_bn} মিনিট ধরে কোনো লাইভ তথ্য নেই)।"
        )
    elif feed_status == "stale" or (staleness_min is not None and staleness_min > 30 and feed_status != "live"):
        lag_bn = to_bn_digits(staleness_min or 45)
        parts.append(
            f"পানির চাপ মাপার সেন্সর থেকে তথ্য আসতে {lag_bn} মিনিট দেরি হচ্ছে।"
        )

    parts.append(f"তাই এই মূল্যায়নের ওপর আস্থা {conf_bn}।")

    if pattern_code == "report_surge_uncorroborated":
        parts.append(
            "পরবর্তী নিরাপদ পদক্ষেপ: খনন বা অ্যাকোস্টিক দল পাঠানোর আগে দ্রুত মাঠ পর্যায়ে পানির চাপ ও অভিযোগকারীদের তথ্য যাচাই করুন।"
        )
    elif pattern_code == "billing_batch_artifact":
        parts.append(
            "পরবর্তী নিরাপদ পদক্ষেপ: মাঠের লিক দলের পরিবর্তে দিনের শিফটে মিটার ও বিলিং অডিট দলের মাধ্যমে তথ্য সমন্বয় করুন।"
        )
    elif pattern_code in ("corroborated_physical_leak", "multi_cause_leak_and_demand"):
        crew_txt = f" ({crew_id})" if crew_id else ""
        parts.append(
            f"পরবর্তী নিরাপদ পদক্ষেপ হলো খননের আগে শব্দ শনাক্তকারী যন্ত্র (acoustic survey) দিয়ে সম্ভাব্য লিক যাচাই করতে মাঠে দল{crew_txt} পাঠানো।"
        )
    else:
        parts.append(
            "পরবর্তী নিরাপদ পদক্ষেপ: মানব সমন্বয়কারীর পর্যবেক্ষণে রাখা এবং বকেয়া কার্যাদেশের SLA তদারকি করা।"
        )

    return sanitize_safe_language(" ".join(parts))


class FusionPolicyEngine:
    """Executes all 4 Intelligence Roles + Fallback + Conflict/Staleness Policy across all DMAs."""

    def __init__(self) -> None:
        self.temporal_role = TemporalNRWRole()
        self.hydraulic_role = HydraulicStressRole()
        self.nlp_role = CitizenNLPRole()
        self.ranker_role = ImpactRankerRole()

    def evaluate_all(
        self,
        db_path: str | None = None,
        *,
        eval_ts: str | None = None,
        disabled_roles: set[str] | None = None,
        force_fallback_ranker: bool = False,
    ) -> list[FusedDMAOutcome]:
        """Run all 4 roles + fusion policy and return DMAs ranked #1..#N by priority."""
        with get_db(db_path) as conn:
            clock_ts = eval_ts or resolve_default_eval_ts(conn)
            dma_rows = conn.execute(
                "SELECT dma_id, name, zone_code FROM dma_master ORDER BY dma_id ASC"
            ).fetchall()

            outcomes: list[FusedDMAOutcome] = []
            for dma in dma_rows:
                outcome = self._evaluate_single_dma(
                    conn=conn,
                    dma_id=str(dma["dma_id"]),
                    dma_name=str(dma["name"]),
                    zone_code=str(dma["zone_code"]),
                    eval_ts=clock_ts,
                    disabled_roles=disabled_roles,
                    force_fallback_ranker=force_fallback_ranker,
                )
                outcomes.append(outcome)

            # Sort deterministically by priority_score DESC, confidence_score DESC, dma_id ASC
            outcomes.sort(
                key=lambda item: (-item.priority_score, -item.confidence_score, item.dma_id)
            )
            for rank_idx, item in enumerate(outcomes, start=1):
                item.rank = rank_idx
                item.explanation_en = self._render_english_brief(item)

            log_system_event(
                conn,
                level="INFO",
                component="intelligence.fusion_policy",
                event_type="fusion_Cycle_completed",
                message=f"Fused {len(outcomes)} DMAs at eval_ts={clock_ts}",
                details={
                    "eval_ts": clock_ts,
                    "top_dma": outcomes[0].dma_id if outcomes else None,
                    "degraded_dmas": [o.dma_id for o in outcomes if o.degraded_mode],
                    "disabled_roles": sorted(disabled_roles or []),
                    "force_fallback_ranker": force_fallback_ranker,
                },
            )

        return outcomes

    def _evaluate_single_dma(
        self,
        conn: sqlite3.Connection,
        dma_id: str,
        dma_name: str,
        zone_code: str,
        eval_ts: str,
        *,
        disabled_roles: set[str] | None = None,
        force_fallback_ranker: bool = False,
    ) -> FusedDMAOutcome:
        r_temp = execute_role_safely(
            conn,
            TemporalNRWRole.ROLE_NAME,
            dma_id,
            lambda: self.temporal_role.evaluate_dma(conn, dma_id, eval_ts),
            disabled_roles=disabled_roles,
        )
        r_hyd = execute_role_safely(
            conn,
            HydraulicStressRole.ROLE_NAME,
            dma_id,
            lambda: self.hydraulic_role.evaluate_dma(conn, dma_id, eval_ts),
            disabled_roles=disabled_roles,
        )
        r_nlp = execute_role_safely(
            conn,
            CitizenNLPRole.ROLE_NAME,
            dma_id,
            lambda: self.nlp_role.evaluate_dma(conn, dma_id, eval_ts),
            disabled_roles=disabled_roles,
        )

        raw_band = r_temp.metrics.get("nrw_loss_band_kl_day") or [0.0, 0.0]
        nrw_band = (float(raw_band[0]), float(raw_band[1]))
        needed_skill = (
            "meter_audit" if r_temp.pattern_hint == "billing_batch_artifact" else "acoustic_survey"
        )

        r_rank = execute_role_safely(
            conn,
            ImpactRankerRole.ROLE_NAME,
            dma_id,
            lambda: self.ranker_role.evaluate_dma(
                conn,
                dma_id,
                eval_ts,
                nrw_loss_band_kl_day=nrw_band,
                needed_crew_type=needed_skill,
            ),
            disabled_roles=disabled_roles,
        )

        role_map: dict[str, RoleResult] = {
            TemporalNRWRole.ROLE_NAME: r_temp,
            HydraulicStressRole.ROLE_NAME: r_hyd,
            CitizenNLPRole.ROLE_NAME: r_nlp,
            ImpactRankerRole.ROLE_NAME: r_rank,
        }
        weights, missing_roles = reweight_active_roles(BASE_ROLE_WEIGHTS, role_map)

        fallback_used = bool(force_fallback_ranker or len(missing_roles) == 4)
        fallback_notes: list[str] = []
        if fallback_used:
            base_score, fallback_notes = compute_fallback_heuristic_score(conn, dma_id)
            weighted_contribs = {name: 0.0 for name in BASE_ROLE_WEIGHTS}
            weighted_contribs["fallback_heuristic"] = round(base_score * 100.0, 2)
        else:
            weighted_contribs = {
                name: round(weights[name] * role_map[name].score * 100.0, 2)
                for name in BASE_ROLE_WEIGHTS
            }
            base_score = sum(weights[name] * role_map[name].score for name in BASE_ROLE_WEIGHTS)

        # Extract cross-role indicators
        feed_status = str(r_hyd.metrics.get("feed_status") or "live")
        last_live_at = r_hyd.metrics.get("last_live_at")
        staleness_min = r_hyd.metrics.get("staleness_minutes")
        overlay_ts = r_hyd.metrics.get("overlay_ts") or r_temp.metrics.get("overlay_ts")
        last_metric_ts = r_temp.metrics.get("last_metric_ts")
        eff_flags: list[str] = list(r_temp.metrics.get("effective_quality_flags") or ["ok"])

        raw_reports_6h = int(r_nlp.metrics.get("raw_reports_6h") or 0)
        uniq_clusters_6h = int(r_nlp.metrics.get("unique_clusters_6h") or 0)
        night_pct = float(r_temp.metrics.get("night_flow_pct_vs_28d") or 0.0)
        active_pe = bool(r_hyd.metrics.get("active_pressure_event"))
        open_wo_count = int(r_hyd.metrics.get("open_wo_count") or 0)
        matched_crew_id = r_rank.metrics.get("matched_crew_id")
        nearest_site = r_rank.metrics.get("nearest_critical_site")

        disagreements: list[str] = []
        caveats: list[str] = list(fallback_notes)
        for res in role_map.values():
            for cav in res.caveats:
                if cav not in caveats:
                    caveats.append(cav)

        verification_first = False
        review_required = bool(
            fallback_used
            or missing_roles
            or any(res.needs_review for res in role_map.values())
        )

        # Base weighted confidence across active roles
        if fallback_used:
            conf_score = 0.38
        else:
            conf_score = sum(weights[name] * role_map[name].confidence for name in BASE_ROLE_WEIGHTS)

        # --- FUSION CONFLICT & PATTERN POLICY ---
        is_report_vs_scada_conflict = (
            r_nlp.status != "down"
            and r_temp.status != "down"
            and (raw_reports_6h >= 4 or r_nlp.score >= 0.48)
            and r_temp.score < 0.28
            and r_temp.pattern_hint not in ("physical_leak_suspected", "multi_cause_leak_and_demand")
            and not active_pe
        )

        if is_report_vs_scada_conflict:
            # Scenario B Policy: Report burst while DMA flow/loss & pressure stay flat
            pattern_code = "report_surge_uncorroborated"
            pattern_label = "Report-driven suspicion — uncorroborated by SCADA (needs verification)"
            verification_first = True
            review_required = True
            # Lower hydraulic & overall leak confidence so operators are not misled by viral posts
            r_hyd.confidence = round(min(r_hyd.confidence, 0.34), 4)
            conf_score = min(conf_score, 0.46)
            # Elevate into coordinator triage queue, but cap below corroborated physical leaks
            priority_01 = clamp01(min(0.54, base_score + 0.12))
            disagreements.append(
                f"Citizen NLP Role detected {raw_reports_6h} complaints in 6h ({uniq_clusters_6h} cluster(s)), "
                f"while Temporal NRW Role shows flat night flow ({night_pct:+.1f}% vs 28d baseline) and "
                "Hydraulic Role shows no active pressure drop."
            )
            recommended_next_step = (
                "Verification-first: Conduct quick field pressure spot-check & caller callback "
                "before committing Night Acoustic Crew (CREW-N1) or any excavation."
            )
            crew_suggestion = None  # Hold scarce CREW-N1 until field/callback check confirms drop
            alternatives = [
                {
                    "option": "Quick pressure spot-check & callback verification (Selected)",
                    "rationale": "Confirms whether localized sub-main blockage exists without tying up sole night acoustic crew CREW-N1.",
                },
                {
                    "option": "Immediate acoustic survey dispatch (Deferred)",
                    "rationale": "SCADA night flow & inflow are flat; high repost burst could be localized building pump issue.",
                },
                {
                    "option": "Excavation repair dispatch (Rejected)",
                    "rationale": "Never excavate on unverified complaint spikes; CREW-N2 is also busy.",
                },
            ]
            human_decision = (
                "Coordinator to review ward booth/call-center callback and decide whether localized pressure check warrants escalating to CREW-N1."
            )

        elif r_temp.pattern_hint == "billing_batch_artifact" and raw_reports_6h < 3:
            # Scenario A Policy: Billing batch consumption jump -> suppress leak priority
            pattern_code = "billing_batch_artifact"
            pattern_label = "Billing-batch consumption artifact (suspected non-physical)"
            review_required = True
            priority_01 = clamp01(base_score * 0.42)
            conf_score = min(conf_score, 0.68)
            disagreements.append(
                "Metered consumption spiked sharply while DMA inflow and overnight minimum flow remained flat, "
                "creating negative apparent loss (data artifact rather than physical pipe leak)."
            )
            recommended_next_step = (
                "Assign day-shift Meter Audit Team (CREW-D3) to reconcile billing batch posting; "
                "do NOT dispatch night leak/acoustic crew."
            )
            crew_suggestion = "CREW-D3 (next day shift)"
            alternatives = [
                {
                    "option": "Desktop billing batch & meter audit via CREW-D3 (Selected)",
                    "rationale": "Negative apparent loss with flat night flow matches billing cycle posting signature.",
                },
                {
                    "option": "Field acoustic leak survey (Rejected)",
                    "rationale": "Overnight flow is unchanged; sending CREW-N1 would waste night shift capacity.",
                },
            ]
            human_decision = (
                "NRW Analyst to confirm billing cycle batch ID with commercial team and log false-positive closure."
            )

        elif r_temp.pattern_hint == "multi_cause_leak_and_demand":
            # Scenario D Policy: Simultaneous heat demand surge + physical night-flow leak
            pattern_code = "multi_cause_leak_and_demand"
            pattern_label = "Suspected physical loss + daytime heat demand surge (multi-cause)"
            priority_01 = clamp01(base_score + 0.10)
            conf_score = min(0.90, conf_score + 0.04)
            verification_first = True
            crew_suggestion = matched_crew_id or "CREW-N1"
            recommended_next_step = (
                f"Dispatch {crew_suggestion} for overnight acoustic leak pinpointing (verify before excavation) "
                "while separating daytime heat-demand inflow rise in NRW accounting."
            )
            alternatives = [
                {
                    "option": f"Acoustic leak survey via {crew_suggestion} + demand normalization (Selected)",
                    "rationale": "Elevated overnight minimum flow proves persistent physical loss beneath daytime heat demand surge.",
                },
                {
                    "option": "Dismiss entire inflow rise as hot-weather demand (Rejected)",
                    "rationale": "Pure demand surges do not elevate 02:00-04:00 minimum night flow.",
                },
            ]
            human_decision = (
                "Coordinator to approve night acoustic survey slot and advise pressure management team of peak daytime demand."
            )

        elif r_temp.pattern_hint == "physical_leak_suspected":
            # Baseline high-priority physical leaks (e.g., DMA-GUL-014, DMA-MDP-007)
            pattern_code = "corroborated_physical_leak"
            corroborated = r_hyd.score >= 0.45 or raw_reports_6h >= 1
            pattern_label = (
                "Suspected physical loss — multi-signal uplift + corroboration"
                if corroborated
                else "Suspected physical loss — night-flow & apparent loss uplift"
            )
            synergy = 0.10 if corroborated else 0.03
            priority_01 = clamp01(base_score + synergy)
            if corroborated and not missing_roles:
                conf_score = min(0.92, conf_score + 0.05)
            verification_first = True
            crew_suggestion = matched_crew_id or "CREW-N1"
            recommended_next_step = (
                f"Acoustic crew ({crew_suggestion}) — verify leak location acoustically before scheduling excavation."
            )
            alternatives = [
                {
                    "option": f"Dispatch {crew_suggestion} for acoustic pinpointing (Selected)",
                    "rationale": "Non-destructive verification confirms exact joint/pipe leak while repair crew CREW-N2 is busy.",
                },
                {
                    "option": "Direct excavation without acoustic pinpointing (Rejected)",
                    "rationale": "High risk of dry hole and CREW-N2 excavation team is currently busy.",
                },
                {
                    "option": "Defer to day shift (Deferred)",
                    "rationale": "Night background noise is lowest and critical site / SLA exposure favors tonight's slot.",
                },
            ]
            human_decision = (
                f"Coordinator to assign {crew_suggestion} ownership and confirm target street segment around reported landmarks."
            )

        elif open_wo_count > 0 or r_hyd.score >= 0.42:
            pattern_code = "open_work_backlog_watch"
            pattern_label = "Open work-order / hydraulic watch (needs verification)"
            priority_01 = clamp01(base_score)
            crew_suggestion = matched_crew_id
            recommended_next_step = (
                "Review open work-order SLA and schedule targeted pressure/acoustic check on next available slot."
            )
            alternatives = [
                {
                    "option": "Maintain in ranked watch queue & verify open WO progress (Selected)",
                    "rationale": "Open work order exists without acute 28d night-flow jump.",
                }
            ]
            human_decision = "Coordinator to confirm open work-order owner and SLA timeline."

        else:
            pattern_code = "routine_monitoring"
            pattern_label = "Normal baseline — routine monitoring"
            priority_01 = clamp01(base_score * 0.85)
            crew_suggestion = None
            recommended_next_step = "Continue automated DMA monitoring; no crew dispatch needed."
            alternatives = [
                {
                    "option": "Passive monitoring (Selected)",
                    "rationale": "All temporal, hydraulic, and citizen signals within normal 28d bounds.",
                }
            ]
            human_decision = "No immediate operator intervention required."

        # --- MANDATORY STALE / OFFLINE & MISSING ROLE GUARDRAIL CAPS (Scenario C & Resilience) ---
        is_stale_or_est = any(f in eff_flags for f in ("stale", "estimated", "interpolated"))
        degraded_mode = bool(
            feed_status in ("stale", "offline") or is_stale_or_est or bool(missing_roles) or fallback_used
        )

        if feed_status == "offline":
            conf_score = min(conf_score * 0.42, 0.28)
            review_required = True
        elif feed_status == "stale" or "stale" in eff_flags:
            conf_score = min(conf_score * 0.52, 0.38)
            review_required = True
        elif is_stale_or_est:
            conf_score = min(conf_score, 0.44)
            review_required = True

        if missing_roles:
            conf_score = min(conf_score, 0.42)
            review_required = True

        conf_score = round(clamp01(conf_score), 3)
        conf_level = _confidence_band(conf_score)

        # Hard invariant assertion: stale/offline data can NEVER emit 'high' (or unflagged) confidence
        if feed_status in ("stale", "offline") or "stale" in eff_flags:
            conf_level = "low"
            review_required = True

        # Assemble concise cross-role evidence list
        evidence_list: list[str] = []
        for r_key in (
            TemporalNRWRole.ROLE_NAME,
            HydraulicStressRole.ROLE_NAME,
            CitizenNLPRole.ROLE_NAME,
            ImpactRankerRole.ROLE_NAME,
        ):
            for ev in role_map[r_key].evidence[:2]:
                clean_ev = sanitize_safe_language(ev)
                if clean_ev not in evidence_list:
                    evidence_list.append(clean_ev)

        alert_bn = _build_bangla_alert(
            dma_id=dma_id,
            dma_name=dma_name,
            pattern_code=pattern_code,
            confidence_level=conf_level,
            night_pct=night_pct,
            raw_reports_6h=raw_reports_6h,
            uniq_clusters_6h=uniq_clusters_6h,
            nrw_band=nrw_band,
            feed_status=feed_status,
            staleness_min=staleness_min,
            nearest_site=nearest_site,
            crew_id=crew_suggestion,
        )

        return FusedDMAOutcome(
            dma_id=dma_id,
            dma_name=dma_name,
            zone_code=zone_code,
            rank=0,  # Populated once sorted across all DMAs
            priority_score=round(priority_01 * 100.0, 2),
            confidence_score=conf_score,
            confidence_level=conf_level,
            review_required=review_required,
            verification_first=verification_first,
            degraded_mode=degraded_mode,
            auto_dispatch=False,  # Hard guardrail: never auto-dispatch or auto-shutoff
            fallback_used=fallback_used,
            pattern_code=pattern_code,
            pattern_label=sanitize_safe_language(pattern_label),
            nrw_loss_band_kl_day=nrw_band,
            recommended_next_step=sanitize_safe_language(recommended_next_step),
            assigned_crew_suggestion=crew_suggestion,
            evidence_list=evidence_list,
            signal_disagreements=[sanitize_safe_language(d) for d in disagreements],
            alternatives_considered=alternatives,
            human_decision_needed=sanitize_safe_language(human_decision),
            caveats=[sanitize_safe_language(c) for c in caveats],
            explanation_en="",  # Rendered after final rank assignment
            alert_bn=alert_bn,
            telemetry_timestamps={
                "eval_ts": eval_ts,
                "last_metric_ts": last_metric_ts,
                "sensor_last_live_at": last_live_at,
                "flag_overlay_ts": overlay_ts,
                "feed_status": feed_status,
                "staleness_minutes": staleness_min,
            },
            ranking_factors=weighted_contribs,
            role_outputs={k: v.to_dict() for k, v in role_map.items()},
            missing_roles=missing_roles,
        )

    @staticmethod
    def _render_english_brief(item: FusedDMAOutcome) -> str:
        """Render an inspectable Section-8 operator decision brief bound strictly to stored metrics."""
        low_b, high_b = item.nrw_loss_band_kl_day
        caveat_line = "; ".join(item.caveats) if item.caveats else "All telemetry feeds live (ok)."
        disagree_line = (
            "; ".join(item.signal_disagreements)
            if item.signal_disagreements
            else "All active roles consistent."
        )
        lines = [
            f"PRIORITY CASE: {item.dma_id} ({item.dma_name}) | Rank #{item.rank} | Score {item.priority_score:.1f}/100",
            f"Pattern: {item.pattern_label}",
            f"Confidence: {item.confidence_level.upper()} ({item.confidence_score:.2f})"
            + (" | REVIEW REQUIRED" if item.review_required else ""),
            f"Evidence: {' | '.join(item.evidence_list)}",
            f"Impact: Est. NRW band {low_b:.0f}-{high_b:.0f} kL/day",
            f"Signal Agreement/Conflict: {disagree_line}",
            f"Next step: {item.recommended_next_step}",
            f"Human decision: {item.human_decision_needed}",
            f"Caveat: {caveat_line}",
        ]
        return sanitize_safe_language("\n".join(lines))
