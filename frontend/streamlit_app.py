"""NeuraHack 2026 — Water Loss & Leak Prioritization Command Center (Clean Light UI).

Architectural invariants:
- Strictly communicates with the FastAPI backend via `API_BASE_URL` (default `http://localhost:8000`).
- Zero direct `sqlite3` imports or database file access in the UI.
- Exposes all scenarios (Baseline, A, B, C, B+C, D, E, and Invalid Ingest) in a calm, clutter-free light theme.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from ui_theme import (  # noqa: E402
    build_light_28d_chart,
    build_light_folium_map,
    build_light_role_bar_chart,
    inject_light_theme_css,
    render_clean_header_html,
    render_kpi_card_html,
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

ROLE_PROFILES: dict[str, str] = {
    "Control Room Coordinator": "coordinator",
    "Crew / Leak Detection Lead": "crew_lead",
    "NRW Analyst": "nrw_analyst",
}

SCENARIO_CATALOG: dict[str, dict[str, str]] = {
    "baseline": {
        "label": "Baseline — Clean 28d + Starter Pack",
        "desc": "Default 8-DMA network state with 28-day synthetic history.",
    },
    "A": {
        "label": "Scenario A — Billing Cycle Spike",
        "desc": "DMA-JTR-002 consumption jumps with flat night flow (negative apparent loss artifact).",
    },
    "B": {
        "label": "Scenario B — Citizen Report Flood (Demo)",
        "desc": "10 burst complaints on DMA-DHN-003 while SCADA stays flat -> verification-first.",
    },
    "C": {
        "label": "Scenario C — Stale / Offline Feeds (Demo)",
        "desc": "DMA-GUL-014 stale & DMA-MDP-007 offline -> per-DMA degraded mode & low confidence.",
    },
    "B+C": {
        "label": "Scenario B + C — Combined Tie-Breaker",
        "desc": "Replays both Report Flood (B) and Stale/Offline Pressure Feeds (C) on same baseline.",
    },
    "D": {
        "label": "Scenario D — Heat Demand + Real Leak",
        "desc": "DMA-MDP-007 experiences daytime heat demand surge layered atop ongoing physical leak.",
    },
    "E": {
        "label": "Scenario E — Work Order Closure & Recovery",
        "desc": "Closes WO-8831 (preserving owner in audit) and normalizes DMA-GUL-014 metrics.",
    },
}

st.set_page_config(
    page_title="NeuraHack 2026 — Water Loss & Leak Command Center",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(inject_light_theme_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# FastAPI HTTP Client
# ---------------------------------------------------------------------------


def api_call(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    expect_text: bool = False,
) -> tuple[Any, str | None]:
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(
            method=method,
            url=url,
            params=params,
            json=json_body,
            timeout=12,
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return None, f"HTTP {resp.status_code} ({path}): {detail}"
        return (resp.text if expect_text else resp.json()), None
    except requests.RequestException as exc:
        return None, f"Cannot connect to FastAPI at {API_BASE_URL}: {exc}"


def trigger_scenario(code: str, *, reset_first: bool = True) -> None:
    if code == "baseline":
        _, err = api_call("POST", "/api/v1/scenarios/reset")
    else:
        _, err = api_call(
            "POST",
            f"/api/v1/scenarios/{code}/replay",
            params={"reset_first": reset_first},
        )
    if err:
        st.error(err)
    else:
        st.rerun()


# ---------------------------------------------------------------------------
# Fetch Live Platform State
# ---------------------------------------------------------------------------

health_data, health_err = api_call("GET", "/api/v1/health")
priorities_data, prio_err = api_call("GET", "/api/v1/priorities")
cases_data, _ = api_call("GET", "/api/v1/cases")

# ---------------------------------------------------------------------------
# Clean White Sidebar — Operator Controls & Full Scenario Switcher (A–E)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### NRW Command Center")
    st.caption("Decision-Support & Leak Prioritization")

    operator_role_label = st.selectbox("Operator Role", list(ROLE_PROFILES.keys()), index=0)
    operator_role_code = ROLE_PROFILES[operator_role_label]
    operator_name = st.text_input("Operator Name", value="Rahim Uddin")

    st.divider()
    st.markdown("#### Demo Scenario Switcher")

    cur_active = (
        str(priorities_data.get("active_scenario", "baseline"))
        if priorities_data
        else "baseline"
    )
    scenario_keys = list(SCENARIO_CATALOG.keys())
    default_sc_idx = scenario_keys.index(cur_active) if cur_active in scenario_keys else 0

    chosen_sc = st.selectbox(
        "Choose Scenario (Baseline & A–E)",
        scenario_keys,
        index=default_sc_idx,
        format_func=lambda k: SCENARIO_CATALOG[k]["label"],
    )
    st.caption(SCENARIO_CATALOG[chosen_sc]["desc"])

    if st.button("Load Selected Scenario", type="primary", width="stretch"):
        trigger_scenario(chosen_sc, reset_first=True)

    col_sb1, col_sb2 = st.columns(2)
    if col_sb1.button("Reset Baseline", width="stretch"):
        trigger_scenario("baseline")
    if col_sb2.button("Refresh Data", width="stretch"):
        st.rerun()

    if st.button("Test Invalid Ingest (6 Bad Rows)", width="stretch"):
        inv_res, inv_err = api_call("POST", "/api/v1/ingest/test-invalid")
        if inv_err:
            st.error(inv_err)
        else:
            st.toast(
                f"Rejected {inv_res['rejected_rows']}/{inv_res['total_rows']} invalid rows (logged)."
            )
            st.rerun()

    st.divider()
    st.caption(
        "**Guardrails Active:** Human case ownership required • No theft claims • "
        "No auto-shutoff • Low confidence on stale data."
    )
    st.caption(f"API: `{API_BASE_URL}`")

# ---------------------------------------------------------------------------
# Connection Check
# ---------------------------------------------------------------------------

if health_err or prio_err or not health_data or not priorities_data:
    st.error(
        f"**FastAPI Backend Offline (`{API_BASE_URL}`)**\n\n"
        f"`{health_err or prio_err}`\n\n"
        "Start the backend in a terminal:\n```bash\n.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000\n```"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Calm Header & 4 Summary KPI Cards
# ---------------------------------------------------------------------------

active_scenario = str(priorities_data.get("active_scenario", "baseline"))
eval_ts = str(priorities_data.get("eval_ts", "2025-12-01T18:00:00Z"))
global_ingest = str(priorities_data.get("global_ingest_status", "ok"))
degraded_cnt = int(priorities_data.get("degraded_dma_count", 0))
res_state = priorities_data.get("resilience_state") or {}
disabled_roles = res_state.get("disabled_roles") or []
is_degraded = bool(
    global_ingest != "ok"
    or degraded_cnt > 0
    or disabled_roles
    or res_state.get("force_fallback_ranker")
    or res_state.get("served_from_snapshot")
)

st.markdown(
    render_clean_header_html(
        active_scenario=active_scenario,
        eval_ts=eval_ts,
        operator_name=operator_name,
        operator_role_label=operator_role_label,
        is_degraded=is_degraded,
    ),
    unsafe_allow_html=True,
)

if is_degraded:
    notes = []
    if global_ingest != "ok":
        notes.append(f"Global Ingest: {global_ingest.upper()}")
    if degraded_cnt > 0:
        notes.append(f"{degraded_cnt} DMA(s) have stale/offline pressure feeds")
    if disabled_roles:
        notes.append(f"Disabled role(s): {', '.join(disabled_roles)}")
    if res_state.get("force_fallback_ranker"):
        notes.append("Fallback Heuristic Ranker active")
    if res_state.get("served_from_snapshot"):
        notes.append("Serving cached read-only snapshot")
    st.markdown(
        f'<div class="white-card-warn"><strong>Degraded Mode Notice:</strong> '
        f'{" • ".join(notes)} — Confidence is capped and human review is required before dispatch.</div>',
        unsafe_allow_html=True,
    )

queue_items: list[dict[str, Any]] = priorities_data.get("queue", [])
dma_ids = [item["dma_id"] for item in queue_items]
if "inspected_dma" not in st.session_state or st.session_state["inspected_dma"] not in dma_ids:
    st.session_state["inspected_dma"] = dma_ids[0] if dma_ids else "DMA-GUL-014"

top_dma = queue_items[0] if queue_items else None
nrw_low = sum(float(q["nrw_loss_band_kl_day"][0]) for q in queue_items if q["priority_score"] >= 35)
nrw_high = sum(float(q["nrw_loss_band_kl_day"][1]) for q in queue_items if q["priority_score"] >= 35)

crew_avail = priorities_data.get("crew_availability") or {}
avail_crews = crew_avail.get("available") or []
busy_crews = crew_avail.get("busy") or []
crew_txt = (
    f"{avail_crews[0]['crew_id']} Free ({avail_crews[0]['max_jobs_per_shift']} slots)"
    if avail_crews
    else "0 Free"
)

cases_list: list[dict[str, Any]] = (cases_data or {}).get("cases") or []
open_cases_cnt = sum(1 for c in cases_list if c.get("status") not in ("resolved", "closed"))

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    render_kpi_card_html(
        "Suspected NRW Exposure",
        f"{nrw_low:.0f}–{nrw_high:.0f} kL/day",
        f"Across {sum(1 for q in queue_items if q['priority_score'] >= 35)} high-risk DMA(s)",
    ),
    unsafe_allow_html=True,
)
k2.markdown(
    render_kpi_card_html(
        "Top Priority Zone",
        top_dma["dma_id"] if top_dma else "-",
        f"Score {top_dma['priority_score']:.1f}/100 • {top_dma['dma_name']}" if top_dma else "-",
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    render_kpi_card_html(
        "Telemetry & Feed Health",
        f"{len(queue_items) - degraded_cnt}/{len(queue_items)} Live",
        f"{sum(1 for q in queue_items if q.get('review_required'))} DMA(s) flagged for review",
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    render_kpi_card_html(
        "Shift Crew & Open Cases",
        crew_txt,
        f"{len(busy_crews)} crew busy • {open_cases_cnt} active case(s)",
    ),
    unsafe_allow_html=True,
)

st.write("")

# ---------------------------------------------------------------------------
# 4 Spacious Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Priority Queue & Map",
        "2. DMA Evidence & Alerts",
        "3. Case Workflow & Audit",
        "4. All Scenarios & System Logs",
    ]
)

# ===========================================================================
# TAB 1: PRIORITY QUEUE & NETWORK MAP
# ===========================================================================
with tab1:
    st.markdown("#### Ranked DMA Investigation Queue (All 4 Intelligence Roles Fused)")
    table_rows = []
    for item in queue_items:
        rf = item.get("ranking_factors") or {}
        ts_meta = item.get("telemetry_timestamps") or {}
        band = item.get("nrw_loss_band_kl_day", [0, 0])
        ac = item.get("active_case")
        feed_str = str(ts_meta.get("feed_status", "live")).upper()
        if item.get("degraded_mode"):
            lag = ts_meta.get("staleness_minutes")
            feed_str = f"{feed_str} ({lag}m lag)" if lag else f"{feed_str} (Degraded)"

        conf_str = f"{item['confidence_level'].upper()} ({item['confidence_score']:.2f})"
        if item.get("review_required"):
            conf_str += " • Review"

        table_rows.append(
            {
                "Rank": int(item["rank"]),
                "DMA ID": item["dma_id"],
                "Zone Name": item["dma_name"],
                "Risk Pattern": item["pattern_label"],
                "Priority": float(item["priority_score"]),
                "Temporal": float(rf.get("temporal_nrw", 0.0)),
                "Hydraulic": float(rf.get("hydraulic_stress", 0.0)),
                "Citizen NLP": float(rf.get("citizen_nlp", 0.0)),
                "Impact": float(rf.get("impact_ranker", 0.0)),
                "NRW (kL/d)": f"{band[0]:.0f}–{band[1]:.0f}",
                "Confidence": conf_str,
                "Telemetry": feed_str,
                "Safe Next Step": item["recommended_next_step"],
                "Case": f"{ac['case_id']} ({ac['status']})" if ac else "None",
            }
        )

    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Priority": st.column_config.ProgressColumn(
                "Priority Score",
                format="%.1f",
                min_value=0.0,
                max_value=100.0,
            ),
            "Temporal": st.column_config.NumberColumn("R1 Temporal", format="%.1f"),
            "Hydraulic": st.column_config.NumberColumn("R2 Hydraulic", format="%.1f"),
            "Citizen NLP": st.column_config.NumberColumn("R3 NLP", format="%.1f"),
            "Impact": st.column_config.NumberColumn("R4 Impact", format="%.1f"),
        },
    )

    # Immediate Metric-Bound Bilingual Alert Spotlight right on Tab 1
    if queue_items:
        st.write("")
        spot_hdr, spot_pick = st.columns([2.6, 1.4])
        with spot_hdr:
            st.markdown("#### Metric-Bound Operator Alert (বাংলা & English)")
        with spot_pick:
            q_idx = dma_ids.index(st.session_state["inspected_dma"]) if st.session_state["inspected_dma"] in dma_ids else 0
            spot_dma_id = st.selectbox(
                "Preview Alert for DMA",
                dma_ids,
                index=q_idx,
                key="tab1_alert_dma_picker",
                label_visibility="collapsed",
            )
            st.session_state["inspected_dma"] = spot_dma_id

        spot_item = next((x for x in queue_items if x["dma_id"] == spot_dma_id), queue_items[0])
        sp_bn, sp_en = st.columns(2)
        with sp_bn:
            st.caption(
                f"Bangla Alert (বাংলা) — {spot_item['dma_id']} • Confidence: {spot_item['confidence_level'].upper()}"
            )
            st.markdown(
                f'<div class="bangla-card">{html.escape(spot_item["alert_bn"])}</div>',
                unsafe_allow_html=True,
            )
        with sp_en:
            st.caption(f"English Decision Brief — {spot_item['dma_id']}")
            st.code(spot_item["explanation_en"], language="text")

    st.write("")
    c_map, c_crew = st.columns([3, 2])
    with c_map:
        st.markdown("#### DMA Network Map, Critical Sites & Citizen Reports")
        map_data, map_err = api_call("GET", "/api/v1/map")
        if map_err or not map_data:
            st.warning(f"Map unavailable: {map_err}")
        else:
            fmap = build_light_folium_map(map_data)
            st_folium(fmap, width=None, height=430, returned_objects=[])
            st.caption(
                "Solid polygons = official `dma_boundaries.geojson` (`DMA-GUL-014`, `DMA-MDP-007`). "
                "Dashed polygons = approximate centroid zones or degraded/stale sensor feeds."
            )

    with c_crew:
        st.markdown("#### Shift Crew Roster (`crews.csv`)")
        crew_rows = []
        for grp_lbl, grp_key in [
            ("Available", "available"),
            ("Busy", "busy"),
            ("Off Shift", "off_shift"),
        ]:
            for c in crew_avail.get(grp_key, []):
                crew_rows.append(
                    {
                        "Crew": c["crew_id"],
                        "Name": c["crew_name"],
                        "Specialty": c["crew_type"],
                        "Status": grp_lbl,
                        "Zone": c.get("base_zone_code") or "-",
                        "Slots": int(c.get("max_jobs_per_shift") or 1),
                    }
                )
        if crew_rows:
            st.dataframe(pd.DataFrame(crew_rows), width="stretch", hide_index=True)

        if map_data and map_data.get("ambiguous_reports"):
            st.warning(
                f"{len(map_data['ambiguous_reports'])} citizen report(s) mention an ambiguous area "
                "(such as standalone 'Mirpur') and are flagged for manual location review."
            )


# ===========================================================================
# TAB 2: DMA EVIDENCE, DISAGREEMENT & BILINGUAL ALERTS
# ===========================================================================
with tab2:
    idx_sel = dma_ids.index(st.session_state["inspected_dma"]) if st.session_state["inspected_dma"] in dma_ids else 0
    selected_dma = st.selectbox("Select DMA to Inspect Evidence & Alerts", dma_ids, index=idx_sel)
    st.session_state["inspected_dma"] = selected_dma

    dma_detail, dma_err = api_call("GET", f"/api/v1/dma/{selected_dma}")
    if dma_err or not dma_detail:
        st.error(f"Could not load DMA detail: {dma_err}")
    else:
        fused = dma_detail["fused_decision"]
        ts_meta = fused["telemetry_timestamps"]

        # Metric-Bound Bilingual Alerts FIRST so operators see them immediately without scrolling
        st.markdown("#### Metric-Bound Operator Alerts (বাংলা & English)")
        al_bn, al_en = st.columns(2)
        with al_bn:
            st.caption(
                f"Bangla Alert (বাংলা) — Confidence: {fused['confidence_level'].upper()} ({fused['confidence_score']:.2f})"
            )
            st.markdown(
                f'<div class="bangla-card">{html.escape(fused["alert_bn"])}</div>',
                unsafe_allow_html=True,
            )
            st.code(fused["alert_bn"], language="text")
        with al_en:
            st.caption("English Decision Brief (Bound to Stored Metrics)")
            st.code(fused["explanation_en"], language="text")

        st.write("")
        # Clean White 28-Day Time-Series Chart
        st.plotly_chart(
            build_light_28d_chart(dma_detail.get("timeseries", []), selected_dma),
            width="stretch",
        )

        # 2-Column Role Comparison & Signal Agreement/Timestamps
        left_diag, right_diag = st.columns([1.8, 2.2])
        with left_diag:
            st.markdown("#### 4-Role Score vs. Confidence")
            st.plotly_chart(build_light_role_bar_chart(fused), width="stretch")

        with right_diag:
            st.markdown("#### Signal Agreement, Caveats & Timestamps")
            if fused.get("signal_disagreements"):
                for dis in fused["signal_disagreements"]:
                    st.warning(f"**Signal Disagreement:** {dis}")
            else:
                st.success("All active intelligence roles agree without contradiction.")

            if fused.get("caveats"):
                for cav in fused["caveats"]:
                    st.info(f"**Caveat:** {cav}")

            st.markdown(
                f"""
                <div class="white-card" style="font-size:0.84rem;line-height:1.7;">
                    <strong>Telemetry Timestamp Provenance</strong><br>
                    • Last Metric Observation: <code>{html.escape(str(ts_meta.get('last_metric_ts') or '-'))}</code><br>
                    • Sensor Last Live At: <code>{html.escape(str(ts_meta.get('sensor_last_live_at') or '-'))}</code>
                      (Status: <strong>{html.escape(str(ts_meta.get('feed_status', 'live')).upper())}</strong>)<br>
                    • Overlay Flags Applied At: <code>{html.escape(str(ts_meta.get('flag_overlay_ts') or 'None'))}</code>
                      | Lag: <strong>{ts_meta.get('staleness_minutes') or 0} min</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("#### Individual Role Evidence")
        role_outputs = fused.get("role_outputs") or {}
        r_cols = st.columns(4)
        for col, (r_key, r_title) in zip(
            r_cols,
            [
                ("temporal_nrw", "1. Temporal & NRW"),
                ("hydraulic_stress", "2. Hydraulic & WO"),
                ("citizen_nlp", "3. Citizen NLP"),
                ("impact_ranker", "4. Impact & Crew"),
            ],
        ):
            ro = role_outputs.get(r_key) or {}
            bullets = "".join(
                f"<li style='margin-bottom:0.3rem;'>{html.escape(str(ev))}</li>"
                for ev in ro.get("evidence", [])
            ) or "<li>Role disabled / unavailable.</li>"
            col.markdown(
                f"""
                <div class="white-card">
                    <div style="font-weight:700;color:#0f172a;margin-bottom:0.2rem;">{r_title}</div>
                    <div style="font-size:0.80rem;color:#64748b;margin-bottom:0.45rem;">
                        Score: <strong>{ro.get('score', 0.0):.2f}</strong> •
                        Conf: <strong>{ro.get('confidence', 0.0):.2f}</strong> •
                        <code>{html.escape(str(ro.get('status', 'ok')))}</code>
                    </div>
                    <ul style="padding-left:1.1rem;margin:0;font-size:0.81rem;color:#334155;line-height:1.5;">
                        {bullets}
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        alt_c, hum_c = st.columns([2.3, 1.7])
        with alt_c:
            st.markdown("#### Alternatives Considered")
            alt_df = pd.DataFrame(fused.get("alternatives_considered") or [])
            if not alt_df.empty:
                st.dataframe(alt_df, width="stretch", hide_index=True)
        with hum_c:
            st.markdown("#### Human Decision Required")
            st.info(
                f"**Coordinator Decision:** {fused['human_decision_needed']}\n\n"
                f"**Safe Next Step:** {fused['recommended_next_step']}"
            )


# ===========================================================================
# TAB 3: HUMAN-OWNED CASE WORKFLOW & AUDIT TRAIL
# ===========================================================================
with tab3:
    c_form, c_list = st.columns([1.4, 2.6])

    with c_form:
        st.markdown("#### Open Human-Owned Case")
        st.caption(
            "Every case requires a human owner. No autonomous crew dispatch, valve shutoff, or billing edits."
        )
        crew_opts = ["(Unassigned)"] + [
            f"{c['crew_id']} — {c['crew_name']} ({c['status']})"
            for grp in ("available", "busy", "off_shift")
            for c in crew_avail.get(grp, [])
        ]

        with st.form("open_case_light_form"):
            d_idx = dma_ids.index(st.session_state["inspected_dma"]) if st.session_state["inspected_dma"] in dma_ids else 0
            c_dma = st.selectbox("DMA Zone", dma_ids, index=d_idx)
            c_owner = st.text_input("Human Owner Name", value=operator_name)
            c_crew = st.selectbox("Assign Crew", crew_opts, index=1 if len(crew_opts) > 1 else 0)
            c_notes = st.text_area(
                "Verification Instructions",
                placeholder="e.g., Assign CREW-N1 for acoustic check before excavation.",
            )
            if st.form_submit_button("Create Case", type="primary", width="stretch"):
                crew_id_val = None if c_crew.startswith("(") else c_crew.split(" — ")[0].strip()
                res_c, err_c = api_call(
                    "POST",
                    "/api/v1/cases",
                    json_body={
                        "dma_id": c_dma,
                        "owner_name": c_owner,
                        "owner_role": operator_role_code,
                        "assigned_crew_id": crew_id_val,
                        "notes": c_notes or None,
                    },
                )
                if err_c:
                    st.error(err_c)
                else:
                    st.success(f"Created `{res_c['case']['case_id']}`.")
                    st.rerun()

    with c_list:
        st.markdown("#### Active Cases & Immutable Audit Trail")
        if not cases_list:
            st.info("No cases created yet. Use the form on the left to open and assign a case.")
        else:
            for cs in cases_list:
                cid = cs["case_id"]
                with st.expander(
                    f"{cid} • {cs['dma_id']} ({cs.get('dma_name', '')}) | "
                    f"Status: {cs['status'].upper()} | Owner: {cs['owner_name']} | "
                    f"Crew: {cs.get('assigned_crew_id') or 'None'}",
                    expanded=True,
                ):
                    st.markdown(
                        f"**Pattern:** `{cs['pattern_type']}` | "
                        f"**Linked WO:** `{cs.get('linked_wo_id') or 'None'}` | "
                        f"**Next Step:** {cs['recommended_next_step']}"
                    )
                    if cs.get("is_false_positive"):
                        st.warning(f"False Positive Logged: {cs.get('false_positive_reason') or 'Yes'}")

                    b1, b2, b3, b4, b5 = st.columns(5)
                    for col, next_st, lbl in [
                        (b1, "acknowledged", "Acknowledge"),
                        (b2, "in_progress", "In Progress"),
                        (b3, "resolved", "Resolve"),
                        (b4, "closed", "Close"),
                        (b5, "escalated", "Escalate"),
                    ]:
                        if col.button(lbl, key=f"st_{cid}_{next_st}", width="stretch"):
                            _, p_err = api_call(
                                "PATCH",
                                f"/api/v1/cases/{cid}",
                                json_body={
                                    "status": next_st,
                                    "actor": operator_name,
                                    "actor_role": operator_role_code,
                                    "notes": f"Status updated to {next_st}.",
                                },
                            )
                            st.error(p_err) if p_err else st.rerun()

                    fp1, fp2, fp3 = st.columns([1.2, 2.8, 1.0])
                    fp_val = fp1.checkbox(
                        "False Positive",
                        value=bool(cs.get("is_false_positive")),
                        key=f"fp_c_{cid}",
                    )
                    fp_rsn = fp2.text_input(
                        "False-Positive Reason",
                        value=cs.get("false_positive_reason") or "",
                        placeholder="False-positive cause (e.g., billing spike / duplicate rumor)",
                        label_visibility="collapsed",
                        key=f"fp_r_{cid}",
                    )
                    if fp3.button("Save Note", key=f"fp_s_{cid}", width="stretch"):
                        _, fp_err = api_call(
                            "PATCH",
                            f"/api/v1/cases/{cid}",
                            json_body={
                                "actor": operator_name,
                                "actor_role": operator_role_code,
                                "is_false_positive": fp_val,
                                "false_positive_reason": fp_rsn or None,
                            },
                        )
                        st.error(fp_err) if fp_err else st.rerun()

                    audit_data, _ = api_call("GET", f"/api/v1/cases/{cid}/audit")
                    if audit_data and audit_data.get("audit_trail"):
                        audit_df = pd.DataFrame(
                            [
                                {
                                    "ID": a["audit_id"],
                                    "Timestamp": a["ts"],
                                    "Actor": f"{a['actor']} ({a['actor_role']})",
                                    "Action": a["action_type"],
                                    "From": a.get("from_status") or "-",
                                    "To": a["to_status"],
                                }
                                for a in audit_data["audit_trail"]
                            ]
                        )
                        st.dataframe(audit_df, width="stretch", hide_index=True)
                        d1, d2 = st.columns(2)
                        d1.download_button(
                            "Download Audit JSON",
                            data=json.dumps(audit_data, indent=2, ensure_ascii=False),
                            file_name=f"{cid}_audit.json",
                            mime="application/json",
                            key=f"dj_{cid}",
                            width="stretch",
                        )
                        d2.download_button(
                            "Download Audit CSV",
                            data=audit_df.to_csv(index=False),
                            file_name=f"{cid}_audit.csv",
                            mime="text/csv",
                            key=f"dc_{cid}",
                            width="stretch",
                        )


# ===========================================================================
# TAB 4: ALL SCENARIOS (A–E), RESILIENCE LAB & SYSTEM LOGS
# ===========================================================================
with tab4:
    st.markdown("#### All Data_Pack Scenarios & Validation Replays")
    reset_opt = st.checkbox("Reset to clean baseline before replaying scenario", value=True)

    r1 = st.columns(4)
    if r1[0].button("Reset to Clean Baseline", width="stretch"):
        trigger_scenario("baseline")
    if r1[1].button("Scenario A: Billing Spike", width="stretch"):
        trigger_scenario("A", reset_first=reset_opt)
    if r1[2].button("Scenario B: Report Flood", type="primary", width="stretch"):
        trigger_scenario("B", reset_first=reset_opt)
    if r1[3].button("Scenario C: Stale Feeds", type="primary", width="stretch"):
        trigger_scenario("C", reset_first=reset_opt)

    r2 = st.columns(4)
    if r2[0].button("Scenario B + C Combined", width="stretch"):
        trigger_scenario("B+C", reset_first=True)
    if r2[1].button("Scenario D: Heat + Leak", width="stretch"):
        trigger_scenario("D", reset_first=reset_opt)
    if r2[2].button("Scenario E: WO Closure", width="stretch"):
        trigger_scenario("E", reset_first=reset_opt)
    if r2[3].button("Run invalid_ingest.csv (6 Rows)", width="stretch"):
        inv_r, inv_e = api_call("POST", "/api/v1/ingest/test-invalid")
        if inv_e:
            st.error(inv_e)
        else:
            st.success(f"Rejected {inv_r['rejected_rows']}/{inv_r['total_rows']} invalid rows.")
            st.rerun()

    st.divider()
    res_col, health_col = st.columns(2)
    with res_col:
        st.markdown("#### Resilience Fault-Injection Controls")
        cur_cfg = health_data.get("resilience_config") or {}
        cur_dis = set(cur_cfg.get("disabled_roles") or [])

        with st.form("light_resilience_form"):
            c1, c2 = st.columns(2)
            d_r1 = c1.checkbox("Disable Role 1 (`temporal_nrw`)", value="temporal_nrw" in cur_dis)
            d_r2 = c1.checkbox("Disable Role 2 (`hydraulic_stress`)", value="hydraulic_stress" in cur_dis)
            d_r3 = c2.checkbox("Disable Role 3 (`citizen_nlp`)", value="citizen_nlp" in cur_dis)
            d_r4 = c2.checkbox("Disable Role 4 (`impact_ranker`)", value="impact_ranker" in cur_dis)
            d_fb = st.checkbox(
                "Force Deterministic Fallback Heuristic Ranker",
                value=bool(cur_cfg.get("force_fallback_ranker", False)),
            )
            d_ro = st.checkbox(
                "Simulate DB Read-Only Cached Snapshot Mode",
                value=bool(cur_cfg.get("simulate_db_readonly", False)),
            )
            if st.form_submit_button("Apply Resilience Settings", width="stretch"):
                dis_list = [
                    k
                    for k, flg in [
                        ("temporal_nrw", d_r1),
                        ("hydraulic_stress", d_r2),
                        ("citizen_nlp", d_r3),
                        ("impact_ranker", d_r4),
                    ]
                    if flg
                ]
                _, e_cfg = api_call(
                    "POST",
                    "/api/v1/resilience/config",
                    json_body={
                        "disabled_roles": dis_list,
                        "force_fallback_ranker": d_fb,
                        "simulate_db_readonly": d_ro,
                    },
                )
                st.error(e_cfg) if e_cfg else st.rerun()

    with health_col:
        st.markdown("#### System Health & Prometheus Metrics")
        st.json(health_data)
        with st.expander("View Raw Prometheus `/metrics`"):
            prom_txt, _ = api_call("GET", "/metrics", expect_text=True)
            st.code(prom_txt or "", language="text")

    st.divider()
    logs_data, _ = api_call("GET", "/api/v1/logs", params={"limit": 25})
    if logs_data:
        l_col1, l_col2 = st.columns(2)
        with l_col1:
            st.markdown("#### Logged Ingest Rejections (`invalid_ingest.csv`)")
            rejs = logs_data.get("ingest_rejections") or []
            if rejs:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Line": r["row_number"],
                                "File": r["source_file"],
                                "Error Code": r["error_code"],
                                "Reason": r["error_message"],
                            }
                            for r in rejs
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No rejected rows yet. Click 'Run invalid_ingest.csv' to test.")

        with l_col2:
            st.markdown("#### Recent Structured System Events")
            evs = logs_data.get("system_events") or []
            if evs:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Timestamp": e["ts"],
                                "Level": e["level"],
                                "Component": e["component"],
                                "Message": e["message"],
                            }
                            for e in evs[:12]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
