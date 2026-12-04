"""NeuraHack 2026 — Water Loss & Leak Prioritization Command Center (Streamlit UI).

Architectural invariant:
- Strictly communicates with the FastAPI backend via `API_BASE_URL` (default `http://localhost:8000`).
- Never imports `sqlite3` or accesses the database directly.
"""

from __future__ import annotations

import json
import os
from typing import Any

import folium
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

ROLE_DISPLAY_TO_CODE = {
    "Control Room Coordinator": "coordinator",
    "Crew / Leak Detection Lead": "crew_lead",
    "NRW Analyst": "nrw_analyst",
}

st.set_page_config(
    page_title="NeuraHack 2026 — Water Loss & Leak Command Center",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
    .banner-ok {
        background: #0f2e1f; border-left: 5px solid #22c55e; color: #dcfce7;
        padding: 0.7rem 1rem; border-radius: 6px; margin-bottom: 0.8rem; font-weight: 500;
    }
    .banner-degraded {
        background: #3b1c0a; border-left: 5px solid #f59e0b; color: #fef3c7;
        padding: 0.7rem 1rem; border-radius: 6px; margin-bottom: 0.8rem; font-weight: 600;
    }
    .bangla-box {
        background: #102438; border: 1px solid #38bdf8; border-radius: 8px;
        padding: 0.9rem 1rem; color: #e0f2fe; font-size: 1.02rem; line-height: 1.65;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# FastAPI HTTP Client Helpers (Strict REST Separation)
# ---------------------------------------------------------------------------


def _api_request(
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
            return None, f"HTTP {resp.status_code} from {path}: {detail}"
        return (resp.text if expect_text else resp.json()), None
    except requests.RequestException as exc:
        return None, f"Backend unreachable at {API_BASE_URL}: {exc}"


def build_network_folium_map(map_payload: dict[str, Any]) -> folium.Map:
    """Render DMA polygons (official + approximate), critical sites, and report clusters."""
    m = folium.Map(location=[23.775, 90.390], zoom_start=12, tiles="OpenStreetMap")

    def _priority_color(score: float | None, degraded: bool) -> str:
        if score is None:
            return "#64748b"
        if score >= 70:
            return "#dc2626" if not degraded else "#d97706"
        if score >= 40:
            return "#ea580c"
        if score >= 20:
            return "#ca8a04"
        return "#16a34a"

    geojson_data = map_payload.get("dma_geojson") or {"type": "FeatureCollection", "features": []}
    for feat in geojson_data.get("features", []):
        props = feat.get("properties") or {}
        score = props.get("priority_score")
        degraded = bool(props.get("degraded_mode"))
        has_official = bool(props.get("has_official_polygon"))
        color = _priority_color(score, degraded)

        popup_html = (
            f"<b>#{props.get('rank')} {props.get('dma_id')} — {props.get('name')}</b><br>"
            f"Score: <b>{score}</b> | Confidence: <b>{str(props.get('confidence_level', '')).upper()}</b><br>"
            f"Pattern: {props.get('pattern_label')}<br>"
            f"Feed Status: <b>{props.get('feed_status', 'live')}</b>"
            f"{' (DEGRADED)' if degraded else ''}<br>"
            f"Boundary: {'Official Data_Pack GeoJSON' if has_official else 'Approximate Centroid Zone'}"
        )

        style = {
            "fillColor": color,
            "color": "#f59e0b" if degraded else color,
            "weight": 3 if has_official else 2,
            "fillOpacity": 0.36 if has_official else 0.22,
            "dashArray": "6, 6" if (degraded or not has_official) else None,
        }
        folium.GeoJson(
            feat,
            style_function=lambda _x, s=style: s,
            tooltip=f"#{props.get('rank')} {props.get('dma_id')} ({score} | {props.get('feed_status')})",
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(m)

    # Critical infrastructure markers
    site_colors = {"hospital": "red", "clinic": "orange", "school": "blue", "other": "gray"}
    for site in map_payload.get("critical_sites", []):
        s_type = str(site.get("site_type", "other"))
        folium.Marker(
            location=[float(site["lat"]), float(site["lon"])],
            tooltip=f"Critical Site: {site['name']} ({s_type})",
            popup=f"<b>{site['name']}</b><br>Type: {s_type}<br>DMA: {site['dma_id']}",
            icon=folium.Icon(color=site_colors.get(s_type, "gray"), icon="plus-sign"),
        ).add_to(m)

    # Citizen report clusters
    for cl in map_payload.get("report_clusters", []):
        raw_n = int(cl.get("raw_report_count", 0))
        uniq_n = int(cl.get("unique_cluster_count", 0))
        folium.CircleMarker(
            location=[float(cl["lat"]), float(cl["lon"])],
            radius=min(18, 6 + raw_n * 1.1),
            color="#7c3aed",
            fill=True,
            fill_color="#8b5cf6",
            fill_opacity=0.65,
            tooltip=f"{cl['dma_id']}: {raw_n} report(s) -> {uniq_n} cluster(s)",
            popup=(
                f"<b>Citizen Reports ({cl['dma_id']})</b><br>"
                f"Raw reports: {raw_n}<br>"
                f"Deduplicated clusters: {uniq_n}<br>"
                f"Duplicates suppressed: {cl.get('duplicates_suppressed', 0)}"
            ),
        ).add_to(m)

    return m


def build_28d_timeseries_chart(ts_records: list[dict[str, Any]], dma_id: str) -> go.Figure:
    """Plot 28-day labelled synthetic baseline (dashed) vs observed/overlay rows (solid)."""
    df = pd.DataFrame(ts_records)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            f"{dma_id} — Daily Inflow, Metered Consumption & Apparent Loss (kL/day)",
            f"{dma_id} — Minimum Night Flow (kL/h)",
        ),
    )
    if df.empty:
        return fig

    df["ts_dt"] = pd.to_datetime(df["ts"])
    synth = df[df["is_synthetic"] == True]  # noqa: E712
    obs = df[df["is_synthetic"] == False]  # noqa: E712

    # Row 1: Volumetric balance
    if not synth.empty:
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["inflow_kl"],
                name="Inflow (28d synthetic baseline)",
                line=dict(color="#60a5fa", dash="dash", width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["metered_consumption_kl"],
                name="Metered Consumption (28d synthetic)",
                line=dict(color="#34d399", dash="dash", width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["apparent_loss_kl"],
                name="Apparent Loss (28d synthetic)",
                line=dict(color="#fbbf24", dash="dot", width=1.6),
            ),
            row=1,
            col=1,
        )

    if not obs.empty:
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["inflow_kl"],
                name="Inflow (observed/overlay)",
                mode="lines+markers",
                line=dict(color="#2563eb", width=3),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["metered_consumption_kl"],
                name="Metered Consumption (observed)",
                mode="lines+markers",
                line=dict(color="#059669", width=3),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["apparent_loss_kl"],
                name="Apparent Loss (observed)",
                mode="lines+markers",
                line=dict(color="#dc2626", width=3),
            ),
            row=1,
            col=1,
        )

    # Row 2: Night flow
    if not synth.empty:
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["night_flow_kl_h"],
                name="Night Flow (28d synthetic)",
                line=dict(color="#a78bfa", dash="dash", width=2),
            ),
            row=2,
            col=1,
        )
    if not obs.empty:
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["night_flow_kl_h"],
                name="Night Flow (observed)",
                mode="lines+markers",
                line=dict(color="#7c3aed", width=3.2),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        height=470,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar & Top Control Bar
# ---------------------------------------------------------------------------

health_data, health_err = _api_request("GET", "/api/v1/health")
priorities_data, prio_err = _api_request("GET", "/api/v1/priorities")
cases_data, _ = _api_request("GET", "/api/v1/cases")

with st.sidebar:
    st.title("💧 NRW Command")
    st.caption("Water Loss & Leak Prioritization Platform")

    operator_role_label = st.selectbox(
        "Operator Role",
        list(ROLE_DISPLAY_TO_CODE.keys()),
        index=0,
    )
    operator_role_code = ROLE_DISPLAY_TO_CODE[operator_role_label]
    operator_name = st.text_input("Operator Name", value="Rahim Uddin")

    st.divider()
    if health_data:
        active_sc = health_data.get("active_scenario", "baseline")
        st.markdown(f"**Active Scenario:** `{active_sc}`")
        st.markdown(f"**Backend Status:** `{health_data.get('status', 'unknown').upper()}`")
        st.markdown(f"**Policy Version:** `{health_data.get('versions', {}).get('policy', 'v1.0')}`")
    else:
        st.error(health_err or "FastAPI backend offline")

    if st.button("🔄 Refresh All Data", use_container_width=True):
        st.rerun()

    st.caption(f"API: `{API_BASE_URL}`")

st.title("Water Loss & Leak Prioritization Command Center")

if health_err or prio_err or not priorities_data or not health_data:
    st.error(
        f"Unable to connect to FastAPI backend at `{API_BASE_URL}`.\n\n"
        f"Error: `{health_err or prio_err}`\n\n"
        "Start the backend with: `uvicorn backend.main:app --port 8000`"
    )
    st.stop()

# Global Ingest Health Banner
global_ingest = priorities_data.get("global_ingest_status", "ok")
degraded_cnt = int(priorities_data.get("degraded_dma_count", 0))
res_state = priorities_data.get("resilience_state", {})
disabled_roles = res_state.get("disabled_roles", [])

if global_ingest != "ok" or degraded_cnt > 0 or disabled_roles or res_state.get("force_fallback_ranker"):
    reasons = []
    if global_ingest != "ok":
        reasons.append(f"Global Ingest={global_ingest.upper()}")
    if degraded_cnt > 0:
        reasons.append(f"{degraded_cnt} DMA(s) in Stale/Offline Degraded Mode")
    if disabled_roles:
        reasons.append(f"Disabled Roles={', '.join(disabled_roles)}")
    if res_state.get("force_fallback_ranker"):
        reasons.append("Fallback Heuristic Ranker Active")
    if res_state.get("served_from_snapshot"):
        reasons.append("Serving Cached Read-Only Snapshot")
    st.markdown(
        f'<div class="banner-degraded">⚠️ DEGRADED — Stale/Offline Feeds or Fault Mode Detected: '
        f'{" | ".join(reasons)} — Confidence Capped & Human Review Required (No Auto-Dispatch)</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="banner-ok">✅ GLOBAL INGEST OK — All 4 Intelligence Roles & Telemetry Feeds Live '
        '| Human-in-the-Loop Guardrails Active (No Auto-Shutoff / No Theft Verdicts)</div>',
        unsafe_allow_html=True,
    )

# Top KPI Strip
crew_avail = priorities_data.get("crew_availability", {})
avail_crews = crew_avail.get("available", [])
busy_crews = crew_avail.get("busy", [])
avail_str = (
    ", ".join(f"{c['crew_id']} ({c['max_jobs_per_shift']} slots)" for c in avail_crews)
    if avail_crews
    else "None available"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Scenario", priorities_data.get("active_scenario", "baseline").upper())
k2.metric("Night Crew Capacity", avail_str, delta=f"{len(busy_crews)} busy", delta_color="off")
k3.metric("Degraded DMAs", str(degraded_cnt), delta=f"Ingest: {global_ingest}")
k4.metric("Active Cases", str((cases_data or {}).get("count", 0)), delta=f"Role: {operator_role_label}")

queue_items: list[dict[str, Any]] = priorities_data.get("queue", [])
dma_ids = [item["dma_id"] for item in queue_items]

# ---------------------------------------------------------------------------
# 4 Operator Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🗺️ 1. Command Queue & Map",
        "🔍 2. Evidence & Bilingual Alerts",
        "📋 3. Case Workflow & Audit",
        "🧪 4. Scenario Replay & Observability",
    ]
)

# ===========================================================================
# TAB 1: COMMAND QUEUE & NETWORK MAP
# ===========================================================================
with tab1:
    col_map, col_info = st.columns([3, 2])

    with col_map:
        st.subheader("DMA Risk Map, Critical Sites & Citizen Clusters")
        map_data, map_err = _api_request("GET", "/api/v1/map")
        if map_err or not map_data:
            st.warning(f"Map data unavailable: {map_err}")
        else:
            fmap = build_network_folium_map(map_data)
            st_folium(fmap, width=None, height=430, returned_objects=[])
            st.caption(
                "Solid borders = Official `dma_boundaries.geojson` (`DMA-GUL-014`, `DMA-MDP-007`). "
                "Dashed borders = Approximate centroid zone boundaries or degraded/stale feeds."
            )

    with col_info:
        st.subheader("Shift Crew Status (`crews.csv`)")
        crew_rows = []
        for grp_label, grp_key in [("Available", "available"), ("Busy", "busy"), ("Off Shift", "off_shift")]:
            for c in crew_avail.get(grp_key, []):
                crew_rows.append(
                    {
                        "Crew": c["crew_id"],
                        "Name": c["crew_name"],
                        "Type": c["crew_type"],
                        "Status": grp_label,
                        "Base": c.get("base_zone_code") or "-",
                        "Slots": c.get("max_jobs_per_shift") or 1,
                    }
                )
        if crew_rows:
            st.dataframe(pd.DataFrame(crew_rows), use_container_width=True, hide_index=True)

        if map_data and map_data.get("ambiguous_reports"):
            st.warning(
                f"⚠️ {len(map_data['ambiguous_reports'])} citizen report(s) have ambiguous landmarks "
                "(e.g., generic 'Mirpur') and are flagged for manual location review."
            )

    st.subheader("Ranked Investigation Queue (4 Roles Fused)")
    table_rows = []
    for item in queue_items:
        rf = item.get("ranking_factors", {})
        ts_meta = item.get("telemetry_timestamps", {})
        band = item.get("nrw_loss_band_kl_day", [0, 0])
        active_case = item.get("active_case")
        case_str = (
            f"{active_case['case_id']} ({active_case['status']})"
            if active_case
            else "No Case"
        )
        conf_badge = f"{item['confidence_level'].upper()} ({item['confidence_score']:.2f})"
        if item.get("review_required"):
            conf_badge += " • REVIEW"
        feed_str = str(ts_meta.get("feed_status", "live")).upper()
        if item.get("degraded_mode"):
            feed_str += " ⚠️"

        table_rows.append(
            {
                "Rank": item["rank"],
                "DMA ID": item["dma_id"],
                "Zone Name": item["dma_name"],
                "Risk Pattern": item["pattern_label"],
                "Score": item["priority_score"],
                "Temporal": rf.get("temporal_nrw", 0.0),
                "Hydraulic": rf.get("hydraulic_stress", 0.0),
                "Citizen NLP": rf.get("citizen_nlp", 0.0),
                "Impact": rf.get("impact_ranker", 0.0),
                "NRW Band (kL/d)": f"{band[0]:.0f}-{band[1]:.0f}",
                "Confidence": conf_badge,
                "Telemetry": feed_str,
                "Safe Next Step": item["recommended_next_step"],
                "Case Status": case_str,
            }
        )

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: EVIDENCE, DISAGREEMENT & BILINGUAL ALERT INSPECTOR
# ===========================================================================
with tab2:
    selected_dma = st.selectbox(
        "Select DMA to Inspect Evidence, 4-Role Breakdown & Bilingual Alerts",
        dma_ids,
        index=0,
    )
    dma_detail, dma_err = _api_request("GET", f"/api/v1/dma/{selected_dma}")
    if dma_err or not dma_detail:
        st.error(f"Could not load DMA detail: {dma_err}")
    else:
        fused = dma_detail["fused_decision"]
        ts_meta = fused["telemetry_timestamps"]

        # Header metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Queue Rank", f"#{fused['rank']}", f"Score: {fused['priority_score']}/100")
        m2.metric(
            "Confidence",
            fused["confidence_level"].upper(),
            f"{fused['confidence_score']:.2f}" + (" (Review Req)" if fused["review_required"] else ""),
        )
        m3.metric(
            "NRW Loss Band",
            f"{fused['nrw_loss_band_kl_day'][0]:.0f}-{fused['nrw_loss_band_kl_day'][1]:.0f} kL/day",
            fused["pattern_code"],
        )
        m4.metric(
            "Telemetry Feed",
            str(ts_meta.get("feed_status", "live")).upper(),
            f"Lag: {ts_meta.get('staleness_minutes', 0)} min" if ts_meta.get("staleness_minutes") else "Live",
        )

        # 28-Day Time Series Plot
        fig = build_28d_timeseries_chart(dma_detail.get("timeseries", []), selected_dma)
        st.plotly_chart(fig, use_container_width=True)

        # 4-Role Breakdown
        st.subheader("4-Role Intelligence Breakdown")
        role_outputs = fused.get("role_outputs", {})
        rc1, rc2, rc3, rc4 = st.columns(4)
        for col, (r_key, r_title) in zip(
            [rc1, rc2, rc3, rc4],
            [
                ("temporal_nrw", "1. Temporal & NRW"),
                ("hydraulic_stress", "2. Hydraulic & WO"),
                ("citizen_nlp", "3. Citizen NLP"),
                ("impact_ranker", "4. Impact & Crew"),
            ],
        ):
            ro = role_outputs.get(r_key, {})
            with col:
                st.markdown(f"**{r_title}**")
                st.caption(f"Status: `{ro.get('status', 'unknown')}` | Pattern: `{ro.get('pattern_hint', '-')}`")
                st.metric("Role Score", f"{ro.get('score', 0.0):.2f}", f"Conf: {ro.get('confidence', 0.0):.2f}")
                for ev in ro.get("evidence", []):
                    st.markdown(f"- {ev}")

        # Signal Disagreements & Telemetry Timestamps
        c_dis, c_ts = st.columns(2)
        with c_dis:
            st.subheader("Signal Agreement / Conflict Matrix")
            if fused.get("signal_disagreements"):
                for dis in fused["signal_disagreements"]:
                    st.warning(f"⚡ Conflict: {dis}")
            else:
                st.success("✅ Active intelligence roles are consistent (no major signal conflict).")
            if fused.get("caveats"):
                for cav in fused["caveats"]:
                    st.info(f"ℹ️ Caveat: {cav}")

        with c_ts:
            st.subheader("Telemetry & Overlay Timestamps")
            st.json(ts_meta)

        # Alternatives Considered & Human Decision
        st.subheader("Alternatives Considered & Human Decision Boundary")
        alt_df = pd.DataFrame(fused.get("alternatives_considered", []))
        if not alt_df.empty:
            st.dataframe(alt_df, use_container_width=True, hide_index=True)
        st.info(f"👤 **Human Decision Required:** {fused['human_decision_needed']}")

        # Bilingual Grounded Alerts
        st.subheader("Metric-Bound Bilingual Operator Alerts (English & বাংলা)")
        col_en, col_bn = st.columns(2)
        with col_en:
            st.markdown("**English Decision Brief**")
            st.code(fused["explanation_en"], language="text")
        with col_bn:
            st.markdown("**Bangla Alert (বাংলা)**")
            st.markdown(
                f'<div class="bangla-box">{fused["alert_bn"]}</div>',
                unsafe_allow_html=True,
            )
            st.code(fused["alert_bn"], language="text")


# ===========================================================================
# TAB 3: HUMAN-OWNED CASE WORKFLOW & AUDIT TRAIL
# ===========================================================================
with tab3:
    st.subheader("Open Human-Owned Investigation Case")
    st.caption(
        "Guardrail: Every case requires an explicit human owner. No autonomous crew dispatch, "
        "valve shutoff, or billing mutation is permitted."
    )

    all_crew_options = ["(Unassigned)"] + [
        f"{c['crew_id']} — {c['crew_name']} ({c['status']})"
        for grp in ("available", "busy", "off_shift")
        for c in crew_avail.get(grp, [])
    ]

    with st.form("create_case_form"):
        f1, f2, f3 = st.columns(3)
        case_dma = f1.selectbox("Target DMA", dma_ids, index=0)
        case_owner = f2.text_input("Human Owner Name", value=operator_name)
        case_crew_sel = f3.selectbox("Assign Crew (Optional)", all_crew_options, index=1 if len(all_crew_options) > 1 else 0)
        case_notes = st.text_area(
            "Coordinator / Analyst Notes",
            placeholder="e.g., Assign Night Acoustic Crew 1 (CREW-N1) for verification before excavation.",
        )
        submitted = st.form_submit_button("➕ Create Human-Owned Case", type="primary")
        if submitted:
            crew_id_val = None if case_crew_sel.startswith("(") else case_crew_sel.split(" — ")[0].strip()
            resp_c, err_c = _api_request(
                "POST",
                "/api/v1/cases",
                json_body={
                    "dma_id": case_dma,
                    "owner_name": case_owner,
                    "owner_role": operator_role_code,
                    "assigned_crew_id": crew_id_val,
                    "notes": case_notes or None,
                },
            )
            if err_c:
                st.error(err_c)
            else:
                st.success(f"Created case `{resp_c['case']['case_id']}` (status: `{resp_c['case']['status']}`).")
                st.rerun()

    st.divider()
    st.subheader("Active Cases & Lifecycle Transitions")
    cases_list = (cases_data or {}).get("cases", [])
    if not cases_list:
        st.info("No cases opened yet. Use the form above to open a human-owned case from the ranked queue.")
    else:
        for cs in cases_list:
            cid = cs["case_id"]
            with st.expander(
                f"{cid} | {cs['dma_id']} ({cs.get('dma_name', '')}) | "
                f"Status: {cs['status'].upper()} | Owner: {cs['owner_name']} ({cs['owner_role']}) | "
                f"Crew: {cs.get('assigned_crew_id') or 'None'}",
                expanded=True,
            ):
                st.markdown(f"**Pattern:** `{cs['pattern_type']}` | **Next Step:** {cs['recommended_next_step']}")
                if cs.get("is_false_positive"):
                    st.warning(f"🏷️ Marked False Positive: {cs.get('false_positive_reason') or 'Documented by NRW Analyst'}")

                b1, b2, b3, b4, b5 = st.columns(5)
                for col, next_st, lbl in [
                    (b1, "acknowledged", "✅ Acknowledge"),
                    (b2, "in_progress", "🔧 In Progress"),
                    (b3, "resolved", "✔️ Resolve"),
                    (b4, "closed", "🔒 Close"),
                    (b5, "escalated", "🚨 Escalate"),
                ]:
                    if col.button(lbl, key=f"btn_{cid}_{next_st}", use_container_width=True):
                        _, up_err = _api_request(
                            "PATCH",
                            f"/api/v1/cases/{cid}",
                            json_body={
                                "status": next_st,
                                "actor": operator_name,
                                "actor_role": operator_role_code,
                                "notes": f"Status transitioned to {next_st} via Command Center.",
                            },
                        )
                        if up_err:
                            st.error(up_err)
                        else:
                            st.rerun()

                # NRW Analyst False-Positive Documentation
                fp_c1, fp_c2, fp_c3 = st.columns([1, 3, 1])
                fp_flag = fp_c1.checkbox(
                    "False Positive", value=bool(cs.get("is_false_positive")), key=f"fp_chk_{cid}"
                )
                fp_reason = fp_c2.text_input(
                    "False-Positive Reason (e.g., billing batch / viral rumor)",
                    value=cs.get("false_positive_reason") or "",
                    key=f"fp_rsn_{cid}",
                )
                if fp_c3.button("Save Note", key=f"fp_save_{cid}", use_container_width=True):
                    _, fp_err = _api_request(
                        "PATCH",
                        f"/api/v1/cases/{cid}",
                        json_body={
                            "actor": operator_name,
                            "actor_role": operator_role_code,
                            "is_false_positive": fp_flag,
                            "false_positive_reason": fp_reason or None,
                        },
                    )
                    if fp_err:
                        st.error(fp_err)
                    else:
                        st.rerun()

                # Audit Trail + Export
                audit_data, audit_err = _api_request("GET", f"/api/v1/cases/{cid}/audit")
                if audit_err:
                    st.warning(audit_err)
                elif audit_data:
                    trail = audit_data.get("audit_trail", [])
                    if trail:
                        audit_df = pd.DataFrame(
                            [
                                {
                                    "Audit ID": a["audit_id"],
                                    "Timestamp": a["ts"],
                                    "Actor": f"{a['actor']} ({a['actor_role']})",
                                    "Action": a["action_type"],
                                    "From": a.get("from_status") or "-",
                                    "To": a["to_status"],
                                    "Details": json.dumps(a.get("details", {}), ensure_ascii=False),
                                }
                                for a in trail
                            ]
                        )
                        st.dataframe(audit_df, use_container_width=True, hide_index=True)
                        dl1, dl2 = st.columns(2)
                        dl1.download_button(
                            "⬇️ Download Audit JSON",
                            data=json.dumps(audit_data, indent=2, ensure_ascii=False),
                            file_name=f"{cid}_audit.json",
                            mime="application/json",
                            key=f"dl_json_{cid}",
                        )
                        dl2.download_button(
                            "⬇️ Download Audit CSV",
                            data=audit_df.to_csv(index=False),
                            file_name=f"{cid}_audit.csv",
                            mime="text/csv",
                            key=f"dl_csv_{cid}",
                        )


# ===========================================================================
# TAB 4: SCENARIO REPLAY, RESILIENCE LAB & OBSERVABILITY
# ===========================================================================
with tab4:
    st.subheader("Scenario Replay Control Deck")
    reset_first_opt = st.checkbox(
        "Reset to clean baseline snapshot before replaying selected scenario",
        value=True,
    )

    sc_r1 = st.columns(4)
    if sc_r1[0].button("🔄 Reset to Baseline", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/reset")
        st.error(err) if err else st.rerun()

    if sc_r1[1].button("📢 Replay Scenario B (Report Flood)", type="primary", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/B/replay", params={"reset_first": reset_first_opt})
        st.error(err) if err else st.rerun()

    if sc_r1[2].button("📡 Replay Scenario C (Stale Pressure)", type="primary", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/C/replay", params={"reset_first": reset_first_opt})
        st.error(err) if err else st.rerun()

    if sc_r1[3].button("🔥 Replay B + C Combined", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/B+C/replay", params={"reset_first": True})
        st.error(err) if err else st.rerun()

    sc_r2 = st.columns(4)
    if sc_r2[0].button("🧾 Scenario A (Billing Spike)", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/A/replay", params={"reset_first": reset_first_opt})
        st.error(err) if err else st.rerun()

    if sc_r2[1].button("🌡️ Scenario D (Heat + Leak)", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/D/replay", params={"reset_first": reset_first_opt})
        st.error(err) if err else st.rerun()

    if sc_r2[2].button("✅ Scenario E (WO Closure)", use_container_width=True):
        _, err = _api_request("POST", "/api/v1/scenarios/E/replay", params={"reset_first": reset_first_opt})
        st.error(err) if err else st.rerun()

    if sc_r2[3].button("🛡️ Test invalid_ingest.csv", use_container_width=True):
        inv_res, err = _api_request("POST", "/api/v1/ingest/test-invalid")
        if err:
            st.error(err)
        else:
            st.success(
                f"Rejected {inv_res['rejected_rows']}/{inv_res['total_rows']} invalid rows "
                f"(accepted={inv_res['accepted_rows']}) — logged to `ingest_rejections`."
            )
            st.rerun()

    st.divider()
    st.subheader("Resilience Fault-Injection Lab")
    cur_res_cfg = health_data.get("resilience_config", {})
    cur_disabled = set(cur_res_cfg.get("disabled_roles", []))

    with st.form("resilience_form"):
        rc_a, rc_b, rc_c = st.columns(3)
        dis_temp = rc_a.checkbox("Disable Role 1 (`temporal_nrw`)", value="temporal_nrw" in cur_disabled)
        dis_hyd = rc_a.checkbox("Disable Role 2 (`hydraulic_stress`)", value="hydraulic_stress" in cur_disabled)
        dis_nlp = rc_b.checkbox("Disable Role 3 (`citizen_nlp`)", value="citizen_nlp" in cur_disabled)
        dis_rank = rc_b.checkbox("Disable Role 4 (`impact_ranker`)", value="impact_ranker" in cur_disabled)
        fb_ranker = rc_c.checkbox(
            "Force Deterministic Fallback Ranker",
            value=bool(cur_res_cfg.get("force_fallback_ranker", False)),
        )
        ro_db = rc_c.checkbox(
            "Simulate DB Read-Only Snapshot Mode",
            value=bool(cur_res_cfg.get("simulate_db_readonly", False)),
        )
        if st.form_submit_button("Apply Fault-Injection Config"):
            new_disabled = [
                name
                for name, flag in [
                    ("temporal_nrw", dis_temp),
                    ("hydraulic_stress", dis_hyd),
                    ("citizen_nlp", dis_nlp),
                    ("impact_ranker", dis_rank),
                ]
                if flag
            ]
            _, r_err = _api_request(
                "POST",
                "/api/v1/resilience/config",
                json_body={
                    "disabled_roles": new_disabled,
                    "force_fallback_ranker": fb_ranker,
                    "simulate_db_readonly": ro_db,
                },
            )
            st.error(r_err) if r_err else st.rerun()

    st.divider()
    st.subheader("Observability Console (`/api/v1/health`, `/api/v1/logs`, `/metrics`)")
    obs_c1, obs_c2 = st.columns(2)
    with obs_c1:
        st.markdown("**Live Component Health (`/api/v1/health`)**")
        st.json(health_data)
    with obs_c2:
        st.markdown("**Prometheus Metrics (`/metrics`)**")
        prom_text, prom_err = _api_request("GET", "/metrics", expect_text=True)
        st.code(prom_text or prom_err or "No metrics", language="text")

    logs_data, logs_err = _api_request("GET", "/api/v1/logs", params={"limit": 30})
    if logs_data:
        st.markdown("**Logged Ingest Rejections (`ingest_rejections`)**")
        rejs = logs_data.get("ingest_rejections", [])
        if rejs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": r["rejection_id"],
                            "File": r["source_file"],
                            "Line": r["row_number"],
                            "Error Code": r["error_code"],
                            "Message": r["error_message"],
                        }
                        for r in rejs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No rejected rows logged yet. Click 'Test invalid_ingest.csv' above to test rejection logging.")

        st.markdown("**Recent Structured System Events**")
        evs = logs_data.get("system_events", [])
        if evs:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "TS": e["ts"],
                            "Level": e["level"],
                            "Component": e["component"],
                            "Event": e["event_type"],
                            "Message": e["message"],
                        }
                        for e in evs[:15]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
