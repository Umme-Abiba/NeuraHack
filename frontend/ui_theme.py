"""Clean, Calm White/Alabaster Light Theme & Visual Components (`frontend/ui_theme.py`).

Design principles:
- Crisp white (`#ffffff`) cards on a soft cool-slate (`#f8fafc`) canvas with subtle `#e2e8f0` hairlines.
- Zero visual clutter, zero neon/dark tension, generous whitespace, and clear typographic hierarchy.
- Soft semantic status pills (emerald = live/ok, amber = verify/stale, rose = physical loss, indigo = artifact).
"""

from __future__ import annotations

import html
from typing import Any

import folium
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PATTERN_PILLS: dict[str, tuple[str, str, str]] = {
    "corroborated_physical_leak": ("#fff1f2", "#be123c", "Suspected Physical Leak"),
    "multi_cause_leak_and_demand": ("#fff7ed", "#c2410c", "Leak + Heat Surge"),
    "report_surge_uncorroborated": ("#fffbeb", "#b45309", "Report Flood • Verify First"),
    "billing_batch_artifact": ("#eef2ff", "#4338ca", "Billing Batch Artifact"),
    "open_work_backlog_watch": ("#f0f9ff", "#0369a1", "Open Work Watch"),
    "routine_monitoring": ("#ecfdf5", "#047857", "Normal Baseline"),
}


def inject_light_theme_css() -> str:
    """Return calm, clean light-mode CSS with clear spacing and zero visual noise."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0f172a;
    }
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .stApp {
        background-color: #f8fafc !important;
    }
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1440px !important;
    }

    /* Clean white sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
    }

    /* Top Header Card */
    .clean-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.0rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .clean-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .clean-subtitle {
        font-size: 0.84rem;
        color: #64748b;
        margin-top: 0.2rem;
    }
    .badge-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .soft-pill {
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.32rem 0.75rem;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }
    .pill-ok {
        background: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
    }
    .pill-warn {
        background: #fffbeb;
        color: #b45309;
        border: 1px solid #fde68a;
    }
    .pill-blue {
        background: #f0f9ff;
        color: #0369a1;
        border: 1px solid #bae6fd;
    }
    .pill-slate {
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #e2e8f0;
    }

    /* Clean White KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.0rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .kpi-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #64748b;
        margin-top: 0.3rem;
    }

    /* Clean Role & Info Cards */
    .white-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.0rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .white-card-warn {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        color: #92400e;
        font-size: 0.88rem;
        margin-bottom: 1.0rem;
    }

    /* Bangla Alert Box (Crisp Light Sky Surface) */
    .bangla-card {
        font-family: 'Hind Siliguri', sans-serif !important;
        background: #f0f9ff;
        border: 1px solid #bae6fd;
        border-left: 4px solid #0284c7;
        border-radius: 10px;
        padding: 1.05rem 1.2rem;
        color: #0c4a6e;
        font-size: 1.04rem;
        line-height: 1.75;
    }

    /* Clean Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        padding: 0.65rem 1.1rem !important;
    }
    </style>
    """


def render_clean_header_html(
    active_scenario: str,
    eval_ts: str,
    operator_name: str,
    operator_role_label: str,
    is_degraded: bool,
) -> str:
    sc_txt = html.escape(active_scenario.upper())
    sc_cls = "pill-warn" if (active_scenario.lower() != "baseline" or is_degraded) else "pill-blue"
    health_cls = "pill-warn" if is_degraded else "pill-ok"
    health_txt = "Degraded / Review Mode" if is_degraded else "All Feeds Live"

    return f"""
    <div class="clean-header">
        <div>
            <div class="clean-title">Water Loss &amp; Leak Prioritization Command Center</div>
            <div class="clean-subtitle">
                Multi-Signal NRW Intelligence • Human-in-the-Loop Decision Support • {html.escape(eval_ts)}
            </div>
        </div>
        <div class="badge-row">
            <span class="soft-pill {sc_cls}">Scenario: {sc_txt}</span>
            <span class="soft-pill {health_cls}">{health_txt}</span>
            <span class="soft-pill pill-slate">{html.escape(operator_name)} • {html.escape(operator_role_label)}</span>
        </div>
    </div>
    """


def render_kpi_card_html(label: str, value: str, subtitle: str) -> str:
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{html.escape(label)}</div>
        <div class="kpi-val">{html.escape(value)}</div>
        <div class="kpi-sub">{html.escape(subtitle)}</div>
    </div>
    """


def build_light_folium_map(map_payload: dict[str, Any]) -> folium.Map:
    """Render a clean, legible daytime GIS network map with white legend card."""
    m = folium.Map(
        location=[23.775, 90.392],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    def _zone_color(score: float | None, degraded: bool) -> str:
        if score is None:
            return "#64748b"
        if score >= 70:
            return "#e11d48" if not degraded else "#d97706"
        if score >= 40:
            return "#ea580c"
        if score >= 20:
            return "#0284c7"
        return "#10b981"

    dma_layer = folium.FeatureGroup(name="DMA Zones", show=True)
    geojson_data = map_payload.get("dma_geojson") or {"type": "FeatureCollection", "features": []}

    for feat in geojson_data.get("features", []):
        props = feat.get("properties") or {}
        score = props.get("priority_score")
        degraded = bool(props.get("degraded_mode"))
        has_official = bool(props.get("has_official_polygon"))
        color = _zone_color(score, degraded)

        popup_html = (
            f"<div style='font-family:Inter,sans-serif;min-width:210px;line-height:1.5;color:#0f172a;'>"
            f"<b>#{props.get('rank')} {html.escape(str(props.get('dma_id')))} — {html.escape(str(props.get('name')))}</b><br>"
            f"Priority Score: <b>{score}/100</b><br>"
            f"Confidence: <b>{str(props.get('confidence_level', '')).upper()}</b><br>"
            f"Pattern: {html.escape(str(props.get('pattern_label')))}<br>"
            f"Sensor Feed: <b>{str(props.get('feed_status', 'live')).upper()}</b>"
            f"{' (Degraded)' if degraded else ''}<br>"
            f"<span style='font-size:11px;color:#64748b;'>"
            f"{'Official GeoJSON Boundary' if has_official else 'Approximate Centroid Zone'}</span>"
            f"</div>"
        )

        style = {
            "fillColor": color,
            "color": "#d97706" if degraded else color,
            "weight": 3 if has_official else 2,
            "fillOpacity": 0.28 if has_official else 0.18,
            "dashArray": "6, 5" if (degraded or not has_official) else None,
        }
        folium.GeoJson(
            feat,
            style_function=lambda _x, s=style: s,
            tooltip=f"#{props.get('rank')} {props.get('dma_id')} ({score}/100 | {props.get('feed_status')})",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(dma_layer)
    dma_layer.add_to(m)

    # Critical Sites
    sites_layer = folium.FeatureGroup(name="Critical Sites", show=True)
    site_colors = {"hospital": "red", "clinic": "orange", "school": "blue", "other": "gray"}
    for site in map_payload.get("critical_sites", []):
        s_type = str(site.get("site_type", "other"))
        folium.Marker(
            location=[float(site["lat"]), float(site["lon"])],
            tooltip=f"{site['name']} ({s_type})",
            popup=f"<b>{html.escape(str(site['name']))}</b><br>Type: {html.escape(s_type)}<br>DMA: {html.escape(str(site['dma_id']))}",
            icon=folium.Icon(color=site_colors.get(s_type, "blue"), icon="info-sign"),
        ).add_to(sites_layer)
    sites_layer.add_to(m)

    # Citizen Report Clusters
    rpt_layer = folium.FeatureGroup(name="Citizen Reports (6h Dedup)", show=True)
    for cl in map_payload.get("report_clusters", []):
        raw_n = int(cl.get("raw_report_count", 0))
        uniq_n = int(cl.get("unique_cluster_count", 0))
        folium.CircleMarker(
            location=[float(cl["lat"]), float(cl["lon"])],
            radius=min(18, 6 + raw_n * 1.1),
            color="#6d28d9",
            weight=2,
            fill=True,
            fill_color="#8b5cf6",
            fill_opacity=0.65,
            tooltip=f"{cl['dma_id']}: {raw_n} report(s) -> {uniq_n} unique cluster(s)",
            popup=(
                f"<b>Citizen Reports ({html.escape(str(cl['dma_id']))})</b><br>"
                f"Raw reports: {raw_n}<br>Unique clusters: {uniq_n}<br>"
                f"Duplicates suppressed: {cl.get('duplicates_suppressed', 0)}"
            ),
        ).add_to(rpt_layer)
    rpt_layer.add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)

    legend_html = """
    <div style="
        position: fixed; bottom: 16px; left: 16px; z-index: 9999;
        background: rgba(255, 255, 255, 0.96); color: #0f172a;
        padding: 9px 12px; border-radius: 8px; border: 1px solid #cbd5e1;
        font-family: sans-serif; font-size: 11px; line-height: 1.55;
        box-shadow: 0 2px 8px rgba(15,23,42,0.10);
    ">
        <div style="font-weight:700;color:#0f172a;margin-bottom:3px;">Map Legend</div>
        <div><span style="display:inline-block;width:10px;height:10px;background:#e11d48;border-radius:2px;margin-right:6px;"></span>High Priority (&ge;70)</div>
        <div><span style="display:inline-block;width:10px;height:10px;background:#ea580c;border-radius:2px;margin-right:6px;"></span>Verify First (40–69)</div>
        <div><span style="display:inline-block;width:10px;height:10px;background:#0284c7;border-radius:2px;margin-right:6px;"></span>Watch Queue (20–39)</div>
        <div><span style="display:inline-block;width:10px;height:10px;background:#10b981;border-radius:2px;margin-right:6px;"></span>Normal (&lt;20)</div>
        <div><span style="display:inline-block;width:10px;height:10px;border:2px dashed #d97706;border-radius:2px;margin-right:6px;"></span>Degraded / Approx Zone</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def build_light_28d_chart(ts_records: list[dict[str, Any]], dma_id: str) -> go.Figure:
    """Clean white Plotly 28-day synthetic baseline (dashed) vs observed/overlay (solid) chart."""
    df = pd.DataFrame(ts_records)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.13,
        row_heights=[0.55, 0.45],
        subplot_titles=(
            f"{dma_id} — Daily Inflow, Metered Consumption & Apparent Loss (kL/day)",
            f"{dma_id} — Overnight Minimum Flow vs. 28-Day Baseline (kL/h)",
        ),
    )
    if df.empty:
        return fig

    df["ts_dt"] = pd.to_datetime(df["ts"])
    synth = df[df["is_synthetic"] == True]  # noqa: E712
    obs = df[df["is_synthetic"] == False]  # noqa: E712

    if not synth.empty:
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["inflow_kl"],
                name="Inflow (28d Synthetic)",
                line=dict(color="#38bdf8", dash="dash", width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["metered_consumption_kl"],
                name="Consumption (28d Synthetic)",
                line=dict(color="#34d399", dash="dash", width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["apparent_loss_kl"],
                name="Apparent Loss (28d Synthetic)",
                line=dict(color="#f59e0b", dash="dot", width=1.6),
            ),
            row=1,
            col=1,
        )

    if not obs.empty:
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["inflow_kl"],
                name="Inflow (Observed)",
                mode="lines+markers",
                line=dict(color="#0284c7", width=2.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["metered_consumption_kl"],
                name="Consumption (Observed)",
                mode="lines+markers",
                line=dict(color="#059669", width=2.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["apparent_loss_kl"],
                name="Apparent Loss (Observed)",
                mode="lines+markers",
                line=dict(color="#e11d48", width=2.8),
            ),
            row=1,
            col=1,
        )

        neg_rows = obs[obs["apparent_loss_kl"] < 0]
        for _, nr in neg_rows.iterrows():
            fig.add_annotation(
                x=nr["ts_dt"],
                y=nr["apparent_loss_kl"],
                text="Billing Batch Artifact (<0 loss)",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#4338ca",
                font=dict(color="#312e81", size=11),
                bgcolor="#eef2ff",
                bordercolor="#c7d2fe",
                row=1,
                col=1,
            )

    if not synth.empty:
        base_med = float(synth["night_flow_kl_h"].median())
        fig.add_hline(
            y=base_med,
            line_dash="dot",
            line_color="#94a3b8",
            annotation_text=f"28d Baseline ({base_med:.1f} kL/h)",
            annotation_position="top left",
            annotation_font_color="#475569",
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=synth["ts_dt"],
                y=synth["night_flow_kl_h"],
                name="Night Flow (28d Synthetic)",
                line=dict(color="#a78bfa", dash="dash", width=1.8),
            ),
            row=2,
            col=1,
        )

    if not obs.empty:
        fig.add_trace(
            go.Scatter(
                x=obs["ts_dt"],
                y=obs["night_flow_kl_h"],
                name="Night Flow (Observed)",
                mode="lines+markers",
                line=dict(color="#7c3aed", width=3.0),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=460,
        margin=dict(l=20, r=20, t=44, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
        hovermode="x unified",
        font=dict(family="Inter, sans-serif", color="#0f172a"),
    )
    fig.update_xaxes(gridcolor="#f1f5f9", linecolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#f1f5f9", linecolor="#e2e8f0")
    return fig


def build_light_role_bar_chart(fused_decision: dict[str, Any]) -> go.Figure:
    """Clean horizontal bar chart comparing the 4 Intelligence Roles' Score vs Confidence."""
    ro = fused_decision.get("role_outputs") or {}
    labels = ["4. Impact & Crew", "3. Citizen NLP", "2. Hydraulic & WO", "1. Temporal NRW"]
    keys = ["impact_ranker", "citizen_nlp", "hydraulic_stress", "temporal_nrw"]

    scores = [round(float((ro.get(k) or {}).get("score", 0.0)) * 100.0, 1) for k in keys]
    confs = [round(float((ro.get(k) or {}).get("confidence", 0.0)) * 100.0, 1) for k in keys]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=scores,
            name="Role Risk Score (%)",
            orientation="h",
            marker_color="#0284c7",
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=confs,
            name="Role Confidence (%)",
            orientation="h",
            marker_color="#cbd5e1",
        )
    )
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=275,
        margin=dict(l=10, r=15, t=32, b=10),
        xaxis=dict(range=[0, 100], gridcolor="#f1f5f9", title="Score / Confidence (%)"),
        legend=dict(orientation="h", y=1.14, x=0),
        font=dict(family="Inter, sans-serif", color="#0f172a", size=12),
    )
    return fig
