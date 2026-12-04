"""Reproducible exporter for NeuraHack 2026 submission assets:
1. Standalone 28-day synthetic baseline dataset (`synthetic_data/*.csv`, `*.geojson`)
2. High-resolution Architecture Diagram (`docs/architecture_diagram.png` & `.svg`)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import get_db
from backend.ingest.loader import DEFAULT_DATA_PACK_DIR, DataPackLoader
from backend.ingest.synthetic_gen import fetch_dma_metrics_df


def export_synthetic_dataset() -> dict[str, int]:
    """Generate and export standalone CSVs + GeoJSON into `synthetic_data/`."""
    out_dir = PROJECT_ROOT / "synthetic_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "export.db"
        loader = DataPackLoader(db_path=db_path, data_pack_dir=DEFAULT_DATA_PACK_DIR)
        loader.load_all_baseline_samples(
            reset_db=True,
            generate_synthetic_history=True,
            synthetic_days=28,
            save_snapshot=False,
        )

        with get_db(db_path) as conn:
            df = fetch_dma_metrics_df(conn, include_quarantined_ground_truth=True)
            dma_rows = conn.execute(
                """
                SELECT dma_id, name, zone_code, centroid_lat, centroid_lon,
                       population_est, pipe_km_est, geometry_json,
                       generated_geometry_json, has_official_polygon
                FROM dma_master
                ORDER BY dma_id ASC
                """
            ).fetchall()

    # Format flags back to pipe-separated CSV convention matching Data_Pack/README.md
    export_df = df.drop(columns=["id"]).copy()
    export_df["data_quality_flags"] = export_df["data_quality_flags"].apply(
        lambda fl: "|".join(fl) if isinstance(fl, list) else str(fl)
    )

    synth_only_df = export_df[export_df["is_synthetic"] == True].copy()  # noqa: E712
    synth_csv = out_dir / "dma_metrics_28d_synthetic_only.csv"
    combined_csv = out_dir / "dma_metrics_combined_baseline.csv"

    synth_only_df.to_csv(synth_csv, index=False)
    export_df.to_csv(combined_csv, index=False)

    # Export all 8 DMA boundaries (2 official + 6 clearly labelled approximate centroid polygons)
    features = []
    for r in dma_rows:
        has_off = bool(r["has_official_polygon"])
        geom_raw = r["geometry_json"] if has_off and r["geometry_json"] else r["generated_geometry_json"]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "dma_id": r["dma_id"],
                    "name": r["name"],
                    "zone_code": r["zone_code"],
                    "population_est": r["population_est"],
                    "pipe_km_est": r["pipe_km_est"],
                    "is_synthetic_geometry": not has_off,
                    "geometry_source": (
                        "Data_Pack/samples/dma_boundaries.geojson"
                        if has_off
                        else "synthetic_centroid_octagon_scaled_by_pipe_km"
                    ),
                },
                "geometry": json.loads(geom_raw),
            }
        )

    geojson_out = out_dir / "dma_boundaries_extended_8dmas.geojson"
    geojson_out.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
        encoding="utf-8",
    )

    return {
        "synthetic_rows": len(synth_only_df),
        "combined_rows": len(export_df),
        "geojson_features": len(features),
    }


def render_architecture_diagram() -> None:
    """Render crisp high-DPI Architecture Diagram (`ingest -> roles -> fusion -> app -> monitoring`)."""
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(18, 10.2), dpi=220)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Title Banner
    ax.text(
        50,
        59.2,
        "NeuraHack 2026 — Water Loss & Leak Prioritization Command Platform",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#0f172a",
        family="sans-serif",
    )
    ax.text(
        50,
        56.8,
        "End-to-End CPU-Only Architecture:  Ingest  ->  4 Intelligence Roles  ->  Multi-Signal Fusion & Guardrails  ->  FastAPI & Streamlit  ->  Observability",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#475569",
        family="sans-serif",
    )

    def draw_card(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        *,
        bg: str = "#ffffff",
        border: str = "#cbd5e1",
        header_bg: str = "#0284c7",
        header_fg: str = "#ffffff",
        title_size: float = 9.5,
        body_size: float = 8.1,
    ) -> None:
        # Card shadow
        shadow = mpatches.FancyBboxPatch(
            (x + 0.25, y - 0.30),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor="#cbd5e1",
            edgecolor="none",
            alpha=0.35,
            zorder=1,
        )
        ax.add_patch(shadow)

        # Card body
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.5,
            zorder=2,
        )
        ax.add_patch(box)

        # Header strip
        hh = min(2.7, h * 0.30)
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle="round,pad=0.35,rounding_size=0.8",
            facecolor=header_bg,
            edgecolor="none",
            zorder=3,
        )
        ax.add_patch(hdr)

        ax.text(
            x + w / 2.0,
            y + h - hh / 2.0 + 0.05,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=header_fg,
            zorder=4,
        )
        ax.text(
            x + w / 2.0,
            y + (h - hh) / 2.0 - 0.1,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#1e293b",
            linespacing=1.38,
            zorder=4,
        )

    def draw_arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#0284c7",
        style: str = "-",
        rad: float = 0.0,
    ) -> None:
        conn_style = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.7,head_width=0.45",
                lw=1.8,
                ls=style,
                color=color,
                connectionstyle=conn_style,
                shrinkA=2,
                shrinkB=2,
            ),
            zorder=5,
        )

    # Stage Labels across top
    stages = [
        (9.5, "1. DATA SOURCES"),
        (26.5, "2. INGEST & STORE"),
        (46.5, "3. 4 INTELLIGENCE ROLES (CPU)"),
        (68.5, "4. FUSION & GUARDRAILS"),
        (89.5, "5. APP & OBSERVABILITY"),
    ]
    for sx, slabel in stages:
        ax.text(
            sx,
            53.6,
            slabel,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#0369a1",
        )

    # --- COLUMN 1: DATA SOURCES ---
    draw_card(
        2.0,
        39.5,
        15.0,
        11.5,
        "Data_Pack Starter Samples",
        "• dma_master & dma_metrics\n• citizen_reports (BN/EN/Banglish)\n• work_orders & pressure_events\n• critical_sites & crews (CREW-N1)\n• landmark_gazetteer & GeoJSON",
        header_bg="#0369a1",
    )
    draw_card(
        2.0,
        25.5,
        15.0,
        11.2,
        "28d Synthetic Baseline",
        "• synthetic_gen.py (seed=2026)\n• 8 DMAs x 28d = 224 rows\n• Marked is_synthetic = True\n• Starter 17 rows untouched\n• night_flow < inflow / 24",
        header_bg="#0d9488",
    )
    draw_card(
        2.0,
        11.5,
        15.0,
        11.2,
        "Scenarios & Gatekeeper",
        "• Scenario A: Billing Spike\n• Scenario B: Report Flood\n• Scenario C: Stale/Offline Feed\n• Scenarios D, E & B+C Tie\n• samples/invalid_ingest.csv",
        header_bg="#d97706",
    )

    # --- COLUMN 2: INGEST & SQLITE ---
    draw_card(
        20.0,
        35.5,
        13.5,
        15.5,
        "Schema & Quirk Loader",
        "• Draft 2020-12 JSON Schema\n• DMA Foreign-Key Validator\n• '|' flags -> JSON array\n• 'null' string -> SQL NULL\n• Gazetteer DMA lookup\n• PII Regex Scrubber",
        header_bg="#0284c7",
    )
    draw_card(
        20.0,
        19.5,
        13.5,
        13.2,
        "SQLite Operational DB",
        "• PRAGMA journal_mode = WAL\n• dma_metrics & telemetry_state\n• ground_truth_tag quarantined\n• Atomic baseline_snapshot.db\n• cases & case_audit_log",
        header_bg="#1e293b",
    )
    draw_card(
        20.0,
        7.5,
        13.5,
        9.2,
        "Rejection Audit Log",
        "• ingest_rejections table\n• 6/6 invalid_ingest.csv caught\n• Structured WARN JSON log",
        bg="#fff1f2",
        border="#fda4af",
        header_bg="#e11d48",
    )

    # --- COLUMN 3: 4 INTELLIGENCE ROLES ---
    draw_card(
        37.0,
        42.0,
        19.0,
        9.2,
        "Role 1: Temporal & NRW (36%)",
        "• 28d Median/MAD + CUSUM + Slope\n• Cached sklearn IsolationForest\n• Leak vs Billing Batch (<0 loss) vs Heat",
        header_bg="#0284c7",
    )
    draw_card(
        37.0,
        30.8,
        19.0,
        9.2,
        "Role 2: Hydraulic & WO Stress (22%)",
        "• Pressure drop deficit & persistence\n• Sensor feed_status & staleness lag\n• Open WO age (WO-8831 13d) & SLA",
        header_bg="#d97706",
    )
    draw_card(
        37.0,
        19.6,
        19.0,
        9.2,
        "Role 3: Citizen NLP (17%)",
        "• BN / EN / Banglish concept mapper\n• 6h char_wb TF-IDF + Cosine Dedup\n• 'Mirpur' ambiguity -> needs_review",
        header_bg="#7c3aed",
    )
    draw_card(
        37.0,
        8.4,
        19.0,
        9.2,
        "Role 4: Impact & Crew Ranker (25%)",
        "• Haversine proximity to Hospitals/Clinics\n• Volumetric NRW loss band (kL/day)\n• Shift crew fit (only CREW-N1 free)",
        header_bg="#059669",
    )

    # --- COLUMN 4: FUSION, GUARDRAILS & FALLBACK ---
    draw_card(
        59.5,
        33.5,
        18.0,
        17.7,
        "Multi-Signal Fusion Policy",
        "• Combines all 4 role signals -> Rank\n• Scenario B Conflict: Report burst vs\n  flat SCADA -> verification_first=True\n• Scenario C Degraded: Per-DMA stale/\n  offline -> LOW confidence + timestamps\n• Emits confidence & review_required",
        header_bg="#0f172a",
    )
    draw_card(
        59.5,
        19.2,
        18.0,
        12.0,
        "Responsible AI Guardrails",
        "• auto_dispatch = False (Human-owned)\n• Zero theft / illegal-use claims\n• Zero auto-shutoff or billing edits\n• Metric-bound EN & Bangla (BN) alerts",
        bg="#ecfdf5",
        border="#6ee7b7",
        header_bg="#047857",
    )
    draw_card(
        59.5,
        7.5,
        18.0,
        9.5,
        "Resilience & Fallback",
        "• Role outage -> reweight active roles\n• Fallback Heuristic Ranker mode\n• Last-good queue snapshot cache",
        bg="#fffbeb",
        border="#fde68a",
        header_bg="#b45309",
    )

    # --- COLUMN 5: FASTAPI, STREAMLIT & MONITORING ---
    draw_card(
        81.0,
        36.5,
        17.0,
        14.7,
        "FastAPI REST Backend (:8000)",
        "• /api/v1/priorities & /dma/{id}\n• /api/v1/map (GeoJSON + clusters)\n• /api/v1/cases & /{id}/audit\n• /api/v1/scenarios/{A..E,B+C}/replay\n• 25-client load test: 0.00% errors",
        header_bg="#0284c7",
    )
    draw_card(
        81.0,
        20.5,
        17.0,
        13.5,
        "Streamlit Command UI (:8501)",
        "• Strict REST via API_BASE_URL\n• Ranked Queue + GIS Folium Map\n• 28d Plotly + Bangla Alert Cards\n• Human Case Lifecycle + Audit Export\n• Scenario Switcher & Chaos Toggles",
        header_bg="#0369a1",
    )
    draw_card(
        81.0,
        7.5,
        17.0,
        10.7,
        "Observability & Docker",
        "• GET /api/v1/health & /api/v1/logs\n• GET /metrics (Prometheus format)\n• PII-redacted JSON logging\n• docker compose up --build (CPU)",
        header_bg="#334155",
    )

    # --- ARROWS ---
    # Sources -> Loader
    draw_arrow(17.3, 45.0, 19.7, 44.0)
    draw_arrow(17.3, 31.0, 19.7, 39.5, color="#0d9488")
    draw_arrow(17.3, 17.5, 19.7, 36.5, color="#d97706")

    # Loader -> DB & Rejections (curved cleanly through margin so zero lines cross cards)
    draw_arrow(26.7, 35.0, 26.7, 33.2, color="#1e293b")
    draw_arrow(19.7, 37.5, 19.7, 13.5, color="#e11d48", style="--", rad=0.18)

    # DB -> 4 Roles
    for ry in (46.5, 35.4, 24.2, 13.0):
        draw_arrow(33.8, 26.5, 36.7, ry, color="#475569")

    # 4 Roles -> Fusion
    for ry in (46.5, 35.4, 24.2, 13.0):
        draw_arrow(56.3, ry, 59.2, 41.5, color="#0284c7")

    # Fallback <-> Fusion -> Guardrails
    draw_arrow(68.5, 17.4, 68.5, 19.0, color="#b45309", style="--")
    draw_arrow(68.5, 33.2, 68.5, 31.6, color="#047857")

    # Fusion & Guardrails -> FastAPI
    draw_arrow(77.8, 42.5, 80.7, 44.0, color="#0f172a")
    draw_arrow(77.8, 25.5, 80.7, 40.5, color="#047857")

    # FastAPI <-> Streamlit & Observability
    draw_arrow(89.5, 36.2, 89.5, 34.4, color="#0284c7")
    draw_arrow(87.0, 34.4, 87.0, 36.2, color="#0369a1")
    draw_arrow(89.5, 20.2, 89.5, 18.6, color="#334155", style="--")

    # Footer caption
    ax.text(
        50,
        2.6,
        "Guardrail Invariants:  No Theft Verdicts  |  No Autonomous Valve Shutoff or Billing Edits  |  Low Confidence Cap on Stale/Offline Feeds  |  Human Case Ownership Required",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#047857",
    )

    plt.tight_layout(pad=0.6)
    fig.savefig(docs_dir / "architecture_diagram.png", dpi=220, facecolor=fig.get_facecolor())
    fig.savefig(docs_dir / "architecture_diagram.svg", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    stats = export_synthetic_dataset()
    render_architecture_diagram()
    print("Exported synthetic dataset:", stats)
    print("Rendered docs/architecture_diagram.png and docs/architecture_diagram.svg")
