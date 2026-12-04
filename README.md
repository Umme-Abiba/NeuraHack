# NeuraHack 2026 — Water Loss & Leak Prioritization Command Platform

> **Build. Fuse. Prioritize. Deploy. Observe.**  
> **100% CPU-Only Stack:** FastAPI + SQLite (WAL) + `scikit-learn`/`pandas`/`networkx` + Streamlit (`plotly` + `folium`) + Docker Compose.

An intelligent, human-in-the-loop **Non-Revenue Water (NRW) & Leak Prioritization Command Platform** built for municipal water utility control rooms (e.g., WASA in Bangladesh). It fuses four distinct CPU-friendly intelligence roles across imperfect telemetry streams, detects signal conflicts and stale/offline sensor feeds without false certainty, generates metric-bound **English & Bangla (`বাংলা`)** operator alerts, and enforces human case ownership with an immutable audit trail.

---

## 1. System Architecture (`ingest → roles → fusion → app → monitoring`)

![Architecture Diagram](./docs/architecture_diagram.png)

```mermaid
flowchart LR
    subgraph DataPack["Data_Pack & Scenario Streams"]
        S1["samples/*.csv + dma_boundaries.geojson"]
        S2["28-Day Synthetic Baseline (is_synthetic=True)"]
        S3["scenarios/ (A, B, C, D, E & B+C)"]
        S4["invalid_ingest.csv (Schema Gatekeeper Test)"]
    end

    subgraph Ingest["Validated Ingestion Layer (backend/ingest/)"]
        NORM["CSV Quirk Normalizer & PII Scrubber\n('|' flags, 'null' strings, gazetteer lookup)"]
        VAL["Draft 2020-12 JSON Schema + DMA FK Check"]
        REJ[("ingest_rejections\n+ Structured Warn Log")]
    end

    subgraph DB["SQLite Operational Store (WAL Mode)"]
        SQLITE[("nrw_platform.db\n(dma_master, dma_metrics,\ndma_telemetry_state, reports,\nWOs, crews, sites, cases,\ncase_audit_log)")]
        SNAP["Baseline Snapshot + Last-Good Queue Cache"]
    end

    subgraph Roles["4 Distinct CPU-Only Intelligence Roles (backend/intelligence/)"]
        R1["Role 1: Temporal & NRW (role_temporal.py)\n28d Median/MAD, CUSUM, Slope, IsolationForest,\nLeak vs Billing Batch vs Heat Disentangler"]
        R2["Role 2: Hydraulic & WO (role_hydraulic.py)\nPressure Events, Sensor Stale/Offline Lag,\nOpen Work-Order Age & SLA Urgency"]
        R3["Role 3: Citizen NLP (role_nlp.py)\nBN/EN/Banglish Gazetteer, 'Mirpur' Ambiguity Guard,\n6h char_wb TF-IDF Cosine Deduplication"]
        R4["Role 4: Impact & Crew Ranker (role_ranker.py)\nHaversine Hospital/Clinic Exposure, NRW kL/d,\nShift Crew Capacity (CREW-N1 Free)"]
    end

    subgraph Fusion["Fusion Policy, Resilience & Guardrails"]
        FP["FusionPolicyEngine (fusion_policy.py)\nConflict Handling (Scenario B Verify-First),\nPer-DMA Stale/Offline Low-Confidence Caps (Scenario C)"]
        FB["Resilience Fallback (fallback.py)\nSingle-Role Outage Reweighting &\nDeterministic Heuristic Fallback Ranker"]
        GR["Safety Guardrails\nauto_dispatch=False, Zero Theft Verdicts,\nMetric-Bound EN + Bangla (বাংলা) Alerts"]
    end

    subgraph App["Operator Application & Observability"]
        API["FastAPI Backend (:8000)\nREST Endpoints + CORS"]
        UI["Streamlit Command Center (:8501)\nQueue, Folium Map, Plotly 28d, Cases, Replay Lab"]
        MON["Observability\n/api/v1/health, Prometheus /metrics,\n/api/v1/logs (PII-Redacted JSON)"]
    end

    S1 & S2 & S3 & S4 --> NORM --> VAL
    VAL -- "Rejected (6/6 invalid_ingest)" --> REJ
    VAL -- "Accepted (ground_truth quarantined)" --> SQLITE
    SQLITE <--> SNAP
    SQLITE --> R1 & R2 & R3 & R4
    R1 & R2 & R3 & R4 --> FP
    FB --> FP --> GR --> API
    API <--> UI
    API & REJ & FP --> MON
```

---

## 2. Quickstart — Reproducible Deployment (`docker compose up`)

### Prerequisites
- Docker & Docker Compose v2+ (CPU-only; no GPU or external API keys required)

### Launch With One Command
```bash
docker compose up --build -d
```

- `api` (`python:3.11-slim`) mounts `./Data_Pack:/app/Data_Pack:ro`, persists SQLite in the `sqlite_data` volume, seeds all 8 baseline files + 28-day synthetic history on startup, and exposes a native `HEALTHCHECK` on `http://localhost:8000/api/v1/health`.
- `ui` (`python:3.11-slim`) waits for `api` (`condition: service_healthy`) and launches Streamlit headlessly (`--server.headless=true`) pointing strictly to `API_BASE_URL=http://api:8000`.

### Confirm Health & Open Command Center
```bash
curl -s http://localhost:8000/api/v1/health | python3 -m json.tool
```
- **Streamlit Operator Command Center:** http://localhost:8501
- **FastAPI OpenAPI / Swagger Docs:** http://localhost:8000/docs
- **Prometheus Metrics:** http://localhost:8000/metrics

---

## 3. Local Development, Testing & Load Test

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt -r frontend/requirements.txt

# 2. Run full automated test suite (ingest, 4 roles, Scenarios B/C/B+C/E, FastAPI, cases, guardrails)
.venv/bin/pytest -v

# 3. Start FastAPI backend (Terminal 1)
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 4. Start Streamlit Command Center (Terminal 2)
.venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501

# 5. Run 25-client concurrent async httpx load test (writes docs/LOAD_TEST_REPORT.md)
.venv/bin/python scripts/load_test.py --spawn-local --concurrency 25 --priorities-requests 450
```

---

## 4. Documented REST API Summary

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/v1/health` | Component status for SQLite DB, global ingest feed, all 4 AI roles, and `active_scenario`. |
| `GET /metrics` | Prometheus exposition metrics (`nrw_http_requests_total`, `nrw_ingest_rejections_total`, `nrw_fusion_runs_total`, `nrw_degraded_dmas`, `nrw_case_transitions_total`). |
| `GET /api/v1/logs` | Recent PII-redacted structured `system_events` and `ingest_rejections`. |
| `POST /api/v1/resilience/config` | Fault-injection toggles: disable specific roles, force fallback ranker, or simulate read-only DB snapshot. |
| `GET /api/v1/priorities` | Runs 4 roles + fusion + guardrails across all 8 DMAs; returns ranked queue, `CREW-N1` shift capacity, and supports `?simulate_role_failure=temporal` or `?force_fallback=true`. |
| `GET /api/v1/dma/{dma_id}` | 28d synthetic + observed time-series (`ground_truth_tag` excluded), 4-role breakdown, conflict notes, alternatives, and **English + Bangla (`বাংলা`)** alerts. |
| `GET /api/v1/map` | GeoJSON `FeatureCollection` (official + labelled approximate polygons), critical sites, and deduplicated 6h citizen report clusters. |
| `POST /api/v1/scenarios/reset` | Fast atomic restore from clean baseline SQLite snapshot. |
| `POST /api/v1/scenarios/{id}/replay` | Replays `A`, `B`, `C`, `D`, `E`, or `B+C` combined from `Data_Pack/scenarios/`. |
| `POST /api/v1/ingest/test-invalid` | Runs `Data_Pack/samples/invalid_ingest.csv` and returns all `6/6` logged rejections. |
| `GET /api/v1/cases` | Lists human-owned investigation cases (`?dma_id=...&status=...`). |
| `POST /api/v1/cases` | Opens a human-owned case with mandatory `owner_name`, `owner_role`, and optional crew (`CREW-N1`). |
| `PATCH /api/v1/cases/{case_id}` | Transitions status (`assigned → acknowledged → in_progress → resolved/closed/escalated`) or records NRW Analyst false-positive verdict + appends immutable `case_audit_log` entry. |
| `GET /api/v1/cases/{case_id}/audit` | Returns full chronological `case_audit_log` history for JSON/CSV export. |

---

## 5. Judge Deliverables & Documentation Index

- **[`docs/architecture_diagram.png`](./docs/architecture_diagram.png) & [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md)** — High-resolution Architecture Diagram (`PNG` + `SVG` + Mermaid walkthrough)
- **[`synthetic_data/`](./synthetic_data/)** — Exported 28-day synthetic baseline CSVs (`dma_metrics_28d_synthetic_only.csv`, `dma_metrics_combined_baseline.csv`) and extended 8-DMA GeoJSON boundaries
- **[`PLAN.md`](./PLAN.md)** — Architecture & rubric design blueprint
- **[`docs/DATA_NOTE.md`](./docs/DATA_NOTE.md)** — 28-day synthetic baseline method (`is_synthetic=True`), `ground_truth_tag` quarantine, `invalid_ingest.csv` rejection log, false-positive catalog, and limitations
- **[`docs/RESPONSIBLE_DESIGN.md`](./docs/RESPONSIBLE_DESIGN.md)** — Human-in-the-loop ownership boundaries, zero theft-verdict policy, zero auto-shutoff policy, PII scrubbing, and stale/offline confidence caps
- **[`docs/LOAD_TEST_REPORT.md`](./docs/LOAD_TEST_REPORT.md)** — Measured 25-client concurrent `httpx` load-test latency (`p50`/`p95`/`p99`), throughput (RPS), and error rate
- **[`docs/DEMO_RUNBOOK.md`](./docs/DEMO_RUNBOOK.md)** — Step-by-step live judge walkthrough (Baseline, Scenario B, Scenario C, B+C tie-breaker, Scenario E closure, invalid ingest, and fault injection)
