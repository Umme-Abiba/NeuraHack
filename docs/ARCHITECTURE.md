# System Architecture (`ARCHITECTURE.md`)

> **Pipeline Flow:** `Data_Pack & 28d Synthetic Baseline → Schema & Quirk Gatekeeper → SQLite (WAL) → 4 CPU Intelligence Roles → Multi-Signal Fusion & Guardrails → FastAPI (:8000) & Streamlit (:8501) → Observability`

![System Architecture Diagram](./architecture_diagram.png)

---

## Architectural Layers

1. **Data Sources & Labelled Synthetic Extension (`Data_Pack/` + `synthetic_data/`):**
   - Ingests all 8 baseline entity types + `dma_boundaries.geojson`, extends each DMA with 28 days of deterministic baseline history (`is_synthetic=True`), and replays Scenarios A–E & combined B+C.
2. **Validated Ingestion & Quirk Normalization (`backend/ingest/loader.py`):**
   - Enforces `Data_Pack/schemas/*.schema.json` + `dma_master` foreign keys, normalizes pipe-separated `data_quality_flags` and literal `'null'` strings, resolves missing `dma_id_hint` via `landmark_gazetteer.csv` (flagging ambiguous `'Mirpur'` mentions as `needs_review`), scrubs PII, and logs rejected rows (`6/6` from `invalid_ingest.csv`) to `ingest_rejections`.
3. **Operational Store (`backend/database.py` — SQLite WAL Mode):**
   - Stores operational tables, per-DMA `dma_telemetry_state` (retaining original metric timestamps during Scenario C flag-only overlays), `cases`, and append-only `case_audit_log`, while quarantining `ground_truth_tag` away from inference.
4. **4 Distinct CPU-Only Intelligence Roles (`backend/intelligence/`):**
   - **Role 1 (`role_temporal.py`):** 28d median/MAD z-scores, positive CUSUM, drift slope, and cached `IsolationForest` disentangling physical leaks, `billing_batch` negative-loss artifacts, and heat demand surges.
   - **Role 2 (`role_hydraulic.py`):** Pressure drop severity/persistence, sensor `feed_status` & lag minutes, and open work-order age/SLA (`WO-8831` open 13d).
   - **Role 3 (`role_nlp.py`):** Multilingual Bangla/English/Banglish symptom & gazetteer mapping + 6-hour `char_wb(3,5)` TF-IDF cosine similarity deduplication.
   - **Role 4 (`role_ranker.py`):** Haversine distance to hospitals/clinics/schools, volumetric NRW loss band, and shift crew capacity (`CREW-N1` available).
5. **Multi-Signal Fusion, Resilience & Guardrails (`fusion_policy.py` + `fallback.py`):**
   - Resolves cross-role conflicts (Scenario B report flood vs. flat SCADA → `verification_first=True`), enforces per-DMA degraded low-confidence caps on stale/offline sensors (Scenario C), isolates role outages via active weight re-normalization or `FallbackHeuristicRanker`, blocks theft/shutoff claims, and generates metric-bound **English & Bangla (`বাংলা`)** alerts.
6. **Application & Observability (`backend/main.py` + `frontend/streamlit_app.py`):**
   - Decoupled FastAPI REST backend (`:8000`) + headless Streamlit Command Center (`:8501`), instrumented with `/api/v1/health`, Prometheus `/metrics`, and PII-redacted JSON `/api/v1/logs`.
