# NeuraHack 2026 — Water Loss & Leak Prioritization Command Platform (`PLAN.md`)

> ** Motto:** *Build. Fuse. Prioritize. Deploy. Observe.*  
> **Compute Constraint:** 100% CPU-only (`scikit-learn`, `pandas`, `numpy`, `scipy`) — zero GPU or external paid LLM dependencies required.  
> **Stack:** FastAPI + SQLite (WAL mode) + `scikit-learn`/`pandas` + Streamlit (Folium + Plotly) + Docker Compose.

---

## 1. Executive Summary & Rubric Alignment Matrix

City water utilities (such as WASA in Bangladesh) face high Non-Revenue Water (NRW) under tight crew capacity and imperfect, asynchronous signals: rising overnight minimum flow, pressure drops, aging work orders, billing-batch jumps, and bursty multilingual citizen complaints (Bangla, English, and Banglish).

This plan defines a modular, observable, human-in-the-loop **Water Loss & Leak Prioritization Command Platform** engineered to satisfy every mandatory requirement and maximize all 100 rubric points:

| Evaluation Dimension | Weight | Architectural Coverage in This Plan |
| :--- | :---: | :--- |
| **1. Intelligence & Fusion** | **25** | **4 distinct CPU-friendly roles** (`TemporalNRWRole`, `HydraulicStressRole`, `CitizenNLPRole`, `ImpactRankerRole`) that each emit structured signals affecting final rank; dedicated **Fusion Policy Layer** resolving conflicts (e.g., Scenario B viral report flood vs. flat SCADA) and emitting `confidence` (`0.00–1.00` + `low`/`medium`/`high`) and `review_required`. |
| **2. Operator App & Case Workflow** | **20** | Streamlit Command Center backed strictly by FastAPI REST endpoints: ranked queue with visible factor breakdown, DMA GeoJSON + synthesized ward zone map, grounded EN + Bangla evidence explanations, alternatives considered, and human-owned case lifecycle (`open → assigned → in_progress → closed / escalated`) with immutable `case_audit_log` & export. |
| **3. Data Ingest & Scenarios** | **15** | Schema-validated ingest (`jsonschema` + Pydantic) for all 8 entity types + GeoJSON; handles all CSV quirks (`\|` flags, `"null"` strings, missing `dma_id_hint`); rejects & logs all 6 malformed rows in `samples/invalid_ingest.csv`; extends starter data into a labelled 28-day baseline; replays **Scenarios A–E** (with dedicated one-click & CLI support for **B**, **C**, and **B+C tie-breaker**). |
| **4. Resilience & Safe Behavior** | **15** | Per-DMA degraded mode on `stale`/`offline` pressure feeds (Scenario C); deterministic `FallbackHeuristicRanker` when ML models fail; single-role outage graceful degradation ("fuse remaining 3 roles + surface gap"); cached read-only snapshot on DB lock; strict lexical & policy guardrails (**no theft verdicts, no valve/shutoff/billing automation, capped confidence on stale data**). |
| **5. Deployment, Observability & Load Test** | **15** | Single-command `docker compose up --build` (`api` + `ui` containers); `/api/v1/health`, Prometheus `/metrics`, and structured JSON logs (`ingest`, `fusion`, `cases`, `rejections`); `httpx`/async load-test suite reporting RPS, p50/p95/p99 latency, and error rates under concurrency. |
| **6. Documentation & Problem Understanding** | **10** | Architecture diagrams, `docs/DATA_NOTE.md` (baseline extension methodology, `ground_truth_tag` quarantine, limitations), `docs/RESPONSIBLE_DESIGN.md` (human review boundaries, false-positive catalog), `docs/LOAD_TEST_REPORT.md`, and live demo runbook. |

---

## 2. Clean System Architecture & Repository Layout

### 2.1 High-Level Data & Control Flow (`ingest → roles → fusion → app → monitoring`)

```mermaid
flowchart LR
    subgraph Sources["Data_Pack & Replay Streams"]
        S1["samples/*.csv + dma_boundaries.geojson"]
        S2["28-Day Baseline Generator (labelled)"]
        S3["scenarios/ (A, B, C, D, E)"]
        S4["invalid_ingest.csv / Live API"]
    end

    subgraph Ingest["Ingestion & Validation Layer"]
        NORM["CSV/JSON Normalizer & PII Redactor"]
        VAL["JSON Schema + DMA FK Validator"]
        REJ[("ingest_rejections\n+ JSON Error Log")]
    end

    subgraph Store["SQLite (WAL Mode)"]
        DB[("Operational Store\n(metrics, sensors, reports,\nWOs, crews, sites, cases,\ncase_audit_log)")]
        SNAP["Last-Good Queue Snapshot Cache"]
    end

    subgraph Roles["4 Distinct Intelligence Roles (CPU-Only)"]
        R1["Role 1: Temporal & NRW Anomaly\n(28d Baseline, CUSUM, Huber Slope,\nIsolationForest, Artifact Disentangler)"]
        R2["Role 2: Hydraulic & WO Stress\n(Pressure Deficit, Sensor Freshness,\nWO Age/SLA Calibrated Model)"]
        R3["Role 3: Multilingual Citizen NLP\n(BN/EN/Banglish Gazetteer, TF-IDF\nCosine Dedup, Spatiotemporal Cluster)"]
        R4["Role 4: Constrained Impact Ranker\n(Critical Sites Haversine, NRW kL/d,\nCrew Shift Fit, HistGBR + Fallback)"]
    end

    subgraph Fusion["Fusion Policy & Guardrail Engine"]
        FP["Conflict & Agreement Policy\n(Verification-First, Degraded Caps,\nRole-Outage Reweighting)"]
        GR["Safety Guardrails\n(No Theft Claims, No Auto-Dispatch,\nStale Confidence Cap, Grounded EN/BN)"]
    end

    subgraph App["FastAPI + Streamlit Command Platform"]
        API["FastAPI REST Backend (:8000)\n/priorities, /cases, /ingest, /scenarios"]
        UI["Streamlit Operator App (:8501)\nQueue, Map, Evidence, Cases, Replay"]
        OBS["Observability\n/health, /metrics, Structured Logs"]
    end

    S1 & S2 & S3 & S4 --> NORM --> VAL
    VAL -- "Invalid" --> REJ
    VAL -- "Valid (ground_truth quarantined)" --> DB
    DB --> R1 & R2 & R3 & R4
    R1 & R2 & R3 & R4 --> FP --> GR --> API
    API --> SNAP
    API <--> UI
    API & REJ & FP --> OBS
```

### 2.2 Why Streamlit + FastAPI Over Monolithic Script or Heavy SPA
- **Strict Decoupling:** Streamlit (`frontend/`) never queries SQLite directly; all reads, case state transitions, scenario replays, and fault-injection toggles flow through documented FastAPI endpoints (`backend/`). This guarantees that API load testing (`GET /api/v1/priorities`, `POST /api/v1/ingest/...`) exercises the real production path.
- **High-Density Control Room UX:** Streamlit + `streamlit-folium` (GeoJSON polygons, critical site markers, report clusters) + `plotly` (28-day night-flow vs. inflow/consumption & apparent loss charts) delivers an interactive operator console rapidly with zero Node/Webpack build fragility inside Docker.

### 2.3 Planned Directory Structure

```text
Nurahack-2026/
├── PLAN.md
├── README.md                          # One-command setup, API docs, demo guide
├── docker-compose.yml                 # Reproducible launch: api (:8000) + ui (:8501)
├── Data_Pack/                         # Original read-only organizer dataset (untouched)
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                    # FastAPI app, lifespan bootstrap, middleware
│   │   ├── config.py                  # Env-based settings (no hardcoded secrets)
│   │   ├── db/
│   │   │   ├── connection.py          # SQLite WAL connection pool + snapshot fallback
│   │   │   ├── models.sql             # DDL for all operational, case, audit & log tables
│   │   │   └── repository.py          # Typed data access layer
│   │   ├── ingest/
│   │   │   ├── normalizer.py          # Quirks handler (pipe flags, 'null', PII redaction)
│   │   │   ├── validator.py           # Strict Data_Pack/schemas/*.schema.json + FK checks
│   │   │   ├── baseline_generator.py  # Deterministic 28-day history extension (labelled)
│   │   │   ├── loader.py              # Baseline seed, CSV/JSON ingest, state reset
│   │   │   └── scenario_runner.py     # Scenarios A, B, C, D, E + B&C combined replay
│   │   ├── intelligence/
│   │   │   ├── contracts.py           # Pydantic outputs: RoleSignal, FusedRecommendation
│   │   │   ├── roles/
│   │   │   │   ├── temporal_nrw.py    # Role 1: CUSUM, Huber trend, IsolationForest, artifacts
│   │   │   │   ├── hydraulic_stress.py# Role 2: Pressure events, WO age/SLA, feed health
│   │   │   │   ├── citizen_nlp.py     # Role 3: BN/EN/Banglish gazetteer, TF-IDF dedup/cluster
│   │   │   │   └── impact_ranker.py   # Role 4: Critical sites, crew shift fit, HistGBR + fallback
│   │   │   ├── fusion_policy.py       # Multi-signal fusion, conflict matrix, confidence caps
│   │   │   ├── explainability.py      # Metric-bound EN & Bangla alert templates + alternatives
│   │   │   └── guardrails.py          # Lexical & policy safety assertions
│   │   ├── cases/
│   │   │   └── service.py             # Assign -> Ack/In-Progress -> Resolve/Escalate + Audit
│   │   ├── observability/
│   │   │   ├── logger.py              # Structured JSON logging + ring buffer for UI
│   │   │   └── metrics.py             # Prometheus counters/histograms + /health status
│   │   └── api/
│   │       ├── routes_priorities.py   # Ranked queue, DMA detail, role breakdown
│   │       ├── routes_cases.py        # Case CRUD, transitions, false-positive notes, export
│   │       ├── routes_ingest.py       # CSV/JSON ingest, invalid_ingest test, scenario replay
│   │       └── routes_system.py       # /health, /metrics, resilience fault-injection toggles
├── frontend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── streamlit_app.py               # Multi-tab Operator Command Center (Queue/Map, Inspector, Cases, Replay/Obs)
├── scripts/
│   ├── validate_offline.py            # Offline evaluation using ground_truth_tag & holdout_injection.csv
│   └── load_test.py                   # Concurrent API load test -> latency/error report
├── tests/
│   ├── test_ingest_and_quirks.py      # Verifies all 6 invalid_ingest.csv rejections & schema edge cases
│   ├── test_roles_and_fusion.py       # Verifies 4 roles, Scenario B conflict, Scenario C stale cap
│   └── test_guardrails_and_cases.py   # Verifies zero theft language, no auto-dispatch, audit trail
└── docs/
    ├── DATA_NOTE.md                   # Baseline extension math, assumptions, limitations
    ├── RESPONSIBLE_DESIGN.md          # Human review boundaries, guardrails, false-positive guide
    ├── LOAD_TEST_REPORT.md            # Concurrency, p50/p95/p99 latencies, throughput, error rate
    └── DEMO_RUNBOOK.md                # Step-by-step live demo script (Baseline, B, C, B+C, E, Resilience)
```

---

## 3. SQLite Schema & Data State Management

SQLite runs with `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;` so concurrent dashboard reads and API ingest writes do not block during load tests.

### 3.1 Core Tables
1. **`dma_master`**: `dma_id` (PK), `name`, `zone_code`, `centroid_lat`, `centroid_lon`, `population_est`, `pipe_km_est`, `parent_dma_id`, `geometry_geojson`, `is_generated_geometry` (`0` for `DMA-GUL-014` & `DMA-MDP-007` from `dma_boundaries.geojson`; `1` for approximate radial/Voronoi zone boundaries generated around centroids for the remaining 6 DMAs so all 8 render clearly on the map).
2. **`dma_metrics`**: `id` (PK), `dma_id` (FK), `ts` (UTC ISO-8601), `metered_consumption_kl`, `night_flow_kl_h`, `inflow_kl`, `apparent_loss_kl` (computed `inflow_kl - metered_consumption_kl`), `data_quality_flags_json` (JSON array), `is_synthetic_baseline` (`0` = original starter/scenario row, `1` = extended 28d baseline), `record_source` (`starter_pack` | `generated_28d_baseline` | `scenario_overlay` | `api_ingest`), `ground_truth_tag_quarantined` (**never queried by `intelligence/`**; accessible only to `scripts/validate_offline.py`). Unique on `(dma_id, ts, record_source)`.
3. **`dma_telemetry_state`** *(Crucial for Scenario C!)*:
   - Tracks per-DMA live operational overlay state separately from raw metric rows: `dma_id` (PK), `sensor_id`, `feed_status` (`live` | `stale` | `offline`), `last_live_at`, `active_quality_flags_json`, `flag_overlay_ts`, `global_ingest_status`.
   - When Scenario C (`pressure_feed_status.json`) is applied, `dma_metrics` retains the last known numeric readings (`metered_consumption_kl`, `night_flow_kl_h`, `inflow_kl`) and their original observation timestamp (`2025-12-01T00:00:00Z`), while `dma_telemetry_state` records `flag_overlay_ts = 2025-12-01T18:00:00Z`, `active_quality_flags_json = ["stale", "estimated"]`, and `last_live_at = 2025-12-01T14:32:00Z` (`DMA-GUL-014`) / `offline` since `10:05:00Z` (`DMA-MDP-007`).
4. **`citizen_reports`**: `report_id` (PK), `ts`, `channel`, `text`, `language_declared`, `language_detected`, `landmark`, `dma_id_hint`, `resolved_dma_id`, `location_resolution_method` (`explicit_hint` | `gazetteer_alias` | `spatial_nearest` | `ambiguous_unresolved`), `location_ambiguous` (`bool`), `lat`, `lon`, `duplicate_of`, `inferred_duplicate_of`, `cluster_id`.
5. **`work_orders`**: `wo_id` (PK), `dma_id` (FK), `opened_at`, `type`, `status`, `priority_hint`, `sla_hours_remaining`, `assignee_role`, `closed_at`, `resolution_code`, `notes`, `updated_at`.
6. **`pressure_events`**, **`critical_sites`**, **`crews`**, **`landmark_gazetteer`**: Exact schema mirrors of `Data_Pack/schemas/`.
7. **`cases`** & **`case_audit_log`** *(Human-Owned Workflow)*:
   - `cases`: `case_id` (PK, e.g. `CASE-2025-001`), `dma_id` (FK), `linked_wo_id`, `pattern_type`, `status` (`open` | `assigned` | `acknowledged` | `in_progress` | `resolved` | `closed` | `escalated`), `owner_name`, `owner_role` (`coordinator` | `crew_lead` | `nrw_analyst`), `assigned_crew_id` (FK to `crews`), `recommended_next_step`, `confidence_at_open`, `is_false_positive` (`bool`), `false_positive_reason`, `resolution_notes`, `created_at`, `updated_at`.
   - `case_audit_log`: Append-only table (`audit_id`, `case_id`, `wo_id`, `ts`, `actor`, `actor_role`, `from_status`, `to_status`, `action_type`, `details_json`) capturing both UI case transitions AND Scenario E (`work_order_update.json`) closure merges!
8. **`ingest_rejections`**: `rejection_id` (PK), `ts`, `source_file`, `entity_type`, `row_number`, `raw_payload_redacted`, `error_code`, `validation_message`.
9. **`baseline_snapshot`**: Clean SQLite backup / table copy taken immediately after loading `samples/` + 28-day extended history so operators and judges can reset to clean baseline in `<100 ms` between Scenario B, Scenario C, and combined B+C replays.

---

## 4. Data Ingestion, Quirk Normalization, `invalid_ingest` Logging & 28-Day Extension

### 4.1 Handling Every Documented Data Pack Quirk
| Quirk in `Data_Pack` | Exact Normalization & Validation Rule in `backend/app/ingest/` |
| :--- | :--- |
| `data_quality_flags` is string in CSV (`ok` or `stale\|estimated`), array in JSON Schema | Split non-empty CSV string on `\|` into `list[str]` before validating against `dma_metrics.schema.json` enum `["ok", "estimated", "stale", "interpolated", "billing_batch"]`. |
| `work_orders.csv` has literal `"null"` in `assignee_role` | Map `""`, `"null"`, `"NULL"`, `"None"` on nullable string fields to Python `None` prior to JSON Schema validation. |
| Empty numeric/optional cells in CSV (`lat`, `lon`, `ts_end`, `duplicate_of`, `dma_id_hint`, `parent_dma_id`) | Convert `""` on nullable fields to `None`; attempt `float`/`int` parsing on numeric fields and emit structured `TYPE_COERCION_ERROR` before schema check if non-numeric (catches `"abc"`). |
| Missing `dma_id` FK check in raw JSON Schema | Enforce two-phase validation: (1) Draft 2020-12 `jsonschema` check against `Data_Pack/schemas/<entity>.schema.json`, followed by (2) Referential integrity check verifying `dma_id` exists in `dma_master`! |
| `citizen_reports` noisy `language` tag & missing `dma_id_hint` / `lat` / `lon` | Keep `language` validated against `["bn", "en", "mixed"]` on ingest, then compute `language_detected` via Unicode Bengali block (`\u0980–\u09FF`) + Banglish lexicon (`pani`, `kom`, `chhap`, `nai`, `rastay`, `wasa`). Resolve missing `dma_id_hint` via `landmark_gazetteer.csv` pipe-separated `aliases` (case/punctuation normalized); if text matches multiple DMAs (e.g., `"Mirpur"` alone matches `DMA-MDP-007` and `DMA-MDP-019`) or zero aliases without coordinates, set `resolved_dma_id = None`, `location_ambiguous = True`, and surface in UI "Unresolved / Needs Triage" tray rather than guessing! |
| `ground_truth_tag` leak prevention | Stored only in `ground_truth_tag_quarantined`; unit test `test_no_ground_truth_leakage` asserts `intelligence/` modules never read or import that column. |
| PII hygiene in logs | Regex scrubber replaces phone numbers (`+?8801\d{9}`, `\b\d{10,11}\b`), emails, and national ID patterns with `[REDACTED]` before writing to `ingest_rejections` or JSON logs. |

### 4.2 Deterministic Rejection & Logging of `samples/invalid_ingest.csv`
Inspecting `Data_Pack/samples/invalid_ingest.csv` reveals **6 distinct malformed rows**—our validator deterministically rejects and logs **all 6/6** with zero valid-table contamination:
1. **Row 2 (`DMA-GUL-014`, `metered_consumption_kl = -50.0`):** Rejected with `SCHEMA_MINIMUM_VIOLATION` (`-50.0 < minimum 0`).
2. **Row 3 (`DMA-GUL-014`, `ts = "not-a-timestamp"`):** Rejected with `INVALID_DATETIME_FORMAT` (fails strict ISO-8601 UTC date-time check).
3. **Row 4 (`DMA-XXX-999`, `2025-12-02T00:00:00Z`):** Rejected with `UNKNOWN_DMA_ID_FK` (`DMA-XXX-999` matches regex pattern `^DMA-[A-Z]{3}-[0-9]{3}$` in `dma_master`, which is why pure schema checking without FK lookup would miss it—our Phase 2 FK check catches it!).
4. **Row 5 (`DMA-DHN-003`, `data_quality_flags = "unknown_flag"`):** Rejected with `SCHEMA_ENUM_VIOLATION` (`"unknown_flag"` not in allowed flag enum).
5. **Row 6 (`DMA-MDP-007`, `metered_consumption_kl = "abc"`):** Rejected with `NUMERIC_PARSE_ERROR` (`"abc"` cannot parse to `number`).
6. **Row 7 (`dma_id = ""`, `2025-12-02T00:00:00Z`):** Rejected with `REQUIRED_FIELD_MISSING` (empty `dma_id`).

All rejections are persisted in `ingest_rejections`, emitted as structured JSON `WARN` log events, increment Prometheus counter `nrw_ingest_rejected_rows_total{entity, error_code}`, and appear in the UI **Observability & Data Hygiene** panel.

### 4.3 Labelled 28-Day Historical Baseline Generator (`baseline_generator.py`)
Starter `dma_metrics.csv` has 4 days (`2025-11-28` to `2025-12-01`) for 3 DMAs (`GUL-014`, `DHN-003`, `MDP-007`) and 1 day (`2025-12-01`) for the other 5 DMAs (`JTR-002`, `UTT-011`, `BRD-005`, `MOT-012`, `MDP-019`).
- **Rule 1 (Immutability):** All 17 starter rows remain **untouched** (`is_synthetic_baseline = 0`, `record_source = 'starter_pack'`).
- **Rule 2 (28-Day Pre-History Window):** Using a fixed seed (`seed = 2026`), generate daily `T00:00:00Z` rows from `2025-11-01` through `2025-11-27` (for the 3 4-day DMAs) and `2025-11-01` through `2025-11-30` (for the 5 1-day DMAs), calibrated to each DMA's earliest clean (`ok`, non-leak, non-surge) observation:
  - Day-of-week modulation (`±2.5%` Friday/weekend residential/commercial shift, e.g., `MOT-012` Motijheel Commercial lower on Fri/Sat).
  - Bounded Gaussian noise (`σ ≈ 1.2%` on consumption/inflow, `σ ≈ 1.8%` on `night_flow_kl_h`) keeping baseline `apparent_loss = inflow_kl - metered_consumption_kl` steady and strictly preserving `0 < night_flow_kl_h < inflow_kl / 24` and `metered_consumption_kl >= 0`.
  - Explicitly marked with `is_synthetic_baseline = 1` and `record_source = 'generated_28d_baseline'`, visually distinguished on UI time-series plots (dashed historical baseline vs. solid observed window) and documented in `docs/DATA_NOTE.md`.
- **Rule 3 (`holdout_injection.csv` Self-Test):** `scripts/validate_offline.py` copies the baseline DB to an isolated temp SQLite instance, completes the partial `holdout_injection.csv` rows for `2025-12-02T00:00:00Z` (`DMA-BRD-005` `night_flow=14.2` vs `8.5` baseline; `DMA-UTT-011` `night_flow=11.1` vs `11.2` baseline) using prior-day metered consumption + `estimated` flag, and verifies that `DMA-BRD-005` triggers a high-priority suspected physical leak while `DMA-UTT-011` remains low-risk negative control.

---

## 5. Four Distinct CPU-Only Intelligence Roles

Every role lives in its own module under `backend/app/intelligence/roles/`, executes in `<25 ms` on CPU, and outputs a standardized `RoleSignal`:
- `role_name`, `status` (`ok` | `degraded` | `down`), `score` (`0.0–1.0`), `confidence` (`0.0–1.0`), `pattern_hints: list[str]`, `evidence_items: list[EvidenceItem]`, `caveats: list[str]`, `metadata: dict`.

### Role 1: Temporal & NRW Anomaly Detector (`temporal_nrw.py`)
- **Inputs:** 28-day + current `dma_metrics` time series (`night_flow_kl_h`, `inflow_kl`, `metered_consumption_kl`, `apparent_loss_kl`, `data_quality_flags`).
- **Techniques (`scikit-learn` + `scipy` + `pandas`):**
  1. **Robust 28-Day Baseline & MAD Z-Score:** Per-DMA baseline median and Median Absolute Deviation (MAD) on clean historical window (`night_flow_pct_delta`, `night_flow_z`, `apparent_loss_z`).
  2. **One-Sided Tabular CUSUM & `HuberRegressor` 4-Day Slope:** Captures persistent upward drift in minimum night flow (`DMA-GUL-014`: `+18.1%` uplift `18.2 → 21.5 kL/h`; `DMA-MDP-007`: `+56.0%` jump `15.0 → 23.4 kL/h`).
  3. **`sklearn.ensemble.IsolationForest`:** Multivariate anomaly score fitted on per-DMA standardized residuals `(night_flow_z, apparent_loss_z, night_to_inflow_ratio)` to avoid cross-DMA scale bias.
  4. **Physical vs. Non-Physical Disentanglement Matrix:**
     - *Suspected Physical Leak:* `night_flow_z >= 2.0` AND `apparent_loss_z >= 2.0` -> high `score`, estimates **NRW Loss Band (`[low_kl_day, high_kl_day]`)** from `max(excess_night_flow * 20..24, excess_apparent_loss)`.
     - *Billing-Cycle Artifact (`billing_batch`):* `'billing_batch' in flags` OR (`apparent_loss_kl < 0` AND `abs(night_flow_z) < 1.5`) -> sets `pattern_hint = "billing_batch_artifact"`, sets **physical leak score near `0.08`** so billing spikes do NOT masquerade as pipe bursts (`DMA-DHN-003` on `11-30`, Scenario A `DMA-JTR-002`).
     - *Heat / Demand Surge:* `inflow_z >= 2.0` AND `consumption_z >= 2.0` with `abs(night_flow_z) < 1.5` and flat `apparent_loss` -> sets `pattern_hint = "demand_surge_non_leak"`.
     - *Multi-Cause (Leak + Heat Demand Surge — Scenario D):* Both elevated `night_flow_z >= 2.5` + `apparent_loss_z >= 2.5` AND simultaneous jump in `metered_consumption_kl` + `inflow_kl` -> sets `pattern_hint = "multi_cause_leak_and_demand"`.

### Role 2: Hydraulic & Operational Stress Analyzer (`hydraulic_stress.py`)
- **Inputs:** `pressure_events`, `dma_telemetry_state`, `work_orders`, `dma_master.pipe_km_est`.
- **Techniques (`scikit-learn` Hybrid Calibrated Model + Domain Rules):**
  1. **Pressure Deficit & Event Persistence:** Scores active (`ts_end IS NULL`, e.g., `PE-4401` on `DMA-GUL-014` at `142 kPa`, medium) and recent (`<36h`, e.g., `PE-4402` on `DMA-MDP-007` at `128 kPa`, high) pressure anomalies relative to `160 kPa` nominal reference.
  2. **Work Order Backlog & Aging Stress:** Computes open work order age (`WO-8831` open `13.5 days` with `36h` SLA remaining on `DMA-GUL-014`; `WO-9155` open `1.5 days` with `48h` SLA on `DMA-JTR-002`; `WO-9012` on `DMA-MDP-007`). Note: `illegal_connection_review` is scored strictly as a routine administrative audit item, never a leak or theft signal.
  3. **`sklearn.linear_model.LogisticRegression` (Calibrated Stress Probability):** Combines `[pressure_deficit_norm, active_event_flag, open_leak_wo_flag, wo_age_days_norm, sla_urgency_norm, flow_per_pipe_km]` into a bounded `0.0–1.0` hydraulic/operational stress score.
  4. **Telemetry Freshness Gate:** Computes `staleness_minutes` from `dma_telemetry_state.last_live_at` vs. current evaluation clock (`2025-12-01T18:00:00Z` baseline/replay reference). Emits `freshness_factor = exp(-staleness_minutes / 180)` when `stale` and `0.25` when `offline`, passing explicit staleness caveats upstream to Fusion.

### Role 3: Multilingual Citizen Report Intelligence (`citizen_nlp.py`)
- **Inputs:** `citizen_reports` (last 72h window, emphasis on last 6h), `landmark_gazetteer`, `dma_master`, `dma_boundaries.geojson`.
- **Techniques (`scikit-learn` TF-IDF + Agglomerative Clustering + Cross-Lingual Gazetteer):**
  1. **Cross-Lingual Concept Mapping & Gazetteer Geo-Tagging:** Maps Bangla, English, and Romanized Banglish symptom phrases into canonical concepts (`NO_WATER`: `"পানি নেই"`, `"পানি আসে না"`, `"no water"`, `"line dry"`; `LOW_PRESSURE`: `"পানির চাপ কম"`, `"চাপ একদম কম"`, `"pani kom"`, `"low pressure"`, `"trickle"`; `SURFACE_WATER`: `"জলাবদ্ধতা"`, `"leak"`). Resolves missing `dma_id_hint` via exact/fuzzy `landmark_gazetteer` alias matching.
  2. **Two-Pass Deduplication & Spatiotemporal Burst Clustering:**
     - *Pass 1 (Explicit Graph):* Collapses explicit `duplicate_of` links (`RPT-1003 → RPT-1001`; `RPT-B-0002, 0003, 0008, 0010 → RPT-B-0001`).
     - *Pass 2 (Semantic + Spatiotemporal):* Fits `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` combined with normalized concept tokens (so `"ধানমন্ডি ২৭-এ পানি নেই"` and `"Dhanmondi 27 no water"` share canonical concept + landmark features!) and applies `AgglomerativeClustering(distance_threshold=0.45, metric="cosine", linkage="average")` within `(resolved_dma_id, 6h_window)`.
  3. **Viral Damping & Channel Credibility Weighting:**
     - Raw count `N_raw = 10` in Scenario B is compressed into `N_clusters` (`1–2` unique incident clusters) with logarithmic saturation `log1p(unique_non_dup_reports)` and **Channel Diversity Bonus** (`call_center` = `1.0`, `ward_booth` = `1.0`, `app` = `0.85`, `social` = `0.50`). Thus 10 rapid social reposts do **not** score 10× higher than 2 independent multi-channel reports!

### Role 4: Constrained Impact & Crew-Aware Ranker (`impact_ranker.py`)
- **Inputs:** Outputs of Roles 1–3 + `critical_sites.csv` + `crews.csv` + `work_orders.csv` + `dma_master`.
- **Techniques (`scikit-learn` `HistGradientBoostingRegressor` + Operational Constraint Solver + Deterministic Fallback):**
  1. **Critical Infrastructure Proximity (Haversine):** Calculates distance from DMA/landmark incident coordinates to `critical_sites` (`hospital` weight `1.0`, `clinic` `0.85`, `school` `0.65`), flagging e.g. `SITE-001` (*Mohammadpur Community Clinic*, `~220 m` from `DMA-GUL-014` Beribadh cluster) and `SITE-005` (*Jatrabari General Hospital*).
  2. **Crew Shift & Skill Matching (`crews.csv`):** At operational time (`2025-12-01` evening shift `16:00Z–02:00Z`), evaluates available crews (`CREW-N1` `acoustic_survey` `available`, `max_jobs_per_shift=2`, zone `GUL`; `CREW-N2` `excavation_repair` `busy`; day crews `CREW-D1..D3` `off_shift`). Scores dispatch readiness and surfaces explicit crew contention ("Only 1 night acoustic crew `CREW-N1` available — 2 slots max").
  3. **Multi-Criteria ML Impact Score + Safe Fallback:** Uses a pre-calibrated CPU `HistGradientBoostingRegressor` (trained on synthetic parametric utility scenarios documented in `DATA_NOTE.md`) over `[nrw_loss_kl_est, critical_site_score, population_exposed, sla_urgency, crew_match_score]` to emit `impact_score`. If ML service is fault-injected (`model_unavailable`), transparently falls back to `FallbackHeuristicRanker` (explicit weighted sum) and sets `fallback_mode = True` + `review_required = True`.

---

## 6. Dedicated Multi-Signal Fusion Policy & Conflict Resolution (`fusion_policy.py`)

All 4 roles feed `FusionPolicyEngine.fuse(r1, r2, r3, r4, telemetry_state)`, which produces a single transparent priority outcome per DMA.

### 6.1 Risk Pattern Taxonomy (5 Explicit Patterns — Exceeds Mandatory ≥2)
1. **`corroborated_physical_leak`**: Night-flow/NRW uplift (Role 1) + pressure drop/open WO (Role 2) and/or deduplicated citizen cluster (Role 3) — e.g., `DMA-GUL-014` & `DMA-MDP-007` in baseline.
2. **`report_surge_uncorroborated`** *(Scenario B)*: Citizen report cluster spike (Role 3) while night-flow, apparent loss, and pressure metrics remain flat (Roles 1 & 2).
3. **`billing_batch_artifact`** *(Baseline `DHN-003` Nov 30 & Scenario A `JTR-002`)*: Metered consumption jump with flat inflow/night-flow and negative apparent loss (`inflow_kl - metered_consumption_kl < 0`).
4. **`multi_cause_leak_and_demand`** *(Scenario D `MDP-007`)*: Concurrent heat-driven daytime consumption/inflow surge layered atop persistent elevated overnight minimum flow.
5. **`chronic_wo_or_Routine_watch`**: Aging open work order / minor stress without acute multi-signal leak surge.

### 6.2 Priority Score & Conflict Handling Policy
Base priority combines all 4 roles:
$$\text{BaseScore} = 0.35 \cdot S_{\text{temporal}} + 0.22 \cdot S_{\text{hydraulic}} + 0.18 \cdot S_{\text{citizen}} + 0.25 \cdot S_{\text{impact}}$$

Then **Fusion Policy Adjustments** execute explicitly and inspectably:
- **Rule F1 — Multi-Signal Corroboration Bonus:** When `S_temporal >= 0.65` AND (`S_hydraulic >= 0.55` OR `S_citizen >= 0.50`), apply `+0.10` synergy boost (corroborated physical loss).
- **Rule F2 — Scenario B Conflict (Report Flood vs. Flat SCADA):** When `S_citizen >= 0.55` AND `S_temporal < 0.25` AND `S_hydraulic < 0.30`:
  - Record explicit conflict: `"Citizen report burst conflicts with flat DMA inflow/night-flow metrics"`.
  - Apply **Verification-First Dampener** (cap priority below corroborated physical leaks that threaten clinics/hospitals so viral posts do not starve `DMA-GUL-014` or `DMA-MDP-007`, while still elevating `DMA-DHN-003` into top actionable triage).
  - Lower hydraulic leak confidence (`<= 0.48`, `medium`/`low`), set `verification_first = True`, `review_required = True`, and set `next_step = "Quick field pressure/spot check & call-back verification (do NOT dispatch excavation or tie up full acoustic survey until verified)"`.
- **Rule F3 — Billing Artifact Suppression (Scenario A):** When Role 1 detects `billing_batch_artifact` and Role 3 has no corroborating burst, damp priority (`× 0.35`), classify as `Data / Billing Batch Artifact`, set `next_step = "Queue day-shift Meter Audit Team (CREW-D3) to verify billing batch posting — no field leak crew needed"`.
- **Rule F4 — Per-DMA Stale / Offline Telemetry Degraded Mode (Scenario C):**
  - If `feed_status == "stale"` or `"stale" in active_quality_flags`: set `degraded_mode = True`, `review_required = True`, **hard-cap `confidence_score <= 0.55` (`medium`)**, freeze/annotate hydraulic component with `last_live_at` timestamp.
  - If `feed_status == "offline"`: set `degraded_mode = True`, `review_required = True`, **hard-cap `confidence_score <= 0.35` (`low`)**, surface prominent `"SENSOR OFFLINE"` warning.
- **Rule F5 — Single Role Outage Resilience:** If any role has `status == "down"`, re-normalize the remaining active role weights to sum to `1.0`, cap `confidence_score <= 0.50`, set `review_required = True`, and populate `degraded_roles: [role_name]`.

---

## 7. Scenario Replay Design (Scenarios A–E, Special Focus on B, C & B+C)

Replays can be triggered via **UI Buttons**, **REST API** (`POST /api/v1/scenarios/{scenario_id}/replay`), or **CLI** (`python -m backend.app.ingest.scenario_runner --scenario B`), plus an instant **Reset to Baseline** (`POST /api/v1/scenarios/reset`).

| Scenario | Input Files | Exact State Transformation & Expected Demo Outcome |
| :--- | :--- | :--- |
| **Baseline** | `samples/*.csv` + `dma_boundaries.geojson` + 28d generated baseline | `DMA-MDP-007` & `DMA-GUL-014` top the ranked queue (corroborated physical leak onset + critical sites + `WO-8831` open 13d on `GUL-014`, matched to night acoustic crew `CREW-N1`). `DMA-DHN-003`'s Nov 30 billing batch is historically recognized as a resolved artifact (`12-01` back to `ok`). |
| **Scenario B (Mandatory Demo)** | `citizen_reports_burst.csv` + `dma_metrics_overlay.csv` | Ingests 10 burst reports (`17:00Z–17:18Z`) on Dhanmondi 27 (`DMA-DHN-003`): 3 missing `dma_id_hint`/`lat`/`lon` are resolved via `landmark_gazetteer` (`LM-002`); explicit + TF-IDF cosine dedup collapses 10 raw posts into 1 burst cluster across `social`, `app`, and `call_center`. Intraday `18:00Z` overlay confirms `DMA-DHN-003` SCADA is flat (`night_flow=12.4`, `inflow=391.5`). **Outcome:** `DMA-DHN-003` rises into active triage with pattern `report_surge_uncorroborated`, `verification_first = True`, `review_required = True`, moderate/low leak confidence, and safe next step: *spot pressure verification*—protecting `CREW-N1` for confirmed night-flow leaks! |
| **Scenario C (Mandatory Demo)** | `pressure_feed_status.json` | Sets `global_ingest_status = "degraded"`. Updates `dma_telemetry_state`: `DMA-GUL-014` (`SNS-GUL-14A` `stale`, `last_live_at = 14:32Z`, flags `["stale", "estimated"]` at `18:00Z`), `DMA-MDP-007` (`SNS-MDP-07B` `offline`, `last_live_at = 10:05Z`, flag `["stale"]` at `18:00Z`), `DMA-DHN-003` (`live` at `18:00Z`). **Preserves** original metric values & `00:00Z` observation timestamps! **Outcome:** `GUL-014` (`medium` confidence cap `<=0.55`, 208 min lag caveat) and `MDP-007` (`low` confidence cap `<=0.35`, offline caveat) enter per-DMA degraded mode with `review_required = True` and zero false high certainty, while `DHN-003` stays `live`. |
| **Scenario B + C Tie-Breaker** | Sequential replay `B` then `C` (or `C` then `B`) on same baseline | Because `citizen_reports`/`dma_metrics` (B) and `dma_telemetry_state` (C) compose cleanly without overwriting each other, replaying B + C together shows `GUL-014` & `MDP-007` in degraded stale/offline telemetry mode AND `DHN-003` (`live` sensor!) experiencing the uncorroborated report burst—giving operators an ultra-clear comparative uncertainty view! |
| **Scenario A** | `scenario_a_billing_spike/dma_metrics_overlay.csv` | `DMA-JTR-002` at `2025-12-02` jumps to `consumption=612.0` while `inflow=462.0` (`apparent_loss = -150 kL`) and `night_flow=14.1` stays flat (`billing_batch`). Flagged as **Billing Artifact**, confidence adjusted, routed to meter audit rather than leak dispatch. |
| **Scenario D** | `scenario_d_combined_stress/dma_metrics_overlay.csv` | `DMA-MDP-007` on `12-02` & `12-03`: `night_flow` stays high (`24.1 → 24.3`) while daytime `consumption` (`562 → 598`) and `inflow` (`725 → 765`) climb together. Generates **Multi-Cause Narrative** (ongoing physical leak + daytime heat demand surge). |
| **Scenario E** | `work_order_update.json` + `dma_metrics_normalize.csv` | Merges `WO-8831` (`status="closed"`, `closed_at="2025-12-01T20:15:00Z"`, `resolution_code="leak_repaired"`) while **preserving `assignee_role="crew_lead_night"`** and logging closure in `case_audit_log`. Ingests `2025-12-02` `DMA-GUL-014` recovery (`night_flow` drops `21.5 → 18.9`, `inflow` `778 → 745`) and refreshes queue rank downward! |

---

## 8. Mandatory Guardrails & Responsible Design (`guardrails.py`)

Every API response and UI view passes through deterministic code-level guardrails:

1. **Zero Theft / Illegal-Use Verdicts:**
   - Prohibited finding vocabulary (`theft`, `stolen`, `pilferage`, `illegal user`, `fraudster`, `criminal`, `meter tampering confirmed`) is blocked by `guardrails.sanitize_explanation()`.
   - `work_orders.type == "illegal_connection_review"` is rendered strictly as `"Administrative Connection / Meter Review (Category Only — Not a Finding)"`.
   - Approved uncertainty phrasing enforced everywhere: *"suspected physical loss"*, *"unusual overnight flow pattern"*, *"report-driven suspicion — needs verification"*, *"possible billing-batch artifact"*.
2. **Zero Autonomous Shutoff, Valve Control, Dispatch, or Billing Action:**
   - The platform has **no valve/SCADA control endpoints**, **no billing mutation logic**, and **`auto_dispatch = False` globally**.
   - Every action recommendation prioritizes non-destructive verification first (e.g., *acoustic survey* or *pressure check* before *excavation*).
   - Creating or advancing a case (`assign`, `acknowledge`, `in_progress`, `resolve`, `escalate`) requires a human operator name/role and writes an immutable record to `case_audit_log`.
3. **Hard Confidence Ceiling on Stale, Offline, Missing, or Conflicting Signals:**
   - Post-fusion assertion guarantees: if `feed_status != 'live'` OR any non-`ok` `data_quality_flags` (`stale`, `estimated`, `interpolated`) OR `signal_conflict == True` OR any intelligence role is degraded/down, `confidence_level` **cannot** be `"high"` (`confidence_score` capped `<= 0.55` for `stale`/conflict and `<= 0.35` for `offline`), and `review_required` is forced to `True`.
4. **Metric-Bound Bilingual Explanations (English + Bangla):**
   - Both English and Bangla operator alerts (`explainability.py`) interpolate **only** stored database/fusion fields (`dma_id`, `landmark`, `night_flow_pct_vs_28d`, `unique_reports_6h`, `raw_reports_6h`, `wo_id`, `wo_open_days`, `nrw_band_kl_day`, `critical_site`, `staleness_min`, `recommended_next_step`). Never invents readings; explicitly lists **where signals disagree**, **alternatives considered** (with reasons rejected/deferred), and **what the human coordinator must decide**.

---

## 9. Operator Application UX (Streamlit Command Center)

The Streamlit UI (`frontend/streamlit_app.py`) supports a top-bar **Operator Role Selector** (*Control Room Coordinator*, *Crew / Leak Detection Lead*, *NRW Analyst*) and organizes workflow into 4 focused tabs:

1. **Tab 1 — Command Queue & Network Map:**
   - Global Ingest Banner (`OK` vs. `DEGRADED — Stale/Offline Feeds Detected` + Active Scenario badge + Night Crew capacity gauge: `CREW-N1 Available (1/2 slots)`).
   - Interactive **Folium Map** showing DMA polygons (`dma_boundaries.geojson` + clearly labelled approximate zone boundaries for remaining DMAs), color-coded by priority & patterned border for degraded/stale feeds, overlaid with Critical Sites (`clinic`, `hospital`, `school`) and Citizen Report clusters.
   - **Ranked Priority Queue Table** displaying Rank, DMA, Risk Pattern Badge, Priority Score + Explicit Factor Bars (`Temporal`, `Hydraulic`, `Citizen NLP`, `Impact/SLA`), NRW Loss Band (`kL/day`), Confidence Badge (`Low`/`Medium`/`High` + `Review Required`), Telemetry Freshness (`live`/`stale`/`offline`), Safe Next Step, and Case Status/Owner.
2. **Tab 2 — Evidence, Disagreement & Bilingual Alert Inspector:**
   - Deep-dive card for any selected DMA matching Section 8 of the Problem Statement:
     - *28-Day Time-Series Chart* (Plotly): `inflow_kl`, `metered_consumption_kl`, `apparent_loss_kl`, and `night_flow_kl_h` (clearly distinguishing labelled generated 28d baseline vs. observed/overlay rows).
     - *4-Role Signal Breakdown & Agreement/Conflict Matrix* (visually highlighting e.g. Scenario B Report Spike vs. Flat SCADA).
     - *Alternatives Considered Table* (e.g., Why *Acoustic Survey* over *Immediate Excavation* or *Hold*) + *Human Decision Prompt*.
     - *Copyable Grounded Alert Cards* in **English** and **Bangla (বাংলা)** bound to exact metrics.
3. **Tab 3 — Human-Owned Case Workflow & Audit Trail:**
   - Create/link case from queue item, assign `owner_name`, `owner_role`, and `assigned_crew_id` (`CREW-N1`, etc.).
   - One-click state machine transitions (`Assign → Acknowledge / In Progress → Resolve / Close` or `Escalate`) + **NRW Analyst False-Positive Documentation** toggle (e.g., documenting billing spike or viral false alarm).
   - Full `case_audit_log` timeline table + **Export Audit JSON/CSV** button.
4. **Tab 4 — Scenario Replay, Resilience Lab & Observability:**
   - **Scenario Control Deck:** One-click buttons for `Reset to Baseline`, `Replay Scenario B (Report Flood)`, `Replay Scenario C (Stale Pressure)`, `Replay B + C Combined`, `Replay Scenario A (Billing Spike)`, `Replay Scenario D (Heat + Leak)`, `Replay Scenario E (WO Closure & Recovery)`, and `Test invalid_ingest.csv Rejection`.
   - **Resilience Fault-Injection Switches:** Toggle *Disable Role 3 (One Role Down)*, *Disable ML Ranker (Trigger Fallback Ranker)*, or *Simulate DB Read-Only Snapshot* to demonstrate graceful degradation live in front of judges.
   - **Observability Console:** Live `/api/v1/health` status per role/DB, `ingest_rejections` table (showing all 6 rejected rows & reasons), structured fusion/case event log stream, and Prometheus metrics summary.

---

## 10. Deployment, Observability & Load Testing Plan

- **Reproducible Deployment (`docker-compose.yml`):**
  - `api` service: Python 3.11-slim, FastAPI + Uvicorn (`:8000`), mounts read-only `./Data_Pack:/app/Data_Pack:ro` and persistent `sqlite_data:/app/data`, auto-initializes schema, loads `samples/`, generates labelled 28d baseline, and exposes `HEALTHCHECK` on `GET /api/v1/health`.
  - `ui` service: Python 3.11-slim, Streamlit (`:8501`), `depends_on: api (service_healthy)`, configured via `API_BASE_URL=http://api:8000` (zero hardcoded secrets).
- **Observability Endpoints:**
  - `GET /api/v1/health`: Returns component status (`db`, `ingest_feed`, `role_1_temporal`, `role_2_hydraulic`, `role_3_citizen_nlp`, `role_4_impact_ranker`, `model_version`, `policy_version`).
  - `GET /metrics`: Prometheus text format (`nrw_http_requests_total`, `nrw_http_request_duration_seconds`, `nrw_ingest_valid_rows_total`, `nrw_ingest_rejected_rows_total`, `nrw_fusion_runs_total`, `nrw_degraded_dmas_gauge`, `nrw_case_transitions_total`).
- **Load Testing (`scripts/load_test.py`):**
  - Uses `asyncio` + `httpx` (and optional Locust config) against `GET /api/v1/priorities` and `POST /api/v1/ingest/citizen-reports` at **25 and 50 concurrent clients** (500+ total requests), recording throughput (req/s), p50 / p95 / p99 latencies, and HTTP error count (`0%` target), saved to `docs/LOAD_TEST_REPORT.md`.

---

## 11. Step-by-Step Implementation Sequence (Post-Plan Approval)

1. **Phase 1 — Foundation & Data Layer:** Create SQLite WAL schema, normalizer, JSON Schema + FK validator, PII scrubber, 28-day labelled baseline generator, and baseline + `invalid_ingest.csv` loader; verify with `test_ingest_and_quirks.py`.
2. **Phase 2 — 4 Intelligence Roles & Fusion Policy:** Implement Roles 1–4 (`scikit-learn`/`pandas`/`scipy`), `fusion_policy.py`, `explainability.py` (EN + Bangla), and `guardrails.py`; run `scripts/validate_offline.py` (`ground_truth_tag` + `holdout_injection.csv`).
3. **Phase 3 — Scenarios, Case Workflow & FastAPI Backend:** Implement Scenario A–E + B&C replay runner, human-owned case state machine + `case_audit_log`, fault-injection resilience modes, `/health`, and `/metrics`.
4. **Phase 4 — Streamlit Operator Command Center:** Build the 4-tab UI (Folium GeoJSON map, ranked queue, evidence/disagreement/Bangla alert inspector, case workflow, scenario & resilience lab).
5. **Phase 5 — Docker Compose, Load Test & Deliverable Docs:** Finalize `docker-compose.yml`, run full pytest suite + `scripts/load_test.py`, and write `README.md`, `docs/DATA_NOTE.md`, `docs/RESPONSIBLE_DESIGN.md`, `docs/LOAD_TEST_REPORT.md`, and `docs/DEMO_RUNBOOK.md`.
