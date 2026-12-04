# Data Methodology, Augmentation & Limitations Note (`DATA_NOTE.md`)

## 1. Starter Dataset & Synthetic Nature

All identifiers, zone codes (`GUL`, `DHN`, `MDP`, `UTT`, `JTR`, `BRD`, `MOT`), coordinates, polygons, and readings in `Data_Pack/` are **100% synthetic** and do not represent real WASA assets or customer records. Because absolute flow ratios vary across synthetic District Metering Areas (DMAs), all anomaly detection in our platform compares each DMA strictly against **its own historical baseline** rather than global absolute thresholds.

---

## 2. Deterministic 28-Day Synthetic Baseline Extension (`is_synthetic=True`)

Starter `Data_Pack/samples/dma_metrics.csv` contains **17 rows** across **8 DMAs** (`4` days from `2025-11-28` to `2025-12-01` for `DMA-GUL-014`, `DMA-DHN-003`, and `DMA-MDP-007`; `1` day on `2025-12-01` for `DMA-JTR-002`, `DMA-UTT-011`, `DMA-BRD-005`, `DMA-MOT-012`, and `DMA-MDP-019`).

To support robust temporal baselines (median/MAD z-scores, tabular CUSUM, drift slope, and `IsolationForest`), [`backend/ingest/synthetic_gen.py`](../backend/ingest/synthetic_gen.py) generates **28 days of pre-history per DMA (`8 × 28 = 224` rows)**:

1. **Original Starter Rows Preserved Unchanged:** All `17` starter rows remain untouched in SQLite with `is_synthetic = 0` (`False`) and `record_source = 'starter_pack'`.
2. **Explicit Labelling:** Every generated row is marked `is_synthetic = 1` (`True` in Python/API/UI) and `record_source = 'synthetic_baseline'`, and rendered with **dashed trajectories** in the Streamlit 28-day Plotly charts versus **solid markers** for observed/scenario rows.
3. **Zero `ground_truth_tag` Dependence:** Each DMA's 28-day pre-history (`earliest_starter_ts - 28 days` through `earliest_starter_ts - 1 day`) is anchored solely to its earliest clean (`ok`, non-`billing_batch`) starter observation—never inspecting `ground_truth_tag`.
4. **Seasonality & Physical Invariants (`seed = 2026`):**
   - Models Bangladesh Friday/Saturday weekend patterns (`-4.0%` daytime consumption dip in commercial `MOT` Motijheel vs. `+2.0%` residential uptick in residential wards).
   - Adds bounded Gaussian variation (`σ = 1.2%` consumption, `σ = 5.5%` baseline apparent loss, `σ = 1.8%` overnight minimum flow).
   - Strictly enforces `metered_consumption_kl >= 0`, `inflow_kl > metered_consumption_kl`, and **`night_flow_kl_h < inflow_kl / 24.0`** on every generated row, and validates every generated record against `Data_Pack/schemas/dma_metrics.schema.json`.
   - On `DMA-GUL-014`, the `2025-12-01` starter night flow (`21.5 kL/h`) sits at **`+18.1%`** above its 28-day baseline median (`~18.2 kL/h`), matching the problem statement's reference uplift.

### Approximate Map Geometry Labelling
`Data_Pack/samples/dma_boundaries.geojson` supplies official polygons for **2 of 8 DMAs** (`DMA-GUL-014` and `DMA-MDP-007`, stored with `has_official_polygon = 1`). For the remaining **6 DMAs**, [`backend/ingest/loader.py`](../backend/ingest/loader.py) generates octagonal zone boundaries scaled by `pipe_km_est` around `(centroid_lat, centroid_lon)` in a separate `generated_geometry_json` column (`has_official_polygon = 0`), rendered with dashed strokes and labelled *"Approximate Centroid Zone"* in map popups.

---

## 3. `ground_truth_tag` Quarantine & Offline Self-Test (`holdout_injection.csv`)

- **Strict Production Quarantine:** `dma_metrics.ground_truth_tag` is stored solely for offline validation. `fetch_dma_metrics_df(..., include_quarantined_ground_truth=False)` strips `ground_truth_tag` before Role 1 (`role_temporal.py`), Fusion (`fusion_policy.py`), or FastAPI (`GET /api/v1/dma/{dma_id}`) ever see the dataframe. Automated unit tests assert `ground_truth_tag` is absent from API responses.
- **Partial Holdout Validation:** [`DataPackLoader.ingest_holdout_injection()`](../backend/ingest/loader.py) tests `samples/holdout_injection.csv` in an isolated in-memory database, completing the omitted `metered_consumption_kl`, `inflow_kl`, and `data_quality_flags=['estimated']` fields from each DMA's baseline anchor and confirming `DMA-BRD-005` (`night_flow=14.2` vs `8.5`) triggers suspected physical leak detection while `DMA-UTT-011` (`11.1` vs `11.2`) stays normal.

---

## 4. Data Quirk Normalization & `invalid_ingest.csv` Gatekeeper Logging

[`backend/ingest/loader.py`](../backend/ingest/loader.py) normalizes CSV quirks prior to Draft 2020-12 JSON Schema + foreign-key validation:
- Pipe-separated `data_quality_flags` (`stale|estimated`) → JSON array `["stale", "estimated"]`.
- Literal string `"null"` in nullable fields (`work_orders.assignee_role` on `WO-9100`, `WO-9155`) → `None` (`SQL NULL`).
- Missing `dma_id_hint` in `citizen_reports` → resolved via `landmark_gazetteer.csv` pipe-separated Bangla/English/Banglish aliases.

When `Data_Pack/samples/invalid_ingest.csv` is ingested (`POST /api/v1/ingest/test-invalid`), **all 6/6 malformed rows are rejected (`accepted_rows = 0`)** and logged with PII redaction to `ingest_rejections`:

| CSV Line | Raw Fault in `invalid_ingest.csv` | Logged `error_code` |
| :---: | :--- | :--- |
| **2** | `metered_consumption_kl = -50.0` (`< minimum 0`) | `SCHEMA_MINIMUM_VIOLATION` |
| **3** | `ts = "not-a-timestamp"` | `INVALID_DATETIME_FORMAT` |
| **4** | `dma_id = "DMA-XXX-999"` (absent from `dma_master`) | `UNKNOWN_DMA_ID_FK` |
| **5** | `data_quality_flags = "unknown_flag"` | `SCHEMA_ENUM_VIOLATION` |
| **6** | `metered_consumption_kl = "abc"` | `NUMERIC_PARSE_ERROR` |
| **7** | `dma_id = ""` (empty required field) | `REQUIRED_FIELD_MISSING` |

---

## 5. False-Positive Catalog & Disentanglement Signatures

| Potential False Positive | Signature in Telemetry | Platform Handling |
| :--- | :--- | :--- |
| **Billing-Cycle Batch Posting** (`DMA-DHN-003` Nov 30; Scenario A `DMA-JTR-002`) | `metered_consumption_kl` spikes while `inflow_kl` and `night_flow_kl_h` remain flat, driving `apparent_loss_kl < 0`. | Classified as `billing_batch_artifact`; physical leak score suppressed (`<= 0.08`); routed to day-shift Meter Audit (`CREW-D3`), never night leak crews. |
| **Hot-Weather Demand Surge** (`DMA-MDP-007` Nov 29) | Daytime `inflow_kl` and `metered_consumption_kl` rise together while `night_flow_kl_h` and `apparent_loss_kl` remain steady. | Classified as `heat_demand_surge` (non-leak). When layered atop elevated night flow (Scenario D), emits a `multi_cause_leak_and_demand` narrative. |
| **Viral Social Complaint Repost Flood** (Scenario B `DMA-DHN-003`) | Burst of duplicate/similar posts within 6h while DMA night flow, apparent loss, and pressure sensors stay flat. | 6h `char_wb(3,5)` TF-IDF cosine deduplication + `log1p` viral damping; Fusion flags conflict (`verification_first=True`, `review_required=True`) and lowers hydraulic certainty. |
| **Ambiguous Multi-DMA Landmarks** (e.g., standalone `'Mirpur'` / `'মিরপুর'`) | Umbrella zone name spans both `DMA-MDP-007` (Mirpur-10) and `DMA-MDP-019` (Mirpur-12). | Never guessed; `resolved_dma_id = None` and `needs_review = True` surfaced in operator warnings. |

---

## 6. Key Assumptions & Honest Limitations

1. **Daily Volumetric Resolution:** `dma_metrics` provides daily aggregates plus minimum overnight flow (`night_flow_kl_h`). Sub-hourly transient bursts between midnight readings rely on `pressure_events` and `citizen_reports` until the next daily meter roll-up.
2. **Boundary Valve Integrity:** Apparent loss (`inflow_kl - metered_consumption_kl`) assumes DMA boundary valves remain closed; a partially open boundary valve between adjacent DMAs can mimic night-flow drift and requires physical step-testing / acoustic verification.
3. **Approximate Zone Polygons:** Map polygons for 6 of the 8 DMAs are radial centroid approximations for visualization only and must not be used for street-main excavation routing.
4. **Verification Before Excavation:** Acoustic pinpointing (`CREW-N1`) or field pressure checks are always recommended prior to excavation (`CREW-N2`) to prevent dry holes.
