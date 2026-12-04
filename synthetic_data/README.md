# Extended 28-Day Synthetic Baseline & Map Geometry Dataset (`synthetic_data/`)

Per Section 12 of the NeuraHack 2026 Problem Statement (*"You are required to extend the history (generated or public data, clearly labelled) so your temporal baselines cover a meaningful window, and to document that in your data note"*), this directory contains the **standalone exported synthetic datasets** generated deterministically by [`backend/ingest/synthetic_gen.py`](../backend/ingest/synthetic_gen.py) (`seed = 2026`).

---

## Files Included

| File | Rows / Features | Description |
| :--- | :---: | :--- |
| [`dma_metrics_28d_synthetic_only.csv`](./dma_metrics_28d_synthetic_only.csv) | **224 rows** (`8 DMAs × 28 days`) | Pure generated 28-day pre-history per DMA, explicitly marked `is_synthetic=True` and `record_source=synthetic_baseline`. |
| [`dma_metrics_combined_baseline.csv`](./dma_metrics_combined_baseline.csv) | **241 rows** (`224` synthetic + `17` starter) | Complete merged baseline showing all `17` original `Data_Pack/samples/dma_metrics.csv` rows **100% unchanged** (`is_synthetic=False`, `record_source=starter_pack`) alongside the `224` synthetic rows (`is_synthetic=True`). |
| [`dma_boundaries_extended_8dmas.geojson`](./dma_boundaries_extended_8dmas.geojson) | **8 GeoJSON Features** | Combines the `2` official polygons from `Data_Pack/samples/dma_boundaries.geojson` (`is_synthetic_geometry: false`) with `6` approximate octagonal centroid zone polygons (`is_synthetic_geometry: true`) for full 8-DMA map coverage. |

---

## Generation Summary & Verified Invariants

1. **Zero `ground_truth_tag` Leakage:** Anchored strictly to each DMA's earliest non-`billing_batch` starter timestamp (`2025-10-31` to `2025-11-27` for the 3 multi-day DMAs; `2025-11-03` to `2025-11-30` for the 5 single-day DMAs).
2. **Bangladesh Ward Seasonality:** Models Friday/Saturday weekend commercial demand dips (`-4.0%` in `MOT` Motijheel Commercial) vs. residential ward demand (`+2.0%`) with bounded Gaussian variation.
3. **100% Schema & Physical Compliance:** Every row passes `Data_Pack/schemas/dma_metrics.schema.json` validation and preserves `night_flow_kl_h < inflow_kl / 24.0` and `metered_consumption_kl >= 0`.
4. **Reproduce Command:**
   ```bash
   python3 scripts/export_submission_assets.py
   ```
5. **Full Methodology & Limitations:** See [`docs/DATA_NOTE.md`](../docs/DATA_NOTE.md).
