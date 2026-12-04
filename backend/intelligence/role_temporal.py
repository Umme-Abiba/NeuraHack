"""Role 1: Temporal & NRW Anomaly Detector (`role_temporal.py`).

CPU-friendly statistical & ML time-series analysis per DMA:
- 28-day robust baseline (median + MAD scale) on `night_flow_kl_h`, `apparent_loss_kl`,
  `metered_consumption_kl`, and `inflow_kl` (strictly excluding `ground_truth_tag`).
- One-sided tabular CUSUM & linear regression drift slope on overnight minimum flow.
- Multivariate outlier scoring (uses `sklearn.ensemble.IsolationForest` when installed,
  paired with standardized radial residual distance).
- Disentangles 4 physical vs. non-physical regimes:
  1. `physical_leak_suspected` (rising night flow + widening positive apparent loss)
  2. `billing_batch_artifact` (consumption jump with flat inflow/night-flow -> negative apparent loss)
  3. `heat_demand_surge` (inflow & consumption rise together while night flow & apparent loss stay flat)
  4. `multi_cause_leak_and_demand` (elevated night flow/loss + simultaneous daytime demand jump)
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from backend.ingest.synthetic_gen import fetch_dma_metrics_df
from backend.intelligence import RoleResult, clamp01

try:
    from sklearn.ensemble import IsolationForest as _SklearnIsolationForest
except ImportError:
    _SklearnIsolationForest = None


def _robust_scale(values: np.ndarray, floor: float) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    std = float(np.std(values, ddof=0))
    scale = max(floor, 1.4826 * mad, std)
    return med, scale


def _compute_cusum_positive(z_series: np.ndarray, slack: float = 0.5) -> float:
    s_pos = 0.0
    for z in z_series:
        s_pos = max(0.0, s_pos + float(z) - slack)
    return round(s_pos, 3)


_ISO_MODEL_CACHE: dict[tuple[int, float, float, float], Any] = {}


def _multivariate_anomaly_score(
    baseline_df: pd.DataFrame,
    latest_features: np.ndarray,
    scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> float:
    """Compute [0, 1] multivariate anomaly score using cached IsolationForest + radial z-norm."""
    (n_med, n_sc), (l_med, l_sc), (r_med, r_sc) = scales
    z_vec = np.array(
        [
            (latest_features[0] - n_med) / n_sc,
            (latest_features[1] - l_med) / l_sc,
            (latest_features[2] - r_med) / r_sc,
        ],
        dtype=float,
    )
    # Only positive physical-loss direction contributes strongly to radial leak anomaly
    pos_z = np.maximum(0.0, z_vec)
    radial_norm = float(np.linalg.norm(pos_z))
    radial_score = float(1.0 - np.exp(-0.28 * radial_norm))

    if _SklearnIsolationForest is not None and len(baseline_df) >= 14:
        cache_key = (len(baseline_df), round(n_med, 3), round(l_med, 3), round(r_med, 4))
        iso = _ISO_MODEL_CACHE.get(cache_key)
        if iso is None:
            hist_ratios = baseline_df["night_flow_kl_h"].to_numpy() / np.maximum(
                1.0, baseline_df["inflow_kl"].to_numpy() / 24.0
            )
            X_train = np.column_stack(
                [
                    baseline_df["night_flow_kl_h"].to_numpy(),
                    baseline_df["apparent_loss_kl"].to_numpy(),
                    hist_ratios,
                ]
            )
            iso = _SklearnIsolationForest(n_estimators=50, contamination=0.08, random_state=2026)
            iso.fit(X_train)
            _ISO_MODEL_CACHE[cache_key] = iso
        raw_df_score = float(-iso.decision_function(latest_features.reshape(1, -1))[0])
        iso_prob = clamp01(0.5 + raw_df_score * 1.8)
        return clamp01(0.65 * radial_score + 0.35 * iso_prob)

    return clamp01(radial_score)


class TemporalNRWRole:
    """Role 1: Evaluates DMA volumetric & night-flow time series against 28-day baselines."""

    ROLE_NAME = "temporal_nrw"

    def evaluate_dma(
        self,
        conn: sqlite3.Connection,
        dma_id: str,
        eval_ts: str | None = None,
    ) -> RoleResult:
        df = fetch_dma_metrics_df(conn, dma_id=dma_id, include_quarantined_ground_truth=False)
        if df.empty:
            return RoleResult(
                role_name=self.ROLE_NAME,
                dma_id=dma_id,
                status="degraded",
                score=0.0,
                confidence=0.2,
                pattern_hint="missing_metrics",
                evidence=["No DMA metric history available."],
                caveats=["DMA metrics missing; temporal NRW baseline cannot be evaluated."],
                needs_review=True,
            )

        if eval_ts is not None:
            filtered = df[df["ts"] <= eval_ts]
            if not filtered.empty:
                df = filtered.copy()

        # Fetch Scenario C flag-only overlay if present on dma_telemetry_state
        tel_row = conn.execute(
            "SELECT overlay_flags, overlay_ts FROM dma_telemetry_state WHERE dma_id = ?",
            (dma_id,),
        ).fetchone()
        overlay_flags: list[str] = (
            json.loads(tel_row["overlay_flags"]) if tel_row and tel_row["overlay_flags"] else ["ok"]
        )
        overlay_ts: str | None = tel_row["overlay_ts"] if tel_row else None

        # Partition 28-day clean baseline vs. recent observation window
        synth_df = df[df["is_synthetic"]].copy()
        obs_df = df[~df["is_synthetic"]].copy()

        if len(synth_df) >= 7:
            baseline_df = synth_df
        else:
            non_billing = df[~df["data_quality_flags"].apply(lambda fl: "billing_batch" in fl)]
            baseline_df = non_billing.iloc[:-1] if len(non_billing) > 1 else df

        base_night_med, base_night_sc = _robust_scale(
            baseline_df["night_flow_kl_h"].to_numpy(dtype=float), floor=0.28
        )
        base_loss_med, base_loss_sc = _robust_scale(
            baseline_df["apparent_loss_kl"].fillna(0.0).to_numpy(dtype=float), floor=1.8
        )
        base_cons_med, _ = _robust_scale(
            baseline_df["metered_consumption_kl"].to_numpy(dtype=float), floor=2.5
        )
        base_inflow_med, _ = _robust_scale(
            baseline_df["inflow_kl"].fillna(baseline_df["metered_consumption_kl"]).to_numpy(dtype=float),
            floor=2.5,
        )
        base_ratios = baseline_df["night_flow_kl_h"].to_numpy(dtype=float) / np.maximum(
            1.0, baseline_df["inflow_kl"].fillna(24.0).to_numpy(dtype=float) / 24.0
        )
        base_ratio_med, base_ratio_sc = _robust_scale(base_ratios, floor=0.015)

        latest = df.iloc[-1]
        cur_ts = str(latest["ts"])
        cur_cons = float(latest["metered_consumption_kl"])
        cur_night = float(latest["night_flow_kl_h"])
        cur_inflow = float(latest["inflow_kl"]) if pd.notna(latest["inflow_kl"]) else cur_cons
        cur_loss = float(latest["apparent_loss_kl"]) if pd.notna(latest["apparent_loss_kl"]) else 0.0
        row_flags: list[str] = list(latest["data_quality_flags"])

        # Combine row quality flags with any newer Scenario C flag-only overlay
        effective_flags = list(dict.fromkeys(row_flags + [f for f in overlay_flags if f != "ok"]))
        if not effective_flags:
            effective_flags = ["ok"]

        night_pct = ((cur_night - base_night_med) / max(0.5, base_night_med)) * 100.0
        night_z = (cur_night - base_night_med) / base_night_sc
        loss_delta = cur_loss - base_loss_med
        loss_z = loss_delta / base_loss_sc
        cons_pct = ((cur_cons - base_cons_med) / max(1.0, base_cons_med)) * 100.0
        inflow_pct = ((cur_inflow - base_inflow_med) / max(1.0, base_inflow_med)) * 100.0
        cur_ratio = cur_night / max(1.0, cur_inflow / 24.0)

        # Trailing non-synthetic observation window for CUSUM and multi-day slope
        recent_window = obs_df.tail(7) if not obs_df.empty else df.tail(7)
        recent_nights = recent_window["night_flow_kl_h"].to_numpy(dtype=float)
        recent_z = (recent_nights - base_night_med) / base_night_sc
        cusum_pos = _compute_cusum_positive(recent_z)

        if len(recent_nights) >= 2:
            x_idx = np.arange(len(recent_nights), dtype=float)
            slope_kl_h_day = float(np.polyfit(x_idx, recent_nights, 1)[0])
        else:
            slope_kl_h_day = 0.0

        mv_anom = _multivariate_anomaly_score(
            baseline_df,
            np.array([cur_night, cur_loss, cur_ratio], dtype=float),
            ((base_night_med, base_night_sc), (base_loss_med, base_loss_sc), (base_ratio_med, base_ratio_sc)),
        )

        # Check if there was a recent resolved billing_batch in trailing 3 observations
        prior_billing_dates: list[str] = []
        if len(obs_df) > 1:
            for _, r in obs_df.iloc[:-1].tail(3).iterrows():
                if "billing_batch" in r["data_quality_flags"] or float(r["apparent_loss_kl"] or 0.0) < 0:
                    prior_billing_dates.append(str(r["ts"])[:10])

        evidence: list[str] = []
        caveats: list[str] = []
        needs_review = False

        is_billing_artifact = ("billing_batch" in row_flags) or (
            cur_loss < 0.0 and abs(night_pct) < 10.0
        )
        is_pure_heat_surge = (
            not is_billing_artifact
            and cons_pct >= 5.5
            and inflow_pct >= 5.5
            and night_pct < 8.0
            and abs(loss_delta) <= max(7.0, 0.30 * abs(base_loss_med))
        )
        is_multi_cause = (
            not is_billing_artifact
            and night_pct >= 12.0
            and loss_z >= 2.5
            and cons_pct >= 10.0
            and inflow_pct >= 12.0
        )
        is_physical_leak = (
            not is_billing_artifact
            and not is_pure_heat_surge
            and (night_z >= 2.2 or (night_pct >= 10.0 and loss_z >= 2.0) or cusum_pos >= 4.0)
        )

        if is_billing_artifact:
            pattern_hint = "billing_batch_artifact"
            score = 0.08
            nrw_band = (0.0, 0.0)
            needs_review = True
            evidence.append(
                f"Metered consumption spiked to {cur_cons:.1f} kL (+{cons_pct:.1f}% vs 28d baseline) "
                f"while inflow stayed at {cur_inflow:.1f} kL, driving apparent loss negative ({cur_loss:.1f} kL)."
            )
            evidence.append(
                f"Overnight flow is flat at {cur_night:.1f} kL/h ({night_pct:+.1f}% vs {base_night_med:.1f} kL/h baseline) "
                "— classic billing-batch posting artifact rather than physical pipe loss."
            )
        elif is_multi_cause:
            pattern_hint = "multi_cause_leak_and_demand"
            leak_strength = clamp01(0.45 * clamp01(night_pct / 45.0) + 0.35 * mv_anom + 0.20 * clamp01(cusum_pos / 10.0))
            score = clamp01(0.60 + 0.38 * leak_strength)
            excess_night = max(0.0, cur_night - base_night_med)
            low_est = round(max(10.0, min(loss_delta * 0.85, excess_night * 16.5)), 1)
            high_est = round(max(low_est + 10.0, max(loss_delta, excess_night * 20.5)), 1)
            nrw_band = (low_est, high_est)
            evidence.append(
                f"Night flow elevated {night_pct:+.1f}% vs 28d baseline ({cur_night:.1f} vs {base_night_med:.1f} kL/h; "
                f"apparent loss {cur_loss:.1f} kL vs {base_loss_med:.1f} kL baseline)."
            )
            evidence.append(
                f"Simultaneous daytime demand surge detected: metered consumption +{cons_pct:.1f}% ({cur_cons:.1f} kL) "
                f"and inflow +{inflow_pct:.1f}% ({cur_inflow:.1f} kL) — multi-cause heat stress + physical loss."
            )
        elif is_pure_heat_surge:
            pattern_hint = "heat_demand_surge"
            score = 0.14
            nrw_band = (0.0, 5.0)
            evidence.append(
                f"Consumption (+{cons_pct:.1f}%) and inflow (+{inflow_pct:.1f}%) rose together while "
                f"night flow stayed flat ({cur_night:.1f} kL/h, {night_pct:+.1f}%) and apparent loss held steady ({cur_loss:.1f} kL)."
            )
        elif is_physical_leak:
            pattern_hint = "physical_leak_suspected"
            pct_component = clamp01(night_pct / 40.0)
            loss_component = clamp01(loss_delta / 90.0)
            cusum_component = clamp01(cusum_pos / 8.0)
            score = clamp01(0.45 + 0.25 * pct_component + 0.18 * loss_component + 0.12 * max(cusum_component, mv_anom))

            excess_night = max(0.0, cur_night - base_night_med)
            low_est = round(max(5.0, min(max(5.0, loss_delta), excess_night * 16.0)), 1)
            high_est = round(max(low_est + 8.0, max(loss_delta * 1.05, excess_night * 19.0)), 1)
            nrw_band = (low_est, high_est)

            evidence.append(
                f"Night flow {night_pct:+.0f}% vs 28d baseline ({cur_night:.1f} vs {base_night_med:.1f} kL/h; "
                f"CUSUM={cusum_pos:.1f}, slope={slope_kl_h_day:+.2f} kL/h/day)."
            )
            evidence.append(
                f"Apparent loss widened to {cur_loss:.1f} kL/day (baseline {base_loss_med:.1f} kL/day; "
                f"estimated NRW loss band {low_est:.0f}-{high_est:.0f} kL/day)."
            )
        else:
            pattern_hint = "normal_baseline"
            score = clamp01(0.05 + 0.10 * max(0.0, night_z / 2.5))
            nrw_band = (0.0, round(max(2.0, max(0.0, loss_delta)), 1))
            evidence.append(
                f"DMA metrics stable near 28d baseline: night flow {cur_night:.1f} kL/h ({night_pct:+.1f}%), "
                f"apparent loss {cur_loss:.1f} kL/day."
            )

        if prior_billing_dates:
            evidence.append(
                f"Prior billing_batch jump on {', '.join(prior_billing_dates)} already accounted for as non-leak artifact."
            )

        # Assess data quality & staleness impact on Role 1 confidence
        status = "ok"
        confidence = 0.88 if len(baseline_df) >= 20 else 0.72
        if any(f in effective_flags for f in ("stale", "estimated", "interpolated")):
            status = "degraded"
            needs_review = True
            confidence = min(confidence, 0.42 if "stale" in effective_flags else 0.55)
            caveats.append(
                f"Metric quality flags active ({'|'.join(effective_flags)})"
                + (f" as of {overlay_ts}" if overlay_ts else "")
                + f"; last observed metric row timestamp is {cur_ts}."
            )

        return RoleResult(
            role_name=self.ROLE_NAME,
            dma_id=dma_id,
            status=status,
            score=round(score, 4),
            confidence=round(confidence, 4),
            pattern_hint=pattern_hint,
            evidence=evidence,
            caveats=caveats,
            needs_review=needs_review,
            metrics={
                "last_metric_ts": cur_ts,
                "overlay_ts": overlay_ts,
                "effective_quality_flags": effective_flags,
                "current_night_flow_kl_h": cur_night,
                "baseline_28d_night_flow_kl_h": round(base_night_med, 2),
                "night_flow_pct_vs_28d": round(night_pct, 1),
                "night_flow_z": round(night_z, 2),
                "cusum_positive": cusum_pos,
                "slope_kl_h_day": round(slope_kl_h_day, 3),
                "current_apparent_loss_kl": round(cur_loss, 2),
                "baseline_28d_apparent_loss_kl": round(base_loss_med, 2),
                "consumption_pct_vs_28d": round(cons_pct, 1),
                "inflow_pct_vs_28d": round(inflow_pct, 1),
                "nrw_loss_band_kl_day": list(nrw_band),
                "multivariate_anomaly_score": round(mv_anom, 3),
            },
        )
