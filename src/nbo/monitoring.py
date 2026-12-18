"""Monthly monitoring: PSI (train-fitted bins), missingness drift, score & coverage stability.

Thresholds are illustrative defaults to be calibrated on historical baseline variance
during human recertification — never treated as universal legal/production limits.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_PSI_EPSILON = 1e-6


def compute_psi(
    expected_train: Sequence[float] | np.ndarray,
    actual_current: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    epsilon: float = DEFAULT_PSI_EPSILON,
    warn_threshold: float = 0.10,
    alert_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute Population Stability Index (PSI) with bin edges defined strictly on train."""
    exp = np.asarray(expected_train, dtype=float)
    act = np.asarray(actual_current, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        raise ValueError("expected_train and actual_current must have finite observations")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(exp, quantiles)
    edges = np.unique(raw_edges)
    if len(edges) < 2:
        return {
            "psi": 0.0,
            "status": "OK",
            "epsilon": epsilon,
            "n_bins_effective": 1,
            "expected_n": int(len(exp)),
            "actual_n": int(len(act)),
            "note": "constant_train_distribution",
        }
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_counts / len(exp), epsilon, None)
    act_pct = np.clip(act_counts / len(act), epsilon, None)
    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    if psi_val >= alert_threshold:
        status = "ALERT"
    elif psi_val >= warn_threshold:
        status = "WARN"
    else:
        status = "OK"

    return {
        "psi": psi_val,
        "status": status,
        "epsilon": epsilon,
        "n_bins_effective": int(len(edges) - 1),
        "expected_n": int(len(exp)),
        "actual_n": int(len(act)),
        "thresholds_note": "illustrative_defaults_calibrate_with_history",
    }


def build_monitoring_monthly_rows(
    *,
    train_scores: Sequence[float] | np.ndarray,
    current_scores: Sequence[float] | np.ndarray,
    ranked_df: pd.DataFrame,
    catalog_products: Sequence[str],
    train_features: pd.DataFrame | None = None,
    current_features: pd.DataFrame | None = None,
    monitored_cols: Sequence[str] = ("owned_count_t", "owned_delta_1m", "null_product_count_t"),
    run_id: str,
    target_month: str,
    model_id: str,
    data_kind: str,
    label_matured: bool = False,
) -> pd.DataFrame:
    """Build structured rows for Gold `monitoring_monthly` and Power BI FactMonitoringMonthly."""
    rows: list[dict[str, Any]] = []
    cur_arr = np.asarray(current_scores, dtype=float)

    psi_info = compute_psi(train_scores, cur_arr)
    rows.append(
        {
            "run_id": run_id,
            "data_kind": data_kind,
            "target_month": str(target_month),
            "model_id": model_id,
            "metric_name": "score_psi_vs_train",
            "metric_value": psi_info["psi"],
            "alert_status": psi_info["status"],
            "label_matured": label_matured,
        }
    )

    for q_label, q_val in (("score_p10", 0.10), ("score_p50", 0.50), ("score_p90", 0.90)):
        rows.append(
            {
                "run_id": run_id,
                "data_kind": data_kind,
                "target_month": str(target_month),
                "model_id": model_id,
                "metric_name": q_label,
                "metric_value": float(np.quantile(cur_arr, q_val)) if len(cur_arr) else 0.0,
                "alert_status": "OK",
                "label_matured": label_matured,
            }
        )

    # Coverage & top-1 concentration
    n_catalog = len(set(catalog_products))
    if not ranked_df.empty and n_catalog > 0:
        coverage = ranked_df["product_id"].nunique() / n_catalog
        top1 = ranked_df.loc[ranked_df["rank"] == 1, "product_id"]
        top1_share = float(top1.value_counts(normalize=True).iloc[0]) if not top1.empty else 0.0
    else:
        coverage = 0.0
        top1_share = 0.0

    rows.append(
        {
            "run_id": run_id,
            "data_kind": data_kind,
            "target_month": str(target_month),
            "model_id": model_id,
            "metric_name": "catalog_coverage_at_k",
            "metric_value": float(coverage),
            "alert_status": "WARN" if coverage < 0.25 else "OK",
            "label_matured": label_matured,
        }
    )
    rows.append(
        {
            "run_id": run_id,
            "data_kind": data_kind,
            "target_month": str(target_month),
            "model_id": model_id,
            "metric_name": "rank1_max_product_share",
            "metric_value": top1_share,
            "alert_status": "WARN" if top1_share > 0.85 else "OK",
            "label_matured": label_matured,
        }
    )

    # Feature missingness drift
    if train_features is not None and current_features is not None:
        for col in monitored_cols:
            if col in train_features.columns and col in current_features.columns:
                tr_null = float(train_features[col].isna().mean())
                cur_null = float(current_features[col].isna().mean())
                delta_null = cur_null - tr_null
                rows.append(
                    {
                        "run_id": run_id,
                        "data_kind": data_kind,
                        "target_month": str(target_month),
                        "model_id": model_id,
                        "metric_name": f"null_rate_delta_{col}",
                        "metric_value": delta_null,
                        "alert_status": "ALERT" if abs(delta_null) > 0.10 else "OK",
                        "label_matured": label_matured,
                    }
                )

    return pd.DataFrame(rows)
