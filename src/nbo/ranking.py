"""Deterministic ranking and Gold `recommendation_scores` construction."""
from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from .contracts import GOLD_RECOMMENDATION_SCORES_COLS, _normalize_month_series


def rank_scored_candidates(
    scored_candidates: pd.DataFrame,
    *,
    k: int = 7,
    products: Sequence[str] | None = None,
    run_id: str = "local_run",
    model_version: str = "v0",
    data_version: str = "synthetic_v0",
    score_col: str = "model_score",
    calibrated_col: str | None = None,
    reason_code_col: str | None = None,
) -> pd.DataFrame:
    """Rank eligible candidates deterministically into Gold `recommendation_scores`.

    Ordering: `score_col DESC`, tie-broken by `product_id ASC`.
    Never fills with ineligible items; customers with 0 eligible candidates produce 0 rows.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    if scored_candidates.empty:
        return pd.DataFrame(columns=list(GOLD_RECOMMENDATION_SCORES_COLS))

    df = scored_candidates.copy()
    if "month" in df.columns and "cutoff_month" not in df.columns:
        df = df.rename(columns={"month": "cutoff_month"})
    if "product" in df.columns and "product_id" not in df.columns:
        df = df.rename(columns={"product": "product_id"})

    required = ["customer_id", "cutoff_month", "product_id", score_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"scored_candidates missing required columns: {missing}")

    df["cutoff_month"] = _normalize_month_series(df["cutoff_month"])

    if products is not None:
        unknown = set(df["product_id"].dropna()) - set(products)
        if unknown:
            raise ValueError(f"unknown products in scored_candidates: {sorted(unknown)}")

    if "state_at_cutoff" in df.columns and not df["state_at_cutoff"].eq(0).all():
        raise ValueError("ineligible row with state_at_cutoff != 0 cannot be ranked")
    if "eligible" in df.columns and not df["eligible"].eq(True).all():
        raise ValueError("ineligible row with eligible != True cannot be ranked")

    key_cols = ["customer_id", "cutoff_month", "product_id"]
    if df[key_cols].isna().any().any() or df.duplicated(key_cols).any():
        raise ValueError("invalid or duplicate candidate keys")

    if df[score_col].isna().any() or not df[score_col].map(
        lambda x: math.isfinite(float(x))
    ).all():
        raise ValueError(f"nonfinite values in {score_col}")

    df["model_score"] = df[score_col].astype(float)
    df["target_month"] = df["cutoff_month"] + 1
    df["eligible"] = True
    df["run_id"] = run_id
    df["model_version"] = model_version
    df["data_version"] = data_version
    df["calibrated_probability"] = (
        df[calibrated_col].astype(float) if calibrated_col and calibrated_col in df.columns else pd.NA
    )
    df["reason_code"] = (
        df[reason_code_col] if reason_code_col and reason_code_col in df.columns else pd.NA
    )

    ordered = df.sort_values(
        ["customer_id", "cutoff_month", "model_score", "product_id"],
        ascending=[True, True, False, True],
    ).copy()
    ordered["rank"] = ordered.groupby(["customer_id", "cutoff_month"], sort=False).cumcount() + 1
    ordered = ordered.loc[ordered["rank"] <= k].reset_index(drop=True)
    return ordered[list(GOLD_RECOMMENDATION_SCORES_COLS)]
