"""Serving-safe monthly batch scoring (including unlabeled June 2016 scoring).

Strictly never consults `product_targets` or records after `cutoff_month`.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from .baselines import ProbabilityCalibrator
from .contracts import (
    build_product_candidates,
    validate_recommendations,
    validate_snapshots,
)
from .features import build_point_in_time_features
from .ranking import rank_scored_candidates


def score_cutoff_batch(
    snapshots: pd.DataFrame,
    products: Sequence[str],
    model: Any,
    *,
    cutoff_month: str | pd.Period,
    calibrator: ProbabilityCalibrator | None = None,
    k: int = 7,
    run_id: str = "batch_score",
    model_version: str = "v0",
    data_version: str = "unknown",
) -> pd.DataFrame:
    """Score eligible candidates at `cutoff_month` for `target_month = cutoff_month + 1`.

    Works identically for offline evaluation cutoffs and unlabeled production/June 2016
    scoring (`cutoff_month="2016-05"` -> `target_month="2016-06"`), never reading future
    snapshots or target labels.
    """
    cutoff_period = pd.Period(str(cutoff_month), freq="M")
    normalized = validate_snapshots(snapshots, products)
    # Hard serving barrier: never inspect snapshots > cutoff_month.
    history_le_cutoff = normalized.loc[normalized["month"] <= cutoff_period].copy()

    candidates = build_product_candidates(history_le_cutoff, products, cutoff_month=cutoff_period)
    if candidates.empty:
        return rank_scored_candidates(candidates, k=k, products=products)

    features = build_point_in_time_features(history_le_cutoff, products, cutoff_month=cutoff_period)
    scoring_frame = candidates.merge(
        features,
        on=["customer_id", "cutoff_month"],
        how="left",
        validate="many_to_one",
    )

    raw_scores = model.predict_scores(scoring_frame)
    scoring_frame["model_score"] = raw_scores

    calibrated_col: str | None = None
    if calibrator is not None:
        if not getattr(model, "outputs_probability", False):
            raise ValueError("Cannot apply ProbabilityCalibrator to a non-probabilistic ranker model")
        scoring_frame["calibrated_probability"] = calibrator.transform(
            raw_scores, products=scoring_frame["product_id"].astype(str).to_numpy()
        )
        calibrated_col = "calibrated_probability"

    ranked = rank_scored_candidates(
        scoring_frame,
        k=k,
        products=products,
        run_id=run_id,
        model_version=model_version,
        data_version=data_version,
        score_col="calibrated_probability" if calibrated_col else "model_score",
        calibrated_col=calibrated_col,
    )
    validate_recommendations(ranked, history_le_cutoff, products, k=k)
    return ranked
