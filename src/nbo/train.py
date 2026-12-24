"""Fair temporal training, ablation, isolated calibration, and optional MLflow tracking.

Supports:
- B0: Conditional eligible acquisition popularity
- B1: Behavioral-segment popularity with global fallback
- B2: Logistic One-vs-Rest with full 1/3/6m PIT windows + train-only co-occurrence
- B2_possession: Ablation of B2 using ownership & recency only (no 1/3/6m windows)
- C1: LightGBM binary global pair model (optional dependency: lightgbm)
- C2: XGBoost binary global pair model (optional dependency: xgboost)
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import gc
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .baselines import (
    DEFAULT_BEHAVIORAL_FEATURES,
    LogisticOneVsRestBaseline,
    PopularityBaseline,
    ProbabilityCalibrator,
    SegmentedPopularityBaseline,
)
from .contracts import validate_recommendations
from .labels import build_observable_actual_map
from .metrics import mapk
from .ranking import rank_scored_candidates


POSSESSION_ONLY_FEATURES: tuple[str, ...] = (
    "owned_count_t",
    "known_product_count_t",
    "null_product_count_t",
    "history_months_observed",
    "tenure_since_first_seen_months",
    "has_prior_acquisition",
    "months_since_last_acquisition",
    "months_since_last_exit",
)

SUPPORTED_MODELS: tuple[str, ...] = ("B0", "B1", "B2", "B2_possession", "C1", "C2")


@dataclass
class GradientBoostedPairModel:
    """Global customer-product binary GBDT model (C1 LightGBM or C2 XGBoost).

    Uses the exact same behavioral + ownership features as B2, plus `product_id`
    encoding. Products with zero positives in train fall back transparently to B0.
    """

    backend: str
    products: tuple[str, ...]
    feature_cols: tuple[str, ...] = DEFAULT_BEHAVIORAL_FEATURES
    seed: int = 42
    n_estimators: int = 100
    max_depth: int = 5
    learning_rate: float = 0.08
    n_jobs: int = 2
    model_name: str = field(init=False)
    outputs_probability: bool = True
    fallback_: PopularityBaseline = field(default_factory=PopularityBaseline, init=False)
    unsupported_products_: set[str] = field(default_factory=set, init=False)
    pipeline_: Pipeline | None = field(default=None, init=False)
    input_columns_: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.backend == "lightgbm":
            self.model_name = "C1"
        elif self.backend == "xgboost":
            self.model_name = "C2"
        else:
            raise ValueError(f"Unsupported GBDT backend: {self.backend!r}")

    def fit(self, train_df: pd.DataFrame, y: pd.Series | np.ndarray) -> "GradientBoostedPairModel":
        y_arr = np.asarray(y, dtype=int)
        if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
            raise ValueError(f"{self.model_name} requires both classes in training data")

        self.fallback_ = PopularityBaseline().fit(train_df, y_arr)
        support = (
            pd.DataFrame({"product_id": train_df["product_id"].astype(str), "y": y_arr})
            .groupby("product_id")["y"]
            .sum()
        )
        self.unsupported_products_ = set(self.products) - set(support.index[support > 0])

        numeric_cols = [c for c in self.feature_cols if c in train_df.columns] + [
            f"own_{p}" for p in self.products if f"own_{p}" in train_df.columns
        ]
        self.input_columns_ = ["product_id", *numeric_cols]

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "product",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                    ["product_id"],
                ),
                (
                    "numeric",
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    numeric_cols,
                ),
            ]
        )

        if self.backend == "lightgbm":
            from lightgbm import LGBMClassifier

            clf: Any = LGBMClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                num_leaves=24,
                learning_rate=self.learning_rate,
                random_state=self.seed,
                n_jobs=self.n_jobs,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
        else:
            from xgboost import XGBClassifier

            clf = XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.seed,
                n_jobs=self.n_jobs,
                tree_method="hist",
                eval_metric="logloss",
            )

        self.pipeline_ = Pipeline([("pre", preprocessor), ("classifier", clf)])
        self.pipeline_.fit(self._model_input(train_df), y_arr)
        return self

    def _model_input(self, df: pd.DataFrame) -> pd.DataFrame:
        """Model columns with numeric features as float32 (memory: the matrix is half of float64).

        XGBoost bins on float32 internally, so its trees are unchanged; LightGBM bins the
        float32-rounded values. Applied identically at fit and predict time.
        """
        frame = df[self.input_columns_]
        numeric = self.input_columns_[1:]
        return frame.astype({c: np.float32 for c in numeric})

    def predict_scores(self, eval_df: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.model_name} must be fitted before predict_scores")
        probs = self.pipeline_.predict_proba(self._model_input(eval_df))[:, 1].astype(float)
        if self.unsupported_products_:
            mask = eval_df["product_id"].astype(str).isin(self.unsupported_products_).to_numpy()
            if mask.any():
                probs[mask] = self.fallback_.predict_scores(eval_df.loc[mask])
        return np.clip(probs, 1e-7, 1.0 - 1e-7)


def build_model(model_code: str, products: Sequence[str], *, seed: int = 42) -> Any:
    """Factory creating a fresh unfitted model instance for fair comparison."""
    prod_tuple = tuple(products)
    if model_code == "B0":
        return PopularityBaseline(model_name="B0")
    if model_code == "B1":
        return SegmentedPopularityBaseline(min_segment_support=25, model_name="B1")
    if model_code == "B2":
        return LogisticOneVsRestBaseline(
            products=prod_tuple,
            feature_cols=DEFAULT_BEHAVIORAL_FEATURES,
            use_cooccurrence=True,
            seed=seed,
            model_name="B2",
        )
    if model_code == "B2_possession":
        return LogisticOneVsRestBaseline(
            products=prod_tuple,
            feature_cols=POSSESSION_ONLY_FEATURES,
            use_cooccurrence=False,
            seed=seed,
            model_name="B2_possession",
        )
    if model_code == "C1":
        return GradientBoostedPairModel(backend="lightgbm", products=prod_tuple, seed=seed)
    if model_code == "C2":
        return GradientBoostedPairModel(backend="xgboost", products=prod_tuple, seed=seed)
    raise ValueError(f"Unknown model code {model_code!r}; expected one of {SUPPORTED_MODELS}")


@dataclass
class CalibratedArtifact:
    """Frozen pair of fitted model + isolated calibrator."""

    model_code: str
    model: Any
    calibrator: ProbabilityCalibrator

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_scores(df)

    def predict_calibrated(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(df)
        return self.calibrator.transform(raw, products=df["product_id"].astype(str).to_numpy())


def run_temporal_experiments(
    *,
    dataset: pd.DataFrame,
    snapshots: pd.DataFrame,
    targets_df: pd.DataFrame,
    products: Sequence[str],
    validation_months: Sequence[pd.Period],
    calibration_month: pd.Period,
    model_codes: Sequence[str],
    k: int = 7,
    seed: int = 42,
    calibration_method: str = "sigmoid",
) -> tuple[dict[str, CalibratedArtifact], pd.DataFrame, str, pd.DataFrame, pd.DataFrame]:
    """Run expanding-window temporal validation, select candidate champion, refit, and calibrate.

    Strictly forbids any rows with `target_month > calibration_month` from entering this stage.
    Returns `(fitted_artifacts, validation_table, candidate_champion, refit_train_df, cal_df)`.
    """
    observed = dataset["observed"].eq(True)
    # Memory: reuse the frame when every row is observed; `.loc[mask]` already returns a new frame.
    obs = dataset if bool(observed.all()) else dataset.loc[observed]
    del observed
    if obs.empty:
        raise ValueError("No observed rows available for temporal experiments")
    if obs["target_month"].max() > calibration_month:
        raise ValueError(
            f"Sealed-test barrier violated: received target_month {obs['target_month'].max()} "
            f"> calibration_month {calibration_month}"
        )

    val_records: list[dict[str, Any]] = []
    for val_month in validation_months:
        train_fold = obs.loc[obs["target_month"] < val_month]
        val_fold = obs.loc[obs["target_month"] == val_month]
        if train_fold.empty or val_fold.empty:
            continue

        actual_val = build_observable_actual_map(snapshots, targets_df, target_month=val_month)
        observable_cids = {cid for cid, _ in actual_val}
        val_eval_rows = val_fold.loc[val_fold["customer_id"].astype(str).isin(observable_cids)]
        del val_fold

        for code in model_codes:
            t0 = time.monotonic()
            model = build_model(code, products, seed=seed)
            model.fit(train_fold, train_fold["y"].astype(int))
            scores = model.predict_scores(val_eval_rows)

            ranked = rank_scored_candidates(
                val_eval_rows.assign(model_score=scores),
                k=k,
                products=products,
                run_id=f"val_{val_month}",
                model_version=code,
                data_version="validation",
            )
            validate_recommendations(ranked, snapshots, products, k=k)
            preds = {
                (str(cid), cut): grp["product_id"].tolist()
                for (cid, cut), grp in ranked.groupby(["customer_id", "cutoff_month"])
            }
            val_map = mapk(actual_val, preds, k=k)
            val_records.append(
                {
                    "model": code,
                    "train_max_target_month": str(train_fold["target_month"].max()),
                    "validation_target_month": str(val_month),
                    "train_pairs": int(len(train_fold)),
                    "n_queries": int(len(actual_val)),
                    "map_at_k": float(val_map),
                    "k": int(k),
                    "seconds": float(time.monotonic() - t0),
                }
            )
            # Memory: one fitted model at a time.
            del model, scores, ranked, preds
            gc.collect()
        del train_fold, val_eval_rows, actual_val
        gc.collect()

    if not val_records:
        raise ValueError("No non-empty validation folds were produced")

    validation_df = pd.DataFrame(val_records)
    # Deterministic selection by mean validation MAP@K (tie-broken alphabetically by model name)
    mean_scores = validation_df.groupby("model")["map_at_k"].mean().sort_index()
    candidate_champion = str(mean_scores.idxmax())

    # Refit strictly on months < calibration_month, then calibrate on isolated calibration_month
    refit_train = obs.loc[obs["target_month"] < calibration_month]
    cal_df = obs.loc[obs["target_month"] == calibration_month]
    del obs
    gc.collect()
    if refit_train.empty or cal_df.empty:
        raise ValueError("Refit training or isolated calibration split is empty")

    fitted_artifacts: dict[str, CalibratedArtifact] = {}
    for code in model_codes:
        model = build_model(code, products, seed=seed)
        model.fit(refit_train, refit_train["y"].astype(int))
        cal_raw = model.predict_scores(cal_df)
        calibrator = ProbabilityCalibrator(method=calibration_method, per_product=False).fit(
            cal_raw,
            cal_df["y"].astype(int).to_numpy(),
            products=cal_df["product_id"].astype(str).to_numpy(),
        )
        fitted_artifacts[code] = CalibratedArtifact(
            model_code=code, model=model, calibrator=calibrator
        )
        del model, cal_raw
        gc.collect()

    return fitted_artifacts, validation_df, candidate_champion, refit_train, cal_df
