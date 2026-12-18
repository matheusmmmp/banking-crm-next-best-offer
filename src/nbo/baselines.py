"""Fair baseline models (B0, B1, B2) and isolated probability calibration.

All preprocessing, segment statistics, and model weights are learned strictly on the
training split of each fold. Rare/single-class products fall back transparently to
conditional baseline rates and report their support.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import CooccurrenceAffinityEncoder


DEFAULT_BEHAVIORAL_FEATURES: tuple[str, ...] = (
    "owned_count_t",
    "known_product_count_t",
    "null_product_count_t",
    "history_months_observed",
    "tenure_since_first_seen_months",
    "has_prev_1m_snapshot",
    "has_prev_3m_snapshot",
    "has_prev_6m_snapshot",
    "prev_owned_count_1m",
    "owned_delta_1m",
    "acquisitions_1m",
    "exits_1m",
    "snapshots_in_3m",
    "snapshots_in_6m",
    "owned_count_mean_3m",
    "owned_count_max_3m",
    "owned_count_mean_6m",
    "owned_count_max_6m",
    "acquisitions_3m",
    "exits_3m",
    "acquisitions_6m",
    "exits_6m",
    "has_prior_acquisition",
    "months_since_last_acquisition",
    "months_since_last_exit",
)


def _behavioral_segment_series(df: pd.DataFrame) -> pd.Series:
    """Deterministic behavioral segment based solely on ownership count & prior acquisition."""
    owned = pd.to_numeric(df["owned_count_t"], errors="coerce").fillna(0)
    tier = np.where(owned <= 0, "tier_0", np.where(owned == 1, "tier_1", np.where(owned <= 3, "tier_2_3", "tier_4p")))
    if "has_prior_acquisition" in df.columns:
        acq_flag = pd.to_numeric(df["has_prior_acquisition"], errors="coerce").fillna(0).astype(int)
        return pd.Series([f"{t}_acq{a}" for t, a in zip(tier, acq_flag)], index=df.index)
    return pd.Series(tier, index=df.index)


@dataclass
class PopularityBaseline:
    """B0: Conditional eligible acquisition frequency per product learned on train."""

    model_name: str = "b0_popularity"
    outputs_probability: bool = True
    product_rates_: dict[str, float] = field(default_factory=dict, init=False)
    global_rate_: float = field(default=0.0, init=False)
    support_table_: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)

    def fit(self, train_df: pd.DataFrame, y: pd.Series | np.ndarray) -> "PopularityBaseline":
        y_arr = np.asarray(y, dtype=float)
        self.global_rate_ = float(y_arr.mean()) if len(y_arr) else 0.0
        work = pd.DataFrame({"product_id": train_df["product_id"].astype(str), "y": y_arr})
        agg = (
            work.groupby("product_id", as_index=False)
            .agg(support_total=("y", "size"), support_positives=("y", "sum"), rate=("y", "mean"))
            .sort_values("product_id")
            .reset_index(drop=True)
        )
        self.support_table_ = agg
        self.product_rates_ = dict(zip(agg["product_id"], agg["rate"]))
        return self

    def predict_scores(self, eval_df: pd.DataFrame) -> np.ndarray:
        return (
            eval_df["product_id"]
            .astype(str)
            .map(self.product_rates_)
            .fillna(self.global_rate_)
            .to_numpy(dtype=float)
        )


@dataclass
class SegmentedPopularityBaseline:
    """B1: Popularity by behavioral segment learned on train with global B0 fallback."""

    min_segment_support: int = 50
    model_name: str = "b1_segmented_popularity"
    outputs_probability: bool = True
    global_fallback_: PopularityBaseline = field(default_factory=PopularityBaseline, init=False)
    segment_rates_: dict[tuple[str, str], float] = field(default_factory=dict, init=False)
    segment_support_: dict[tuple[str, str], int] = field(default_factory=dict, init=False)

    def fit(self, train_df: pd.DataFrame, y: pd.Series | np.ndarray) -> "SegmentedPopularityBaseline":
        self.global_fallback_ = PopularityBaseline().fit(train_df, y)
        y_arr = np.asarray(y, dtype=float)
        work = pd.DataFrame(
            {
                "segment": _behavioral_segment_series(train_df),
                "product_id": train_df["product_id"].astype(str),
                "y": y_arr,
            }
        )
        self.segment_rates_ = {}
        self.segment_support_ = {}
        for (seg, prod), grp in work.groupby(["segment", "product_id"]):
            n = int(len(grp))
            self.segment_support_[(str(seg), str(prod))] = n
            if n >= self.min_segment_support:
                self.segment_rates_[(str(seg), str(prod))] = float(grp["y"].mean())
        return self

    def predict_scores(self, eval_df: pd.DataFrame) -> np.ndarray:
        segments = _behavioral_segment_series(eval_df)
        products = eval_df["product_id"].astype(str)
        fallback_scores = self.global_fallback_.predict_scores(eval_df)
        out = np.empty(len(eval_df), dtype=float)
        for i, (seg, prod) in enumerate(zip(segments, products)):
            out[i] = self.segment_rates_.get((str(seg), str(prod)), float(fallback_scores[i]))
        return out


@dataclass
class LogisticOneVsRestBaseline:
    """B2: One-vs-Rest sklearn LogisticRegression per product (personalized within-customer).

    Each product model learns product-specific weights over behavioral features, current
    ownership indicators, and train-only co-occurrence affinity. Rare/single-class
    products fall back transparently to their B0 conditional rate with explicit logging.
    """

    products: tuple[str, ...]
    feature_cols: tuple[str, ...] = DEFAULT_BEHAVIORAL_FEATURES
    min_positives: int = 5
    use_cooccurrence: bool = True
    seed: int = 42
    c_reg: float = 1.0
    model_name: str = "b2_logistic_ovr"
    outputs_probability: bool = True
    fallback_: PopularityBaseline = field(default_factory=PopularityBaseline, init=False)
    cooc_encoder_: CooccurrenceAffinityEncoder | None = field(default=None, init=False)
    product_models_: dict[str, Pipeline] = field(default_factory=dict, init=False)
    product_status_: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    active_features_: list[str] = field(default_factory=list, init=False)

    def _prepare_matrix(self, df: pd.DataFrame, fit_cooc: bool = False, y: np.ndarray | None = None) -> pd.DataFrame:
        avail_base = [c for c in self.feature_cols if c in df.columns]
        avail_own = [f"own_{p}" for p in self.products if f"own_{p}" in df.columns]
        mat = df[avail_base + avail_own].copy()

        if self.use_cooccurrence:
            if fit_cooc:
                assert y is not None
                self.cooc_encoder_ = CooccurrenceAffinityEncoder(products=self.products).fit(df, y)
            if self.cooc_encoder_ is not None:
                cooc_df = self.cooc_encoder_.transform(df)
                mat["cooccurrence_max_lift"] = cooc_df["cooccurrence_max_lift"].to_numpy()
                mat["cooccurrence_mean_lift"] = cooc_df["cooccurrence_mean_lift"].to_numpy()
        return mat

    def fit(self, train_df: pd.DataFrame, y: pd.Series | np.ndarray) -> "LogisticOneVsRestBaseline":
        y_arr = np.asarray(y, dtype=int)
        self.fallback_ = PopularityBaseline().fit(train_df, y_arr)
        mat = self._prepare_matrix(train_df, fit_cooc=True, y=y_arr)
        self.active_features_ = list(mat.columns)
        self.product_models_ = {}
        self.product_status_ = {}

        prod_series = train_df["product_id"].astype(str).reset_index(drop=True)
        mat_reset = mat.reset_index(drop=True)

        for prod in sorted(set(self.products)):
            mask = (prod_series == prod).to_numpy()
            n_total = int(mask.sum())
            if n_total == 0:
                self.product_status_[prod] = {
                    "status": "fallback_b0",
                    "reason": "no_training_rows",
                    "support_total": 0,
                    "support_positives": 0,
                }
                continue

            sub_y = y_arr[mask]
            n_pos = int(sub_y.sum())
            n_neg = n_total - n_pos
            if n_pos < self.min_positives or n_neg == 0:
                self.product_status_[prod] = {
                    "status": "fallback_b0",
                    "reason": "insufficient_class_support",
                    "support_total": n_total,
                    "support_positives": n_pos,
                }
                continue

            sub_x = mat_reset.loc[mask, self.active_features_]
            # Drop all-NaN columns for this specific product (e.g., own_{prod} is always 0 for candidates!)
            usable_cols = [c for c in self.active_features_ if sub_x[c].notna().any()]
            pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(C=self.c_reg, max_iter=500, random_state=self.seed)),
                ]
            )
            pipe.fit(sub_x[usable_cols], sub_y)
            self.product_models_[prod] = (pipe, usable_cols)  # type: ignore[assignment]
            self.product_status_[prod] = {
                "status": "fitted_logistic",
                "reason": "ok",
                "support_total": n_total,
                "support_positives": n_pos,
                "n_features": len(usable_cols),
            }
        return self

    def predict_scores(self, eval_df: pd.DataFrame) -> np.ndarray:
        mat = self._prepare_matrix(eval_df, fit_cooc=False).reset_index(drop=True)
        prod_series = eval_df["product_id"].astype(str).reset_index(drop=True)
        scores = self.fallback_.predict_scores(eval_df).copy()

        for prod, entry in self.product_models_.items():
            pipe, usable_cols = entry  # type: ignore[misc]
            mask = (prod_series == prod).to_numpy()
            if not mask.any():
                continue
            scores[mask] = pipe.predict_proba(mat.loc[mask, usable_cols])[:, 1]
        return scores


@dataclass
class ProbabilityCalibrator:
    """Isolated post-hoc probability calibrator fit strictly on the calibration split.

    Supports Platt ('sigmoid') and 'isotonic' (with automatic fallback to sigmoid when
    sample support is below `min_isotonic_support`). Never call this on non-probabilistic
    ranker relevance scores without explicit justification.
    """

    method: str = "sigmoid"
    min_isotonic_support: int = 500
    per_product: bool = False
    min_product_positives: int = 20
    effective_method_: str = field(default="sigmoid", init=False)
    global_calibrator_: Any = field(default=None, init=False)
    product_calibrators_: dict[str, tuple[str, Any]] = field(default_factory=dict, init=False)

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def _fit_single(self, raw_probs: np.ndarray, y: np.ndarray) -> tuple[str, Any]:
        if len(np.unique(y)) < 2:
            return "constant", float(y.mean()) if len(y) else 0.0
        chosen = self.method
        if chosen == "isotonic" and len(y) < self.min_isotonic_support:
            chosen = "sigmoid"
        if chosen == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(raw_probs, y)
            return "isotonic", iso
        if chosen == "sigmoid":
            lr = LogisticRegression(C=1e6, max_iter=500)
            lr.fit(self._to_logit(raw_probs), y)
            return "sigmoid", lr
        raise ValueError(f"Unsupported calibration method: {self.method!r}")

    def _predict_single(self, mode: str, model: Any, raw_probs: np.ndarray) -> np.ndarray:
        if mode == "constant":
            return np.full(len(raw_probs), float(model), dtype=float)
        if mode == "isotonic":
            return np.asarray(model.predict(raw_probs), dtype=float)
        return model.predict_proba(self._to_logit(raw_probs))[:, 1]

    def fit(
        self,
        raw_probs: Sequence[float] | np.ndarray,
        y_true: Sequence[int] | np.ndarray,
        *,
        products: Sequence[str] | None = None,
    ) -> "ProbabilityCalibrator":
        p = np.asarray(raw_probs, dtype=float)
        y = np.asarray(y_true, dtype=int)
        if len(p) != len(y) or len(y) == 0:
            raise ValueError("raw_probs and y_true must be non-empty and same length")

        mode, cal = self._fit_single(p, y)
        self.effective_method_ = mode
        self.global_calibrator_ = (mode, cal)
        self.product_calibrators_ = {}

        if self.per_product and products is not None:
            prod_arr = np.asarray(products, dtype=str)
            for prod in sorted(set(prod_arr.tolist())):
                mask = prod_arr == prod
                sub_y = y[mask]
                if int(sub_y.sum()) >= self.min_product_positives and int((sub_y == 0).sum()) >= self.min_product_positives:
                    self.product_calibrators_[prod] = self._fit_single(p[mask], sub_y)
        return self

    def transform(
        self,
        raw_probs: Sequence[float] | np.ndarray,
        *,
        products: Sequence[str] | None = None,
    ) -> np.ndarray:
        if self.global_calibrator_ is None:
            raise RuntimeError("Calibrator must be fitted before transform")
        p = np.asarray(raw_probs, dtype=float)
        g_mode, g_cal = self.global_calibrator_
        out = self._predict_single(g_mode, g_cal, p)
        if self.per_product and products is not None and self.product_calibrators_:
            prod_arr = np.asarray(products, dtype=str)
            for prod, (mode, cal) in self.product_calibrators_.items():
                mask = prod_arr == prod
                if mask.any():
                    out[mask] = self._predict_single(mode, cal, p[mask])
        return np.clip(out, 0.0, 1.0)


def compute_reliability_curve(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute calibration reliability bins for plotting and BI/MLflow logging."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (yp >= edges[i]) & (yp <= edges[i + 1] if i == n_bins - 1 else yp < edges[i + 1])
        cnt = int(mask.sum())
        rows.append(
            {
                "bin_index": i,
                "bin_low": float(edges[i]),
                "bin_high": float(edges[i + 1]),
                "count": cnt,
                "mean_predicted_prob": float(yp[mask].mean()) if cnt else None,
                "observed_positive_rate": float(yt[mask].mean()) if cnt else None,
            }
        )
    return pd.DataFrame(rows)
