"""Pure ranking, binary, calibration, bootstrap, and contact-budget metrics.

All query IDs must be explicit; unlabeled queries must never be mixed with negatives.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Hashable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _validate_k_and_predicted(predicted: Sequence[str], k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")
    if len(set(predicted)) != len(predicted):
        raise ValueError("duplicate predicted product")


def _validate_query_maps(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    k: int,
) -> None:
    if k <= 0:
        raise ValueError("k must be positive")
    if not actual:
        raise ValueError("no labeled queries")
    extra = set(predicted) - set(actual)
    if extra:
        raise ValueError("predictions contain queries outside labeled population")


def apk(actual: Iterable[str], predicted: Sequence[str], k: int = 7) -> float:
    """Average Precision at K matching the official Santander convention."""
    _validate_k_and_predicted(predicted, k)
    truth = set(actual)
    if not truth:
        return 0.0
    hits = 0
    total = 0.0
    for rank, product in enumerate(predicted[:k], start=1):
        if product in truth:
            hits += 1
            total += hits / rank
    return total / min(k, len(truth))


def mapk(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    k: int = 7,
) -> float:
    """Mean Average Precision at K over all explicit labeled queries."""
    _validate_query_maps(actual, predicted, k)
    return sum(apk(a, predicted.get(q, []), k) for q, a in actual.items()) / len(actual)


def recall_at_k(actual: Iterable[str], predicted: Sequence[str], k: int = 7) -> float:
    """Recall@K for a single query; returns 0.0 when actual is empty."""
    _validate_k_and_predicted(predicted, k)
    truth = set(actual)
    if not truth:
        return 0.0
    hits = sum(1 for p in predicted[:k] if p in truth)
    return hits / len(truth)


def mean_recall_at_k(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    k: int = 7,
    conditional_on_positives: bool = False,
) -> float | None:
    """Mean Recall@K across all queries or conditioned on queries with |A| > 0."""
    _validate_query_maps(actual, predicted, k)
    if conditional_on_positives:
        pos_queries = {q: list(a) for q, a in actual.items() if len(set(a)) > 0}
        if not pos_queries:
            return None
        return sum(recall_at_k(a, predicted.get(q, []), k) for q, a in pos_queries.items()) / len(
            pos_queries
        )
    return sum(recall_at_k(a, predicted.get(q, []), k) for q, a in actual.items()) / len(actual)


def precision_at_k(
    actual: Iterable[str],
    predicted: Sequence[str],
    k: int = 7,
    denominator: str = "k",
) -> float:
    """Precision@K with explicit denominator ('k' or 'returned')."""
    _validate_k_and_predicted(predicted, k)
    if denominator not in {"k", "returned"}:
        raise ValueError("denominator must be 'k' or 'returned'")
    top = predicted[:k]
    denom = k if denominator == "k" else len(top)
    if denom == 0:
        return 0.0
    truth = set(actual)
    hits = sum(1 for p in top if p in truth)
    return hits / denom


def mean_precision_at_k(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    k: int = 7,
    denominator: str = "k",
) -> float:
    """Mean Precision@K across all labeled queries."""
    _validate_query_maps(actual, predicted, k)
    return (
        sum(precision_at_k(a, predicted.get(q, []), k, denominator=denominator) for q, a in actual.items())
        / len(actual)
    )


def ndcg_at_k(actual: Iterable[str], predicted: Sequence[str], k: int = 7) -> float:
    """Binary-relevance NDCG@K; returns 0.0 when actual is empty."""
    _validate_k_and_predicted(predicted, k)
    truth = set(actual)
    if not truth:
        return 0.0
    dcg = 0.0
    for rank, product in enumerate(predicted[:k], start=1):
        if product in truth:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(truth))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mean_ndcg_at_k(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    k: int = 7,
) -> float:
    """Mean NDCG@K across all labeled queries."""
    _validate_query_maps(actual, predicted, k)
    return sum(ndcg_at_k(a, predicted.get(q, []), k) for q, a in actual.items()) / len(actual)


def hit_rate_at_k(actual: Iterable[str], predicted: Sequence[str], k: int = 7) -> float:
    """1.0 if at least one true acquisition appears in top-K, else 0.0."""
    _validate_k_and_predicted(predicted, k)
    truth = set(actual)
    if not truth:
        return 0.0
    return 1.0 if any(p in truth for p in predicted[:k]) else 0.0


def mean_hit_rate_at_k(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    k: int = 7,
) -> float:
    """Mean HitRate@K across all labeled queries."""
    _validate_query_maps(actual, predicted, k)
    return sum(hit_rate_at_k(a, predicted.get(q, []), k) for q, a in actual.items()) / len(actual)


def catalog_coverage(
    predicted: Mapping[Hashable, Sequence[str]],
    catalog_products: Sequence[str],
    k: int = 7,
) -> float:
    """Fraction of catalog products recommended at least once in top-K."""
    if k <= 0:
        raise ValueError("k must be positive")
    catalog = set(catalog_products)
    if not catalog:
        raise ValueError("catalog_products must be non-empty")
    recommended: set[str] = set()
    for preds in predicted.values():
        _validate_k_and_predicted(preds, k)
        recommended.update(preds[:k])
    unknown = recommended - catalog
    if unknown:
        raise ValueError(f"predicted products outside catalog: {sorted(unknown)}")
    return len(recommended) / len(catalog)


def abstention_rate(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
) -> float:
    """Fraction of queries for which the recommender returned 0 products."""
    if not actual:
        raise ValueError("no labeled queries")
    if set(predicted) - set(actual):
        raise ValueError("predictions contain queries outside labeled population")
    abstained = sum(1 for q in actual if len(predicted.get(q, [])) == 0)
    return abstained / len(actual)


def zero_positive_share(actual: Mapping[Hashable, Iterable[str]]) -> float:
    """Fraction of labeled queries with zero new acquisitions."""
    if not actual:
        raise ValueError("no labeled queries")
    zeros = sum(1 for a in actual.values() if len(set(a)) == 0)
    return zeros / len(actual)


def expected_calibration_error(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10) -> float:
    """Uniform-width Expected Calibration Error (ECE) on probabilities in [0, 1]."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if len(yt) == 0:
        raise ValueError("empty input for ECE")
    if np.any((yp < 0.0) | (yp > 1.0)) or not np.all(np.isfinite(yp)):
        raise ValueError("probabilities for ECE must be finite and within [0, 1]")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (yp >= bins[i]) & (yp <= bins[i + 1])
        else:
            mask = (yp >= bins[i]) & (yp < bins[i + 1])
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def binary_classification_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    products: Sequence[str] | None = None,
    is_probability: bool = True,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute micro and optional per-product PR-AUC, ROC-AUC, Brier, and ECE.

    Gracefully returns None for metrics requiring both classes when only one class exists,
    always reporting support counts instead of silently dropping rare products.
    """
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if len(yt) != len(ys) or len(yt) == 0:
        raise ValueError("y_true and y_score must be non-empty and same length")

    def _calc(sub_y: np.ndarray, sub_s: np.ndarray) -> dict[str, Any]:
        pos = int(sub_y.sum())
        total = int(len(sub_y))
        has_both = 0 < pos < total
        out: dict[str, Any] = {
            "support_total": total,
            "support_positives": pos,
            "positive_rate": pos / total if total else 0.0,
            "pr_auc": float(average_precision_score(sub_y, sub_s)) if has_both else None,
            "roc_auc": float(roc_auc_score(sub_y, sub_s)) if has_both else None,
            "brier_score": None,
            "ece": None,
        }
        if is_probability and np.all((sub_s >= 0.0) & (sub_s <= 1.0)):
            out["brier_score"] = float(brier_score_loss(sub_y, sub_s))
            out["ece"] = expected_calibration_error(sub_y, sub_s, n_bins=n_bins)
        return out

    result: dict[str, Any] = {"micro": _calc(yt, ys)}
    if products is not None:
        prod_arr = np.asarray(products)
        per_product: dict[str, Any] = {}
        for prod in sorted(set(prod_arr.tolist())):
            mask = prod_arr == prod
            per_product[str(prod)] = _calc(yt[mask], ys[mask])
        result["by_product"] = per_product
    return result


def paired_bootstrap_ci(
    actual: Mapping[Hashable, Iterable[str]],
    predicted_a: Mapping[Hashable, Sequence[str]],
    predicted_b: Mapping[Hashable, Sequence[str]],
    metric_fn: Callable[[Iterable[str], Sequence[str]], float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap confidence interval over customer queries for model B minus model A."""
    if not actual:
        raise ValueError("no labeled queries")
    if set(predicted_a) - set(actual) or set(predicted_b) - set(actual):
        raise ValueError("predictions contain queries outside labeled population")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    queries = sorted(actual.keys(), key=str)
    vals_a = np.array([metric_fn(actual[q], predicted_a.get(q, [])) for q in queries], dtype=float)
    vals_b = np.array([metric_fn(actual[q], predicted_b.get(q, [])) for q in queries], dtype=float)
    diffs = vals_b - vals_a

    rng = np.random.default_rng(seed)
    n = len(queries)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_a = vals_a[idx].mean(axis=1)
    boot_b = vals_b[idx].mean(axis=1)
    boot_diff = diffs[idx].mean(axis=1)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    return {
        "n_queries": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "alpha": alpha,
        "small_sample_warning": n < 100,
        "model_a_mean": float(vals_a.mean()),
        "model_a_ci": [float(np.percentile(boot_a, lo_q)), float(np.percentile(boot_a, hi_q))],
        "model_b_mean": float(vals_b.mean()),
        "model_b_ci": [float(np.percentile(boot_b, lo_q)), float(np.percentile(boot_b, hi_q))],
        "delta_b_minus_a": float(diffs.mean()),
        "delta_ci": [float(np.percentile(boot_diff, lo_q)), float(np.percentile(boot_diff, hi_q))],
    }


def evaluate_ranking_suite(
    actual: Mapping[Hashable, Iterable[str]],
    predicted: Mapping[Hashable, Sequence[str]],
    catalog_products: Sequence[str],
    *,
    ks: Sequence[int] = (1, 3, 7),
    precision_denominator: str = "k",
) -> dict[str, Any]:
    """Compute full ranking metric suite with exact sum_ap & query_count for BI reconciliation."""
    if not actual:
        raise ValueError("no labeled queries")
    if set(predicted) - set(actual):
        raise ValueError("predictions contain queries outside labeled population")

    n_queries = len(actual)
    n_positive_queries = sum(1 for a in actual.values() if len(set(a)) > 0)
    total_positives = sum(len(set(a)) for a in actual.values())

    by_k: dict[int, dict[str, Any]] = {}
    for k in ks:
        ap_values = [apk(a, predicted.get(q, []), k) for q, a in actual.items()]
        sum_ap = float(sum(ap_values))
        by_k[int(k)] = {
            "k": int(k),
            "map": sum_ap / n_queries,
            "sum_ap": sum_ap,
            "query_count": n_queries,
            "recall": mean_recall_at_k(actual, predicted, k, conditional_on_positives=False),
            "recall_conditional_on_positives": mean_recall_at_k(
                actual, predicted, k, conditional_on_positives=True
            ),
            "precision": mean_precision_at_k(
                actual, predicted, k, denominator=precision_denominator
            ),
            "precision_denominator": precision_denominator,
            "ndcg": mean_ndcg_at_k(actual, predicted, k),
            "hit_rate": mean_hit_rate_at_k(actual, predicted, k),
            "catalog_coverage": catalog_coverage(predicted, catalog_products, k),
        }

    return {
        "n_queries": n_queries,
        "n_positive_queries": n_positive_queries,
        "total_positives": total_positives,
        "zero_positive_share": zero_positive_share(actual),
        "abstention_rate": abstention_rate(actual, predicted),
        "by_k": by_k,
    }


def simulate_contact_budget(
    scored_df: pd.DataFrame,
    *,
    budgets: Sequence[float] = (0.01, 0.05, 0.10, 0.20),
    unit: str = "customer_product",
    score_col: str = "model_score",
    label_col: str = "y",
    customer_col: str = "customer_id",
    product_col: str = "product_id",
) -> pd.DataFrame:
    """Simulate offline contact budget capture vs random baseline (strictly non-causal).

    unit='customer_product': selects top fraction of eligible (customer, product) pairs.
    unit='customer': selects top fraction of eligible customers using their max score (1 offer/customer).
    """
    if unit not in {"customer_product", "customer"}:
        raise ValueError("unit must be 'customer_product' or 'customer'")
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    if unit == "customer":
        df = (
            df.sort_values([customer_col, score_col, product_col], ascending=[True, False, True])
            .drop_duplicates(subset=[customer_col], keep="first")
            .reset_index(drop=True)
        )

    df = df.sort_values([score_col, product_col, customer_col], ascending=[False, True, True]).reset_index(
        drop=True
    )
    total_n = len(df)
    total_pos = int(df[label_col].astype(int).sum())
    pop_rate = total_pos / total_n if total_n else 0.0

    rows = []
    for frac in budgets:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"budget fraction must be in (0, 1], got {frac}")
        selected_n = max(1, int(math.floor(total_n * frac)))
        top_slice = df.iloc[:selected_n]
        hits = int(top_slice[label_col].astype(int).sum())
        selected_rate = hits / selected_n if selected_n else 0.0
        lift = (selected_rate / pop_rate) if pop_rate > 0 else None
        random_expected_hits = total_pos * (selected_n / total_n) if total_n else 0.0
        rows.append(
            {
                "budget_fraction": float(frac),
                "unit": unit,
                "population_eligible_n": total_n,
                "population_positives_n": total_pos,
                "population_positive_rate": pop_rate,
                "selected_n": selected_n,
                "captured_positives_n": hits,
                "selected_positive_rate": selected_rate,
                "capture_share": (hits / total_pos) if total_pos > 0 else 0.0,
                "random_expected_positives": random_expected_hits,
                "lift_vs_random": lift,
                "is_causal_estimate": False,
            }
        )
    return pd.DataFrame(rows)
