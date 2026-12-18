"""Point-in-time customer features strictly bounded by cutoff_month (records <= t).

Local reference implementation; Spark/Delta feature engineering in E3 must satisfy
the exact same point-in-time invariance tests.
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .contracts import KEYS, validate_snapshots


FEATURE_VERSION_E1 = "pit_basic_v1"


def build_point_in_time_features(
    snapshots: pd.DataFrame,
    products: Sequence[str],
    *,
    cutoff_month: str | pd.Period | None = None,
    feature_version: str = FEATURE_VERSION_E1,
) -> pd.DataFrame:
    """Compute strictly point-in-time customer features using only records <= cutoff_month.

    Features produced (behavioral / ownership only; no demographic attributes or IDs as features):
    - owned_count_t: count of known products equal to 1 at cutoff t
    - known_product_count_t: count of non-null product indicators at cutoff t
    - null_product_count_t: count of null product indicators at cutoff t
    - history_months_observed: number of snapshots observed for the customer <= t
    - tenure_since_first_seen_months: calendar months between first_seen_month and cutoff t
    - prev_owned_count_1m: owned_count in strictly consecutive month t-1 (NaN if absent)
    - owned_delta_1m: owned_count_t - prev_owned_count_1m (NaN if t-1 absent)
    - has_prev_1m_snapshot: 1 if t-1 snapshot exists, else 0
    - max_source_month: latest source snapshot month used (always <= cutoff_month)
    - feature_version: version tag for lineage
    """
    normalized = validate_snapshots(snapshots, products)
    if cutoff_month is not None:
        cutoff_period = pd.Period(str(cutoff_month), freq="M")
        # Hard point-in-time barrier: drop everything strictly after cutoff_month first.
        normalized = normalized.loc[normalized["month"] <= cutoff_period].copy()

    if normalized.empty:
        return pd.DataFrame(
            columns=[
                "customer_id",
                "cutoff_month",
                "owned_count_t",
                "known_product_count_t",
                "null_product_count_t",
                "history_months_observed",
                "tenure_since_first_seen_months",
                "prev_owned_count_1m",
                "owned_delta_1m",
                "has_prev_1m_snapshot",
                "max_source_month",
                "feature_version",
            ]
        )

    prod_df = normalized[list(products)].apply(pd.to_numeric, errors="coerce")
    base = normalized[KEYS].copy()
    base["owned_count_t"] = prod_df.eq(1).sum(axis=1).astype(int)
    base["known_product_count_t"] = prod_df.notna().sum(axis=1).astype(int)
    base["null_product_count_t"] = prod_df.isna().sum(axis=1).astype(int)

    base = base.sort_values(["customer_id", "month"], ascending=[True, True]).reset_index(drop=True)
    base["history_months_observed"] = base.groupby("customer_id").cumcount() + 1

    first_seen = base.groupby("customer_id")["month"].transform("min")
    base["tenure_since_first_seen_months"] = [
        int((cur - fst).n) for cur, fst in zip(base["month"], first_seen)
    ]

    # Strictly consecutive 1-month lag join (t-1 -> t), never skipping gaps silently.
    prev = base[["customer_id", "month", "owned_count_t"]].copy()
    prev["month"] = prev["month"] + 1
    prev = prev.rename(columns={"owned_count_t": "prev_owned_count_1m"})

    out = base.merge(prev, on=KEYS, how="left", validate="one_to_one")
    out["has_prev_1m_snapshot"] = out["prev_owned_count_1m"].notna().astype(int)
    out["owned_delta_1m"] = out["owned_count_t"] - out["prev_owned_count_1m"]
    out = out.rename(columns={"month": "cutoff_month"})
    out["max_source_month"] = out["cutoff_month"]
    out["feature_version"] = feature_version

    if cutoff_month is not None:
        cutoff_period = pd.Period(str(cutoff_month), freq="M")
        out = out.loc[out["cutoff_month"] == cutoff_period].copy()

    return out.reset_index(drop=True)
