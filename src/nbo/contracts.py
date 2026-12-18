"""Domain contracts for monthly snapshots, candidates, labels, and recommendations.

Small local reference implementation; Spark/Delta implementation must match it exactly.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

KEYS = ["customer_id", "month"]

SANTANDER_PRODUCTS: tuple[str, ...] = (
    "ind_ahor_fin_ult1",
    "ind_aval_fin_ult1",
    "ind_cco_fin_ult1",
    "ind_cder_fin_ult1",
    "ind_cno_fin_ult1",
    "ind_ctju_fin_ult1",
    "ind_ctma_fin_ult1",
    "ind_ctop_fin_ult1",
    "ind_ctpp_fin_ult1",
    "ind_deco_fin_ult1",
    "ind_deme_fin_ult1",
    "ind_dela_fin_ult1",
    "ind_ecue_fin_ult1",
    "ind_fond_fin_ult1",
    "ind_hip_fin_ult1",
    "ind_plan_fin_ult1",
    "ind_pres_fin_ult1",
    "ind_reca_fin_ult1",
    "ind_tjcr_fin_ult1",
    "ind_valo_fin_ult1",
    "ind_viv_fin_ult1",
    "ind_nomina_ult1",
    "ind_nom_pens_ult1",
    "ind_recibo_ult1",
)

GOLD_PRODUCT_CANDIDATES_COLS: tuple[str, ...] = (
    "customer_id",
    "cutoff_month",
    "product_id",
    "candidate_reason",
    "state_at_cutoff",
)

GOLD_PRODUCT_TARGETS_COLS: tuple[str, ...] = (
    "customer_id",
    "cutoff_month",
    "target_month",
    "product_id",
    "observed",
    "y",
)

GOLD_RECOMMENDATION_SCORES_COLS: tuple[str, ...] = (
    "run_id",
    "customer_id",
    "cutoff_month",
    "target_month",
    "product_id",
    "rank",
    "model_score",
    "calibrated_probability",
    "eligible",
    "model_version",
    "data_version",
    "reason_code",
)


def _normalize_month_series(series: pd.Series) -> pd.PeriodIndex:
    if isinstance(series.dtype, pd.PeriodDtype):
        return pd.PeriodIndex(series, freq="M")
    return pd.PeriodIndex(pd.to_datetime(series.astype(str), errors="raise"), freq="M")


def validate_snapshots(snapshots: pd.DataFrame, products: Sequence[str]) -> pd.DataFrame:
    """Validate snapshot uniqueness, key completeness, and binary/null product states.

    Returns a copy with `month` normalized to monthly `Period` (`freq="M"`).
    Never coerces null states to 0.
    """
    if not products:
        raise ValueError("products must be a non-empty sequence")
    if len(set(products)) != len(products):
        raise ValueError("duplicate product names in product catalog")

    missing_cols = [c for c in list(KEYS) + list(products) if c not in snapshots.columns]
    if missing_cols:
        raise ValueError(f"missing required snapshot columns: {missing_cols}")

    if snapshots[KEYS].isna().any().any():
        raise ValueError("missing keys")
    if snapshots.duplicated(KEYS).any():
        raise ValueError("duplicate snapshot keys")

    for product in products:
        non_null = snapshots[product].dropna()
        if non_null.map(lambda v: isinstance(v, bool)).any():
            raise ValueError(f"boolean value not allowed for product state: {product}")
        numeric = pd.to_numeric(non_null, errors="coerce")
        if numeric.isna().any() or not numeric.isin([0, 1]).all():
            raise ValueError(f"invalid product state: {product}")

    normalized = snapshots.copy()
    normalized["month"] = _normalize_month_series(normalized["month"])
    if normalized.duplicated(KEYS).any():
        raise ValueError("duplicate normalized snapshot keys")
    return normalized


def build_product_candidates(
    snapshots: pd.DataFrame,
    products: Sequence[str],
    cutoff_month: str | pd.Period | None = None,
) -> pd.DataFrame:
    """Build serving-safe Gold `product_candidates` strictly using data <= cutoff_month.

    A product is eligible for the benchmark at cutoff t iff its observed state at t is
    strictly 0. Missing rows, monthly gaps, and null states are never treated as 0.
    This function never inspects records after cutoff_month.
    """
    normalized = validate_snapshots(snapshots, products)
    if cutoff_month is not None:
        cutoff_period = pd.Period(str(cutoff_month), freq="M")
        normalized = normalized.loc[normalized["month"] <= cutoff_period].copy()
        target_slice = normalized.loc[normalized["month"] == cutoff_period].copy()
    else:
        target_slice = normalized

    if target_slice.empty:
        return pd.DataFrame(columns=list(GOLD_PRODUCT_CANDIDATES_COLS))

    long = target_slice.melt(
        id_vars=KEYS,
        value_vars=list(products),
        var_name="product_id",
        value_name="state_at_cutoff",
    )
    numeric_state = pd.to_numeric(long["state_at_cutoff"], errors="coerce")
    candidates = long.loc[numeric_state.eq(0).fillna(False)].copy()
    candidates = candidates.rename(columns={"month": "cutoff_month"})
    candidates["state_at_cutoff"] = 0
    candidates["candidate_reason"] = "benchmark_unowned_known_zero_at_cutoff"
    candidates = candidates.sort_values(
        ["customer_id", "cutoff_month", "product_id"], ascending=[True, True, True]
    ).reset_index(drop=True)
    return candidates[list(GOLD_PRODUCT_CANDIDATES_COLS)]


def assign_customer_cohorts(
    snapshots: pd.DataFrame,
    products: Sequence[str],
    cutoff_month: str | pd.Period | None = None,
) -> pd.DataFrame:
    """Assign each (customer_id, cutoff_month) to 'new_customer' or 'tenured'.

    Strictly uses history <= cutoff_month (point-in-time safe): a customer with no
    snapshot strictly earlier than cutoff_month is labeled 'new_customer'.
    """
    normalized = validate_snapshots(snapshots, products)
    if cutoff_month is not None:
        cutoff_period = pd.Period(str(cutoff_month), freq="M")
        normalized = normalized.loc[normalized["month"] <= cutoff_period].copy()

    first_seen = normalized.groupby("customer_id")["month"].min().rename("first_seen_month")
    out = normalized[KEYS].merge(first_seen, on="customer_id", how="left", validate="many_to_one")
    out = out.rename(columns={"month": "cutoff_month"})
    out["cohort"] = "tenured"
    out.loc[out["cutoff_month"] == out["first_seen_month"], "cohort"] = "new_customer"
    if cutoff_month is not None:
        out = out.loc[out["cutoff_month"] == pd.Period(str(cutoff_month), freq="M")].copy()
    return out[["customer_id", "cutoff_month", "cohort"]].reset_index(drop=True)


def build_product_targets(
    snapshots: pd.DataFrame,
    products: Sequence[str],
    candidates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build offline Gold `product_targets` joining strictly consecutive months (t -> t+1).

    Never fills missing t+1 snapshots or null t+1 states with 0; those remain
    `observed=False` and `y=pd.NA`.
    """
    normalized = validate_snapshots(snapshots, products)
    if candidates is None:
        cand = build_product_candidates(normalized, products)
    else:
        cand = candidates.copy()
        if "month" in cand.columns and "cutoff_month" not in cand.columns:
            cand = cand.rename(columns={"month": "cutoff_month"})
        if "product" in cand.columns and "product_id" not in cand.columns:
            cand = cand.rename(columns={"product": "product_id"})
        cand["cutoff_month"] = _normalize_month_series(cand["cutoff_month"])

    if cand.empty:
        return pd.DataFrame(columns=list(GOLD_PRODUCT_TARGETS_COLS))

    cand["target_month"] = cand["cutoff_month"] + 1
    long_next = normalized.melt(
        id_vars=KEYS,
        value_vars=list(products),
        var_name="product_id",
        value_name="next_state",
    ).rename(columns={"month": "target_month"})
    long_next["next_state"] = pd.to_numeric(long_next["next_state"], errors="coerce")

    merged = cand[["customer_id", "cutoff_month", "target_month", "product_id"]].merge(
        long_next,
        on=["customer_id", "target_month", "product_id"],
        how="left",
        validate="one_to_one",
    )
    merged["observed"] = merged["next_state"].notna()
    merged["y"] = merged["next_state"].where(merged["observed"]).astype("Int64")
    return merged[list(GOLD_PRODUCT_TARGETS_COLS)].reset_index(drop=True)


def compute_attrition_report(snapshots: pd.DataFrame, products: Sequence[str]) -> pd.DataFrame:
    """Document offline observable denominator and attrition bias per cutoff_month."""
    normalized = validate_snapshots(snapshots, products)
    candidates = build_product_candidates(normalized, products)
    targets = build_product_targets(normalized, products, candidates=candidates)

    customer_months = normalized[KEYS].rename(columns={"month": "cutoff_month"}).copy()
    customer_months["target_month"] = customer_months["cutoff_month"] + 1

    next_present = (
        normalized[KEYS]
        .rename(columns={"month": "target_month"})
        .assign(has_next_snapshot=True)
    )
    cm = customer_months.merge(
        next_present,
        on=["customer_id", "target_month"],
        how="left",
        validate="one_to_one",
    )
    cm["has_next_snapshot"] = cm["has_next_snapshot"].eq(True)

    cand_counts = (
        candidates.groupby(["customer_id", "cutoff_month"])
        .size()
        .rename("candidate_count")
        .reset_index()
    )
    cm = cm.merge(cand_counts, on=["customer_id", "cutoff_month"], how="left", validate="one_to_one")
    cm["candidate_count"] = cm["candidate_count"].fillna(0).astype(int)

    pos_counts = (
        targets.loc[targets["observed"] & targets["y"].eq(1)]
        .groupby(["customer_id", "cutoff_month"])
        .size()
        .rename("positive_count")
        .reset_index()
    )
    cm = cm.merge(pos_counts, on=["customer_id", "cutoff_month"], how="left", validate="one_to_one")
    cm["positive_count"] = cm["positive_count"].fillna(0).astype(int)

    rows = []
    for cutoff, grp in cm.groupby("cutoff_month", sort=True):
        active_n = len(grp)
        observable_n = int(grp["has_next_snapshot"].sum())
        zero_cand_n = int((grp["candidate_count"] == 0).sum())
        obs_grp = grp.loc[grp["has_next_snapshot"]]
        positive_cust_n = int((obs_grp["positive_count"] > 0).sum())
        rows.append(
            {
                "cutoff_month": str(cutoff),
                "target_month": str(cutoff + 1),
                "active_customers_at_t": active_n,
                "zero_candidate_customers_at_t": zero_cand_n,
                "observable_followup_customers": observable_n,
                "attrition_customers": active_n - observable_n,
                "attrition_rate": (active_n - observable_n) / active_n if active_n else 0.0,
                "observable_customers_with_positive": positive_cust_n,
                "observable_zero_positive_share": (
                    1.0 - (positive_cust_n / observable_n) if observable_n else None
                ),
            }
        )
    return pd.DataFrame(rows)


def to_candidates(snapshots: pd.DataFrame, products: list[str]) -> pd.DataFrame:
    """Backward-compatible starter API combining candidates and offline labels."""
    normalized = validate_snapshots(snapshots, products)
    long = normalized.melt(id_vars=KEYS, value_vars=products, var_name="product", value_name="state")
    candidates = long.loc[long.state.eq(0).fillna(False), KEYS + ["product"]].copy()
    candidates["target_month"] = candidates["month"] + 1
    next_states = long.rename(columns={"month": "target_month", "state": "next_state"})
    # The join is only for offline labels, never for selection at score time.
    labeled = candidates.merge(
        next_states,
        on=["customer_id", "target_month", "product"],
        how="left",
        validate="one_to_one",
    )
    labeled["observed"] = labeled.next_state.notna()
    labeled["label"] = labeled.next_state.where(labeled.observed).astype("Int64")
    return labeled.drop(columns="next_state")


def rank_candidates(candidates: pd.DataFrame, k: int = 7) -> pd.DataFrame:
    """Backward-compatible deterministic top-K candidate ranker."""
    if k <= 0:
        raise ValueError("k must be positive")
    keys = KEYS + ["product"]
    if candidates[keys].isna().any().any() or candidates.duplicated(keys).any():
        raise ValueError("invalid candidate keys")
    if candidates.score.isna().any() or not candidates.score.map(
        lambda x: math.isfinite(float(x))
    ).all():
        raise ValueError("nonfinite score")
    out = candidates.sort_values(
        KEYS + ["score", "product"], ascending=[True, True, False, True]
    ).copy()
    out["rank"] = out.groupby(KEYS, sort=False).cumcount() + 1
    return out[out["rank"] <= k].reset_index(drop=True)


def validate_recommendations(
    recommendations: pd.DataFrame,
    snapshots: pd.DataFrame,
    products: Sequence[str],
    k: int = 7,
) -> None:
    """Enforce acceptance criterion A2 on Gold `recommendation_scores`.

    Checks:
    - no unknown products outside catalog
    - no owned or null-state products at cutoff_month
    - no duplicate (customer_id, cutoff_month, product_id)
    - contiguous ranks 1..m with m <= k
    - deterministic ordering by (model_score DESC, product_id ASC)
    - finite model_score and eligible == True
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if recommendations.empty:
        return

    required = {"customer_id", "cutoff_month", "product_id", "rank", "model_score", "eligible"}
    missing = required - set(recommendations.columns)
    if missing:
        raise ValueError(f"recommendations missing required columns: {sorted(missing)}")

    rec = recommendations.copy()
    rec["cutoff_month"] = _normalize_month_series(rec["cutoff_month"])

    product_set = set(products)
    unknown = set(rec["product_id"].dropna()) - product_set
    if unknown:
        raise ValueError(f"unknown products in recommendations: {sorted(unknown)}")

    key_cols = ["customer_id", "cutoff_month", "product_id"]
    if rec[key_cols].isna().any().any() or rec.duplicated(key_cols).any():
        raise ValueError("duplicate or missing recommendation keys")

    if not rec["eligible"].eq(True).all():
        raise ValueError("ineligible product present in recommendations")

    if rec["model_score"].isna().any() or not rec["model_score"].map(
        lambda x: math.isfinite(float(x))
    ).all():
        raise ValueError("nonfinite model_score in recommendations")

    eligible_candidates = build_product_candidates(snapshots, products)[key_cols].assign(_ok=True)
    joined = rec[key_cols].merge(eligible_candidates, on=key_cols, how="left", validate="one_to_one")
    if not joined["_ok"].eq(True).all():
        raise ValueError("recommended product was already owned or had unknown state at cutoff")

    for (cid, cutoff), grp in rec.groupby(["customer_id", "cutoff_month"], sort=False):
        ordered = grp.sort_values("rank", ascending=True)
        ranks = ordered["rank"].tolist()
        if len(ranks) > k or ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(f"non-contiguous or >k ranks for ({cid}, {cutoff}): {ranks}")
        expected_order = ordered.sort_values(
            ["model_score", "product_id"], ascending=[False, True]
        )["product_id"].tolist()
        if ordered["product_id"].tolist() != expected_order:
            raise ValueError(f"tie-break / score ordering violated for ({cid}, {cutoff})")
