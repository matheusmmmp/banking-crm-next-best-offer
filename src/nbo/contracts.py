"""Small local reference implementation; Spark implementation must match it."""
import pandas as pd

KEYS = ["customer_id", "month"]

def to_candidates(snapshots: pd.DataFrame, products: list[str]) -> pd.DataFrame:
    if snapshots.duplicated(KEYS).any():
        raise ValueError("duplicate snapshot keys")
    if snapshots[KEYS].isna().any().any():
        raise ValueError("missing keys")
    for p in products:
        if not snapshots[p].dropna().isin([0, 1]).all():
            raise ValueError(f"invalid product state: {p}")
    s = snapshots.copy()
    s["month"] = pd.PeriodIndex(s["month"], freq="M")
    if s.duplicated(KEYS).any():
        raise ValueError("duplicate normalized snapshot keys")
    long = s.melt(id_vars=KEYS, value_vars=products, var_name="product", value_name="state")
    candidates = long.loc[long.state.eq(0).fillna(False), KEYS + ["product"]].copy()
    candidates["target_month"] = candidates["month"] + 1
    next_states = long.rename(columns={"month": "target_month", "state": "next_state"})
    # The join is only for offline labels, never for selection at score time.
    labeled = candidates.merge(next_states, on=["customer_id", "target_month", "product"],
                               how="left", validate="one_to_one")
    labeled["observed"] = labeled.next_state.notna()
    labeled["label"] = labeled.next_state.where(labeled.observed).astype("Int64")
    return labeled.drop(columns="next_state")

def rank_candidates(candidates: pd.DataFrame, k: int = 7) -> pd.DataFrame:
    if k <= 0:
        raise ValueError("k must be positive")
    keys = KEYS + ["product"]
    if candidates[keys].isna().any().any() or candidates.duplicated(keys).any():
        raise ValueError("invalid candidate keys")
    if candidates.score.isna().any() or not candidates.score.map(
        lambda x: float("-inf") < float(x) < float("inf")).all():
        raise ValueError("nonfinite score")
    out = candidates.sort_values(KEYS + ["score", "product"],
                                ascending=[True, True, False, True]).copy()
    out["rank"] = out.groupby(KEYS, sort=False).cumcount() + 1
    return out[out["rank"] <= k].reset_index(drop=True)
