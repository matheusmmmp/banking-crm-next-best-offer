"""Point-in-time customer features (1/3/6m windows, transitions, recency, co-occurrence).

All features strictly respect the temporal cutoff barrier (records <= cutoff_month).
IDs are keys only, never features. No demographic variables are used in the baseline.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .contracts import KEYS, validate_snapshots


FEATURE_VERSION_E1 = "pit_basic_v1"
FEATURE_VERSION_E3 = "pit_windows_v2"


def build_point_in_time_features(
    snapshots: pd.DataFrame,
    products: Sequence[str],
    *,
    cutoff_month: str | pd.Period | None = None,
    feature_version: str = FEATURE_VERSION_E3,
    include_ownership_flags: bool = True,
) -> pd.DataFrame:
    """Compute strictly point-in-time behavioral & ownership features (records <= t).

    Calendar-aware rolling windows (1, 3, and 6 calendar months) ensure monthly gaps
    never shift older observations into recent windows.
    """
    normalized = validate_snapshots(snapshots, products)
    if cutoff_month is not None:
        cutoff_period = pd.Period(str(cutoff_month), freq="M")
        # Hard point-in-time barrier: drop every record strictly after cutoff_month first.
        normalized = normalized.loc[normalized["month"] <= cutoff_period].copy()

    prod_list = list(products)
    own_cols = [f"own_{p}" for p in prod_list] if include_ownership_flags else []
    base_cols = [
        "customer_id",
        "cutoff_month",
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
        *own_cols,
        "max_source_month",
        "feature_version",
    ]
    if normalized.empty:
        return pd.DataFrame(columns=base_cols)

    normalized = normalized.sort_values(["customer_id", "month"], ascending=[True, True]).reset_index(
        drop=True
    )
    prod_df = normalized[prod_list].apply(pd.to_numeric, errors="coerce")
    month_int = normalized["month"].map(lambda p: p.ordinal).to_numpy(dtype=np.int64)
    prod_vals = prod_df.to_numpy(dtype=float)

    owned_count = np.sum(prod_vals == 1.0, axis=1)
    known_count = np.sum(~np.isnan(prod_vals), axis=1)
    null_count = np.sum(np.isnan(prod_vals), axis=1)

    n_rows = len(normalized)
    history_months_observed = np.zeros(n_rows, dtype=np.int64)
    tenure_months = np.zeros(n_rows, dtype=np.int64)
    has_prev_1m = np.zeros(n_rows, dtype=np.int64)
    has_prev_3m = np.zeros(n_rows, dtype=np.int64)
    has_prev_6m = np.zeros(n_rows, dtype=np.int64)
    prev_owned_1m = np.full(n_rows, np.nan, dtype=float)
    owned_delta_1m = np.full(n_rows, np.nan, dtype=float)
    acq_1m = np.zeros(n_rows, dtype=float)
    exit_1m = np.zeros(n_rows, dtype=float)
    snaps_3m = np.zeros(n_rows, dtype=np.int64)
    snaps_6m = np.zeros(n_rows, dtype=np.int64)
    mean_3m = np.full(n_rows, np.nan, dtype=float)
    max_3m = np.full(n_rows, np.nan, dtype=float)
    mean_6m = np.full(n_rows, np.nan, dtype=float)
    max_6m = np.full(n_rows, np.nan, dtype=float)
    acq_3m = np.zeros(n_rows, dtype=float)
    exit_3m = np.zeros(n_rows, dtype=float)
    acq_6m = np.zeros(n_rows, dtype=float)
    exit_6m = np.zeros(n_rows, dtype=float)
    has_prior_acq = np.zeros(n_rows, dtype=np.int64)
    recency_acq = np.full(n_rows, np.nan, dtype=float)
    recency_exit = np.full(n_rows, np.nan, dtype=float)

    # Group row indices by customer_id while preserving sorted chronological order per customer.
    cust_groups = normalized.groupby("customer_id", sort=False).indices
    for _, idx_arr in cust_groups.items():
        m_arr = month_int[idx_arr]
        oc_arr = owned_count[idx_arr]
        pv_arr = prod_vals[idx_arr]
        m_to_pos = {int(m): pos for pos, m in enumerate(m_arr)}
        first_m = int(m_arr[0])

        c_acq = np.zeros(len(idx_arr), dtype=float)
        c_exit = np.zeros(len(idx_arr), dtype=float)
        last_acq_month: int | None = None
        last_exit_month: int | None = None

        for pos, global_i in enumerate(idx_arr):
            cur_m = int(m_arr[pos])
            history_months_observed[global_i] = pos + 1
            tenure_months[global_i] = cur_m - first_m

            prev_pos = m_to_pos.get(cur_m - 1)
            if prev_pos is not None:
                has_prev_1m[global_i] = 1
                prev_owned_1m[global_i] = float(oc_arr[prev_pos])
                owned_delta_1m[global_i] = float(oc_arr[pos] - oc_arr[prev_pos])
                prev_vec = pv_arr[prev_pos]
                cur_vec = pv_arr[pos]
                n_acq = float(np.sum((prev_vec == 0.0) & (cur_vec == 1.0)))
                n_exit = float(np.sum((prev_vec == 1.0) & (cur_vec == 0.0)))
                c_acq[pos] = n_acq
                c_exit[pos] = n_exit
                acq_1m[global_i] = n_acq
                exit_1m[global_i] = n_exit
                if n_acq > 0:
                    last_acq_month = cur_m
                if n_exit > 0:
                    last_exit_month = cur_m
            else:
                acq_1m[global_i] = np.nan
                exit_1m[global_i] = np.nan

            if (cur_m - 3) in m_to_pos:
                has_prev_3m[global_i] = 1
            if (cur_m - 6) in m_to_pos:
                has_prev_6m[global_i] = 1

            # Calendar windows strictly bounded by [cur_m - (W - 1), cur_m]
            w3_mask = (m_arr[: pos + 1] >= cur_m - 2) & (m_arr[: pos + 1] <= cur_m)
            w6_mask = (m_arr[: pos + 1] >= cur_m - 5) & (m_arr[: pos + 1] <= cur_m)

            snaps_3m[global_i] = int(np.sum(w3_mask))
            snaps_6m[global_i] = int(np.sum(w6_mask))
            mean_3m[global_i] = float(np.mean(oc_arr[: pos + 1][w3_mask]))
            max_3m[global_i] = float(np.max(oc_arr[: pos + 1][w3_mask]))
            mean_6m[global_i] = float(np.mean(oc_arr[: pos + 1][w6_mask]))
            max_6m[global_i] = float(np.max(oc_arr[: pos + 1][w6_mask]))
            acq_3m[global_i] = float(np.sum(c_acq[: pos + 1][w3_mask]))
            exit_3m[global_i] = float(np.sum(c_exit[: pos + 1][w3_mask]))
            acq_6m[global_i] = float(np.sum(c_acq[: pos + 1][w6_mask]))
            exit_6m[global_i] = float(np.sum(c_exit[: pos + 1][w6_mask]))

            if last_acq_month is not None:
                has_prior_acq[global_i] = 1
                recency_acq[global_i] = float(cur_m - last_acq_month)
            if last_exit_month is not None:
                recency_exit[global_i] = float(cur_m - last_exit_month)

    out_data: dict[str, object] = {
        "customer_id": normalized["customer_id"],
        "cutoff_month": normalized["month"],
        "owned_count_t": owned_count.astype(int),
        "known_product_count_t": known_count.astype(int),
        "null_product_count_t": null_count.astype(int),
        "history_months_observed": history_months_observed,
        "tenure_since_first_seen_months": tenure_months,
        "has_prev_1m_snapshot": has_prev_1m,
        "has_prev_3m_snapshot": has_prev_3m,
        "has_prev_6m_snapshot": has_prev_6m,
        "prev_owned_count_1m": prev_owned_1m,
        "owned_delta_1m": owned_delta_1m,
        "acquisitions_1m": acq_1m,
        "exits_1m": exit_1m,
        "snapshots_in_3m": snaps_3m,
        "snapshots_in_6m": snaps_6m,
        "owned_count_mean_3m": mean_3m,
        "owned_count_max_3m": max_3m,
        "owned_count_mean_6m": mean_6m,
        "owned_count_max_6m": max_6m,
        "acquisitions_3m": acq_3m,
        "exits_3m": exit_3m,
        "acquisitions_6m": acq_6m,
        "exits_6m": exit_6m,
        "has_prior_acquisition": has_prior_acq,
        "months_since_last_acquisition": recency_acq,
        "months_since_last_exit": recency_exit,
    }
    if include_ownership_flags:
        for idx, prod in enumerate(prod_list):
            out_data[f"own_{prod}"] = prod_vals[:, idx]

    out_data["max_source_month"] = normalized["month"]
    out_data["feature_version"] = feature_version

    out = pd.DataFrame(out_data)
    if cutoff_month is not None:
        cutoff_period = pd.Period(str(cutoff_month), freq="M")
        out = out.loc[out["cutoff_month"] == cutoff_period].copy()
    return out.reset_index(drop=True)


@dataclass
class CooccurrenceAffinityEncoder:
    """Train-only encoder capturing historical product co-occurrence acquisition lift.

    Fits strictly on training pairs (customer_id, cutoff_month, product_id) with y,
    preventing any leakage from validation, calibration, or test periods.
    """

    products: tuple[str, ...]
    smoothing: float = 20.0
    base_rates_: dict[str, float] = field(default_factory=dict, init=False)
    lift_matrix_: dict[tuple[str, str], float] = field(default_factory=dict, init=False)
    global_rate_: float = field(default=0.0, init=False)

    def fit(self, train_df: pd.DataFrame, y: pd.Series | np.ndarray) -> "CooccurrenceAffinityEncoder":
        y_arr = np.asarray(y, dtype=float)
        self.global_rate_ = float(y_arr.mean()) if len(y_arr) else 0.0
        self.base_rates_ = {}
        self.lift_matrix_ = {}

        work = train_df.copy()
        work["_y"] = y_arr

        for target_prod, grp in work.groupby("product_id"):
            t_prod = str(target_prod)
            n_t = float(len(grp))
            pos_t = float(grp["_y"].sum())
            base_rate = (pos_t + self.smoothing * self.global_rate_) / (n_t + self.smoothing)
            self.base_rates_[t_prod] = base_rate

            for owned_prod in self.products:
                own_col = f"own_{owned_prod}"
                if own_col not in grp.columns or owned_prod == t_prod:
                    continue
                sub = grp.loc[grp[own_col].eq(1.0)]
                if sub.empty:
                    self.lift_matrix_[(t_prod, owned_prod)] = 1.0
                    continue
                cond_rate = (float(sub["_y"].sum()) + self.smoothing * base_rate) / (
                    float(len(sub)) + self.smoothing
                )
                self.lift_matrix_[(t_prod, owned_prod)] = (
                    cond_rate / base_rate if base_rate > 0 else 1.0
                )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        max_lifts = np.ones(len(df), dtype=float)
        mean_lifts = np.ones(len(df), dtype=float)

        own_cols = [f"own_{p}" for p in self.products if f"own_{p}" in df.columns]
        avail_prods = [c.removeprefix("own_") for c in own_cols]
        own_matrix = df[own_cols].to_numpy(dtype=float) if own_cols else np.zeros((len(df), 0))
        target_prods = df["product_id"].astype(str).to_numpy()

        for i, t_prod in enumerate(target_prods):
            lifts = [
                self.lift_matrix_.get((t_prod, avail_prods[j]), 1.0)
                for j in range(len(avail_prods))
                if own_matrix[i, j] == 1.0
            ]
            if lifts:
                max_lifts[i] = float(max(lifts))
                mean_lifts[i] = float(sum(lifts) / len(lifts))

        out["cooccurrence_max_lift"] = max_lifts
        out["cooccurrence_mean_lift"] = mean_lifts
        return out
