"""Temporal split protocol enforcement, expanding-window folds, and sealed-test guard."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import TemporalProtocol
from .contracts import _normalize_month_series


class SealedTestViolationError(PermissionError):
    """Raised when attempting to access the sealed final_test split without explicit unseal."""


@dataclass(frozen=True)
class TemporalFold:
    """Single expanding-window / rolling-origin temporal validation fold."""

    fold_name: str
    train_max_target_month: pd.Period
    val_target_month: pd.Period
    train_df: pd.DataFrame
    val_df: pd.DataFrame


def assign_protocol_split(
    target_months: pd.Series,
    protocol: TemporalProtocol,
) -> pd.Series:
    """Map each `target_month` strictly according to the pre-registered temporal protocol."""
    periods = _normalize_month_series(target_months)
    val_set = set(protocol.validation)
    labels: list[str] = []
    for p in periods:
        if p <= protocol.train_end:
            labels.append("train")
        elif p in val_set:
            labels.append("validation")
        elif p == protocol.calibration:
            labels.append("calibration")
        elif p == protocol.final_test:
            labels.append("final_test")
        elif p == protocol.unlabeled_scoring:
            labels.append("unlabeled_scoring")
        else:
            labels.append("out_of_protocol")
    return pd.Series(labels, index=target_months.index, name="split")


def build_expanding_validation_folds(
    labeled_df: pd.DataFrame,
    protocol: TemporalProtocol,
    *,
    target_col: str = "target_month",
) -> list[TemporalFold]:
    """Generate strictly chronological expanding-window folds for validation months.

    For each validation target_month M_v, training includes only observed rows with
    target_month < M_v (never using M_v, calibration, or final_test).
    """
    df = labeled_df.copy()
    df[target_col] = _normalize_month_series(df[target_col])
    if "observed" in df.columns:
        df = df.loc[df["observed"].eq(True)].copy()

    folds: list[TemporalFold] = []
    for idx, val_month in enumerate(protocol.validation, start=1):
        train_slice = df.loc[df[target_col] < val_month].copy()
        val_slice = df.loc[df[target_col] == val_month].copy()
        if train_slice.empty or val_slice.empty:
            continue
        max_train_m = train_slice[target_col].max()
        if max_train_m >= val_month:
            raise ValueError(f"Temporal leakage detected: train max {max_train_m} >= val {val_month}")
        folds.append(
            TemporalFold(
                fold_name=f"val_fold_{idx}_{val_month}",
                train_max_target_month=max_train_m,
                val_target_month=val_month,
                train_df=train_slice,
                val_df=val_slice,
            )
        )
    return folds


def extract_calibration_split(
    labeled_df: pd.DataFrame,
    protocol: TemporalProtocol,
    *,
    target_col: str = "target_month",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_up_to_val, calibration_df) keeping calibration strictly isolated."""
    df = labeled_df.copy()
    df[target_col] = _normalize_month_series(df[target_col])
    if "observed" in df.columns:
        df = df.loc[df["observed"].eq(True)].copy()
    train_df = df.loc[df[target_col] < protocol.calibration].copy()
    cal_df = df.loc[df[target_col] == protocol.calibration].copy()
    return train_df, cal_df


def extract_final_test_split(
    labeled_df: pd.DataFrame,
    protocol: TemporalProtocol,
    *,
    allow_unseal: bool = False,
    target_col: str = "target_month",
) -> pd.DataFrame:
    """Return the final labeled test split ONLY when explicitly unsealed."""
    if protocol.test_sealed and not allow_unseal:
        raise SealedTestViolationError(
            f"Final test ({protocol.final_test}) is sealed by protocol. "
            "Freeze model, calibrator, and selection criteria before setting allow_unseal=True."
        )
    df = labeled_df.copy()
    df[target_col] = _normalize_month_series(df[target_col])
    if "observed" in df.columns:
        df = df.loc[df["observed"].eq(True)].copy()
    return df.loc[df[target_col] == protocol.final_test].copy()


def build_observable_actual_map(
    snapshots: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    target_month: str | pd.Period,
) -> dict[tuple[str, pd.Period], list[str]]:
    """Build exact labeled query map for `target_month` (cutoff = target_month - 1).

    Includes every customer active at cutoff AND present at target_month — preserving
    customers with 0 candidates and customers with 0 new acquisitions in the denominator.
    """
    t_period = pd.Period(str(target_month), freq="M")
    cutoff = t_period - 1

    snaps = snapshots.copy()
    snaps["month"] = _normalize_month_series(snaps["month"])

    active_at_cutoff = set(snaps.loc[snaps["month"] == cutoff, "customer_id"].astype(str))
    present_at_target = set(snaps.loc[snaps["month"] == t_period, "customer_id"].astype(str))
    observable_customers = sorted(active_at_cutoff & present_at_target)

    actual: dict[tuple[str, pd.Period], list[str]] = {
        (cid, cutoff): [] for cid in observable_customers
    }

    tgt = targets_df.copy()
    if not tgt.empty:
        tgt["cutoff_month"] = _normalize_month_series(tgt["cutoff_month"])
        tgt["target_month"] = _normalize_month_series(tgt["target_month"])
        obs_pos = tgt.loc[
            (tgt["target_month"] == t_period) & tgt["observed"].eq(True) & tgt["y"].eq(1)
        ]
        for (cid, cut), grp in obs_pos.groupby(["customer_id", "cutoff_month"]):
            key = (str(cid), cut)
            if key in actual:
                actual[key] = sorted(grp["product_id"].astype(str).tolist())
    return actual
