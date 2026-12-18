"""SHAP TreeExplainer utilities for C1 (LightGBM) and C2 (XGBoost).

Strictly enforces:
- Background sample drawn ONLY from training data (stratified by product_id)
- Explicit output space (`raw_margin`) and method (`interventional`)
- SHAP values are correlational attributions, NEVER causal effects
- Local per-customer explanations are blocked unless all customer IDs are synthetic (`SYN-*`)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .train import GradientBoostedPairModel


def explain_tree_model(
    model: GradientBoostedPairModel,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    seed: int = 42,
    background_per_product: int = 12,
    eval_per_product: int = 20,
    include_local_synthetic: bool = False,
    local_rows: int = 12,
    top_n_local_features: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute global/per-product SHAP importance and optional synthetic local reasons."""
    import shap

    if not isinstance(model, GradientBoostedPairModel) or model.pipeline_ is None:
        raise ValueError("explain_tree_model requires a fitted C1/C2 GradientBoostedPairModel")

    def _stratified_sample(frame: pd.DataFrame, n_per_prod: int) -> pd.DataFrame:
        parts = [
            grp.sample(min(n_per_prod, len(grp)), random_state=seed)
            for _, grp in frame.groupby("product_id", sort=True)
        ]
        return pd.concat(parts, ignore_index=True)

    bg_df = _stratified_sample(train_df, background_per_product)
    ev_df = _stratified_sample(eval_df, eval_per_product)

    pre = model.pipeline_.named_steps["pre"]
    clf = model.pipeline_.named_steps["classifier"]
    x_bg = pre.transform(bg_df[model.input_columns_])
    x_ev = pre.transform(ev_df[model.input_columns_])

    explainer = shap.TreeExplainer(
        clf,
        data=x_bg,
        feature_perturbation="interventional",
        model_output="raw",
    )
    shap_vals = np.asarray(explainer.shap_values(x_ev, check_additivity=False))
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, -1]
    if shap_vals.shape != x_ev.shape:
        raise ValueError(f"Unexpected SHAP shape {shap_vals.shape} vs input {x_ev.shape}")

    feature_names = [str(n) for n in pre.get_feature_names_out()]

    global_rows = []
    for prod in ["all", *sorted(ev_df["product_id"].astype(str).unique())]:
        mask = (
            np.ones(len(ev_df), dtype=bool)
            if prod == "all"
            else ev_df["product_id"].astype(str).eq(prod).to_numpy()
        )
        mean_abs = np.abs(shap_vals[mask]).mean(axis=0)
        for fname, val in zip(feature_names, mean_abs):
            global_rows.append(
                {
                    "model_id": model.model_name,
                    "product_id": prod,
                    "feature": fname,
                    "mean_abs_shap": float(val),
                    "sample_n": int(mask.sum()),
                    "output_space": "raw_margin",
                    "method": "TreeExplainer_interventional",
                    "is_causal": False,
                }
            )

    local_out: list[dict[str, object]] = []
    if include_local_synthetic:
        sample_local = ev_df.head(local_rows)
        bad_ids = [
            str(cid)
            for cid in sample_local["customer_id"].unique()
            if not str(cid).startswith("SYN-")
        ]
        if bad_ids:
            raise ValueError(
                f"Privacy violation: local SHAP explanations are restricted to SYN-* synthetic IDs (got {bad_ids[:3]})"
            )
        for idx, row in enumerate(sample_local.itertuples(index=False)):
            top_feats = np.argsort(np.abs(shap_vals[idx]))[-top_n_local_features:][::-1]
            for j in top_feats:
                local_out.append(
                    {
                        "customer_id": str(row.customer_id),
                        "product_id": str(row.product_id),
                        "model_id": model.model_name,
                        "feature": feature_names[j],
                        "shap_value": float(shap_vals[idx, j]),
                        "output_space": "raw_margin",
                        "method": "TreeExplainer_interventional",
                        "is_causal": False,
                    }
                )

    return pd.DataFrame(global_rows), pd.DataFrame(local_out)
