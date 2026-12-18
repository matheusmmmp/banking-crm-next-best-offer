"""Synthetic end-to-end local smoke pipeline; NOT an estimate of real CRM performance.

Exercises: config validation, Bronze/Silver/Quarantine local ingestion, idempotent writes,
point-in-time features, separated candidates vs targets, B0 popularity + B2 logistic
regression, deterministic ranking + A2 validation, full ranking metrics + paired bootstrap
CI, non-causal contact-budget simulation, and attrition reporting.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import load_run_config
from .contracts import (
    build_product_candidates,
    build_product_targets,
    compute_attrition_report,
    validate_recommendations,
)
from .features import FEATURE_VERSION_E1, build_point_in_time_features
from .ingest import EXECUTION_ENGINE_LOCAL, ingest_snapshots_local, write_idempotent_slice
from .logging_utils import get_logger, log_event
from .metrics import (
    apk,
    binary_classification_metrics,
    evaluate_ranking_suite,
    paired_bootstrap_ci,
    simulate_contact_budget,
)
from .ranking import rank_scored_candidates
from .synthetic import DATA_KIND_SYNTHETIC, generate_synthetic_snapshots

logger = get_logger("nbo.smoke")


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "smoke.yml"


def main(out: Path, config_path: Path | None = None) -> list[dict[str, Any]]:
    cfg_path = config_path or _default_config_path()
    cfg = load_run_config(cfg_path)
    syn_cfg = cfg.raw.get("synthetic", {})
    dq_cfg = cfg.raw.get("data_quality", {})

    run_id = f"smoke_{cfg.seed}"
    data_version = f"synthetic_seed{cfg.seed}"

    log_event(
        logger,
        "Starting synthetic smoke pipeline",
        run_id=run_id,
        profile=cfg.profile,
        data_kind=DATA_KIND_SYNTHETIC,
        execution_engine=EXECUTION_ENGINE_LOCAL,
    )

    raw_snapshots, products = generate_synthetic_snapshots(
        seed=cfg.seed,
        n_customers=int(syn_cfg.get("n_customers", 300)),
        n_products=int(syn_cfg.get("n_products", 8)),
        start_month=str(syn_cfg.get("start_month", "2015-01")),
        n_months=int(syn_cfg.get("n_months", 8)),
        gap_rate=float(syn_cfg.get("gap_rate", 0.05)),
        dropout_rate=float(syn_cfg.get("dropout_rate", 0.05)),
        null_state_rate=float(syn_cfg.get("null_state_rate", 0.02)),
    )

    ingest_res = ingest_snapshots_local(
        raw_snapshots,
        products,
        run_id=run_id,
        source_file="synthetic_in_memory",
        data_version=data_version,
        max_quarantine_rate=float(dq_cfg.get("max_quarantine_rate", 0.05)),
        fail_on_duplicate_keys=bool(dq_cfg.get("fail_on_duplicate_keys", True)),
    )
    silver = ingest_res.silver[["customer_id", "month", *products]].copy()

    out.mkdir(parents=True, exist_ok=True)
    write_idempotent_slice(
        ingest_res.silver,
        out / "silver",
        partition_key=run_id,
        key_cols=["customer_id", "month"],
    )

    # Separated Gold tables: features (<= t), candidates (t only), targets (t -> t+1 offline only)
    features_df = build_point_in_time_features(silver, products)
    candidates_df = build_product_candidates(silver, products)
    targets_df = build_product_targets(silver, products, candidates=candidates_df)
    attrition_df = compute_attrition_report(silver, products)

    dataset = (
        candidates_df.merge(
            targets_df,
            on=["customer_id", "cutoff_month", "product_id"],
            how="inner",
            validate="one_to_one",
        ).merge(
            features_df,
            on=["customer_id", "cutoff_month"],
            how="left",
            validate="many_to_one",
        )
    )

    train_target_end = pd.Period(str(syn_cfg.get("train_target_end", "2015-05")), freq="M")
    eval_target_month = pd.Period(str(syn_cfg.get("eval_target_month", "2015-07")), freq="M")
    eval_cutoff_month = eval_target_month - 1

    train = dataset.loc[(dataset["target_month"] <= train_target_end) & dataset["observed"]].copy()
    eval_df = dataset.loc[(dataset["target_month"] == eval_target_month) & dataset["observed"]].copy()

    # Observable evaluation population at eval_cutoff_month (including 0-candidate & 0-acquisition customers!)
    active_at_cutoff = set(
        silver.loc[silver["month"] == eval_cutoff_month, "customer_id"].tolist()
    )
    present_at_target = set(
        silver.loc[silver["month"] == eval_target_month, "customer_id"].tolist()
    )
    observable_customers = sorted(active_at_cutoff & present_at_target)
    actual: dict[tuple[str, pd.Period], list[str]] = {
        (cid, eval_cutoff_month): [] for cid in observable_customers
    }
    for (cid, cutoff), grp in eval_df.groupby(["customer_id", "cutoff_month"]):
        actual[(str(cid), cutoff)] = grp.loc[grp["y"].eq(1), "product_id"].tolist()

    # B0: Conditional eligible acquisition popularity learned strictly on train
    popularity = train.groupby("product_id")["y"].mean().to_dict()

    # B2: Logistic regression pipeline fit strictly on train (no leakage)
    num_features = [
        "owned_count_t",
        "known_product_count_t",
        "history_months_observed",
        "tenure_since_first_seen_months",
        "has_prev_1m_snapshot",
        "owned_delta_1m",
    ]
    cat_features = ["product_id"]
    feature_cols = cat_features + num_features

    preprocessor = ColumnTransformer(
        transformers=[
            ("product", OneHotEncoder(handle_unknown="ignore"), cat_features),
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                num_features,
            ),
        ]
    )
    logistic_model = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500, random_state=cfg.seed)),
        ]
    )
    logistic_model.fit(train[feature_cols], train["y"].astype(int))

    model_scores = {
        "b0_popularity": eval_df["product_id"].map(popularity).fillna(0.0).to_numpy(dtype=float),
        "b2_logistic": logistic_model.predict_proba(eval_df[feature_cols])[:, 1],
    }

    results: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    budget_frames: list[pd.DataFrame] = []
    preds_by_model: dict[str, dict[tuple[str, pd.Period], list[str]]] = {}

    for model_name, raw_scores in model_scores.items():
        scored = eval_df[["customer_id", "cutoff_month", "product_id", "state_at_cutoff", "y"]].copy()
        scored["model_score"] = raw_scores
        ranked = rank_scored_candidates(
            scored,
            k=cfg.top_k,
            products=products,
            run_id=run_id,
            model_version=f"{model_name}_v0",
            data_version=data_version,
            score_col="model_score",
        )
        validate_recommendations(ranked, silver, products, k=cfg.top_k)

        write_idempotent_slice(
            ranked,
            out / "recommendation_scores",
            partition_key=f"{run_id}_{model_name}_{eval_target_month}",
            key_cols=["run_id", "customer_id", "cutoff_month", "product_id"],
        )

        preds: dict[tuple[str, pd.Period], list[str]] = {
            (str(cid), cutoff): grp["product_id"].tolist()
            for (cid, cutoff), grp in ranked.groupby(["customer_id", "cutoff_month"])
        }
        preds_by_model[model_name] = preds

        suite = evaluate_ranking_suite(
            actual,
            preds,
            products,
            ks=(1, 3, 7),
            precision_denominator=cfg.precision_denominator,
        )
        bin_metrics = binary_classification_metrics(
            scored["y"].astype(int).to_numpy(),
            scored["model_score"].to_numpy(dtype=float),
            products=scored["product_id"].to_numpy(),
            is_probability=True,
        )
        budget_df = simulate_contact_budget(scored, unit="customer_product")
        budget_df["model"] = model_name
        budget_df["data_kind"] = DATA_KIND_SYNTHETIC
        budget_frames.append(budget_df)

        k7 = suite["by_k"][7]
        results.append(
            {
                "data_kind": DATA_KIND_SYNTHETIC,
                "execution_engine": EXECUTION_ENGINE_LOCAL,
                "model": model_name,
                "target_month": str(eval_target_month),
                "map_at_1": suite["by_k"][1]["map"],
                "map_at_3": suite["by_k"][3]["map"],
                "map_at_7": k7["map"],
                "sum_ap_at_7": k7["sum_ap"],
                "recall_at_7": k7["recall"],
                "precision_at_7": k7["precision"],
                "precision_denominator": cfg.precision_denominator,
                "ndcg_at_7": k7["ndcg"],
                "hit_rate_at_7": k7["hit_rate"],
                "catalog_coverage_at_7": k7["catalog_coverage"],
                "abstention_rate": suite["abstention_rate"],
                "zero_positive_share": suite["zero_positive_share"],
                "micro_pr_auc": bin_metrics["micro"]["pr_auc"],
                "micro_roc_auc": bin_metrics["micro"]["roc_auc"],
                "micro_brier": bin_metrics["micro"]["brier_score"],
                "micro_ece": bin_metrics["micro"]["ece"],
                "n_queries": suite["n_queries"],
                "total_positives": suite["total_positives"],
            }
        )

        for k_val, k_metrics in suite["by_k"].items():
            for metric_name in ("map", "recall", "precision", "ndcg", "hit_rate", "catalog_coverage"):
                eval_rows.append(
                    {
                        "run_id": run_id,
                        "data_kind": DATA_KIND_SYNTHETIC,
                        "execution_engine": EXECUTION_ENGINE_LOCAL,
                        "target_month": str(eval_target_month),
                        "model": model_name,
                        "cohort": "all_observable",
                        "k": k_val,
                        "metric": metric_name,
                        "value": k_metrics[metric_name],
                        "sample_n": suite["n_queries"],
                        "sum_ap": k_metrics["sum_ap"] if metric_name == "map" else None,
                        "query_count": k_metrics["query_count"],
                    }
                )

    bootstrap_ci = paired_bootstrap_ci(
        actual,
        preds_by_model["b0_popularity"],
        preds_by_model["b2_logistic"],
        lambda a, p: apk(a, p, 7),
        n_resamples=500,
        seed=cfg.seed,
    )

    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "paired_bootstrap_ci.json").write_text(
        json.dumps(
            {
                "data_kind": DATA_KIND_SYNTHETIC,
                "model_a": "b0_popularity",
                "model_b": "b2_logistic",
                "metric": "map_at_7",
                **bootstrap_ci,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(eval_rows).to_csv(out / "evaluation_by_month.csv", index=False, encoding="utf-8")
    attrition_df.to_csv(out / "attrition_report.csv", index=False, encoding="utf-8")
    pd.concat(budget_frames, ignore_index=True).to_csv(
        out / "contact_budget_simulation.csv", index=False, encoding="utf-8"
    )
    run_meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": cfg.profile,
        "data_kind": DATA_KIND_SYNTHETIC,
        "execution_engine": EXECUTION_ENGINE_LOCAL,
        "data_version": data_version,
        "feature_version": FEATURE_VERSION_E1,
        "seed": cfg.seed,
        "ingest_audit": ingest_res.audit,
    }
    (out / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    log_event(
        logger,
        "Completed synthetic smoke pipeline",
        run_id=run_id,
        output_dir=str(out),
        n_models=len(results),
    )
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run local synthetic NBO smoke pipeline.")
    parser.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    main(args.out, config_path=args.config)
