"""Synthetic end-to-end local smoke pipeline; NOT an estimate of real CRM performance.

Exercises: config validation, Bronze/Silver/Quarantine local ingestion, idempotent writes,
full point-in-time features (1/3/6m windows + transitions + recency), separated candidates
vs targets, B0/B1/B2-OvR models, isolated calibration split, serving-safe batch scoring
(including unlabeled future month), A2 validation, full ranking + binary metrics, paired
bootstrap CI, non-causal budget simulation, monitoring PSI, and Power BI Star Schema CSVs.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .baselines import (
    LogisticOneVsRestBaseline,
    PopularityBaseline,
    ProbabilityCalibrator,
    SegmentedPopularityBaseline,
    compute_reliability_curve,
)
from .config import load_run_config
from .contracts import (
    build_product_candidates,
    build_product_targets,
    compute_attrition_report,
)
from .export import build_product_performance_rows, export_powerbi_star_schema
from .features import FEATURE_VERSION_E3, build_point_in_time_features
from .ingest import EXECUTION_ENGINE_LOCAL, ingest_snapshots_local, write_idempotent_slice
from .labels import build_observable_actual_map
from .logging_utils import get_logger, log_event
from .metrics import (
    apk,
    binary_classification_metrics,
    evaluate_ranking_suite,
    paired_bootstrap_ci,
    simulate_contact_budget,
)
from .monitoring import build_monitoring_monthly_rows
from .score import score_cutoff_batch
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
    features_df = build_point_in_time_features(silver, products, feature_version=FEATURE_VERSION_E3)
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
    cal_target_month = pd.Period(str(syn_cfg.get("validation_target_month", "2015-06")), freq="M")
    eval_target_month = pd.Period(str(syn_cfg.get("eval_target_month", "2015-07")), freq="M")
    eval_cutoff_month = eval_target_month - 1
    unlabeled_cutoff_month = silver["month"].max()

    train_df = dataset.loc[(dataset["target_month"] <= train_target_end) & dataset["observed"]].copy()
    cal_df = dataset.loc[(dataset["target_month"] == cal_target_month) & dataset["observed"]].copy()
    eval_df = dataset.loc[(dataset["target_month"] == eval_target_month) & dataset["observed"]].copy()

    actual = build_observable_actual_map(silver, targets_df, target_month=eval_target_month)

    models = [
        PopularityBaseline(),
        SegmentedPopularityBaseline(min_segment_support=25),
        LogisticOneVsRestBaseline(products=tuple(products), seed=cfg.seed, min_positives=5),
    ]

    results: list[dict[str, Any]] = []
    fact_ranking_rows: list[dict[str, Any]] = []
    fact_product_frames: list[pd.DataFrame] = []
    fact_monitoring_frames: list[pd.DataFrame] = []
    budget_frames: list[pd.DataFrame] = []
    models_meta: list[dict[str, Any]] = []
    preds_by_model: dict[str, dict[tuple[str, pd.Period], list[str]]] = {}
    demo_ranked: pd.DataFrame | None = None

    for model in models:
        model.fit(train_df, train_df["y"].astype(int))
        model_id = model.model_name

        # Isolated calibration on cal_target_month (never on train or eval)
        cal_raw_scores = model.predict_scores(cal_df)
        calibrator = ProbabilityCalibrator(method="sigmoid", per_product=False).fit(
            cal_raw_scores, cal_df["y"].astype(int).to_numpy()
        )

        # Serving-safe batch scoring at eval_cutoff_month
        ranked_full = score_cutoff_batch(
            silver,
            products,
            model,
            cutoff_month=eval_cutoff_month,
            calibrator=calibrator,
            k=cfg.top_k,
            run_id=run_id,
            model_version=f"{model_id}_v1",
            data_version=data_version,
        )
        write_idempotent_slice(
            ranked_full,
            out / "recommendation_scores",
            partition_key=f"{run_id}_{model_id}_{eval_target_month}",
            key_cols=["run_id", "customer_id", "cutoff_month", "product_id"],
        )

        # Filter recommendations strictly to the observable evaluation denominator
        observable_cids = {cid for cid, _ in actual}
        ranked_eval = ranked_full.loc[ranked_full["customer_id"].astype(str).isin(observable_cids)].copy()

        preds: dict[tuple[str, pd.Period], list[str]] = {
            (str(cid), cutoff): grp["product_id"].tolist()
            for (cid, cutoff), grp in ranked_eval.groupby(["customer_id", "cutoff_month"])
        }
        preds_by_model[model_id] = preds

        # Evaluate raw vs calibrated scores on eval_df
        eval_raw = model.predict_scores(eval_df)
        eval_cal = calibrator.transform(eval_raw)
        scored_eval = eval_df[["customer_id", "cutoff_month", "product_id", "y"]].copy()
        scored_eval["model_score"] = eval_cal

        suite = evaluate_ranking_suite(
            actual,
            preds,
            products,
            ks=(1, 3, 7),
            precision_denominator=cfg.precision_denominator,
        )
        bin_raw = binary_classification_metrics(
            scored_eval["y"].astype(int).to_numpy(),
            eval_raw,
            products=scored_eval["product_id"].to_numpy(),
            is_probability=True,
        )
        bin_cal = binary_classification_metrics(
            scored_eval["y"].astype(int).to_numpy(),
            eval_cal,
            products=scored_eval["product_id"].to_numpy(),
            is_probability=True,
        )
        compute_reliability_curve(scored_eval["y"].astype(int).to_numpy(), eval_cal).to_csv(
            out / f"reliability_{model_id}.csv", index=False, encoding="utf-8"
        )

        budget_df = simulate_contact_budget(scored_eval, unit="customer_product")
        budget_df["model"] = model_id
        budget_df["data_kind"] = DATA_KIND_SYNTHETIC
        budget_frames.append(budget_df)

        fact_product_frames.append(
            build_product_performance_rows(
                scored_eval_df=scored_eval,
                ranked_df=ranked_eval,
                run_id=run_id,
                target_month=str(eval_target_month),
                model_id=model_id,
                data_kind=DATA_KIND_SYNTHETIC,
                k=cfg.top_k,
            )
        )

        train_scores = calibrator.transform(model.predict_scores(train_df))
        fact_monitoring_frames.append(
            build_monitoring_monthly_rows(
                train_scores=train_scores,
                current_scores=eval_cal,
                ranked_df=ranked_eval,
                catalog_products=products,
                train_features=train_df,
                current_features=eval_df,
                run_id=run_id,
                target_month=str(eval_target_month),
                model_id=model_id,
                data_kind=DATA_KIND_SYNTHETIC,
                label_matured=True,
            )
        )

        models_meta.append(
            {
                "model_id": model_id,
                "model_family": model.__class__.__name__,
                "is_probabilistic": True,
                "calibration_method": calibrator.effective_method_,
            }
        )

        k7 = suite["by_k"][7]
        results.append(
            {
                "data_kind": DATA_KIND_SYNTHETIC,
                "execution_engine": EXECUTION_ENGINE_LOCAL,
                "model": model_id,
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
                "micro_pr_auc": bin_cal["micro"]["pr_auc"],
                "micro_roc_auc": bin_cal["micro"]["roc_auc"],
                "micro_brier_raw": bin_raw["micro"]["brier_score"],
                "micro_brier_calibrated": bin_cal["micro"]["brier_score"],
                "micro_ece_raw": bin_raw["micro"]["ece"],
                "micro_ece_calibrated": bin_cal["micro"]["ece"],
                "n_queries": suite["n_queries"],
                "total_positives": suite["total_positives"],
            }
        )

        for k_val, km in suite["by_k"].items():
            fact_ranking_rows.append(
                {
                    "run_id": run_id,
                    "data_kind": DATA_KIND_SYNTHETIC,
                    "execution_engine": EXECUTION_ENGINE_LOCAL,
                    "target_month": str(eval_target_month),
                    "model_id": model_id,
                    "cohort": "all_observable",
                    "k": int(k_val),
                    "query_count": suite["n_queries"],
                    "positive_query_count": suite["n_positive_queries"],
                    "total_positives": suite["total_positives"],
                    "sum_ap": km["sum_ap"],
                    "map_at_k": km["map"],
                    "recall_at_k": km["recall"],
                    "precision_at_k": km["precision"],
                    "precision_denominator": cfg.precision_denominator,
                    "ndcg_at_k": km["ndcg"],
                    "hit_rate_at_k": km["hit_rate"],
                    "catalog_coverage_at_k": km["catalog_coverage"],
                    "abstention_rate": suite["abstention_rate"],
                    "zero_positive_share": suite["zero_positive_share"],
                }
            )

        if model_id == "b2_logistic_ovr":
            # Also exercise unlabeled future scoring (latest snapshot -> next unlabeled month)
            unlabeled_ranked = score_cutoff_batch(
                silver,
                products,
                model,
                cutoff_month=unlabeled_cutoff_month,
                calibrator=calibrator,
                k=cfg.top_k,
                run_id=f"{run_id}_unlabeled",
                model_version=f"{model_id}_v1",
                data_version=data_version,
            )
            write_idempotent_slice(
                unlabeled_ranked,
                out / "unlabeled_scores",
                partition_key=f"{run_id}_{model_id}_{unlabeled_cutoff_month + 1}",
                key_cols=["run_id", "customer_id", "cutoff_month", "product_id"],
            )
            sample_cids = sorted(ranked_eval["customer_id"].astype(str).unique())[:10]
            demo_ranked = ranked_eval.loc[ranked_eval["customer_id"].astype(str).isin(sample_cids)].copy()

    bootstrap_ci = paired_bootstrap_ci(
        actual,
        preds_by_model["b0_popularity"],
        preds_by_model["b2_logistic_ovr"],
        lambda a, p: apk(a, p, 7),
        n_resamples=500,
        seed=cfg.seed,
    )

    fact_ranking_df = pd.DataFrame(fact_ranking_rows)
    fact_product_df = pd.concat(fact_product_frames, ignore_index=True)
    fact_monitoring_df = pd.concat(fact_monitoring_frames, ignore_index=True)

    export_powerbi_star_schema(
        out / "powerbi",
        products=products,
        models_meta=models_meta,
        fact_ranking=fact_ranking_df,
        fact_product=fact_product_df,
        fact_monitoring=fact_monitoring_df,
        synthetic_demo_rows=demo_ranked,
        is_synthetic_catalog=True,
    )

    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "paired_bootstrap_ci.json").write_text(
        json.dumps(
            {
                "data_kind": DATA_KIND_SYNTHETIC,
                "model_a": "b0_popularity",
                "model_b": "b2_logistic_ovr",
                "metric": "map_at_7",
                **bootstrap_ci,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fact_ranking_df.to_csv(out / "evaluation_by_month.csv", index=False, encoding="utf-8")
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
        "feature_version": FEATURE_VERSION_E3,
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
