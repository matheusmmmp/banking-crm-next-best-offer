"""Unified reproducible CLI for Banking CRM Next Best Offer (NBO).

Stages:
- ingest: validate authorized raw CSV + SHA-256 manifest; on Spark profiles also
  Bronze -> Silver + Quarantine Delta tables (idempotent per source file)
- prepare: point-in-time Gold Delta tables for the configured customer sample (Spark)
- train: expanding-window validation, candidate selection, isolated calibration, freeze + SHA-256
- evaluate: atomic single-open sealed final test (`open("x")`), bootstrap CI, SHAP, BI star schema
- score: serving-safe unlabeled monthly scoring (never reads labels)
- synthetic-all: local-smoke end-to-end run (train -> evaluate -> score) on synthetic data only
"""
from __future__ import annotations

import gc

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import joblib
import pandas as pd

from .config import (
    PROFILE_CONFIG_FILES,
    RunConfig,
    expand_env,
    load_profile,
    load_run_config,
    resolve_location,
    uses_spark,
)
from .competition import load_competition_snapshots
from .contracts import (
    SANTANDER_PRODUCTS,
    build_product_candidates,
    build_product_targets,
    compute_attrition_report,
)
from .explain import explain_tree_model
from .export import build_product_performance_rows, export_powerbi_star_schema
from .features import FEATURE_VERSION_E3, build_point_in_time_features
from .ingest import (
    EXECUTION_ENGINE_LOCAL,
    compute_file_sha256,
    generate_data_manifest,
    ingest_snapshots_local,
    write_idempotent_slice,
)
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
from .storage import RunStore
from .tracking import capture_environment, log_training_run
from .train import GradientBoostedPairModel, run_temporal_experiments

logger = get_logger("nbo.pipeline")

# Kept for backward compatibility; profiles now ship inside the package (nbo/configs).
PROFILE_CONFIG_MAP: dict[str, str] = {k: f"nbo/configs/{v}" for k, v in PROFILE_CONFIG_FILES.items()}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=str, allow_nan=False, ensure_ascii=False),
        encoding="utf-8",
    )


def get_git_revision() -> str:
    """Return current Git commit SHA or NBO_COMMIT_SHA fallback for deployed wheels."""
    override = os.getenv("NBO_COMMIT_SHA")
    if override:
        return override
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(_repo_root()),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _resolve_profile_config(profile: str, config_path: Path | None) -> RunConfig:
    if config_path is not None:
        return load_run_config(config_path)
    return load_profile(profile)


def _resolve_split_months(cfg: RunConfig) -> dict[str, Any]:
    if cfg.profile == "local-smoke":
        syn = cfg.raw.get("synthetic", {})
        val_raw = syn.get("validation_target_months", ["2015-04", "2015-05"])
        return {
            "validation": [pd.Period(str(m), freq="M") for m in val_raw],
            "calibration": pd.Period(str(syn.get("calibration_target_month", "2015-06")), freq="M"),
            "final_test": pd.Period(str(syn.get("final_test_target_month", "2015-07")), freq="M"),
            "unlabeled_scoring": pd.Period(
                str(syn.get("unlabeled_scoring_target_month", "2015-09")), freq="M"
            ),
        }
    return {
        "validation": list(cfg.protocol.validation),
        "calibration": cfg.protocol.calibration,
        "final_test": cfg.protocol.final_test,
        "unlabeled_scoring": cfg.protocol.unlabeled_scoring,
    }


def _load_local_tables(
    cfg: RunConfig,
    *,
    upper_target_month: pd.Period,
    include_targets: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str], str]:
    """Build Silver/Gold tables locally (synthetic smoke or sampled competition CSV), bounded by upper_target_month."""
    dq = cfg.raw.get("data_quality", {})
    if uses_spark(cfg):
        from .spark_stages import load_snapshots_spark

        raw_snaps, products, data_version, source_file = load_snapshots_spark(cfg)
    elif cfg.profile == "local-competition":
        sampling = cfg.raw.get("sampling", {})
        paths = cfg.raw.get("paths", {})
        raw_snaps, products, data_version = load_competition_snapshots(
            resolve_location(str(paths.get("raw_dir", "data/raw"))),
            sample_fraction=float(sampling.get("sample_fraction", 0.02)),
            hash_salt=str(sampling.get("hash_salt", "nbo_v1_local")),
            cache_dir=resolve_location(str(paths.get("cache_dir", "outputs/cache"))),
        )
        source_file = "data/raw/train_ver2.csv"
    else:
        syn = cfg.raw.get("synthetic", {})
        raw_snaps, products = generate_synthetic_snapshots(
            seed=cfg.seed,
            n_customers=int(syn.get("n_customers", 300)),
            n_products=int(syn.get("n_products", 8)),
            start_month=str(syn.get("start_month", "2015-01")),
            n_months=int(syn.get("n_months", 8)),
            gap_rate=float(syn.get("gap_rate", 0.05)),
            dropout_rate=float(syn.get("dropout_rate", 0.05)),
            null_state_rate=float(syn.get("null_state_rate", 0.02)),
        )
        digest = hashlib.sha256(raw_snaps.to_csv(index=False).encode("utf-8")).hexdigest()
        data_version = f"synthetic_sha256:{digest[:16]}"
        source_file = "synthetic_in_memory"

    ingest_res = ingest_snapshots_local(
        raw_snaps,
        products,
        run_id=f"{cfg.profile}_{cfg.seed}",
        source_file=source_file,
        data_version=data_version,
        max_quarantine_rate=float(dq.get("max_quarantine_rate", 0.05)),
        fail_on_duplicate_keys=bool(dq.get("fail_on_duplicate_keys", True)),
    )
    silver = ingest_res.silver[["customer_id", "month", *products]].copy()

    # Hard temporal ceiling: training never sees final_test labels; scoring never sees labels.
    max_snap_month = upper_target_month if include_targets else (upper_target_month - 1)
    silver = silver.loc[silver["month"] <= max_snap_month].copy()

    features = build_point_in_time_features(silver, products, feature_version=FEATURE_VERSION_E3)
    candidates = build_product_candidates(silver, products)
    candidates["target_month"] = candidates["cutoff_month"] + 1
    candidates = candidates.loc[candidates["target_month"] <= upper_target_month].copy()

    if not include_targets:
        return silver, features, candidates, None, products, data_version

    targets = build_product_targets(silver, products, candidates=candidates)
    return silver, features, candidates, targets, products, data_version


def run_train_stage(
    cfg: RunConfig,
    *,
    out_dir: Path,
    model_codes: list[str],
    tracking: bool = False,
    register: bool = False,
) -> dict[str, Any]:
    """Run expanding-window validation, isolated calibration, optional MLflow, and freeze."""
    if (out_dir / "frozen.json").exists() or (out_dir / "final_opened.json").exists():
        raise FileExistsError(
            f"Immutable run directory {out_dir} already contains frozen/evaluated artifacts; "
            "use a fresh --out directory."
        )
    if cfg.profile not in ("local-smoke", "local-competition") and not uses_spark(cfg):
        raise NotImplementedError(f"Profile {cfg.profile} has no snapshot source for training.")

    splits = _resolve_split_months(cfg)
    silver, features, candidates, targets, products, data_version = _load_local_tables(
        cfg, upper_target_month=splits["calibration"], include_targets=True
    )
    assert targets is not None
    source_label = "delta_silver" if uses_spark(cfg) else (
        "competition_csv" if cfg.profile == "local-competition" else "synthetic_in_memory"
    )

    dataset = (
        candidates.merge(
            targets,
            on=["customer_id", "cutoff_month", "target_month", "product_id"],
            how="inner",
            validate="one_to_one",
        ).merge(
            features,
            on=["customer_id", "cutoff_month"],
            how="left",
            validate="many_to_one",
        )
    )
    # Memory: the merged dataset replaces its inputs for the rest of the stage.
    del candidates, features
    gc.collect()

    fitted, val_df, champion, refit_train, cal_df = run_temporal_experiments(
        dataset=dataset,
        snapshots=silver,
        targets_df=targets,
        products=products,
        validation_months=splits["validation"],
        calibration_month=splits["calibration"],
        model_codes=model_codes,
        k=cfg.top_k,
        seed=cfg.seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = out_dir.name
    val_df.to_csv(out_dir / "validation.csv", index=False, encoding="utf-8")
    support_df = (
        refit_train.groupby("product_id", as_index=False)["y"]
        .agg(support_positives="sum", support_total="count")
        .sort_values("product_id")
    )
    support_df.to_csv(out_dir / "train_support.csv", index=False, encoding="utf-8")

    # Persist fitted artifacts + training score distributions for PSI monitoring reference
    train_score_ref = {
        code: artifact.predict_calibrated(refit_train) for code, artifact in fitted.items()
    }
    models_path = out_dir / "models.joblib"
    joblib.dump(
        {
            "artifacts": fitted,
            "train_score_reference": train_score_ref,
            "train_feature_sample": refit_train[
                [c for c in ("product_id", "owned_count_t", "owned_delta_1m", "null_product_count_t") if c in refit_train.columns]
            ].head(2000),
            "products": products,
        },
        models_path,
    )
    model_sha = compute_file_sha256(models_path)

    environment = capture_environment(_repo_root())
    _write_json(out_dir / "environment.json", environment)

    mlflow_info: dict[str, Any] = {}
    if tracking:
        mlflow_cfg = cfg.raw.get("mlflow", {})
        experiment = expand_env(
            str(mlflow_cfg.get("experiment", os.getenv("NBO_MLFLOW_EXPERIMENT", "Banking CRM NBO")))
        )
        registered_model = (
            expand_env(str(mlflow_cfg.get("registered_model", "nbo_ranker"))) if register else None
        )
        mlflow_info = log_training_run(
            out_dir=out_dir,
            run_name=run_id,
            params={
                "profile": cfg.profile,
                "data_kind": cfg.data_kind,
                "execution_engine": cfg.execution_engine,
                "seed": cfg.seed,
                "data_version": data_version,
                "feature_version": FEATURE_VERSION_E3,
                "git_commit": environment["git_commit"],
                "calibration_month": str(splits["calibration"]),
                "champion_candidate": champion,
                "train_pairs": len(refit_train),
                "calibration_pairs": len(cal_df),
                "model_sha256": model_sha,
            },
            validation_df=val_df,
            champion_code=champion,
            champion_artifact=fitted[champion],
            input_example=cal_df,
            experiment=experiment,
            registered_model=registered_model,
            environment=environment,
        )
    mlflow_run_id: str | None = mlflow_info.get("mlflow_run_id")

    frozen: dict[str, Any] = {
        "run_id": run_id,
        "git_commit": get_git_revision(),
        "git_dirty": environment.get("git_dirty"),
        "profile": cfg.profile,
        "data_kind": cfg.data_kind,
        "execution_engine": cfg.execution_engine,
        "data_version": data_version,
        "feature_version": FEATURE_VERSION_E3,
        "seed": cfg.seed,
        "top_k": cfg.top_k,
        "models": list(model_codes),
        "champion_candidate": champion,
        "promotion_status": "candidate_not_promoted",
        "calibration_month": str(splits["calibration"]),
        "final_test_month": str(splits["final_test"]),
        "unlabeled_scoring_month": str(splits["unlabeled_scoring"]),
        "products": products,
        "model_sha256": model_sha,
        "mlflow_run_id": mlflow_run_id,
        "registered_model_version": mlflow_info.get("registered_version"),
        "snapshot_source": source_label,
        "environment": {
            "python": environment["python"],
            "platform": environment["platform"],
            "databricks_runtime": environment["databricks_runtime"],
            "key_packages": environment["key_packages"],
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "frozen.json", frozen)
    log_event(
        logger,
        "Frozen training bundle",
        run_id=run_id,
        champion_candidate=champion,
        model_sha256=model_sha[:12],
    )
    return frozen


def load_frozen_bundle(
    cfg: RunConfig,
    out_dir: Path,
    *,
    verify_git_commit: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and cryptographically verify frozen artifacts against tampering or drift."""
    frozen_path = out_dir / "frozen.json"
    models_path = out_dir / "models.joblib"
    if not frozen_path.exists() or not models_path.exists():
        raise FileNotFoundError(f"Frozen bundle missing in {out_dir}; run train stage first.")

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen["profile"] != cfg.profile:
        raise ValueError(f"Profile mismatch: frozen={frozen['profile']} vs current={cfg.profile}")
    actual_sha = compute_file_sha256(models_path)
    if frozen["model_sha256"] != actual_sha:
        raise ValueError("Frozen models.joblib SHA-256 integrity check failed (artifact modified).")
    if verify_git_commit and frozen["git_commit"] != get_git_revision():
        raise ValueError(
            f"Git commit changed since freeze (frozen={frozen['git_commit']}, current={get_git_revision()})."
        )
    bundle = joblib.load(models_path)
    return frozen, bundle


def run_evaluate_stage(
    cfg: RunConfig,
    *,
    out_dir: Path,
    open_final_test: bool = False,
    verify_git_commit: bool = True,
    store: RunStore | None = None,
) -> dict[str, Any]:
    """Open the sealed final test AT MOST ONCE using atomic OS file creation (`open('x')`).

    With a remote ``store`` the seal is created at the destination before labels are read.
    """
    frozen, bundle = load_frozen_bundle(cfg, out_dir, verify_git_commit=verify_git_commit)

    if cfg.profile != "local-smoke" and not open_final_test:
        raise PermissionError(
            "Sealed final test requires explicit --open-final-test confirmation after reviewing freeze."
        )

    # Atomic single-open marker BEFORE any test labels are loaded.
    seal_payload = {
        "run_id": frozen["run_id"],
        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_test_month": frozen["final_test_month"],
    }
    if store is not None and store.remote:
        store.create_exclusive("final_opened.json", seal_payload)
    else:
        with (out_dir / "final_opened.json").open("x", encoding="utf-8") as handle:
            json.dump(seal_payload, handle, indent=2)

    splits = _resolve_split_months(cfg)
    final_month: pd.Period = splits["final_test"]
    final_cutoff = final_month - 1

    silver, features, candidates, targets, products, data_version = _load_local_tables(
        cfg, upper_target_month=final_month, include_targets=True
    )
    assert targets is not None
    if data_version != frozen["data_version"]:
        raise ValueError("Data version changed between freeze and final evaluation.")

    dataset = (
        candidates.merge(
            targets,
            on=["customer_id", "cutoff_month", "target_month", "product_id"],
            how="inner",
            validate="one_to_one",
        ).merge(
            features,
            on=["customer_id", "cutoff_month"],
            how="left",
            validate="many_to_one",
        )
    )
    eval_df = dataset.loc[(dataset["target_month"] == final_month) & dataset["observed"]].copy()
    train_for_shap = dataset.loc[(dataset["target_month"] < splits["calibration"]) & dataset["observed"]].copy()
    actual = build_observable_actual_map(silver, targets, target_month=final_month)
    observable_cids = {cid for cid, _ in actual}

    fact_ranking_rows: list[dict[str, Any]] = []
    fact_product_frames: list[pd.DataFrame] = []
    fact_monitoring_frames: list[pd.DataFrame] = []
    budget_frames: list[pd.DataFrame] = []
    models_meta: list[dict[str, Any]] = []
    summary_results: list[dict[str, Any]] = []
    preds_by_model: dict[str, dict[tuple[str, pd.Period], list[str]]] = {}
    shap_global_frames: list[pd.DataFrame] = []
    shap_local_frames: list[pd.DataFrame] = []
    demo_ranked: pd.DataFrame | None = None

    for code, artifact in bundle["artifacts"].items():
        ranked_full = score_cutoff_batch(
            silver,
            products,
            artifact.model,
            cutoff_month=final_cutoff,
            calibrator=artifact.calibrator,
            k=cfg.top_k,
            run_id=frozen["run_id"],
            model_version=code,
            data_version=data_version,
        )
        ranked_eval = ranked_full.loc[ranked_full["customer_id"].astype(str).isin(observable_cids)].copy()
        preds = {
            (str(cid), cut): grp["product_id"].tolist()
            for (cid, cut), grp in ranked_eval.groupby(["customer_id", "cutoff_month"])
        }
        preds_by_model[code] = preds

        eval_obs = eval_df.loc[eval_df["customer_id"].astype(str).isin(observable_cids)].copy()
        eval_cal_scores = artifact.predict_calibrated(eval_obs)
        scored_eval = eval_obs[["customer_id", "cutoff_month", "product_id", "y"]].copy()
        scored_eval["model_score"] = eval_cal_scores

        suite = evaluate_ranking_suite(
            actual,
            preds,
            products,
            ks=(1, 3, 7),
            precision_denominator=cfg.precision_denominator,
        )
        bin_metrics = binary_classification_metrics(
            scored_eval["y"].astype(int).to_numpy(),
            eval_cal_scores,
            products=scored_eval["product_id"].to_numpy(),
            is_probability=True,
        )

        budget_df = simulate_contact_budget(scored_eval, unit="customer")
        budget_df["model"] = code
        budget_df["data_kind"] = cfg.data_kind
        budget_frames.append(budget_df)

        fact_product_frames.append(
            build_product_performance_rows(
                scored_eval_df=scored_eval,
                ranked_df=ranked_eval,
                run_id=frozen["run_id"],
                target_month=str(final_month),
                model_id=code,
                data_kind=cfg.data_kind,
                k=cfg.top_k,
            )
        )

        fact_monitoring_frames.append(
            build_monitoring_monthly_rows(
                train_scores=bundle["train_score_reference"][code],
                current_scores=eval_cal_scores,
                ranked_df=ranked_eval,
                catalog_products=products,
                train_features=bundle["train_feature_sample"],
                current_features=eval_obs,
                run_id=frozen["run_id"],
                target_month=str(final_month),
                model_id=code,
                data_kind=cfg.data_kind,
                label_matured=True,
            )
        )

        models_meta.append(
            {
                "model_id": code,
                "model_family": artifact.model.__class__.__name__,
                "is_probabilistic": True,
                "calibration_method": artifact.calibrator.effective_method_,
            }
        )

        k7 = suite["by_k"][7]
        summary_results.append(
            {
                "data_kind": cfg.data_kind,
                "execution_engine": cfg.execution_engine,
                "model": code,
                "target_month": str(final_month),
                "map_at_7": k7["map"],
                "sum_ap_at_7": k7["sum_ap"],
                "query_count": k7["query_count"],
                "recall_at_7": k7["recall"],
                "precision_at_7": k7["precision"],
                "ndcg_at_7": k7["ndcg"],
                "hit_rate_at_7": k7["hit_rate"],
                "catalog_coverage_at_7": k7["catalog_coverage"],
                "micro_pr_auc": bin_metrics["micro"]["pr_auc"],
                "micro_roc_auc": bin_metrics["micro"]["roc_auc"],
                "micro_brier": bin_metrics["micro"]["brier_score"],
                "micro_ece": bin_metrics["micro"]["ece"],
            }
        )

        for k_val, km in suite["by_k"].items():
            fact_ranking_rows.append(
                {
                    "run_id": frozen["run_id"],
                    "data_kind": cfg.data_kind,
                    "execution_engine": cfg.execution_engine,
                    "target_month": str(final_month),
                    "model_id": code,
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

        if isinstance(artifact.model, GradientBoostedPairModel):
            try:
                g_shap, l_shap = explain_tree_model(
                    artifact.model,
                    train_for_shap,
                    eval_obs,
                    seed=cfg.seed,
                    include_local_synthetic=(cfg.profile == "local-smoke"),
                )
                shap_global_frames.append(g_shap.assign(run_id=frozen["run_id"], target_month=str(final_month)))
                if not l_shap.empty:
                    shap_local_frames.append(l_shap.assign(data_kind=cfg.data_kind))
            except ImportError:
                log_event(logger, "SHAP not installed; skipping tree explanations", model=code)

        if code == frozen["champion_candidate"] and cfg.profile == "local-smoke":
            sample_cids = sorted(ranked_eval["customer_id"].astype(str).unique())[:10]
            demo_ranked = ranked_eval.loc[ranked_eval["customer_id"].astype(str).isin(sample_cids)].copy()

    # Paired bootstrap against B0 (or first model if B0 not present)
    ref_model = "B0" if "B0" in preds_by_model else next(iter(preds_by_model))
    boot_rows = []
    for code, preds in preds_by_model.items():
        ci = paired_bootstrap_ci(
            actual,
            preds_by_model[ref_model],
            preds,
            lambda a, p: apk(a, p, cfg.top_k),
            n_resamples=500,
            seed=cfg.seed,
        )
        boot_rows.append({"model_id": code, "reference_model": ref_model, "data_kind": cfg.data_kind, **ci})

    fact_ranking_df = pd.DataFrame(fact_ranking_rows)
    fact_product_df = pd.concat(fact_product_frames, ignore_index=True)
    fact_monitoring_df = pd.concat(fact_monitoring_frames, ignore_index=True)

    bi_dir = out_dir / "bi"
    export_powerbi_star_schema(
        bi_dir,
        products=products,
        models_meta=models_meta,
        fact_ranking=fact_ranking_df,
        fact_product=fact_product_df,
        fact_monitoring=fact_monitoring_df,
        synthetic_demo_rows=demo_ranked,
        is_synthetic_catalog=(cfg.profile == "local-smoke"),
    )
    pd.DataFrame(boot_rows).to_csv(bi_dir / "paired_bootstrap_ci.csv", index=False, encoding="utf-8")
    pd.concat(budget_frames, ignore_index=True).to_csv(
        bi_dir / "contact_budget_simulation.csv", index=False, encoding="utf-8"
    )
    compute_attrition_report(silver, products).to_csv(
        bi_dir / "attrition_report.csv", index=False, encoding="utf-8"
    )
    if shap_global_frames:
        pd.concat(shap_global_frames, ignore_index=True).to_csv(
            bi_dir / "shap_global.csv", index=False, encoding="utf-8"
        )
    if shap_local_frames:
        pd.concat(shap_local_frames, ignore_index=True).to_csv(
            bi_dir / "synthetic_shap_local.csv", index=False, encoding="utf-8"
        )

    _write_json(out_dir / "final_metrics.json", summary_results)
    _write_json(
        out_dir / "final_completed.json",
        {
            "status": "completed",
            "run_id": frozen["run_id"],
            "data_kind": cfg.data_kind,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return {"summary": summary_results, "bi_dir": str(bi_dir)}


def run_score_stage(
    cfg: RunConfig,
    *,
    out_dir: Path,
    verify_git_commit: bool = True,
) -> dict[str, Any]:
    """Serving-safe unlabeled monthly scoring (never consults labels)."""
    frozen, bundle = load_frozen_bundle(cfg, out_dir, verify_git_commit=verify_git_commit)
    splits = _resolve_split_months(cfg)
    scoring_target: pd.Period = splits["unlabeled_scoring"]
    scoring_cutoff = scoring_target - 1

    silver, _, _, _, products, data_version = _load_local_tables(
        cfg, upper_target_month=scoring_target, include_targets=False
    )
    if data_version != frozen["data_version"]:
        raise ValueError("Data version changed between freeze and scoring.")

    champion = frozen["champion_candidate"]
    artifact = bundle["artifacts"][champion]
    ranked = score_cutoff_batch(
        silver,
        products,
        artifact.model,
        cutoff_month=scoring_cutoff,
        calibrator=artifact.calibrator,
        k=cfg.top_k,
        run_id=frozen["run_id"],
        model_version=champion,
        data_version=data_version,
    )
    out_path = write_idempotent_slice(
        ranked,
        out_dir / "scores",
        partition_key=f"scores_{scoring_target}",
        key_cols=["run_id", "customer_id", "cutoff_month", "product_id"],
    )
    result = {
        "run_id": frozen["run_id"],
        "model": champion,
        "scoring_cutoff_month": str(scoring_cutoff),
        "scoring_target_month": str(scoring_target),
        "data_kind": cfg.data_kind,
        "ranked_rows": int(len(ranked)),
        "ranked_customers": int(ranked["customer_id"].nunique()) if not ranked.empty else 0,
        "labels_used": False,
        "output_file": out_path.relative_to(out_dir).as_posix(),
    }
    _write_json(out_dir / "scoring_summary.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Banking CRM Next Best Offer (NBO) unified CLI.")
    parser.add_argument(
        "stage",
        choices=["ingest", "prepare", "train", "evaluate", "score", "synthetic-all"],
    )
    parser.add_argument("--profile", default="local-smoke", choices=sorted(PROFILE_CONFIG_FILES))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--source", default=None, help="Raw CSV (local path, /Volumes/... or fsspec URL)")
    parser.add_argument(
        "--out",
        default="outputs/nbo-run",
        help="Run directory: local path, /Volumes/... or fsspec URL (abfss://, s3://, gs://)",
    )
    parser.add_argument("--models", default="B0,B1,B2,B2_possession")
    parser.add_argument("--tracking", action="store_true")
    parser.add_argument(
        "--register",
        action="store_true",
        help="With --tracking: register the champion candidate (no alias; promotion stays manual)",
    )
    parser.add_argument("--open-final-test", action="store_true")
    parser.add_argument("--authorized-source", action="store_true")
    parser.add_argument("--commit", default=None)
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Set an environment variable used by the profile (e.g. NBO_CATALOG=workspace); "
        "serverless jobs take parameters, not environment variables",
    )
    args = parser.parse_args(argv)

    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            parser.error(f"--env expects KEY=VALUE, got {item!r}")
        os.environ[key] = value
    if args.commit:
        os.environ["NBO_COMMIT_SHA"] = args.commit
    if args.register and not args.tracking:
        parser.error("--register requires --tracking")

    cfg = _resolve_profile_config(args.profile, args.config)
    model_codes = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.stage == "ingest":
        if not args.authorized_source:
            raise PermissionError(
                "Authorized Kaggle rules acceptance required: pass --authorized-source explicitly."
            )
        if args.source is None:
            raise ValueError("--source path is required for ingest stage")
        with RunStore(args.out) as store:
            if uses_spark(cfg):
                from .spark_stages import run_ingest_spark

                result: Any = run_ingest_spark(
                    cfg, source=args.source, run_id=store.run_id, store_dir=store.local_dir
                )
            else:
                result = generate_data_manifest(
                    [resolve_location(args.source)],
                    output_path=store.local_dir / "manifest.json",
                    expected_products=SANTANDER_PRODUCTS,
                )
        print(json.dumps(result, indent=2, default=str))
    elif args.stage == "prepare":
        if not uses_spark(cfg):
            raise NotImplementedError(
                "prepare builds Gold Delta tables; use a Spark profile (databricks-dev, databricks-repro, full). "
                "Local profiles build Gold in memory inside train/evaluate/score."
            )
        from .spark_stages import run_prepare_spark

        with RunStore(args.out) as store:
            result = run_prepare_spark(cfg, run_id=store.run_id, store_dir=store.local_dir)
        print(json.dumps(result, indent=2, default=str))
    elif args.stage == "train":
        with RunStore(args.out) as store:
            if store.has("frozen.json") or store.has("final_opened.json"):
                raise FileExistsError(f"Immutable run directory {store.location} already has a freeze.")
            frozen = run_train_stage(
                cfg,
                out_dir=store.local_dir,
                model_codes=model_codes,
                tracking=args.tracking,
                register=args.register,
            )
        print(json.dumps(frozen, indent=2))
    elif args.stage == "evaluate":
        with RunStore(args.out) as store:
            res = run_evaluate_stage(
                cfg, out_dir=store.local_dir, open_final_test=args.open_final_test, store=store
            )
        print(json.dumps(res["summary"], indent=2))
    elif args.stage == "score":
        with RunStore(args.out) as store:
            res = run_score_stage(cfg, out_dir=store.local_dir)
        print(json.dumps(res, indent=2))
    elif args.stage == "synthetic-all":
        if cfg.profile != "local-smoke":
            raise ValueError("synthetic-all is restricted to profile=local-smoke")
        with RunStore(args.out) as store:
            frozen = run_train_stage(
                cfg,
                out_dir=store.local_dir,
                model_codes=model_codes,
                tracking=args.tracking,
                register=args.register,
            )
            eval_res = run_evaluate_stage(cfg, out_dir=store.local_dir, open_final_test=True, store=store)
            score_res = run_score_stage(cfg, out_dir=store.local_dir)
        print(
            json.dumps(
                {
                    "data_kind": DATA_KIND_SYNTHETIC,
                    "execution_engine": EXECUTION_ENGINE_LOCAL,
                    "champion_candidate": frozen["champion_candidate"],
                    "final_metrics": eval_res["summary"],
                    "scoring": score_res,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
