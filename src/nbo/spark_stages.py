"""Spark/Delta stages of the CLI (profiles with ``execution_engine: pyspark_delta``).

- ``ingest``: raw CSV -> Bronze (lineage columns) -> Silver + Quarantine, fail-fast on
  quality, idempotent per source file (``replaceWhere source_sha256 = ...``).
- ``prepare``: Silver -> deterministic customer sample -> Gold point-in-time tables,
  idempotent per data version.
- :func:`load_snapshots_spark`: Silver sample collected (bounded) for train/evaluate/score.

Modelling stays in pandas on purpose: features for training, evaluation and serving
come from one implementation (:mod:`nbo.features`), so there is no train/serve skew
between a Spark feature path and a pandas scoring path. The Spark Gold tables are
published for BI/feature tables and checked against pandas by the parity tests.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

import pandas as pd

from .competition import TRAIN_FILE, competition_data_version, train_sha256
from .config import RunConfig, expand_env, is_uri, resolve_location
from .contracts import SANTANDER_PRODUCTS
from .features import FEATURE_VERSION_E3
from .ingest import DataQualityError, generate_data_manifest
from . import storage

EXECUTION_ENGINE_SPARK = "pyspark_delta"


def _paths(cfg: RunConfig) -> dict[str, str]:
    raw = cfg.raw.get("paths", {})
    keys = ("raw_dir", "bronze_table", "silver_table", "quarantine_table", "gold_prefix")
    missing = [k for k in keys if k not in raw]
    if missing:
        raise ValueError(f"Profile {cfg.profile} is missing paths: {missing}")
    out = {k: resolve_location(raw[k]) if k == "raw_dir" else _expand_name(raw[k]) for k in keys}
    return out


def _expand_name(value: str) -> str:
    expanded = expand_env(str(value))
    # Table names stay as-is; relative Delta paths are anchored like other locations.
    if expanded.startswith(("./", "../")):
        return resolve_location(expanded)
    return expanded


def _sampling(cfg: RunConfig) -> tuple[float, str]:
    sampling = cfg.raw.get("sampling", {})
    fraction = float(sampling.get("sample_fraction", 1.0)) if sampling.get("sample_by_customer_hash", False) else 1.0
    return fraction, str(sampling.get("hash_salt", "nbo_v1"))


def _spark() -> Any:
    from .spark_prepare import build_spark_session

    return build_spark_session(app_name="nbo")


def run_ingest_spark(
    cfg: RunConfig,
    *,
    source: str,
    run_id: str,
    store_dir: Any,
) -> dict[str, Any]:
    """Raw CSV -> Bronze -> Silver + Quarantine as Delta tables."""
    from pyspark.sql import functions as F

    from .spark_prepare import read_bronze_csv, validate_silver_spark, write_delta_slice

    paths = _paths(cfg)
    source = resolve_location(source)
    source_dir = source.replace("\\", "/").rsplit("/", 1)[0]
    manifest_path = storage.join(source_dir, "manifest.json")
    if not storage.exists(manifest_path):
        if is_uri(source):
            raise FileNotFoundError(
                f"{manifest_path} is required for URL sources; generate it with scripts/generate_manifest.py."
            )
        generate_data_manifest([source], output_path=manifest_path, expected_products=SANTANDER_PRODUCTS)
    manifest = json.loads(storage.read_text(manifest_path))
    file_sha = train_sha256(source_dir) if source.endswith(TRAIN_FILE) else None
    if file_sha is None:
        entry = next(
            (e for e in manifest.get("files", []) if source.replace("\\", "/").endswith(str(e.get("file_name")))),
            None,
        )
        if entry is None:
            raise ValueError(f"{source} is not listed in {manifest_path}")
        file_sha = str(entry["sha256"])

    spark = _spark()
    bronze = read_bronze_csv(spark, source, file_sha256=file_sha, run_id=run_id)
    missing_cols = [c for c in ("fecha_dato", "ncodpers", *SANTANDER_PRODUCTS) if c not in bronze.columns]
    dq = cfg.raw.get("data_quality", {})
    if missing_cols and dq.get("fail_on_schema_mismatch", True):
        raise DataQualityError(f"Schema mismatch: missing columns {missing_cols}")

    write_delta_slice(bronze, paths["bronze_table"], slice_column="source_sha256", slice_value=file_sha)
    bronze_tbl = storage_read(spark, paths["bronze_table"]).filter(F.col("source_sha256") == file_sha)

    silver, quarantine = validate_silver_spark(bronze_tbl, SANTANDER_PRODUCTS)
    silver = silver.withColumn("source_sha256", F.lit(file_sha))
    quarantine = quarantine.select(
        "ncodpers",
        "fecha_dato",
        "duplicate_count",
        "source_file",
        "source_sha256",
        "ingest_run_id",
        "source_row",
    )
    n_bronze = bronze_tbl.count()
    n_quarantine = quarantine.count()
    rate = (n_quarantine / n_bronze) if n_bronze else 0.0
    write_delta_slice(quarantine, paths["quarantine_table"], slice_column="source_sha256", slice_value=file_sha)
    max_rate = float(dq.get("max_quarantine_rate", 0.02))
    if rate > max_rate:
        raise DataQualityError(
            f"Quarantine rate {rate:.4%} exceeds max_quarantine_rate {max_rate:.2%}; "
            f"inspect {paths['quarantine_table']}"
        )
    write_delta_slice(silver, paths["silver_table"], slice_column="source_sha256", slice_value=file_sha)
    n_silver = storage_read(spark, paths["silver_table"]).filter(F.col("source_sha256") == file_sha).count()

    summary = {
        "stage": "ingest",
        "run_id": run_id,
        "profile": cfg.profile,
        "execution_engine": EXECUTION_ENGINE_SPARK,
        "source": source,
        "source_sha256": file_sha,
        "manifest_data_version": manifest.get("data_version"),
        "bronze_rows": int(n_bronze),
        "silver_rows": int(n_silver),
        "quarantine_rows": int(n_quarantine),
        "quarantine_rate": rate,
        "tables": {k: paths[k] for k in ("bronze_table", "silver_table", "quarantine_table")},
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "ingest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def storage_read(spark: Any, target: str) -> Any:
    from .spark_prepare import read_delta

    return read_delta(spark, target)


def _sampled_silver(cfg: RunConfig, spark: Any) -> tuple[Any, str, str]:
    from pyspark.sql import functions as F

    from .spark_prepare import sample_customers_spark

    paths = _paths(cfg)
    file_sha = train_sha256(paths["raw_dir"])
    fraction, salt = _sampling(cfg)
    silver = storage_read(spark, paths["silver_table"]).filter(F.col("source_sha256") == file_sha)
    sampled = sample_customers_spark(silver, fraction=fraction, salt=salt)
    return sampled, file_sha, competition_data_version(file_sha, fraction, salt)


def run_prepare_spark(cfg: RunConfig, *, run_id: str, store_dir: Any) -> dict[str, Any]:
    """Silver -> sample -> Gold point-in-time tables, idempotent per data version."""
    from pyspark.sql import functions as F

    from .spark_prepare import build_gold_spark, write_delta_slice

    paths = _paths(cfg)
    spark = _spark()
    sampled, _, data_version = _sampled_silver(cfg, spark)
    silver_cols = sampled.select("customer_id", "month", *SANTANDER_PRODUCTS)
    features, candidates, targets, query_pop = build_gold_spark(
        silver_cols, SANTANDER_PRODUCTS, feature_version=FEATURE_VERSION_E3
    )
    counts: dict[str, int] = {}
    for name, df in (
        ("customer_features", features),
        ("product_candidates", candidates),
        ("product_targets", targets),
        ("query_population", query_pop),
    ):
        target = f"{paths['gold_prefix']}_{name}"
        write_delta_slice(
            df.withColumn("data_version", F.lit(data_version)),
            target,
            slice_column="data_version",
            slice_value=data_version,
        )
        counts[name] = int(
            storage_read(spark, target).filter(F.col("data_version") == data_version).count()
        )
    summary = {
        "stage": "prepare",
        "run_id": run_id,
        "profile": cfg.profile,
        "execution_engine": EXECUTION_ENGINE_SPARK,
        "data_version": data_version,
        "feature_version": FEATURE_VERSION_E3,
        "gold_rows": counts,
        "gold_prefix": paths["gold_prefix"],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_snapshots_spark(cfg: RunConfig) -> tuple[pd.DataFrame, list[str], str, str]:
    """Collect the sampled Silver (bounded) in the same layout as the pandas CSV loader.

    Returns ``(raw_snapshots, products, data_version, source_file)``; ``data_version``
    equals the pandas loader's for the same file and sample, so frozen runs line up.
    """
    from .spark_prepare import bounded_to_pandas

    spark = _spark()
    sampled, _, data_version = _sampled_silver(cfg, spark)
    sampling = cfg.raw.get("sampling", {})
    pdf = bounded_to_pandas(
        sampled.select("customer_id", "month", *SANTANDER_PRODUCTS, "source_row"),
        max_rows=int(sampling.get("max_collect_rows", 1_500_000)),
        max_bytes=int(sampling.get("max_collect_bytes", 4 * 1024**3)),
    )
    products = list(SANTANDER_PRODUCTS)
    raw = pd.DataFrame(
        {
            "customer_id": pdf["customer_id"].astype(str),
            "month": pd.to_datetime(pdf["month"]).dt.strftime("%Y-%m-%d"),
        }
    )
    for prod in products:
        raw[prod] = pd.to_numeric(pdf[prod], errors="coerce").astype("float32")
    order = pdf["source_row"].to_numpy().argsort(kind="mergesort")
    raw = raw.iloc[order].reset_index(drop=True)
    return raw, products, data_version, _paths(cfg)["silver_table"]
