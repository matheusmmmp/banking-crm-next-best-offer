"""PySpark + Spark SQL Medallion transforms and bounded pandas collection.

Implements Silver validation/quarantine, deterministic customer-hash sampling before
unpivot/long, calendar-aware point-in-time Gold features/candidates/targets, and strict
row/memory-bounded collection so the full Santander dataset is never collected blindly.

NOTE: PySpark and Delta Lake are optional dependencies validated in Spark/Databricks
runtimes (opt-in tests `NBO_SPARK_TEST=1` / `NBO_DELTA_TEST=1`).
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from operator import add
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .features import FEATURE_VERSION_E3


def build_spark_session(app_name: str = "nbo-pipeline", enable_delta: bool = True) -> Any:
    """Create or retrieve a SparkSession (Databricks serverless or local Spark)."""
    from pyspark.sql import SparkSession

    if os.getenv("DATABRICKS_RUNTIME_VERSION"):
        return SparkSession.builder.getOrCreate()

    builder = (
        SparkSession.builder.master("local[2]")
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
    )
    if enable_delta:
        from delta import configure_spark_with_delta_pip

        builder = (
            builder.config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
        )
        return configure_spark_with_delta_pip(builder).getOrCreate()
    return builder.getOrCreate()


def validate_silver_spark(bronze_df: Any, products: Sequence[str]) -> tuple[Any, Any]:
    """Validate Bronze rows into typed Silver snapshots and Quarantine on Spark.

    Contract:
    - Unique (customer_id, as_of_month)
    - Product indicators strictly in {0, 1, NULL}; NULL is never coerced to 0
    - Invalid keys, unparseable dates, invalid product values, or duplicates go to quarantine
    """
    from pyspark.sql import Window, functions as F

    parsed_date = F.expr("try_cast(fecha_dato as date)")
    valid = (
        F.col("ncodpers").isNotNull()
        & F.trim(F.col("ncodpers")).rlike("^[0-9]+$")
        & parsed_date.isNotNull()
    )
    work = bronze_df.withColumn("customer_id", F.trim(F.col("ncodpers"))).withColumn(
        "as_of_month", F.trunc(parsed_date, "month")
    )

    for prod in products:
        raw_val = F.trim(F.col(prod))
        is_missing = raw_val.isNull() | raw_val.isin("", "NA", "NULL")
        valid = valid & (is_missing | raw_val.isin("0", "1", "0.0", "1.0"))
        work = work.withColumn(
            f"{prod}__typed",
            F.when(raw_val.isin("0", "0.0"), F.lit(0))
            .when(raw_val.isin("1", "1.0"), F.lit(1))
            .cast("int"),
        )

    dup_window = Window.partitionBy("customer_id", "as_of_month")
    work = work.withColumn("duplicate_count", F.count("*").over(dup_window))
    work = work.withColumn(
        "quality_ok",
        F.coalesce(valid & (F.col("duplicate_count") == F.lit(1)), F.lit(False)),
    )

    lineage = [F.col("source_row")] if "source_row" in bronze_df.columns else []
    silver = work.filter(F.col("quality_ok")).select(
        "customer_id",
        F.col("as_of_month").alias("month"),
        *[F.col(f"{p}__typed").alias(p) for p in products],
        *lineage,
    )
    quarantine = work.filter(~F.col("quality_ok"))
    return silver, quarantine


def sample_customers_spark(
    silver_df: Any,
    *,
    fraction: float,
    salt: str,
) -> Any:
    """Deterministic customer-level hash sampling BEFORE unpivot/long operations.

    Same rule as the pandas sampler (:func:`nbo.ingest.customer_hash_mask`):
    ``int(sha256(f"{salt}:{customer_id}")[:8], 16) % 10_000 < int(fraction * 10_000)``,
    so local and Databricks runs keep exactly the same customers.
    """
    from pyspark.sql import functions as F

    from .ingest import HASH_BUCKETS, sample_threshold

    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return silver_df
    digest = F.sha2(F.concat(F.lit(f"{salt}:"), F.col("customer_id").cast("string")), 256)
    bucket = F.pmod(F.conv(F.substring(digest, 1, 8), 16, 10).cast("long"), F.lit(HASH_BUCKETS))
    return silver_df.filter(bucket < F.lit(sample_threshold(fraction)))


def read_bronze_csv(
    spark: Any,
    source: str,
    *,
    file_sha256: str,
    run_id: str,
) -> Any:
    """Read the raw CSV as strings (no inference) and add Bronze lineage columns."""
    from pyspark.sql import functions as F

    raw = spark.read.option("header", True).option("inferSchema", False).csv(str(source))
    return (
        raw.withColumn("source_file", F.lit(str(source).replace("\\", "/").rsplit("/", 1)[-1]))
        .withColumn("source_sha256", F.lit(file_sha256))
        .withColumn("ingest_ts", F.current_timestamp())
        .withColumn("ingest_run_id", F.lit(run_id))
        # File order (partitions are read in order): lets the collected sample keep the
        # CSV row order of the pandas loader, so both engines feed identical frames.
        .withColumn("source_row", F.monotonically_increasing_id())
    )


def is_path_target(target: str) -> bool:
    """Delta path (local, Volume or URL) rather than a Unity Catalog / metastore table name."""
    t = str(target)
    return (
        "://" in t
        or t.startswith(("/", "./", "../", "\\"))
        or (len(t) > 2 and t[1] == ":" and t[2] in "/\\")
    )


def _delta_exists(spark: Any, target: str) -> bool:
    if is_path_target(target):
        try:
            spark.read.format("delta").load(str(target)).limit(0).collect()
            return True
        except Exception:  # noqa: BLE001 - Spark raises AnalysisException subclasses
            return False
    return bool(spark.catalog.tableExists(target))


def read_delta(spark: Any, target: str) -> Any:
    """Read a Delta table by name or by path."""
    if is_path_target(target):
        return spark.read.format("delta").load(str(target))
    return spark.read.table(target)


def write_delta_slice(
    spark_df: Any,
    target: str,
    *,
    slice_column: str,
    slice_value: str,
) -> None:
    """Idempotent Delta write of one slice (``slice_column == slice_value``).

    First write creates the table; later writes use ``replaceWhere`` so re-running the
    same file or sample replaces its rows without duplicating keys or touching others.
    """
    from pyspark.sql import functions as F

    df = spark_df.withColumn(slice_column, F.lit(slice_value)) if slice_column not in spark_df.columns else spark_df
    writer = df.write.format("delta").option("overwriteSchema", "false")
    if _delta_exists(df.sparkSession, target):
        writer = writer.mode("overwrite").option("replaceWhere", f"{slice_column} = '{slice_value}'")
    else:
        writer = writer.mode("overwrite")
    if is_path_target(target):
        writer.save(str(target))
    else:
        writer.saveAsTable(target)


def build_gold_spark(
    silver_df: Any,
    products: Sequence[str],
    *,
    feature_version: str = FEATURE_VERSION_E3,
) -> tuple[Any, Any, Any, Any]:
    """Build point-in-time Gold tables natively in PySpark + Spark SQL.

    Returns (customer_features, product_candidates, product_targets, query_population).
    """
    from pyspark.sql import Window, functions as F

    prod_list = list(products)
    order_w = Window.partitionBy("customer_id").orderBy("month")
    prior_w = order_w.rowsBetween(Window.unboundedPreceding, 0)

    s = silver_df.withColumn("month_index", F.year("month") * F.lit(12) + F.month("month"))
    s = s.withColumn(
        "has_prev_1m_snapshot",
        F.coalesce(
            ((F.col("month_index") - F.lag("month_index").over(order_w)) == F.lit(1)).cast("int"),
            F.lit(0),
        ),
    )
    s = s.withColumn(
        "owned_count_t",
        reduce(add, [F.coalesce(F.when(F.col(p) == 1, F.lit(1)).otherwise(F.lit(0)), F.lit(0)) for p in prod_list]),
    )
    s = s.withColumn(
        "known_product_count_t",
        reduce(add, [F.col(p).isNotNull().cast("int") for p in prod_list]),
    )
    s = s.withColumn(
        "null_product_count_t",
        reduce(add, [F.col(p).isNull().cast("int") for p in prod_list]),
    )
    s = s.withColumn("history_months_observed", F.count("*").over(prior_w))
    s = s.withColumn(
        "tenure_since_first_seen_months",
        F.col("month_index") - F.min("month_index").over(prior_w),
    )
    s = s.withColumn(
        "prev_owned_count_1m",
        F.when(F.col("has_prev_1m_snapshot") == 1, F.lag("owned_count_t").over(order_w)),
    )
    s = s.withColumn("owned_delta_1m", F.col("owned_count_t") - F.col("prev_owned_count_1m"))

    for col_name, prev_val, cur_val in (("acquisitions_1m", 0, 1), ("exits_1m", 1, 0)):
        expr = reduce(
            add,
            [
                F.when(
                    (F.col("has_prev_1m_snapshot") == 1)
                    & (F.lag(p).over(order_w) == prev_val)
                    & (F.col(p) == cur_val),
                    F.lit(1),
                ).otherwise(F.lit(0))
                for p in prod_list
            ],
        )
        s = s.withColumn(col_name, F.when(F.col("has_prev_1m_snapshot") == 1, expr))

    s = s.withColumn(
        "months_since_last_acquisition",
        F.col("month_index")
        - F.max(F.when(F.col("acquisitions_1m") > 0, F.col("month_index"))).over(prior_w),
    )
    s = s.withColumn(
        "months_since_last_exit",
        F.col("month_index")
        - F.max(F.when(F.col("exits_1m") > 0, F.col("month_index"))).over(prior_w),
    )
    s = s.withColumn(
        "has_prior_acquisition",
        F.col("months_since_last_acquisition").isNotNull().cast("int"),
    )

    feature_cols = [
        "owned_count_t",
        "known_product_count_t",
        "null_product_count_t",
        "history_months_observed",
        "tenure_since_first_seen_months",
        "has_prev_1m_snapshot",
        "prev_owned_count_1m",
        "owned_delta_1m",
        "acquisitions_1m",
        "exits_1m",
        "has_prior_acquisition",
        "months_since_last_acquisition",
        "months_since_last_exit",
    ]

    for w in (3, 6):
        cal_w = Window.partitionBy("customer_id").orderBy("month_index").rangeBetween(1 - w, 0)
        s = (
            s.withColumn(f"snapshots_in_{w}m", F.count("*").over(cal_w))
            .withColumn(f"owned_count_mean_{w}m", F.avg("owned_count_t").over(cal_w))
            .withColumn(f"owned_count_max_{w}m", F.max("owned_count_t").over(cal_w))
            .withColumn(
                f"acquisitions_{w}m",
                F.sum(F.coalesce(F.col("acquisitions_1m"), F.lit(0))).over(cal_w),
            )
            .withColumn(
                f"exits_{w}m",
                F.sum(F.coalesce(F.col("exits_1m"), F.lit(0))).over(cal_w),
            )
        )
        feature_cols.extend(
            [
                f"snapshots_in_{w}m",
                f"owned_count_mean_{w}m",
                f"owned_count_max_{w}m",
                f"acquisitions_{w}m",
                f"exits_{w}m",
            ]
        )

    customer_features = s.select(
        "customer_id",
        F.date_format("month", "yyyy-MM").alias("cutoff_month"),
        *feature_cols,
        *[F.col(p).alias(f"own_{p}") for p in prod_list],
        F.date_format("month", "yyyy-MM").alias("max_source_month"),
        F.lit(feature_version).alias("feature_version"),
    )

    long_df = s.select(
        "customer_id",
        "month",
        F.explode(
            F.array(*[F.struct(F.lit(p).alias("product_id"), F.col(p).alias("state")) for p in prod_list])
        ).alias("item"),
    ).select("customer_id", "month", "item.*")

    product_candidates = long_df.filter(F.col("state") == F.lit(0)).select(
        "customer_id",
        F.date_format("month", "yyyy-MM").alias("cutoff_month"),
        "product_id",
        F.lit("benchmark_unowned_known_zero_at_cutoff").alias("candidate_reason"),
        F.col("state").alias("state_at_cutoff"),
    )

    long_df.createOrReplaceTempView("nbo_silver_customer_product")
    product_targets = long_df.sparkSession.sql(
        """
        SELECT
            c.customer_id,
            date_format(c.month, 'yyyy-MM') AS cutoff_month,
            date_format(add_months(c.month, 1), 'yyyy-MM') AS target_month,
            c.product_id,
            n.state IS NOT NULL AS observed,
            n.state AS y
        FROM nbo_silver_customer_product c
        LEFT JOIN nbo_silver_customer_product n
            ON c.customer_id = n.customer_id
           AND c.product_id = n.product_id
           AND n.month = add_months(c.month, 1)
        WHERE c.state = 0
        """
    )

    query_pop = customer_features.select(
        "customer_id",
        "cutoff_month",
        "owned_count_t",
        "tenure_since_first_seen_months",
        "has_prev_1m_snapshot",
    ).withColumn(
        "target_month",
        F.date_format(F.add_months(F.to_date(F.concat("cutoff_month", F.lit("-01"))), 1), "yyyy-MM"),
    )
    followup = customer_features.select(
        "customer_id", F.col("cutoff_month").alias("target_month")
    ).withColumn("has_followup", F.lit(True))
    query_pop = (
        query_pop.join(followup, ["customer_id", "target_month"], "left")
        .fillna({"has_followup": False})
        .withColumn(
            "cohort",
            F.when(F.col("tenure_since_first_seen_months") == 0, F.lit("new_customer")).otherwise(
                F.lit("tenured")
            ),
        )
    )
    return customer_features, product_candidates, product_targets, query_pop


def bounded_to_pandas(
    spark_df: Any,
    *,
    max_rows: int = 1_500_000,
    max_bytes: int = 512 * 1024 * 1024,
    bytes_per_cell: int = 64,
) -> pd.DataFrame:
    """Safely collect a Spark DataFrame to pandas only within strict row & memory budgets."""
    n_rows = int(spark_df.limit(max_rows + 1).count())
    if n_rows > max_rows:
        raise MemoryError(
            f"Collection budget exceeded: rows > {max_rows}. Reduce customer hash sample fraction."
        )
    estimated_bytes = n_rows * len(spark_df.columns) * bytes_per_cell
    if estimated_bytes > max_bytes:
        raise MemoryError(
            f"Estimated collection memory ({estimated_bytes} bytes) exceeds budget ({max_bytes} bytes)."
        )
    pdf = spark_df.toPandas()
    actual_bytes = int(pdf.memory_usage(deep=True).sum())
    if actual_bytes > max_bytes:
        raise MemoryError(
            f"Actual pandas memory ({actual_bytes} bytes) exceeds budget ({max_bytes} bytes)."
        )
    return pdf


def write_delta_overwrite(spark_df: Any, target_path: Path | str) -> None:
    """Idempotent Delta table write with schema enforcement enabled."""
    (
        spark_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "false")
        .save(str(target_path))
    )
