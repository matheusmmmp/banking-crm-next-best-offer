"""Ingestion, SHA-256 data manifest, quarantine, and idempotent local storage.

NOTE: Local pandas functions here explicitly tag `execution_engine="local_pandas_fallback"`.
They validate data quality and idempotency contracts locally and MUST NEVER be reported
as real Apache Spark or Delta Lake executions.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .contracts import KEYS, SANTANDER_PRODUCTS


EXECUTION_ENGINE_LOCAL = "local_pandas_fallback"


class DataQualityError(ValueError):
    """Raised when an ingestion or schema quality gate fails."""


@dataclass(frozen=True)
class IngestResult:
    """Outputs and audit trail from Bronze -> Silver + Quarantine ingestion."""

    bronze: pd.DataFrame
    silver: pd.DataFrame
    quarantine: pd.DataFrame
    audit: dict[str, Any]


def compute_file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 digest of a file without loading it into memory."""
    from .storage import open_binary

    hasher = hashlib.sha256()
    with open_binary(str(path)) as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_csv_header(path: Path | str) -> list[str]:
    """Read only the header row of a CSV file."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
    return [col.strip() for col in header]


def generate_data_manifest(
    paths: Sequence[Path | str],
    *,
    output_path: Path | str | None = None,
    dataset_name: str = "santander-product-recommendation",
    expected_products: Sequence[str] = SANTANDER_PRODUCTS,
) -> dict[str, Any]:
    """Generate a verifiable SHA-256 manifest (size, timestamp, schema) for raw files.

    Never stores raw customer records or secrets.
    """
    if not paths:
        raise ValueError("paths must contain at least one file")

    entries: list[dict[str, Any]] = []
    combined_hasher = hashlib.sha256()

    for raw_path in sorted((Path(p) for p in paths), key=lambda p: p.name):
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {raw_path}")
        stat = raw_path.stat()
        digest = compute_file_sha256(raw_path)
        header = inspect_csv_header(raw_path)
        header_set = set(header)
        missing_products = [p for p in expected_products if p not in header_set]

        entries.append(
            {
                "file_name": raw_path.name,
                "size_bytes": int(stat.st_size),
                "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "sha256": digest,
                "n_columns": len(header),
                "columns": header,
                "has_all_expected_products": len(missing_products) == 0,
                "missing_expected_products": missing_products,
            }
        )
        combined_hasher.update(f"{raw_path.name}:{digest}\n".encode("utf-8"))

    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_version": f"sha256:{combined_hasher.hexdigest()[:16]}",
        "files": entries,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return manifest


HASH_BUCKETS = 10_000


def sample_threshold(fraction: float) -> int:
    """Bucket threshold shared by the pandas and Spark samplers (identical customers)."""
    return int(fraction * HASH_BUCKETS)


def customer_hash_mask(
    customer_ids: pd.Series,
    fraction: float,
    salt: str = "nbo_v1",
) -> pd.Series:
    """Deterministic customer-level hash sampling mask before pivot/long operations."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return pd.Series(True, index=customer_ids.index)

    threshold = sample_threshold(fraction)

    def _keep(cid: Any) -> bool:
        digest = hashlib.sha256(f"{salt}:{cid}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % HASH_BUCKETS
        return bucket < threshold

    return customer_ids.map(_keep)


def ingest_snapshots_local(
    raw_df: pd.DataFrame,
    products: Sequence[str],
    *,
    run_id: str,
    source_file: str,
    data_version: str,
    customer_col: str = "customer_id",
    month_col: str = "month",
    max_quarantine_rate: float = 0.05,
    fail_on_duplicate_keys: bool = True,
) -> IngestResult:
    """Run local-fallback Bronze -> Silver + Quarantine ingestion with strict DQ gates."""
    required = [customer_col, month_col, *products]
    missing_cols = [c for c in required if c not in raw_df.columns]
    if missing_cols:
        raise DataQualityError(f"Schema mismatch: missing columns {missing_cols}")

    ingest_ts = datetime.now(timezone.utc).isoformat()
    bronze = raw_df.copy()
    bronze["source_file"] = source_file
    bronze["ingest_ts"] = ingest_ts
    bronze["data_version"] = data_version
    bronze["run_id"] = run_id

    work = raw_df[required].copy()
    work = work.rename(columns={customer_col: "customer_id", month_col: "month"})

    reasons: list[str] = []
    parsed_months: list[pd.Period | None] = []

    for row in work.itertuples(index=False):
        row_reasons: list[str] = []
        cid = row[0]
        raw_month = row[1]
        if pd.isna(cid) or str(cid).strip() == "":
            row_reasons.append("missing_customer_id")

        parsed_period: pd.Period | None = None
        if pd.isna(raw_month) or str(raw_month).strip() == "":
            row_reasons.append("missing_month")
        else:
            try:
                parsed_period = pd.Period(pd.to_datetime(str(raw_month), errors="raise"), freq="M")
            except Exception:
                row_reasons.append("invalid_month")
        parsed_months.append(parsed_period)

        for idx, prod in enumerate(products, start=2):
            val = row[idx]
            if pd.isna(val):
                continue
            if isinstance(val, bool):
                row_reasons.append(f"invalid_product_bool:{prod}")
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                row_reasons.append(f"invalid_product_value:{prod}")
                continue
            if num not in (0.0, 1.0):
                row_reasons.append(f"out_of_domain_product:{prod}")

        reasons.append(";".join(row_reasons))

    work["month"] = parsed_months
    work["quarantine_reason"] = reasons

    valid_mask = work["quarantine_reason"].eq("")
    valid_df = work.loc[valid_mask].copy()

    # Check duplicate (customer_id, month) keys among otherwise valid rows.
    dup_mask = valid_df.duplicated(subset=KEYS, keep=False)
    duplicate_key_rows = int(dup_mask.sum())
    if duplicate_key_rows > 0:
        valid_df.loc[dup_mask, "quarantine_reason"] = "duplicate_snapshot_key"

    silver = valid_df.loc[valid_df["quarantine_reason"].eq("")].drop(columns=["quarantine_reason"]).copy()
    quarantine_invalid = work.loc[~valid_mask].copy()
    quarantine_dups = valid_df.loc[valid_df["quarantine_reason"].ne("")].copy()
    quarantine = pd.concat([quarantine_invalid, quarantine_dups], ignore_index=True)

    # Normalize numeric nullable Int64 product columns in Silver (never coerce null -> 0).
    for prod in products:
        silver[prod] = pd.to_numeric(silver[prod], errors="coerce").astype("Int64")
    silver["as_of_month"] = silver["month"].map(lambda p: p.to_timestamp(how="start").strftime("%Y-%m-%d"))
    silver["data_version"] = data_version
    silver["run_id"] = run_id
    silver["ingest_ts"] = ingest_ts

    bronze_rows = len(bronze)
    silver_rows = len(silver)
    quarantine_rows = len(quarantine)
    quarantine_rate = (quarantine_rows / bronze_rows) if bronze_rows > 0 else 0.0

    audit: dict[str, Any] = {
        "execution_engine": EXECUTION_ENGINE_LOCAL,
        "run_id": run_id,
        "source_file": source_file,
        "data_version": data_version,
        "ingest_ts": ingest_ts,
        "bronze_rows": bronze_rows,
        "silver_rows": silver_rows,
        "quarantine_rows": quarantine_rows,
        "duplicate_key_rows": duplicate_key_rows,
        "quarantine_rate": quarantine_rate,
        "null_counts_silver": {p: int(silver[p].isna().sum()) for p in products},
        "distinct_customers_silver": int(silver["customer_id"].nunique()) if silver_rows else 0,
        "distinct_months_silver": sorted(silver["month"].astype(str).unique().tolist())
        if silver_rows
        else [],
    }

    if fail_on_duplicate_keys and duplicate_key_rows > 0:
        raise DataQualityError(
            f"Data quality gate failed: {duplicate_key_rows} duplicate (customer_id, month) rows"
        )
    if quarantine_rate > max_quarantine_rate:
        raise DataQualityError(
            f"Data quality gate failed: quarantine_rate={quarantine_rate:.4f} "
            f"exceeds max_quarantine_rate={max_quarantine_rate:.4f}"
        )

    return IngestResult(bronze=bronze, silver=silver, quarantine=quarantine, audit=audit)


def write_idempotent_slice(
    df: pd.DataFrame,
    table_dir: Path | str,
    *,
    partition_key: str,
    key_cols: Sequence[str],
) -> Path:
    """Write a single partition slice idempotently (local fallback CSV) and verify uniqueness.

    Re-running with the same `partition_key` replaces the slice atomically without
    duplicating keys. Explicitly local-only; Delta MERGE/replaceWhere is used on Spark.
    """
    if df.duplicated(list(key_cols)).any():
        raise DataQualityError(f"Refusing to write slice '{partition_key}': duplicate keys {list(key_cols)}")

    root = Path(table_dir)
    root.mkdir(parents=True, exist_ok=True)
    safe_key = partition_key.replace("/", "_").replace(":", "_")
    target = root / f"{safe_key}.csv"
    tmp = root / f".{safe_key}.tmp.csv"

    out_df = df.copy()
    for col in out_df.columns:
        if isinstance(out_df[col].dtype, pd.PeriodDtype):
            out_df[col] = out_df[col].astype(str)

    out_df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(target)
    return target
