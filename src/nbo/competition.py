"""Local pandas loader for the Santander Product Recommendation competition CSV.

Reads only the snapshot keys and the 24 product indicators from ``train_ver2.csv``,
keeps a deterministic customer-level hash sample (whole histories, decided before any
reshaping), and caches the sampled frame so repeated stages see identical bytes.
Demographic columns are never loaded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .contracts import SANTANDER_PRODUCTS
from .ingest import compute_file_sha256, customer_hash_mask

DATA_KIND_COMPETITION = "COMPETITION_SANTANDER"
TRAIN_FILE = "train_ver2.csv"
_KEY_COLS = ["fecha_dato", "ncodpers"]


def _train_sha256(raw_dir: Path) -> str:
    """Prefer the SHA-256 recorded in the manifest; hash the file only if absent."""
    train_path = raw_dir / TRAIN_FILE
    manifest_path = raw_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("files", []):
            name = Path(str(entry.get("file_name", entry.get("path", "")))).name
            if name == TRAIN_FILE and entry.get("sha256"):
                return str(entry["sha256"])
    return compute_file_sha256(train_path)


def load_competition_snapshots(
    raw_dir: Path | str,
    *,
    sample_fraction: float,
    hash_salt: str,
    cache_dir: Path | str | None = None,
    chunksize: int = 1_000_000,
) -> tuple[pd.DataFrame, list[str], str]:
    """Return (raw snapshots with customer_id/month/products, products, data_version)."""
    raw_dir = Path(raw_dir)
    train_path = raw_dir / TRAIN_FILE
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Accept the competition rules on Kaggle and place the CSVs in {raw_dir}."
        )

    products = list(SANTANDER_PRODUCTS)
    train_sha = _train_sha256(raw_dir)
    data_version = f"santander_sha256:{train_sha[:16]}|sample:{sample_fraction}:{hash_salt}"
    cache_key = hashlib.sha256(data_version.encode("utf-8")).hexdigest()[:16]

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"santander_sample_{cache_key}.pkl"
        if cache_path.exists():
            return pd.read_pickle(cache_path), products, data_version

    usecols = [*_KEY_COLS, *products]
    dtypes = {"fecha_dato": "string", "ncodpers": "int64", **{p: "float32" for p in products}}
    kept_ids: dict[int, bool] = {}
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(train_path, usecols=usecols, dtype=dtypes, chunksize=chunksize):
        new_ids = pd.Series(chunk["ncodpers"].unique())
        new_ids = new_ids[~new_ids.isin(kept_ids.keys())]
        if not new_ids.empty:
            mask = customer_hash_mask(new_ids.astype(str), sample_fraction, salt=hash_salt)
            kept_ids.update(zip(new_ids.tolist(), mask.tolist()))
        keep = chunk["ncodpers"].map(kept_ids).astype(bool)
        parts.append(chunk.loc[keep])

    raw = pd.concat(parts, ignore_index=True)
    raw = raw.rename(columns={"ncodpers": "customer_id", "fecha_dato": "month"})
    raw["customer_id"] = raw["customer_id"].astype(str)
    raw["month"] = raw["month"].astype(str)
    raw = raw[["customer_id", "month", *products]]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_pickle(cache_path)
    return raw, products, data_version
