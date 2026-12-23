"""Opt-in Spark/Delta stage tests: ingest -> prepare -> collected Silver equals pandas.

    NBO_DELTA_TEST=1 python -m unittest tests.integration.test_spark_stages -v

Needs pyspark + delta-spark and a JVM (Linux/macOS, or Windows with Hadoop winutils).
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from nbo.competition import load_competition_snapshots
from nbo.config import CONFIG_DIR, load_run_config
from nbo.contracts import SANTANDER_PRODUCTS as _PRODUCTS

SANTANDER_PRODUCTS = list(_PRODUCTS)
from nbo.ingest import customer_hash_mask

HAS_SPARK = importlib.util.find_spec("pyspark") is not None and importlib.util.find_spec("delta") is not None
SALT = "nbo_test_salt"


def _write_fake_competition_csv(path: Path, n_customers: int = 60, n_months: int = 8) -> None:
    """Santander-shaped CSV: unsorted ids, NA states, a missing month and one bad row."""
    rng = np.random.default_rng(7)
    months = pd.period_range("2015-01", periods=n_months, freq="M")
    rows = []
    for month in months:
        ids = rng.permutation(np.arange(15_000, 15_000 + n_customers))
        for cid in ids:
            if rng.random() < 0.05:
                continue  # gap: missing snapshot
            row = {"fecha_dato": f"{month}-28", "ncodpers": str(cid), "age": " 35"}
            for prod in SANTANDER_PRODUCTS:
                row[prod] = "NA" if rng.random() < 0.01 else str(int(rng.random() < 0.2))
            rows.append(row)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


@unittest.skipUnless(os.getenv("NBO_DELTA_TEST") == "1" and HAS_SPARK, "Spark/Delta stages are opt-in")
class SparkStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.raw_dir = root / "raw"
        _write_fake_competition_csv(cls.raw_dir / "train_ver2.csv")
        base = yaml.safe_load((CONFIG_DIR / "databricks_repro.yml").read_text(encoding="utf-8"))
        base["protocol_path"] = str(CONFIG_DIR / "protocol.yml")
        base["sampling"].update({"sample_fraction": 0.5, "hash_salt": SALT})
        base["paths"] = {
            "raw_dir": str(cls.raw_dir),
            "runs_root": str(root / "runs"),
            "bronze_table": str(root / "delta" / "bronze"),
            "silver_table": str(root / "delta" / "silver"),
            "quarantine_table": str(root / "delta" / "quarantine"),
            "gold_prefix": str(root / "delta" / "gold"),
            "output_dir": str(root / "out"),
        }
        cls.cfg_path = root / "spark_test.yml"
        cls.cfg_path.write_text(yaml.safe_dump(base), encoding="utf-8")
        cls.cfg = load_run_config(cls.cfg_path)
        cls.root = root

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            from pyspark.sql import SparkSession

            active = SparkSession.getActiveSession()
            if active is not None:
                active.stop()
        finally:
            cls.tmp.cleanup()

    def test_ingest_prepare_and_collect_match_pandas(self) -> None:
        from nbo.pipeline import main
        from nbo.spark_stages import load_snapshots_spark

        source = str(self.raw_dir / "train_ver2.csv")
        args = ["--config", str(self.cfg_path), "--profile", "databricks-repro"]
        main(["ingest", *args, "--source", source, "--authorized-source", "--out", str(self.root / "runs" / "ing1")])
        first = json.loads((self.root / "runs" / "ing1" / "ingest_summary.json").read_text(encoding="utf-8"))
        # Re-ingesting the same file replaces its slice instead of appending.
        main(["ingest", *args, "--source", source, "--authorized-source", "--out", str(self.root / "runs" / "ing2")])
        second = json.loads((self.root / "runs" / "ing2" / "ingest_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(first["silver_rows"], second["silver_rows"])
        self.assertEqual(first["quarantine_rows"], 0)

        main(["prepare", *args, "--out", str(self.root / "runs" / "prep1")])
        prep = json.loads((self.root / "runs" / "prep1" / "prepare_summary.json").read_text(encoding="utf-8"))
        self.assertGreater(prep["gold_rows"]["product_candidates"], 0)

        spark_raw, _, spark_version, _ = load_snapshots_spark(self.cfg)
        pandas_raw, _, pandas_version = load_competition_snapshots(
            self.raw_dir, sample_fraction=0.5, hash_salt=SALT, cache_dir=None
        )
        self.assertEqual(spark_version, pandas_version)
        # Same customers, same row order, same states (NULL stays NULL).
        self.assertEqual(spark_raw["customer_id"].tolist(), pandas_raw["customer_id"].tolist())
        self.assertEqual(
            pd.PeriodIndex(spark_raw["month"], freq="M").tolist(),
            pd.PeriodIndex(pandas_raw["month"], freq="M").tolist(),
        )
        pd.testing.assert_frame_equal(
            spark_raw[SANTANDER_PRODUCTS].reset_index(drop=True),
            pandas_raw[SANTANDER_PRODUCTS].reset_index(drop=True),
        )
        ids = pd.Series(sorted(pandas_raw["customer_id"].unique()))
        self.assertTrue(customer_hash_mask(ids, 0.5, salt=SALT).all())


if __name__ == "__main__":
    unittest.main()
