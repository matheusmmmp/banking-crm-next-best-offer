"""Unit tests for E2-prep manifest, quarantine, data-quality gates, and idempotency (A6-local)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from nbo.ingest import (
    EXECUTION_ENGINE_LOCAL,
    DataQualityError,
    customer_hash_mask,
    generate_data_manifest,
    ingest_snapshots_local,
    write_idempotent_slice,
)
from nbo.smoke import main as run_smoke


class IngestManifestAndIdempotencyTests(unittest.TestCase):
    def test_manifest_sha256_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_csv = Path(tmp) / "sample.csv"
            raw_csv.write_text("fecha_dato,ncodpers,P0,P1\n2015-01-28,1001,1,0\n", encoding="utf-8")
            manifest_path = Path(tmp) / "manifest.json"
            manifest = generate_data_manifest(
                [raw_csv],
                output_path=manifest_path,
                expected_products=("P0", "P1"),
            )
            self.assertTrue(manifest_path.exists())
            self.assertEqual(len(manifest["files"]), 1)
            entry = manifest["files"][0]
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertTrue(entry["has_all_expected_products"])
            self.assertEqual(entry["columns"], ["fecha_dato", "ncodpers", "P0", "P1"])

    def test_quarantine_and_fail_fast_quality_gates(self) -> None:
        products = ["P0", "P1"]
        # 1 bad row out of 5 -> quarantine_rate = 0.20
        df = pd.DataFrame(
            [
                ("C1", "2015-01-28", 1, 0),
                ("C2", "2015-01-28", 0, None),
                ("C3", "2015-01-28", 0, 1),
                ("C4", "2015-01-28", 1, 1),
                ("C5", "bad-date", 0, 0),
            ],
            columns=["customer_id", "month"] + products,
        )
        # Fails when max_quarantine_rate=0.05
        with self.assertRaises(DataQualityError):
            ingest_snapshots_local(
                df, products, run_id="r1", source_file="test.csv", data_version="v1", max_quarantine_rate=0.05
            )
        # Passes when max_quarantine_rate=0.25 and routes bad row to quarantine without coercing C2's null
        res = ingest_snapshots_local(
            df, products, run_id="r1", source_file="test.csv", data_version="v1", max_quarantine_rate=0.25
        )
        self.assertEqual(res.audit["execution_engine"], EXECUTION_ENGINE_LOCAL)
        self.assertEqual(res.audit["silver_rows"], 4)
        self.assertEqual(res.audit["quarantine_rows"], 1)
        self.assertEqual(res.quarantine.iloc[0]["quarantine_reason"], "invalid_month")
        self.assertTrue(pd.isna(res.silver.loc[res.silver["customer_id"] == "C2", "P1"].iloc[0]))

        # Duplicate keys fail-fast
        dup_df = pd.DataFrame(
            [("C1", "2015-01-28", 1, 0), ("C1", "2015-01-15", 0, 0)],
            columns=["customer_id", "month"] + products,
        )
        with self.assertRaises(DataQualityError):
            ingest_snapshots_local(
                dup_df, products, run_id="r1", source_file="dup.csv", data_version="v1", fail_on_duplicate_keys=True
            )

    def test_idempotent_slice_rerun_does_not_duplicate_keys(self) -> None:
        df = pd.DataFrame(
            {"customer_id": ["C1", "C2"], "month": ["2015-01", "2015-01"], "P0": [0, 1]}
        )
        with tempfile.TemporaryDirectory() as tmp:
            out1 = write_idempotent_slice(df, Path(tmp), partition_key="2015-01", key_cols=["customer_id", "month"])
            out2 = write_idempotent_slice(df, Path(tmp), partition_key="2015-01", key_cols=["customer_id", "month"])
            self.assertEqual(out1, out2)
            loaded = pd.read_csv(out2)
            self.assertEqual(len(loaded), 2)
            self.assertFalse(loaded.duplicated(["customer_id", "month"]).any())

    def test_customer_hash_sampling_is_deterministic(self) -> None:
        cids = pd.Series([f"C{i}" for i in range(500)])
        m1 = customer_hash_mask(cids, fraction=0.2, salt="dev")
        m2 = customer_hash_mask(cids, fraction=0.2, salt="dev")
        pd.testing.assert_series_equal(m1, m2)
        self.assertGreater(int(m1.sum()), 50)
        self.assertLess(int(m1.sum()), 150)

    def test_end_to_end_smoke_reproducible_and_tagged_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke"
            res1 = run_smoke(out_dir)
            res2 = run_smoke(out_dir)
            self.assertEqual(res1, res2)
            self.assertTrue(all(r["data_kind"] == "SYNTHETIC_SMOKE_ONLY" for r in res1))
            self.assertTrue(all(r["execution_engine"] == EXECUTION_ENGINE_LOCAL for r in res1))
            for expected in (
                "metrics.json",
                "paired_bootstrap_ci.json",
                "evaluation_by_month.csv",
                "attrition_report.csv",
                "contact_budget_simulation.csv",
                "run_metadata.json",
            ):
                self.assertTrue((out_dir / expected).exists(), f"Missing smoke output: {expected}")


if __name__ == "__main__":
    unittest.main()
