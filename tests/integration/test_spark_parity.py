"""Opt-in Spark and Delta Lake parity tests.

Run only when a compatible PySpark / Delta runtime is available:
    NBO_SPARK_TEST=1 python -m unittest discover -s tests/integration -v
    NBO_DELTA_TEST=1 python -m unittest discover -s tests/integration -v
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest

import pandas as pd

from nbo.contracts import build_product_candidates, build_product_targets
from nbo.features import build_point_in_time_features
from nbo.spark_prepare import build_gold_spark, build_spark_session, write_delta_overwrite
from nbo.synthetic import generate_edge_case_snapshots


HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None
HAS_DELTA = importlib.util.find_spec("delta") is not None


@unittest.skipUnless(
    os.getenv("NBO_SPARK_TEST") == "1" and HAS_PYSPARK,
    "Spark parity test is opt-in (set NBO_SPARK_TEST=1 with pyspark installed)",
)
class SparkParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = build_spark_session(app_name="nbo-parity-test", enable_delta=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def test_spark_gold_matches_pandas_reference_on_edge_cases(self) -> None:
        from pyspark.sql import functions as F

        snaps, products = generate_edge_case_snapshots()
        snaps_date = snaps.copy()
        snaps_date["month"] = snaps_date["month"].astype(str) + "-01"

        sdf = self.spark.createDataFrame(snaps_date).withColumn("month", F.to_date("month"))
        sf, sc, st, _ = build_gold_spark(sdf, products)

        pf = build_point_in_time_features(snaps, products)
        pc = build_product_candidates(snaps, products)
        pt = build_product_targets(snaps, products, candidates=pc)

        sc_pd = sc.toPandas().sort_values(["customer_id", "cutoff_month", "product_id"]).reset_index(drop=True)
        pc_cmp = pc.copy()
        pc_cmp["cutoff_month"] = pc_cmp["cutoff_month"].astype(str)
        self.assertEqual(
            list(zip(sc_pd["customer_id"], sc_pd["cutoff_month"], sc_pd["product_id"])),
            list(zip(pc_cmp["customer_id"], pc_cmp["cutoff_month"], pc_cmp["product_id"])),
        )

        st_pd = st.toPandas().sort_values(["customer_id", "cutoff_month", "product_id"]).reset_index(drop=True)
        pt_cmp = pt.sort_values(["customer_id", "cutoff_month", "product_id"]).reset_index(drop=True)
        self.assertEqual(st_pd["observed"].tolist(), pt_cmp["observed"].tolist())

        sf_pd = sf.toPandas().sort_values(["customer_id", "cutoff_month"]).reset_index(drop=True)
        pf_cmp = pf.sort_values(["customer_id", "cutoff_month"]).reset_index(drop=True)
        self.assertEqual(sf_pd["owned_count_t"].tolist(), pf_cmp["owned_count_t"].tolist())
        self.assertEqual(sf_pd["snapshots_in_3m"].tolist(), pf_cmp["snapshots_in_3m"].tolist())


@unittest.skipUnless(
    os.getenv("NBO_DELTA_TEST") == "1" and HAS_PYSPARK and HAS_DELTA,
    "Delta Lake JVM test is opt-in (set NBO_DELTA_TEST=1 with pyspark + delta-spark installed)",
)
class DeltaIdempotencyTests(unittest.TestCase):
    def test_delta_overwrite_is_idempotent(self) -> None:
        spark = build_spark_session(app_name="nbo-delta-test", enable_delta=True)
        try:
            df = spark.createDataFrame(pd.DataFrame({"customer_id": ["C1", "C2"], "val": [0, 1]}))
            with tempfile.TemporaryDirectory() as tmp:
                write_delta_overwrite(df, tmp)
                write_delta_overwrite(df, tmp)
                loaded = spark.read.format("delta").load(tmp)
                self.assertEqual(loaded.count(), 2)
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()
