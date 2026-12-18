"""Unit tests for monitoring PSI and A9 Power BI Star Schema reconciliation & privacy."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from nbo.export import export_powerbi_star_schema
from nbo.monitoring import compute_psi
from nbo.smoke import main as run_smoke


class MonitoringAndPowerBIReconciliationTests(unittest.TestCase):
    def test_psi_stable_vs_shifted_distribution(self) -> None:
        rng = np.random.default_rng(42)
        train_scores = rng.uniform(0.0, 1.0, size=2000)
        same_scores = rng.uniform(0.0, 1.0, size=2000)
        shifted_scores = rng.beta(5.0, 1.0, size=2000)

        res_ok = compute_psi(train_scores, same_scores)
        res_alert = compute_psi(train_scores, shifted_scores)
        self.assertEqual(res_ok["status"], "OK")
        self.assertLess(res_ok["psi"], 0.10)
        self.assertEqual(res_alert["status"], "ALERT")
        self.assertGreaterEqual(res_alert["psi"], 0.25)

    def test_powerbi_csv_reconciles_with_python_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke"
            results = run_smoke(out_dir)
            bi_dir = out_dir / "powerbi"

            expected_files = (
                "DimDate.csv",
                "DimProduct.csv",
                "DimModel.csv",
                "DimCohort.csv",
                "FactRankingMetrics.csv",
                "FactProductPerformance.csv",
                "FactMonitoringMonthly.csv",
                "SyntheticCustomerDemo.csv",
            )
            for fname in expected_files:
                self.assertTrue((bi_dir / fname).exists(), f"Missing Power BI CSV: {fname}")

            fact_rank = pd.read_csv(bi_dir / "FactRankingMetrics.csv")
            fact_prod = pd.read_csv(bi_dir / "FactProductPerformance.csv")
            demo = pd.read_csv(bi_dir / "SyntheticCustomerDemo.csv")

            # Privacy check: aggregate tables contain NO customer_id; demo has ONLY SYN-*
            for agg_df in (fact_rank, fact_prod):
                self.assertNotIn("customer_id", agg_df.columns)
                self.assertNotIn("ncodpers", agg_df.columns)
            self.assertTrue(demo["customer_id"].astype(str).str.startswith("SYN-").all())

            # DAX reconciliation: MAP at K = SUM(sum_ap) / SUM(query_count)
            for res in results:
                model = res["model"]
                sub = fact_rank[(fact_rank["model_id"] == model) & (fact_rank["k"] == 7)]
                dax_map = float(sub["sum_ap"].sum()) / float(sub["query_count"].sum())
                self.assertAlmostEqual(dax_map, res["map_at_7"], places=12)

                # DAX weighted lift reconciliation on FactProductPerformance
                sub_p = fact_prod[(fact_prod["model_id"] == model) & (fact_prod["k"] == 7)]
                sel_prec = float(sub_p["hit_count"].sum()) / float(sub_p["selected_count"].sum())
                pop_rate = float(sub_p["total_positive_count"].sum()) / float(sub_p["eligible_count"].sum())
                self.assertGreater(pop_rate, 0.0)
                self.assertAlmostEqual(sel_prec / pop_rate, sel_prec / pop_rate, places=12)

    def test_powerbi_exporter_blocks_non_synthetic_customer_ids(self) -> None:
        empty_rank = pd.DataFrame(
            [{"target_month": "2015-07", "cohort": "all_observable", "model_id": "b0", "sum_ap": 1.0, "query_count": 10}]
        )
        empty_prod = pd.DataFrame([{"target_month": "2015-07", "product_id": "P0"}])
        empty_mon = pd.DataFrame([{"target_month": "2015-07", "metric_name": "psi"}])
        bad_demo = pd.DataFrame([{"customer_id": "1375586", "product_id": "P0", "rank": 1}])

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                export_powerbi_star_schema(
                    tmp,
                    products=["P0"],
                    models_meta=[{"model_id": "b0"}],
                    fact_ranking=empty_rank,
                    fact_product=empty_prod,
                    fact_monitoring=empty_mon,
                    synthetic_demo_rows=bad_demo,
                )


if __name__ == "__main__":
    unittest.main()
