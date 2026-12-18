"""Unit tests for ranking, binary, calibration, bootstrap, and budget metrics (A4)."""
from __future__ import annotations

import math
import unittest

import pandas as pd

from nbo.metrics import (
    abstention_rate,
    apk,
    binary_classification_metrics,
    catalog_coverage,
    evaluate_ranking_suite,
    expected_calibration_error,
    hit_rate_at_k,
    mapk,
    mean_precision_at_k,
    mean_recall_at_k,
    ndcg_at_k,
    paired_bootstrap_ci,
    precision_at_k,
    recall_at_k,
    simulate_contact_budget,
    zero_positive_share,
)


class MetricsAcceptanceTests(unittest.TestCase):
    def test_manual_ap_at_7_and_truncated_list(self) -> None:
        # Truth {A, C}, predicted [A, B, C] -> (1/1 + 2/3) / 2 = 5/6
        self.assertAlmostEqual(apk(["A", "C"], ["A", "B", "C"], k=7), (1.0 + 2.0 / 3.0) / 2.0)
        # Truncated at k=2 -> only A hits at rank 1, denom min(2, 2)=2 -> 0.5
        self.assertAlmostEqual(apk(["A", "C"], ["A", "B", "C"], k=2), 0.5)
        # Multiple positives > k: truth has 4 items, k=2 -> denom min(2, 4)=2
        self.assertAlmostEqual(apk(["A", "B", "C", "D"], ["A", "X", "B"], k=2), 0.5)

    def test_empty_missing_unknown_and_duplicate_inputs(self) -> None:
        self.assertEqual(apk([], ["A", "B"], k=7), 0.0)
        self.assertEqual(apk(["A"], [], k=7), 0.0)
        # Missing query in predicted gets AP=0 and stays in denominator
        self.assertAlmostEqual(mapk({"q1": ["A"], "q2": ["B"]}, {"q1": ["A"]}, k=7), 0.5)
        # Empty truth query stays in denominator
        self.assertAlmostEqual(mapk({"q1": ["A"], "q2": []}, {"q1": ["A"], "q2": ["B"]}, k=7), 0.5)
        with self.assertRaises(ValueError):
            apk(["A"], ["A", "A"], k=7)
        with self.assertRaises(ValueError):
            mapk({"q1": ["A"]}, {"q2": ["A"]}, k=7)
        with self.assertRaises(ValueError):
            mapk({}, {}, k=7)
        with self.assertRaises(ValueError):
            apk(["A"], ["A"], k=0)

    def test_recall_precision_ndcg_hitrate_coverage_abstention(self) -> None:
        actual = {"q1": ["A", "C"], "q2": [], "q3": ["B"]}
        pred = {"q1": ["A", "B"], "q2": [], "q3": ["C"]}

        self.assertAlmostEqual(recall_at_k(["A", "C"], ["A", "B"], k=7), 0.5)
        self.assertEqual(recall_at_k([], ["A"], k=7), 0.0)
        self.assertAlmostEqual(mean_recall_at_k(actual, pred, k=7, conditional_on_positives=False), 0.5 / 3)
        self.assertAlmostEqual(mean_recall_at_k(actual, pred, k=7, conditional_on_positives=True), 0.25)

        # Precision denominator 'k' vs 'returned'
        self.assertAlmostEqual(precision_at_k(["A", "C"], ["A", "B"], k=4, denominator="k"), 0.25)
        self.assertAlmostEqual(precision_at_k(["A", "C"], ["A", "B"], k=4, denominator="returned"), 0.5)
        self.assertEqual(precision_at_k(["A"], [], k=4, denominator="returned"), 0.0)
        self.assertGreater(
            mean_precision_at_k(actual, pred, k=4, denominator="returned"),
            mean_precision_at_k(actual, pred, k=4, denominator="k"),
        )

        # NDCG@2: truth={A,C}, pred=[A,B] -> dcg=1/log2(2)=1, idcg=1+1/log2(3)
        expected_ndcg = 1.0 / (1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(["A", "C"], ["A", "B"], k=2), expected_ndcg)
        self.assertEqual(hit_rate_at_k(["A"], ["B", "A"], k=2), 1.0)
        self.assertEqual(hit_rate_at_k(["A"], ["B", "A"], k=1), 0.0)

        self.assertAlmostEqual(catalog_coverage(pred, ["A", "B", "C", "D"], k=7), 3 / 4)
        self.assertAlmostEqual(abstention_rate(actual, pred), 1 / 3)
        self.assertAlmostEqual(zero_positive_share(actual), 1 / 3)

    def test_ranking_suite_bi_reconciliation_sum_ap(self) -> None:
        actual = {"q1": ["A", "C"], "q2": [], "q3": ["B"]}
        pred = {"q1": ["A", "B", "C"], "q2": ["A"], "q3": ["B"]}
        suite = evaluate_ranking_suite(actual, pred, ["A", "B", "C", "D"], ks=(1, 3, 7))
        k7 = suite["by_k"][7]
        self.assertAlmostEqual(k7["sum_ap"] / k7["query_count"], k7["map"])
        self.assertAlmostEqual(k7["map"], mapk(actual, pred, k=7))

    def test_binary_metrics_handles_rare_single_class_product(self) -> None:
        y_true = [1, 0, 1, 0, 0, 0]
        y_prob = [0.9, 0.2, 0.8, 0.1, 0.05, 0.05]
        products = ["P0", "P0", "P0", "P0", "P_RARE", "P_RARE"]
        res = binary_classification_metrics(y_true, y_prob, products=products, is_probability=True)
        self.assertIsNotNone(res["micro"]["pr_auc"])
        self.assertIsNotNone(res["micro"]["roc_auc"])
        self.assertIsNone(res["by_product"]["P_RARE"]["pr_auc"])
        self.assertIsNone(res["by_product"]["P_RARE"]["roc_auc"])
        self.assertEqual(res["by_product"]["P_RARE"]["support_total"], 2)
        self.assertEqual(res["by_product"]["P_RARE"]["support_positives"], 0)
        self.assertGreaterEqual(expected_calibration_error(y_true, y_prob), 0.0)

    def test_paired_bootstrap_ci_reproducible_and_small_sample_flag(self) -> None:
        actual = {f"q{i}": ["A"] if i % 2 == 0 else [] for i in range(20)}
        pred_a = {f"q{i}": ["B", "A"] for i in range(20)}
        pred_b = {f"q{i}": ["A", "B"] for i in range(20)}
        ci1 = paired_bootstrap_ci(actual, pred_a, pred_b, lambda a, p: apk(a, p, 7), n_resamples=200, seed=7)
        ci2 = paired_bootstrap_ci(actual, pred_a, pred_b, lambda a, p: apk(a, p, 7), n_resamples=200, seed=7)
        self.assertEqual(ci1, ci2)
        self.assertTrue(ci1["small_sample_warning"])
        self.assertGreater(ci1["delta_b_minus_a"], 0.0)

    def test_contact_budget_simulation_units_and_non_causal_flag(self) -> None:
        df = pd.DataFrame(
            {
                "customer_id": ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c5"],
                "product_id": ["P0", "P1"] * 5,
                "model_score": [0.95, 0.85, 0.70, 0.20, 0.60, 0.15, 0.10, 0.05, 0.04, 0.01],
                "y": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            }
        )
        cp = simulate_contact_budget(df, budgets=(0.2, 0.5), unit="customer_product")
        cust = simulate_contact_budget(df, budgets=(0.2, 0.5), unit="customer")
        self.assertTrue((cp["is_causal_estimate"] == False).all())  # noqa: E712
        self.assertEqual(cp.loc[0, "selected_n"], 2)
        self.assertAlmostEqual(cp.loc[0, "lift_vs_random"], 5.0)
        # Customer unit deduplicates to 5 customers (1 best offer/customer)
        self.assertEqual(cust.loc[0, "population_eligible_n"], 5)


if __name__ == "__main__":
    unittest.main()
