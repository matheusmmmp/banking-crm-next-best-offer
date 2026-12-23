"""Unit tests for E3 temporal splits, E4 baselines (B0/B1/B2-OvR), calibration, and scoring."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from nbo.baselines import (
    LogisticOneVsRestBaseline,
    PopularityBaseline,
    ProbabilityCalibrator,
    SegmentedPopularityBaseline,
    compute_reliability_curve,
)
from nbo.config import load_protocol
from nbo.contracts import build_product_candidates, build_product_targets
from nbo.features import CooccurrenceAffinityEncoder, build_point_in_time_features
from nbo.labels import (
    SealedTestViolationError,
    assign_protocol_split,
    build_expanding_validation_folds,
    extract_final_test_split,
)
from nbo.score import score_cutoff_batch
from nbo.synthetic import generate_synthetic_snapshots


REPO_ROOT = Path(__file__).resolve().parents[2]


class BaselinesCalibrationAndSplitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshots, cls.products = generate_synthetic_snapshots(
            seed=7, n_customers=120, n_products=5, start_month="2015-01", n_months=7
        )
        cls.features = build_point_in_time_features(cls.snapshots, cls.products)
        cls.candidates = build_product_candidates(cls.snapshots, cls.products)
        cls.targets = build_product_targets(cls.snapshots, cls.products, candidates=cls.candidates)
        cls.dataset = (
            cls.candidates.merge(
                cls.targets, on=["customer_id", "cutoff_month", "product_id"], how="inner"
            ).merge(cls.features, on=["customer_id", "cutoff_month"], how="left")
        )
        cls.train = cls.dataset[
            (cls.dataset["target_month"] <= pd.Period("2015-04", freq="M")) & cls.dataset["observed"]
        ].copy()
        cls.cal = cls.dataset[
            (cls.dataset["target_month"] == pd.Period("2015-05", freq="M")) & cls.dataset["observed"]
        ].copy()
        cls.eval_df = cls.dataset[
            (cls.dataset["target_month"] == pd.Period("2015-06", freq="M")) & cls.dataset["observed"]
        ].copy()

    def test_pit_v2_features_calendar_windows_and_future_invariance(self) -> None:
        cutoff = "2015-05"
        f_before = build_point_in_time_features(self.snapshots, self.products, cutoff_month=cutoff)
        future = pd.DataFrame(
            [("SYN-0001", "2015-10", 1, 1, 1, 1, 1), ("SYN-9999", "2015-11", 0, 1, 0, 1, 0)],
            columns=self.snapshots.columns,
        )
        f_after = build_point_in_time_features(
            pd.concat([self.snapshots, future], ignore_index=True),
            self.products,
            cutoff_month=cutoff,
        )
        pd.testing.assert_frame_equal(f_before, f_after)
        for col in (
            "acquisitions_1m",
            "exits_1m",
            "acquisitions_3m",
            "owned_count_mean_3m",
            "owned_count_mean_6m",
            "snapshots_in_3m",
            "months_since_last_acquisition",
        ):
            self.assertIn(col, f_after.columns)

    def test_b0_b1_b2_and_rare_product_fallback(self) -> None:
        b0 = PopularityBaseline().fit(self.train, self.train["y"].astype(int))
        b1 = SegmentedPopularityBaseline(min_segment_support=20).fit(
            self.train, self.train["y"].astype(int)
        )
        b2 = LogisticOneVsRestBaseline(products=tuple(self.products), min_positives=5, seed=7).fit(
            self.train, self.train["y"].astype(int)
        )

        for model in (b0, b1, b2):
            scores = model.predict_scores(self.eval_df)
            self.assertEqual(len(scores), len(self.eval_df))
            self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))

        # Rare product with 0 positives in train must gracefully fall back to B0
        train_rare = self.train.copy()
        train_rare.loc[train_rare["product_id"] == "P4", "y"] = 0
        b2_rare = LogisticOneVsRestBaseline(products=tuple(self.products), min_positives=5).fit(
            train_rare, train_rare["y"].astype(int)
        )
        self.assertEqual(b2_rare.product_status_["P4"]["status"], "fallback_b0")
        self.assertEqual(b2_rare.product_status_["P4"]["support_positives"], 0)

    def test_cooccurrence_encoder_and_isolated_calibration(self) -> None:
        enc = CooccurrenceAffinityEncoder(products=tuple(self.products)).fit(
            self.train, self.train["y"].astype(int)
        )
        cooc = enc.transform(self.eval_df)
        self.assertIn("cooccurrence_max_lift", cooc.columns)
        self.assertTrue(np.all(np.isfinite(cooc["cooccurrence_max_lift"])))

        b2 = LogisticOneVsRestBaseline(products=tuple(self.products), seed=7).fit(
            self.train, self.train["y"].astype(int)
        )
        cal_raw = b2.predict_scores(self.cal)
        calibrator = ProbabilityCalibrator(method="sigmoid", per_product=False).fit(
            cal_raw, self.cal["y"].astype(int).to_numpy()
        )
        eval_cal = calibrator.transform(b2.predict_scores(self.eval_df))
        self.assertTrue(np.all((eval_cal >= 0.0) & (eval_cal <= 1.0)))
        rel = compute_reliability_curve(self.eval_df["y"].astype(int).to_numpy(), eval_cal, n_bins=5)
        self.assertEqual(len(rel), 5)

    def test_serving_safe_unlabeled_batch_scoring(self) -> None:
        b2 = LogisticOneVsRestBaseline(products=tuple(self.products), seed=7).fit(
            self.train, self.train["y"].astype(int)
        )
        # Score latest snapshot (2015-07 -> unlabeled target 2015-08)
        ranked = score_cutoff_batch(
            self.snapshots,
            self.products,
            b2,
            cutoff_month="2015-07",
            k=3,
            run_id="unlabeled_test",
            model_version="b2_v1",
            data_version="syn_v1",
        )
        self.assertFalse(ranked.empty)
        self.assertTrue((ranked["target_month"] == pd.Period("2015-08", freq="M")).all())
        self.assertTrue((ranked["rank"] <= 3).all())

    def test_protocol_splits_expanding_folds_and_sealed_test_guard(self) -> None:
        protocol = load_protocol(REPO_ROOT / "src" / "nbo" / "configs" / "protocol.yml")
        months = pd.Series(["2015-12", "2016-01", "2016-02", "2016-03", "2016-04", "2016-05", "2016-06"])
        splits = assign_protocol_split(months, protocol).tolist()
        self.assertEqual(
            splits,
            ["train", "train", "validation", "validation", "calibration", "final_test", "unlabeled_scoring"],
        )

        dummy = pd.DataFrame(
            {
                "customer_id": [f"C{i}" for i in range(len(months))],
                "target_month": months,
                "observed": [True] * len(months),
                "y": [0, 1, 0, 1, 0, 1, 0],
            }
        )
        folds = build_expanding_validation_folds(dummy, protocol)
        self.assertEqual(len(folds), 2)
        self.assertEqual(str(folds[0].val_target_month), "2016-02")
        self.assertLess(folds[0].train_max_target_month, folds[0].val_target_month)
        self.assertEqual(str(folds[1].val_target_month), "2016-03")
        self.assertEqual(str(folds[1].train_max_target_month), "2016-02")

        with self.assertRaises(SealedTestViolationError):
            extract_final_test_split(dummy, protocol, allow_unseal=False)

        unsealed = extract_final_test_split(dummy, protocol, allow_unseal=True)
        self.assertEqual(len(unsealed), 1)
        self.assertEqual(str(unsealed.iloc[0]["target_month"]), "2016-05")


if __name__ == "__main__":
    unittest.main()
