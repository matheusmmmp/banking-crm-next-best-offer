"""Unit tests for A2 recommendation contracts, ranking tie-breaks, and config validation."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from nbo.config import load_protocol, load_run_config
from nbo.contracts import build_product_candidates, validate_recommendations
from nbo.ranking import rank_scored_candidates


REPO_ROOT = Path(__file__).resolve().parents[2]


class RankingAndContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.products = ["P0", "P1", "P2", "P3"]
        self.snapshots = pd.DataFrame(
            [
                ("C1", "2015-01", 1, 0, 0, 0),  # owns P0; candidates P1, P2, P3
                ("C2", "2015-01", 1, 1, 1, 1),  # 0 candidates (valid)
                ("C3", "2015-01", 0, None, 0, 1),  # P1 is null -> candidates P0, P2 only
            ],
            columns=["customer_id", "month"] + self.products,
        )

    def test_deterministic_tie_break_cap_and_zero_candidates_ok(self) -> None:
        cands = build_product_candidates(self.snapshots, self.products)
        # Assign tie scores for C1 (P2 and P3 tied at 0.5, P1 at 0.8)
        score_map = {("C1", "P1"): 0.8, ("C1", "P2"): 0.5, ("C1", "P3"): 0.5, ("C3", "P0"): 0.4, ("C3", "P2"): 0.4}
        cands["model_score"] = [score_map[(r.customer_id, r.product_id)] for r in cands.itertuples()]

        ranked = rank_scored_candidates(cands, k=2, products=self.products)
        validate_recommendations(ranked, self.snapshots, self.products, k=2)

        c1_prods = ranked.loc[ranked["customer_id"] == "C1", "product_id"].tolist()
        c1_ranks = ranked.loc[ranked["customer_id"] == "C1", "rank"].tolist()
        self.assertEqual(c1_prods, ["P1", "P2"])  # tie broken by product_id ASC
        self.assertEqual(c1_ranks, [1, 2])
        # C2 has 0 candidates -> 0 rows is valid
        self.assertEqual((ranked["customer_id"] == "C2").sum(), 0)
        # C3 has P0 and P2 tied at 0.4 -> P0 before P2
        self.assertEqual(ranked.loc[ranked["customer_id"] == "C3", "product_id"].tolist(), ["P0", "P2"])

    def test_reject_owned_unknown_duplicate_and_nonfinite(self) -> None:
        bad_owned = pd.DataFrame(
            [
                {
                    "run_id": "r1",
                    "customer_id": "C1",
                    "cutoff_month": "2015-01",
                    "target_month": "2015-02",
                    "product_id": "P0",  # already owned!
                    "rank": 1,
                    "model_score": 0.9,
                    "calibrated_probability": pd.NA,
                    "eligible": True,
                    "model_version": "v0",
                    "data_version": "d0",
                    "reason_code": pd.NA,
                }
            ]
        )
        with self.assertRaises(ValueError):
            validate_recommendations(bad_owned, self.snapshots, self.products, k=7)

        bad_unknown = bad_owned.assign(product_id="P_UNKNOWN")
        with self.assertRaises(ValueError):
            validate_recommendations(bad_unknown, self.snapshots, self.products, k=7)

        cands = build_product_candidates(self.snapshots, self.products)
        cands["model_score"] = float("nan")
        with self.assertRaises(ValueError):
            rank_scored_candidates(cands, k=7, products=self.products)

    def test_profile_and_protocol_configs_validate(self) -> None:
        protocol = load_protocol(REPO_ROOT / "src" / "nbo" / "configs" / "protocol.yml")
        self.assertEqual(str(protocol.final_test), "2016-05")
        self.assertTrue(protocol.test_sealed)

        for name in ("smoke.yml", "dev.yml", "full.yml"):
            cfg = load_run_config(REPO_ROOT / "src" / "nbo" / "configs" / name, base_dir=REPO_ROOT)
            self.assertEqual(cfg.top_k, 7)

        # Out-of-order temporal protocol must fail validation
        with tempfile.TemporaryDirectory() as tmp:
            bad_proto = Path(tmp) / "bad.yml"
            bad_proto.write_text(
                "\n".join(
                    [
                        "dataset: test",
                        "top_k: 7",
                        "seed: 42",
                        "split_by: target_month",
                        'train_end: "2016-03"',
                        'validation: ["2016-02"]',
                        'calibration: "2016-04"',
                        'final_test: "2016-05"',
                        'unlabeled_scoring: "2016-06"',
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_protocol(bad_proto)


if __name__ == "__main__":
    unittest.main()
