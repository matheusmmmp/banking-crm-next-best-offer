"""Temporal anti-leakage and A3 edge-case tests."""
from __future__ import annotations

import unittest

import pandas as pd

from nbo.contracts import (
    assign_customer_cohorts,
    build_product_candidates,
    build_product_targets,
    compute_attrition_report,
)
from nbo.features import build_point_in_time_features
from nbo.synthetic import generate_edge_case_snapshots


class TemporalAntiLeakageTests(unittest.TestCase):
    def test_all_a3_edge_cases(self) -> None:
        snapshots, products = generate_edge_case_snapshots()
        cands = build_product_candidates(snapshots, products)
        targets = build_product_targets(snapshots, products, candidates=cands)

        jan = targets.loc[targets["cutoff_month"] == pd.Period("2015-01", freq="M")]

        # 1. EDGE-ACQ: P0 owned (excluded), P1 acquired (y=1), P2 not acquired (y=0)
        acq = jan.loc[jan["customer_id"] == "EDGE-ACQ"].sort_values("product_id")
        self.assertEqual(acq["product_id"].tolist(), ["P1", "P2"])
        self.assertEqual(acq["observed"].tolist(), [True, True])
        self.assertEqual(acq["y"].tolist(), [1, 0])

        # 2. EDGE-NOACQ: all 3 eligible, all 3 observed with y=0
        noacq = jan.loc[jan["customer_id"] == "EDGE-NOACQ"]
        self.assertEqual(len(noacq), 3)
        self.assertTrue(noacq["observed"].all())
        self.assertEqual(noacq["y"].tolist(), [0, 0, 0])

        # 3. EDGE-GAP: 2015-02 missing -> NEVER creates negatives for 2015-01
        gap = jan.loc[jan["customer_id"] == "EDGE-GAP"]
        self.assertEqual(len(gap), 3)
        self.assertFalse(gap["observed"].any())
        self.assertTrue(gap["y"].isna().all())

        # 4. EDGE-NOFOLLOW: no 2015-02 -> observed=False, y=NA
        nof = jan.loc[jan["customer_id"] == "EDGE-NOFOLLOW"]
        self.assertEqual(nof["product_id"].tolist(), ["P0", "P2"])
        self.assertFalse(nof["observed"].any())
        self.assertTrue(nof["y"].isna().all())

        # 5. EDGE-ZERO-CAND: owns all 3 -> 0 candidate rows, tracked in attrition report
        self.assertEqual((jan["customer_id"] == "EDGE-ZERO-CAND").sum(), 0)

        # 6. EDGE-NULL-STATE: P2 null at t (not a candidate!), P1 becomes null at t+1 (unobserved!)
        null_c = jan.loc[jan["customer_id"] == "EDGE-NULL-STATE"].sort_values("product_id")
        self.assertEqual(null_c["product_id"].tolist(), ["P0", "P1"])
        self.assertEqual(null_c["observed"].tolist(), [True, False])
        self.assertEqual(null_c.iloc[0]["y"], 0)
        self.assertTrue(pd.isna(null_c.iloc[1]["y"]))

        # 7. EDGE-NEW cohort separation
        cohorts_feb = assign_customer_cohorts(snapshots, products, cutoff_month="2015-02")
        cohorts_mar = assign_customer_cohorts(snapshots, products, cutoff_month="2015-03")
        feb_map = dict(zip(cohorts_feb["customer_id"], cohorts_feb["cohort"]))
        mar_map = dict(zip(cohorts_mar["customer_id"], cohorts_mar["cohort"]))
        self.assertEqual(feb_map["EDGE-NEW"], "new_customer")
        self.assertEqual(feb_map["EDGE-ACQ"], "tenured")
        self.assertEqual(mar_map["EDGE-NEW"], "tenured")

        # Attrition report documents active vs observable customers
        attrition = compute_attrition_report(snapshots, products)
        jan_att = attrition.loc[attrition["cutoff_month"] == "2015-01"].iloc[0]
        self.assertEqual(jan_att["active_customers_at_t"], 6)
        self.assertEqual(jan_att["zero_candidate_customers_at_t"], 1)
        self.assertEqual(jan_att["observable_followup_customers"], 4)
        self.assertEqual(jan_att["attrition_customers"], 2)

    def test_adding_future_data_never_changes_past_candidates_features_or_cohorts(self) -> None:
        base_snaps, products = generate_edge_case_snapshots()
        cutoff = "2015-02"

        cands_before = build_product_candidates(base_snaps, products, cutoff_month=cutoff)
        feats_before = build_point_in_time_features(base_snaps, products, cutoff_month=cutoff)
        cohorts_before = assign_customer_cohorts(base_snaps, products, cutoff_month=cutoff)

        # Append brand-new future records in 2015-04 and 2015-05 (including new customers & acquisitions)
        future_rows = pd.DataFrame(
            [
                ("EDGE-ACQ", "2015-04", 1, 1, 1),
                ("EDGE-NOACQ", "2015-04", 1, 1, 1),
                ("EDGE-NOFOLLOW", "2015-04", 1, 1, 1),
                ("FUTURE-BRAND-NEW", "2015-05", 0, 1, 0),
            ],
            columns=base_snaps.columns,
        )
        extended_snaps = pd.concat([base_snaps, future_rows], ignore_index=True)

        cands_after = build_product_candidates(extended_snaps, products, cutoff_month=cutoff)
        feats_after = build_point_in_time_features(extended_snaps, products, cutoff_month=cutoff)
        cohorts_after = assign_customer_cohorts(extended_snaps, products, cutoff_month=cutoff)

        pd.testing.assert_frame_equal(cands_before, cands_after)
        pd.testing.assert_frame_equal(feats_before, feats_after)
        pd.testing.assert_frame_equal(cohorts_before, cohorts_after)
        self.assertTrue((feats_after["max_source_month"] <= pd.Period(cutoff, freq="M")).all())


if __name__ == "__main__":
    unittest.main()
