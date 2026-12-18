"""Independent CLI verifier reconciling exported Power BI CSVs against ranking formulas.

Verifies primary-key uniqueness, exact MAP@K = sum_ap / query_count reconciliation,
hit/selected/positive count bounds, and zero real customer ID leakage in aggregate tables.

Usage:
    python scripts/verify_bi.py outputs/smoke/powerbi
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def verify_bi_directory(bi_dir: Path) -> None:
    if not bi_dir.exists():
        raise FileNotFoundError(f"BI directory not found: {bi_dir}")

    fact_rank = pd.read_csv(bi_dir / "FactRankingMetrics.csv")
    fact_prod = pd.read_csv(bi_dir / "FactProductPerformance.csv")

    # 1. Privacy check: aggregate tables must never contain customer identifiers.
    for name, df in (("FactRankingMetrics", fact_rank), ("FactProductPerformance", fact_prod)):
        for forbidden in ("customer_id", "ncodpers"):
            if forbidden in df.columns:
                raise AssertionError(f"Privacy violation: {forbidden} found in {name}")

    # 2. Primary key uniqueness at declared grains.
    rank_keys = ["run_id", "target_month", "model_id", "cohort", "k"]
    prod_keys = ["run_id", "target_month", "model_id", "product_id", "k"]
    if fact_rank.duplicated(rank_keys).any():
        raise AssertionError(f"Duplicate keys in FactRankingMetrics on {rank_keys}")
    if fact_prod.duplicated(prod_keys).any():
        raise AssertionError(f"Duplicate keys in FactProductPerformance on {prod_keys}")

    # 3. Exact DAX MAP@K reconciliation: sum_ap / query_count == map_at_k.
    recomputed_map = fact_rank["sum_ap"] / fact_rank["query_count"]
    np.testing.assert_allclose(recomputed_map, fact_rank["map_at_k"], rtol=0, atol=1e-12)

    # 4. Product count bounds & consistency across FactProductPerformance.
    if not (fact_prod["hit_count"] <= fact_prod["selected_count"]).all():
        raise AssertionError("hit_count exceeds selected_count")
    if not (fact_prod["hit_count"] <= fact_prod["total_positive_count"]).all():
        raise AssertionError("hit_count exceeds total_positive_count")
    if not (fact_prod["selected_count"] <= fact_prod["eligible_count"]).all():
        raise AssertionError("selected_count exceeds eligible_count")

    # 5. Synthetic demo guardrail if file exists.
    demo_path = bi_dir / "SyntheticCustomerDemo.csv"
    if demo_path.exists():
        demo = pd.read_csv(demo_path)
        if not demo["customer_id"].astype(str).str.startswith("SYN-").all():
            raise AssertionError("Non-synthetic customer_id detected in SyntheticCustomerDemo.csv")

    print(
        f"BI reconciliation PASS ({bi_dir}): "
        f"{len(fact_rank)} ranking rows, {len(fact_prod)} product rows verified."
    )
    print("Note: Power BI Desktop / DAX engine execution is external (NOT RUN here).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Power BI aggregate CSV exports.")
    parser.add_argument("bi_dir", type=Path)
    args = parser.parse_args()
    try:
        verify_bi_directory(args.bi_dir)
    except Exception as exc:
        print(f"BI reconciliation FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
