"""Power BI Star Schema aggregate CSV exporter (zero real customer IDs allowed).

Exports dimensional tables (`DimDate`, `DimProduct`, `DimModel`, `DimCohort`) and
explicit-grain fact tables (`FactRankingMetrics`, `FactProductPerformance`,
`FactMonitoringMonthly`) plus an opt-in `SyntheticCustomerDemo` strictly restricted
to `SYN-*` synthetic identifiers.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd


def build_product_performance_rows(
    *,
    scored_eval_df: pd.DataFrame,
    ranked_df: pd.DataFrame,
    run_id: str,
    target_month: str,
    model_id: str,
    data_kind: str,
    k: int = 7,
) -> pd.DataFrame:
    """Aggregate product-level eligible, selected, hit, and positive counts for BI.

    Grain: (run_id, target_month, model_id, product_id, k).
    Stores raw numerators and denominators so Power BI DAX computes exact weighted Lift.
    """
    selected_keys = set(
        zip(
            ranked_df["customer_id"].astype(str),
            ranked_df["product_id"].astype(str),
        )
    )
    work = scored_eval_df[["customer_id", "product_id", "y"]].copy()
    work["customer_id"] = work["customer_id"].astype(str)
    work["product_id"] = work["product_id"].astype(str)
    work["y"] = work["y"].astype(int)
    work["selected"] = [
        1 if (cid, prod) in selected_keys else 0
        for cid, prod in zip(work["customer_id"], work["product_id"])
    ]
    work["hit"] = work["selected"] * work["y"]

    rows: list[dict[str, Any]] = []
    for prod, grp in work.groupby("product_id", sort=True):
        eligible_n = int(len(grp))
        selected_n = int(grp["selected"].sum())
        hit_n = int(grp["hit"].sum())
        total_pos_n = int(grp["y"].sum())
        pop_rate = (total_pos_n / eligible_n) if eligible_n else 0.0
        sel_prec = (hit_n / selected_n) if selected_n else 0.0
        lift = (sel_prec / pop_rate) if (selected_n and pop_rate > 0) else None
        rows.append(
            {
                "run_id": run_id,
                "data_kind": data_kind,
                "target_month": str(target_month),
                "model_id": model_id,
                "k": int(k),
                "product_id": str(prod),
                "eligible_count": eligible_n,
                "selected_count": selected_n,
                "hit_count": hit_n,
                "total_positive_count": total_pos_n,
                "population_positive_rate": pop_rate,
                "selected_precision": sel_prec,
                "lift_vs_population": lift,
            }
        )
    return pd.DataFrame(rows)


def export_powerbi_star_schema(
    out_dir: Path | str,
    *,
    products: Sequence[str],
    models_meta: Sequence[dict[str, Any]],
    fact_ranking: pd.DataFrame,
    fact_product: pd.DataFrame,
    fact_monitoring: pd.DataFrame,
    synthetic_demo_rows: pd.DataFrame | None = None,
    is_synthetic_catalog: bool = True,
) -> dict[str, Path]:
    """Write Power BI Star Schema CSV files with explicit grains and privacy guardrails."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # DimDate
    months = sorted(
        set(fact_ranking["target_month"].astype(str))
        | set(fact_product["target_month"].astype(str))
        | set(fact_monitoring["target_month"].astype(str))
    )
    dim_date = pd.DataFrame(
        [
            {
                "month_key": m,
                "month_start_date": f"{m}-01",
                "year": int(m.split("-")[0]),
                "month_num": int(m.split("-")[1]),
            }
            for m in months
        ]
    )

    # DimProduct
    dim_product = pd.DataFrame(
        [
            {
                "product_id": str(p),
                "is_synthetic_catalog": bool(is_synthetic_catalog),
            }
            for p in sorted(set(products))
        ]
    )

    # DimModel
    dim_model = pd.DataFrame(list(models_meta))

    # DimCohort
    cohorts = sorted(set(fact_ranking["cohort"].astype(str))) if not fact_ranking.empty else ["all_observable"]
    dim_cohort = pd.DataFrame(
        [
            {
                "cohort": c,
                "description": (
                    "All customers active at cutoff t with observable follow-up at t+1"
                    if c == "all_observable"
                    else f"Customer cohort: {c}"
                ),
            }
            for c in cohorts
        ]
    )

    written: dict[str, Path] = {}
    tables: dict[str, pd.DataFrame] = {
        "DimDate": dim_date,
        "DimProduct": dim_product,
        "DimModel": dim_model,
        "DimCohort": dim_cohort,
        "FactRankingMetrics": fact_ranking,
        "FactProductPerformance": fact_product,
        "FactMonitoringMonthly": fact_monitoring,
    }

    # Privacy guardrail: NEVER allow raw/real customer IDs in aggregate BI tables.
    for name, df in tables.items():
        if "customer_id" in df.columns or "ncodpers" in df.columns:
            raise ValueError(f"Privacy violation: customer identifier column found in BI table {name}")
        path = root / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        written[name] = path

    if synthetic_demo_rows is not None and not synthetic_demo_rows.empty:
        if "customer_id" not in synthetic_demo_rows.columns:
            raise ValueError("synthetic_demo_rows must contain customer_id")
        bad_ids = [
            str(cid)
            for cid in synthetic_demo_rows["customer_id"].unique()
            if not str(cid).startswith("SYN-")
        ]
        if bad_ids:
            raise ValueError(
                f"Privacy violation: non-synthetic customer IDs blocked from BI demo export: {bad_ids[:5]}"
            )
        demo_path = root / "SyntheticCustomerDemo.csv"
        synthetic_demo_rows.to_csv(demo_path, index=False, encoding="utf-8")
        written["SyntheticCustomerDemo"] = demo_path

    return written
