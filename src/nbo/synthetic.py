"""Deterministic synthetic fixtures for local smoke and temporal edge-case testing.

All datasets produced here are strictly synthetic (`SYNTHETIC_SMOKE_ONLY`) and
never represent real Santander or bank customers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


DATA_KIND_SYNTHETIC = "SYNTHETIC_SMOKE_ONLY"


def generate_edge_case_snapshots() -> tuple[pd.DataFrame, list[str]]:
    """Return a compact fixture covering every acceptance criterion A3 edge case.

    Included cases:
    - EDGE-ACQ: acquires P1 in 2015-02 (0->1), keeps P2=0 (0->0), already owns P0 (1->1)
    - EDGE-NOACQ: eligible for all products in 2015-01, acquires none in 2015-02
    - EDGE-GAP: present in 2015-01 and 2015-03 (missing 2015-02) -> not observed at 2015-01
    - EDGE-NOFOLLOW: present only in 2015-01 -> missing follow-up -> not observed
    - EDGE-ZERO-CAND: owns all products in 2015-01 and 2015-02 -> 0 candidates, valid query
    - EDGE-NULL-STATE: null state for P2 at 2015-01 (excluded from candidates),
      and P1=0 -> None at 2015-02 (unobserved label, never coerced to 0)
    - EDGE-NEW: first appears in 2015-02 (new_customer cohort at 2015-02, tenured at 2015-03)
    """
    products = ["P0", "P1", "P2"]
    rows = [
        # EDGE-ACQ: acquisition on P1, negative on P2, already owns P0
        ("EDGE-ACQ", "2015-01", 1, 0, 0),
        ("EDGE-ACQ", "2015-02", 1, 1, 0),
        ("EDGE-ACQ", "2015-03", 1, 1, 1),
        # EDGE-NOACQ: zero acquisitions in 2015-02
        ("EDGE-NOACQ", "2015-01", 0, 0, 0),
        ("EDGE-NOACQ", "2015-02", 0, 0, 0),
        # EDGE-GAP: 2015-02 missing (monthly gap)
        ("EDGE-GAP", "2015-01", 0, 0, 0),
        ("EDGE-GAP", "2015-03", 1, 1, 0),
        # EDGE-NOFOLLOW: no follow-up after 2015-01
        ("EDGE-NOFOLLOW", "2015-01", 0, 1, 0),
        # EDGE-ZERO-CAND: already owns all products
        ("EDGE-ZERO-CAND", "2015-01", 1, 1, 1),
        ("EDGE-ZERO-CAND", "2015-02", 1, 1, 1),
        # EDGE-NULL-STATE: null state at t and at t+1
        ("EDGE-NULL-STATE", "2015-01", 0, 0, None),
        ("EDGE-NULL-STATE", "2015-02", 0, None, 1),
        # EDGE-NEW: enters in 2015-02
        ("EDGE-NEW", "2015-02", 0, 0, 0),
        ("EDGE-NEW", "2015-03", 1, 0, 0),
    ]
    df = pd.DataFrame(rows, columns=["customer_id", "month"] + products)
    return df, products


def generate_synthetic_snapshots(
    *,
    seed: int = 42,
    n_customers: int = 300,
    n_products: int = 8,
    start_month: str = "2015-01",
    n_months: int = 8,
    gap_rate: float = 0.05,
    dropout_rate: float = 0.05,
    null_state_rate: float = 0.02,
) -> tuple[pd.DataFrame, list[str]]:
    """Generate a deterministic synthetic monthly panel for local smoke tests.

    Includes structured product propensities, occasional monthly gaps, dropouts,
    null states, and zero-candidate customers while keeping strict reproducibility.
    """
    rng = np.random.default_rng(seed)
    products = [f"P{i}" for i in range(n_products)]
    months = [str(m) for m in pd.period_range(start_month, periods=n_months, freq="M")]

    base_product_rates = np.linspace(0.14, 0.02, num=n_products)
    rows: list[dict[str, object]] = []

    for cid in range(n_customers):
        customer_id = f"SYN-{cid:04d}"
        # Guarantee at least a few zero-candidate (all-owned) customers for contract testing.
        if cid < 5:
            state = np.ones(n_products, dtype=int)
        else:
            state = rng.binomial(1, 0.15, size=n_products)

        customer_factor = rng.uniform(0.6, 1.6)
        dropped = False
        dropout_month_idx = (
            int(rng.integers(2, n_months)) if (cid >= 5 and rng.random() < dropout_rate) else n_months
        )

        for m_idx, month in enumerate(months):
            if m_idx >= dropout_month_idx:
                dropped = True
            if dropped:
                break

            # Occasional single-month gap (never at month 0)
            is_gap = cid >= 10 and 0 < m_idx < n_months - 1 and rng.random() < gap_rate
            if not is_gap:
                row: dict[str, object] = {"customer_id": customer_id, "month": month}
                for p_idx, prod in enumerate(products):
                    val: int | None = int(state[p_idx])
                    if cid >= 10 and rng.random() < null_state_rate:
                        val = None
                    row[prod] = val
                rows.append(row)

            # Evolve true underlying ownership for next month
            owned_boost = 1.0 + 0.10 * float(state.sum())
            acq_probs = np.clip(base_product_rates * customer_factor * owned_boost, 0.005, 0.45)
            acquisitions = rng.binomial(1, acq_probs)
            state = np.maximum(state, acquisitions)

    return pd.DataFrame(rows), products
