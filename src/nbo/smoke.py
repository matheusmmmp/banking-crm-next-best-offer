"""Synthetic end-to-end local smoke; not an estimate of real CRM performance."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .contracts import to_candidates, rank_candidates
from .metrics import mapk

def fixture(seed=42):
    rng = np.random.default_rng(seed)
    products = [f"P{i}" for i in range(8)]
    rows = []
    for cid in range(300):
        state = rng.binomial(1, .12, size=len(products))
        propensity = rng.uniform(.02, .16)
        for month in pd.period_range("2015-01", periods=8, freq="M"):
            rows.append(dict(customer_id=f"SYN-{cid:04}", month=str(month),
                             **dict(zip(products, state.tolist()))))
            state = np.maximum(state, rng.binomial(1, propensity, size=len(products)))
    return pd.DataFrame(rows), products

def main(out: Path):
    s, products = fixture()
    s["month"] = pd.PeriodIndex(s.month, freq="M")
    s["owned_count"] = s[products].sum(axis=1)
    rows = to_candidates(s, products).merge(
        s[["customer_id", "month", "owned_count"]], on=["customer_id", "month"],
        validate="many_to_one")
    # The demo uses complete synthetic consecutive snapshots only.
    train = rows[(rows.target_month <= pd.Period("2015-05")) & rows.observed].copy()
    test = rows[(rows.target_month == pd.Period("2015-07")) & rows.observed].copy()
    features = ["product", "owned_count"]
    transform = ColumnTransformer([
        ("p", OneHotEncoder(handle_unknown="ignore"), ["product"]),
        ("n", StandardScaler(), ["owned_count"])])
    model = make_pipeline(transform, LogisticRegression(max_iter=500, random_state=42))
    model.fit(train[features], train.label.astype(int))
    popularity = train.groupby("product").label.mean().to_dict()
    actual = {(cid, pd.Period("2015-06")): [] for cid in s.loc[
        s.month == pd.Period("2015-06"), "customer_id"]}
    for key, group in test.groupby(["customer_id", "month"]):
        actual[key] = group.loc[group.label.eq(1), "product"].tolist()
    results = []
    for name, scores in [("popularity", test["product"].map(popularity).fillna(0)),
                         ("logistic", model.predict_proba(test[features])[:, 1])]:
        ranked = rank_candidates(test.assign(score=scores), 7)
        preds = ranked.groupby(["customer_id", "month"])["product"].apply(list).to_dict()
        results.append({"data_kind": "SYNTHETIC_SMOKE_ONLY", "model": name,
                        "target_month": "2015-07", "map_at_7": mapk(actual, preds),
                        "n_queries": len(actual)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    main(p.parse_args().out)
