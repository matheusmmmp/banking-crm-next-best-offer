"""Local competition loader: column pruning, whole-history hash sampling and cache stability."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from nbo.competition import load_competition_snapshots
from nbo.contracts import SANTANDER_PRODUCTS


def _write_fake_train(raw_dir: Path, n_customers: int = 200) -> None:
    rows = []
    for cid in range(1, n_customers + 1):
        for month in ("2015-01-28", "2015-02-28", "2015-03-28"):
            row = {"fecha_dato": month, "ncodpers": cid, "age": 40, "renta": 1000.0}
            row.update({p: 0 for p in SANTANDER_PRODUCTS})
            rows.append(row)
    pd.DataFrame(rows).to_csv(raw_dir / "train_ver2.csv", index=False)


class CompetitionLoaderTest(unittest.TestCase):
    def test_sampling_keeps_whole_histories_and_drops_demographics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            _write_fake_train(raw_dir)
            df, products, version = load_competition_snapshots(
                raw_dir, sample_fraction=0.3, hash_salt="t", chunksize=97
            )
            self.assertEqual(list(df.columns), ["customer_id", "month", *products])
            self.assertTrue(0 < df["customer_id"].nunique() < 200)
            self.assertTrue((df.groupby("customer_id").size() == 3).all())
            self.assertIn("sample:0.3:t", version)

    def test_cache_returns_identical_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            _write_fake_train(raw_dir, n_customers=50)
            kwargs = dict(sample_fraction=0.5, hash_salt="t", cache_dir=raw_dir / "cache")
            first, _, v1 = load_competition_snapshots(raw_dir, **kwargs)
            second, _, v2 = load_competition_snapshots(raw_dir, **kwargs)
            self.assertEqual(v1, v2)
            pd.testing.assert_frame_equal(first, second)


if __name__ == "__main__":
    unittest.main()
