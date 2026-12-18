"""CLI helper to generate a SHA-256 data manifest for authorized local Kaggle CSVs.

Usage:
    python scripts/generate_manifest.py --raw-dir data/raw --out data/raw/manifest.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nbo.ingest import generate_data_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHA-256 manifest for raw competition CSVs.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/manifest.json"))
    args = parser.parse_args()

    csv_files = sorted(args.raw_dir.glob("*.csv"))
    if not csv_files:
        raise SystemExit(
            f"No CSV files found in {args.raw_dir}. Download authorized Kaggle competition files first."
        )
    manifest = generate_data_manifest(csv_files, output_path=args.out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
