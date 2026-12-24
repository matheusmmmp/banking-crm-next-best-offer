"""One-command local runner for the Banking CRM Next Best Offer (NBO) pipeline.

Executes train -> freeze -> sealed evaluate -> unlabeled score -> Power BI CSV
reconciliation and prints a readable summary of metrics and generated artifacts.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --out outputs/demo --models B0,B1,B2,B2_possession
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from nbo.config import load_run_config
from nbo.pipeline import run_evaluate_stage, run_score_stage, run_train_stage
from verify_bi import verify_bi_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete local NBO pipeline and verify Power BI outputs."
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--models", default="B0,B1,B2,B2_possession")
    parser.add_argument("--tracking", action="store_true", help="Enable MLflow tracking if installed.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory before running.",
    )
    args = parser.parse_args()

    out_dir = args.out
    if out_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_dir)
        else:
            raise SystemExit(
                f"Output directory {out_dir} already exists (immutable run protection). "
                "Use a new --out path or pass --overwrite."
            )

    cfg = load_run_config(REPO_ROOT / "src" / "nbo" / "configs" / "smoke.yml", base_dir=REPO_ROOT)
    model_codes = [m.strip() for m in args.models.split(",") if m.strip()]

    print(f"[1/4] Training, temporal validation, calibration, and freeze ({cfg.data_kind})...")
    frozen = run_train_stage(cfg, out_dir=out_dir, model_codes=model_codes, tracking=args.tracking)

    print("[2/4] Opening sealed final evaluation once and exporting Power BI Star Schema...")
    eval_res = run_evaluate_stage(cfg, out_dir=out_dir, open_final_test=True)

    print("[3/4] Running serving-safe unlabeled monthly scoring...")
    score_res = run_score_stage(cfg, out_dir=out_dir)

    print("[4/4] Reconciling exported Power BI CSVs...")
    bi_dir = out_dir / "bi"
    verify_bi_directory(bi_dir)

    summary_df = pd.DataFrame(eval_res["summary"])[
        ["model", "target_month", "map_at_7", "recall_at_7", "ndcg_at_7", "micro_pr_auc", "micro_brier", "micro_ece"]
    ]
    print("\n=== NBO Pipeline Summary (SYNTHETIC_SMOKE_ONLY / local_pandas_fallback) ===")
    print(f"Candidate selected on validation: {frozen['champion_candidate']} (not auto-promoted)")
    print(summary_df.to_string(index=False))
    print(
        f"\nUnlabeled scoring ({score_res['scoring_cutoff_month']} -> {score_res['scoring_target_month']}): "
        f"{score_res['ranked_rows']} rows across {score_res['ranked_customers']} customers "
        f"(labels_used={score_res['labels_used']})"
    )
    print(f"\nArtifacts written to: {out_dir}")
    print(f"Power BI Star Schema CSVs: {bi_dir}")


if __name__ == "__main__":
    main()
