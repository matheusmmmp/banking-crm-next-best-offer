"""Unit tests for unified CLI pipeline, freeze SHA-256 tamper guard, atomic seal, and DAB YAML."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import yaml

from nbo.config import load_run_config
from nbo.pipeline import (
    load_frozen_bundle,
    main as pipeline_main,
    run_evaluate_stage,
    run_score_stage,
    run_train_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from verify_bi import verify_bi_directory  # noqa: E402


class PipelineAndGovernanceTests(unittest.TestCase):
    def test_train_freeze_atomic_single_open_tamper_and_score(self) -> None:
        cfg = load_run_config(REPO_ROOT / "src" / "nbo" / "configs" / "smoke.yml", base_dir=REPO_ROOT)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_001"
            frozen = run_train_stage(
                cfg, out_dir=out_dir, model_codes=["B0", "B1", "B2", "B2_possession"], tracking=False
            )
            self.assertEqual(frozen["data_kind"], "SYNTHETIC_SMOKE_ONLY")
            self.assertEqual(frozen["promotion_status"], "candidate_not_promoted")
            self.assertTrue((out_dir / "frozen.json").exists())
            self.assertTrue((out_dir / "models.joblib").exists())
            self.assertTrue((out_dir / "validation.csv").exists())

            # Immutable run directory: re-running train in same out_dir must fail
            with self.assertRaises(FileExistsError):
                run_train_stage(cfg, out_dir=out_dir, model_codes=["B0"], tracking=False)

            # First evaluation opens final_opened.json atomically and generates reconciled BI CSVs
            eval_res = run_evaluate_stage(cfg, out_dir=out_dir, open_final_test=True)
            self.assertTrue((out_dir / "final_opened.json").exists())
            self.assertTrue((out_dir / "final_completed.json").exists())
            self.assertEqual(len(eval_res["summary"]), 4)
            verify_bi_directory(out_dir / "bi")

            # Second evaluation on the same run must fail atomically (single-open seal!)
            with self.assertRaises(FileExistsError):
                run_evaluate_stage(cfg, out_dir=out_dir, open_final_test=True)

            # Serving-safe unlabeled scoring runs without labels
            score_res = run_score_stage(cfg, out_dir=out_dir)
            self.assertFalse(score_res["labels_used"])
            self.assertGreater(score_res["ranked_rows"], 0)

            # Tampering with models.joblib must fail SHA-256 verification
            models_path = out_dir / "models.joblib"
            models_path.write_bytes(models_path.read_bytes() + b"tamper")
            with self.assertRaises(ValueError):
                load_frozen_bundle(cfg, out_dir)

    def test_ingest_requires_explicit_authorized_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                pipeline_main(["ingest", "--profile", "databricks-dev", "--out", tmp])

    def test_databricks_dab_yamls_parse_cleanly(self) -> None:
        dab = yaml.safe_load((REPO_ROOT / "databricks.yml").read_text(encoding="utf-8"))
        jobs = yaml.safe_load((REPO_ROOT / "resources" / "jobs.yml").read_text(encoding="utf-8"))
        self.assertEqual(dab["bundle"]["name"], "banking-crm-next-best-offer")
        for target in ("dev", "azure"):
            self.assertIn(target, dab["targets"])
        dev_jobs = jobs["targets"]["dev"]["resources"]["jobs"]
        self.assertIn("nbo_ingest_prepare_train", dev_jobs)
        self.assertIn("nbo_batch_score", dev_jobs)


if __name__ == "__main__":
    unittest.main()
