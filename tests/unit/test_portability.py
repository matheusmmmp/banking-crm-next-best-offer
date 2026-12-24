"""Portability: packaged profiles, path resolution, remote run stores, MLflow pyfunc."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd

from nbo.config import (
    CONFIG_DIR,
    PROFILE_CONFIG_FILES,
    expand_env,
    is_uri,
    load_profile,
    resolve_location,
    uses_spark,
)
from nbo.pipeline import main, run_train_stage
from nbo.storage import RunStore, join

HAS_FSSPEC = importlib.util.find_spec("fsspec") is not None
HAS_MLFLOW = importlib.util.find_spec("mlflow") is not None


class PackagedProfileTests(unittest.TestCase):
    def test_every_profile_ships_inside_the_package(self) -> None:
        self.assertEqual(CONFIG_DIR.parent.name, "nbo")
        for profile, file_name in PROFILE_CONFIG_FILES.items():
            self.assertTrue((CONFIG_DIR / file_name).exists(), file_name)
            cfg = load_profile(profile)  # no env vars needed until a path is used
            self.assertEqual(cfg.profile, profile)
            self.assertEqual(str(cfg.protocol.final_test), "2016-05")

    def test_spark_profiles_and_repro_sample_match_local_run(self) -> None:
        self.assertTrue(uses_spark(load_profile("databricks-dev")))
        self.assertFalse(uses_spark(load_profile("local-competition")))
        local = load_profile("local-competition").raw["sampling"]
        repro = load_profile("databricks-repro").raw["sampling"]
        self.assertEqual(
            (local["sample_fraction"], local["hash_salt"]),
            (repro["sample_fraction"], repro["hash_salt"]),
        )


class LocationTests(unittest.TestCase):
    def test_env_expansion_defaults_and_missing(self) -> None:
        with mock.patch.dict(os.environ, {"NBO_CATALOG": "main", "NBO_SCHEMA": "nbo"}, clear=False):
            os.environ.pop("NBO_VOLUME", None)
            self.assertEqual(
                expand_env("/Volumes/${NBO_CATALOG}/${NBO_SCHEMA}/${NBO_VOLUME:-nbo}/raw"),
                "/Volumes/main/nbo/nbo/raw",
            )
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(KeyError):
                expand_env("${NBO_CATALOG}.x")

    def test_uris_volumes_and_relative_paths(self) -> None:
        self.assertTrue(is_uri("abfss://c@acct.dfs.core.windows.net/nbo"))
        self.assertFalse(is_uri("/Volumes/main/nbo/raw"))
        self.assertEqual(resolve_location("s3://bucket/runs"), "s3://bucket/runs")
        self.assertEqual(resolve_location("/Volumes/main/nbo/raw"), "/Volumes/main/nbo/raw")
        with mock.patch.dict(os.environ, {"NBO_PROJECT_ROOT": "/tmp/proj"}):
            self.assertEqual(Path(resolve_location("outputs/x")), Path("/tmp/proj") / "outputs" / "x")
        self.assertEqual(join("gs://b/runs", "r1", "scores"), "gs://b/runs/r1/scores")


@unittest.skipUnless(HAS_FSSPEC, "fsspec not installed")
class RemoteRunStoreTests(unittest.TestCase):
    def test_synthetic_run_on_remote_store_and_single_open_seal(self) -> None:
        import fsspec

        fs = fsspec.filesystem("memory")
        uri = "memory://nbo-tests/runs/remote_001"
        if fs.exists("/nbo-tests"):
            fs.rm("/nbo-tests", recursive=True)

        main(["synthetic-all", "--out", uri])
        for name in ("frozen.json", "models.joblib", "final_opened.json", "final_metrics.json",
                     "environment.json", "scoring_summary.json", "bi/FactRankingMetrics.csv"):
            self.assertTrue(fs.exists(f"/nbo-tests/runs/remote_001/{name}"), name)
        scoring = json.loads(fs.cat_file("/nbo-tests/runs/remote_001/scoring_summary.json"))
        self.assertTrue(fs.exists(f"/nbo-tests/runs/remote_001/{scoring['output_file']}"))

        # The seal lives at the destination: a second opening is refused.
        with self.assertRaises(FileExistsError):
            main(["evaluate", "--out", uri, "--open-final-test"])
        # Train refuses to overwrite a frozen remote run.
        with self.assertRaises(FileExistsError):
            main(["train", "--out", uri])
        # Scoring is repeatable and idempotent.
        main(["score", "--out", uri])
        store = RunStore(uri)
        self.assertTrue(store.has("frozen.json"))
        store.close()

    def test_frozen_records_environment_and_git_state(self) -> None:
        cfg = load_profile("local-smoke")
        with tempfile.TemporaryDirectory() as tmp:
            frozen = run_train_stage(cfg, out_dir=Path(tmp) / "env_001", model_codes=["B0"])
        self.assertIn("git_dirty", frozen)
        self.assertEqual(frozen["snapshot_source"], "synthetic_in_memory")
        self.assertIn("pandas", frozen["environment"]["key_packages"])


@unittest.skipUnless(HAS_MLFLOW, "mlflow not installed (pip install -e '.[models]')")
class MlflowTrackingTests(unittest.TestCase):
    def test_pyfunc_reproduces_frozen_scores_and_registers_without_alias(self) -> None:
        import joblib
        import mlflow

        from nbo.tracking import serving_frame

        cfg = load_profile("local-smoke")
        # SQLite stays open in MLflow's engine pool on Windows; ignore cleanup errors.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "mlflow_001"
            with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}):
                os.environ.pop("MLFLOW_TRACKING_URI")
                frozen = run_train_stage(
                    cfg, out_dir=out, model_codes=["B0", "B2"], tracking=True, register=True
                )
                info = json.loads((out / "mlflow_run.json").read_text(encoding="utf-8"))
                self.assertEqual(info["mlflow_run_id"], frozen["mlflow_run_id"])
                self.assertEqual(frozen["registered_model_version"], "1")

                mlflow.set_tracking_uri(info["tracking_uri"])
                client = mlflow.MlflowClient()
                version = client.get_model_version("nbo_ranker", "1")
                self.assertEqual(version.tags["promotion_status"], "candidate_not_promoted")
                self.assertEqual(client.get_registered_model("nbo_ranker").aliases, {})

                bundle = joblib.load(out / "models.joblib")
                champion = frozen["champion_candidate"]
                example = mlflow.models.Model.load(info["model_uri"]).load_input_example(
                    mlflow.artifacts.download_artifacts(info["model_uri"])
                )
                loaded = mlflow.pyfunc.load_model(info["model_uri"])
                got = loaded.predict(example).to_numpy()
                from nbo.tracking import _restore_periods

                expected = bundle["artifacts"][champion].predict_calibrated(_restore_periods(example))
                self.assertTrue((abs(got - expected) < 1e-12).all())
                self.assertIsInstance(serving_frame(pd.DataFrame({"y": [1], "a": [2]})), pd.DataFrame)


if __name__ == "__main__":
    unittest.main()


class BundleContractTests(unittest.TestCase):
    """Jobs live per target: `dev` (serverless, resources/jobs.yml) and `azure` (classic, resources/jobs_azure.yml)."""

    def _bundle(self):
        import yaml

        repo = Path(__file__).resolve().parents[2]
        bundle = yaml.safe_load((repo / "databricks.yml").read_text(encoding="utf-8"))
        jobs_by_target = {}
        for inc in bundle["include"]:
            doc = yaml.safe_load((repo / inc).read_text(encoding="utf-8"))
            self.assertNotIn("resources", doc, f"{inc}: jobs must be scoped to a target")
            for target, body in doc["targets"].items():
                self.assertIn(target, bundle["targets"])
                jobs_by_target.setdefault(target, {}).update(body["resources"]["jobs"])
        return bundle, jobs_by_target

    def test_job_tasks_call_existing_cli_stages_with_known_profiles(self) -> None:
        bundle, jobs_by_target = self._bundle()
        default_profile = bundle["variables"]["profile"]["default"]
        self.assertIn(default_profile, PROFILE_CONFIG_FILES)
        stages = {"ingest", "prepare", "train", "evaluate", "score"}
        self.assertEqual(set(jobs_by_target), {"dev", "azure"})
        for target, jobs in jobs_by_target.items():
            self.assertEqual(set(jobs), {"nbo_ingest_prepare_train", "nbo_batch_score"}, target)
            for job in jobs.values():
                self.assertNotIn("schedule", job)
                for task in job["tasks"]:
                    params = task["python_wheel_task"]["parameters"]
                    self.assertIn(params[0], stages)
                    self.assertNotIn("--open-final-test", params)
                    envs = [params[i + 1] for i, p in enumerate(params) if p == "--env"]
                    self.assertTrue(all("=" in e for e in envs))
                    if "--register" in params:
                        self.assertIn("--tracking", params)

    def test_targets_carry_no_host_and_azure_uses_single_node_py312(self) -> None:
        bundle, jobs_by_target = self._bundle()
        for name, target in bundle["targets"].items():
            self.assertNotIn("host", (target or {}).get("workspace", {}), name)
        self.assertNotIn("workspace", bundle)
        for job in jobs_by_target["azure"].values():
            (cluster,) = job["job_clusters"]
            spec = cluster["new_cluster"]
            self.assertEqual(spec["num_workers"], 0)
            self.assertEqual(spec["spark_conf"]["spark.databricks.cluster.profile"], "singleNode")
            self.assertEqual(spec["node_type_id"], "${var.node_type_id}")
            for task in job["tasks"]:
                self.assertEqual(task["job_cluster_key"], cluster["job_cluster_key"])
                pins = {lib["pypi"]["package"] for lib in task["libraries"] if "pypi" in lib}
                self.assertIn("xgboost==3.4.1", pins)
        self.assertTrue(bundle["variables"]["spark_version"]["default"].startswith("17.3"))
        for job in jobs_by_target["dev"].values():
            self.assertEqual(job["environments"][0]["spec"]["environment_version"], "3")
