"""Run environment capture and MLflow tracking / model registry.

- :func:`capture_environment` records interpreter, platform, key library versions,
  every installed distribution and the Git state (commit + dirty flag). It is written
  to ``environment.json`` and embedded in ``frozen.json`` for every run, tracked or not.
- :func:`log_training_run` logs params, validation metrics and artifacts, and the
  champion candidate as an MLflow ``pyfunc`` (model + frozen calibrator) with a
  signature, so it can be registered in Unity Catalog (``catalog.schema.model``) or in
  a local SQLite registry. Registration never sets an alias: ``champion`` is a manual,
  reviewed promotion (see docs/runbook.md).
"""
from __future__ import annotations

from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any

import joblib
import pandas as pd

KEY_PACKAGES = (
    "banking-crm-next-best-offer",
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "pyyaml",
    "lightgbm",
    "xgboost",
    "shap",
    "mlflow",
    "pyspark",
    "delta-spark",
    "fsspec",
)
_LABEL_COLUMNS = ("y", "observed")


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=str(cwd), text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(repo_root: Path) -> dict[str, Any]:
    """Commit and dirty flag; falls back to NBO_COMMIT_SHA on deployed wheels."""
    override = os.getenv("NBO_COMMIT_SHA")
    commit = _git(["rev-parse", "HEAD"], repo_root)
    porcelain = _git(["status", "--porcelain", "--untracked-files=no"], repo_root) if commit else None
    if override and (commit is None or override != commit):
        return {"git_commit": override, "git_dirty": None, "git_source": "NBO_COMMIT_SHA"}
    return {
        "git_commit": commit or "unknown",
        "git_dirty": (bool(porcelain) if porcelain is not None else None),
        "git_source": "git" if commit else "unknown",
    }


def capture_environment(repo_root: Path) -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in KEY_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    distributions = sorted(
        {f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"]},
        key=str.lower,
    )
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "databricks_runtime": os.getenv("DATABRICKS_RUNTIME_VERSION"),
        "key_packages": versions,
        "distributions": distributions,
        **git_state(repo_root),
    }


def serving_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Model input without labels; Period columns as 'YYYY-MM' strings (signature-safe)."""
    out = df.drop(columns=[c for c in _LABEL_COLUMNS if c in df.columns]).copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.PeriodDtype):
            out[col] = out[col].astype(str)
    return out.reset_index(drop=True)


def _restore_periods(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("cutoff_month", "target_month"):
        if col in out.columns and not isinstance(out[col].dtype, pd.PeriodDtype):
            out[col] = pd.PeriodIndex(out[col].astype(str), freq="M")
    return out


def _pyfunc_class() -> Any:
    import mlflow.pyfunc

    class NboRankerPyfunc(mlflow.pyfunc.PythonModel):
        """Calibrated propensity per (customer, cutoff_month, product) candidate row."""

        def load_context(self, context: Any) -> None:
            self.artifact = joblib.load(context.artifacts["frozen_artifact"])

        def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.Series:
            frame = _restore_periods(pd.DataFrame(model_input))
            return pd.Series(self.artifact.predict_calibrated(frame), name="calibrated_probability")

    return NboRankerPyfunc


def _resolve_tracking(out_dir: Path) -> tuple[str, str | None]:
    """Tracking URI and (local only) artifact root for the experiment."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        return uri, None
    if os.getenv("DATABRICKS_RUNTIME_VERSION"):
        return "databricks", None
    return f"sqlite:///{(out_dir / 'mlflow.db').resolve().as_posix()}", (out_dir / "mlartifacts").resolve().as_uri()


def _log_pyfunc(mlflow: Any, name: str, **kwargs: Any) -> Any:
    try:
        return mlflow.pyfunc.log_model(name=name, **kwargs)
    except TypeError:  # MLflow < 3 uses artifact_path
        return mlflow.pyfunc.log_model(artifact_path=name, **kwargs)


def log_training_run(
    *,
    out_dir: Path,
    run_name: str,
    params: dict[str, Any],
    validation_df: pd.DataFrame,
    champion_code: str,
    champion_artifact: Any,
    input_example: pd.DataFrame,
    experiment: str,
    registered_model: str | None,
    environment: dict[str, Any],
) -> dict[str, Any]:
    """Log one training run; optionally register the champion candidate (no alias)."""
    import mlflow
    from mlflow.models import infer_signature

    import nbo

    tracking_uri, artifact_root = _resolve_tracking(out_dir)
    mlflow.set_tracking_uri(tracking_uri)
    if registered_model and registered_model.count(".") == 2 and tracking_uri.startswith("databricks"):
        mlflow.set_registry_uri("databricks-uc")
    if artifact_root and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_root)
    mlflow.set_experiment(experiment)

    example = serving_frame(input_example.head(200))
    preds = champion_artifact.predict_calibrated(_restore_periods(example))
    signature = infer_signature(example, pd.Series(preds, name="calibrated_probability"))

    result: dict[str, Any] = {"tracking_uri": tracking_uri, "experiment": experiment}
    with mlflow.start_run(run_name=run_name) as run:
        result["mlflow_run_id"] = run.info.run_id
        mlflow.log_params({k: ("" if v is None else v) for k, v in params.items()})
        mlflow.set_tags(
            {
                "promotion_status": "candidate_not_promoted",
                "git_commit": str(environment.get("git_commit")),
                "git_dirty": str(environment.get("git_dirty")),
            }
        )
        for row in validation_df.itertuples(index=False):
            mlflow.log_metric(f"{row.model}_map{row.k}_{row.validation_target_month}", float(row.map_at_k))
        for name in ("validation.csv", "train_support.csv"):
            if (out_dir / name).exists():
                mlflow.log_artifact(str(out_dir / name))
        mlflow.log_dict(environment, "environment.json")
        mlflow.log_dict(
            {
                "champion_candidate": champion_code,
                "promotion_status": "candidate_not_promoted",
                "limitations": "offline propensity ranking only; no causal or commercial eligibility claim",
            },
            "model_card.json",
        )
        with tempfile.TemporaryDirectory() as tmp:
            art_path = Path(tmp) / f"{champion_code}.joblib"
            joblib.dump(champion_artifact, art_path)
            info = _log_pyfunc(
                mlflow,
                f"model_{champion_code}",
                python_model=_pyfunc_class()(),
                artifacts={"frozen_artifact": str(art_path)},
                code_paths=[str(Path(nbo.__file__).resolve().parent)],
                signature=signature,
                input_example=example.head(5),
                pip_requirements=[
                    f"{pkg}=={ver}"
                    for pkg, ver in environment["key_packages"].items()
                    if ver and pkg in {"numpy", "pandas", "scikit-learn", "joblib", "pyyaml", "lightgbm", "xgboost"}
                ],
            )
        result["model_uri"] = info.model_uri

    if registered_model:
        version = mlflow.register_model(info.model_uri, registered_model)
        client = mlflow.MlflowClient()
        for key, value in {
            "promotion_status": "candidate_not_promoted",
            "nbo_run_id": run_name,
            "data_version": str(params.get("data_version")),
            "champion_candidate": champion_code,
        }.items():
            client.set_model_version_tag(registered_model, version.version, key, value)
        result["registered_model"] = registered_model
        result["registered_version"] = str(version.version)
    (out_dir / "mlflow_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
