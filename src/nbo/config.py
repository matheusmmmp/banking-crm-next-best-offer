"""Validated configuration loader for protocol and execution profiles."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd
import yaml


VALID_PRECISION_DENOMINATORS = {"k", "returned"}
VALID_PROFILES = {"local-smoke", "local-competition", "databricks-dev", "databricks-repro", "full"}

# Profiles ship inside the package (nbo/configs/*.yml) so an installed wheel on
# Databricks finds them without a repository checkout.
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
PROFILE_CONFIG_FILES: dict[str, str] = {
    "local-smoke": "smoke.yml",
    "local-competition": "local_competition.yml",
    "databricks-dev": "dev.yml",
    "databricks-repro": "databricks_repro.yml",
    "full": "full.yml",
}
SPARK_ENGINES = {"pyspark_delta"}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def packaged_config_path(name: str) -> Path:
    """Path of a profile or protocol YAML bundled in the package."""
    path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Packaged configuration not found: {path}")
    return path


def project_root() -> Path:
    """Base directory for relative paths in profiles.

    Order: ``NBO_PROJECT_ROOT``; the repository root when running from a checkout
    (editable install); otherwise the current working directory (installed wheel).
    """
    override = os.getenv("NBO_PROJECT_ROOT")
    if override:
        return Path(override)
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").exists() and (repo / "src" / "nbo").is_dir():
        return repo
    return Path.cwd()


def expand_env(value: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}``; fail loudly on unset variables."""

    def _sub(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        resolved = os.getenv(name, default)
        if resolved is None or resolved == "":
            if default is not None:
                return default
            raise KeyError(f"Environment variable {name} is required by the profile but is not set")
        return resolved

    return _ENV_PATTERN.sub(_sub, str(value))


def is_uri(location: str) -> bool:
    """True for fsspec URLs such as abfss://, s3://, gs://, memory:// (not file paths)."""
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]+://", str(location))) and not str(location).startswith("file://")


def resolve_location(value: str | Path) -> str:
    """Expand env vars and anchor relative local paths at :func:`project_root`.

    URIs and absolute paths (including Databricks ``/Volumes/...``) are returned unchanged.
    """
    expanded = expand_env(str(value))
    if is_uri(expanded):
        return expanded
    if expanded.startswith("file://"):
        expanded = expanded[len("file://"):]
    path = Path(expanded)
    if path.is_absolute() or expanded.startswith("/"):
        return expanded
    return str(project_root() / path)


@dataclass(frozen=True)
class TemporalProtocol:
    """Pre-registered temporal split protocol keyed by target_month."""

    dataset: str
    top_k: int
    seed: int
    split_by: str
    train_end: pd.Period
    validation: tuple[pd.Period, ...]
    calibration: pd.Period
    final_test: pd.Period
    unlabeled_scoring: pd.Period
    test_sealed: bool


@dataclass(frozen=True)
class RunConfig:
    """Validated runtime configuration for a given execution profile."""

    profile: str
    data_kind: str
    execution_engine: str
    seed: int
    top_k: int
    precision_denominator: str
    protocol: TemporalProtocol
    raw: dict[str, Any]


def _parse_month(value: str, field_name: str) -> pd.Period:
    try:
        return pd.Period(str(value), freq="M")
    except Exception as exc:
        raise ValueError(f"Invalid YYYY-MM period for '{field_name}': {value!r}") from exc


def load_protocol(path: Path | str) -> TemporalProtocol:
    """Load and validate the pre-registered temporal protocol YAML."""
    protocol_path = Path(path)
    if not protocol_path.exists():
        raise FileNotFoundError(f"Protocol configuration not found: {protocol_path}")
    data = yaml.safe_load(protocol_path.read_text(encoding="utf-8")) or {}

    top_k = int(data.get("top_k", 0))
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    split_by = str(data.get("split_by", ""))
    if split_by != "target_month":
        raise ValueError(f"split_by must be 'target_month', got {split_by!r}")

    train_end = _parse_month(data["train_end"], "train_end")
    validation_raw = data.get("validation", [])
    if not validation_raw:
        raise ValueError("validation must contain at least one target_month")
    validation = tuple(_parse_month(m, "validation") for m in validation_raw)
    calibration = _parse_month(data["calibration"], "calibration")
    final_test = _parse_month(data["final_test"], "final_test")
    unlabeled_scoring = _parse_month(data["unlabeled_scoring"], "unlabeled_scoring")

    if sorted(validation) != list(validation):
        raise ValueError("validation target months must be sorted ascending")
    if not (train_end < validation[0] and validation[-1] < calibration < final_test < unlabeled_scoring):
        raise ValueError(
            "Temporal protocol months must be strictly ordered: "
            "train_end < validation < calibration < final_test < unlabeled_scoring"
        )

    return TemporalProtocol(
        dataset=str(data.get("dataset", "santander-product-recommendation")),
        top_k=top_k,
        seed=int(data.get("seed", 42)),
        split_by=split_by,
        train_end=train_end,
        validation=validation,
        calibration=calibration,
        final_test=final_test,
        unlabeled_scoring=unlabeled_scoring,
        test_sealed=bool(data.get("test_sealed", True)),
    )


def load_run_config(profile_path: Path | str, base_dir: Path | str | None = None) -> RunConfig:
    """Load and validate a profile config (smoke, dev, or full) plus its protocol."""
    cfg_path = Path(profile_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Profile configuration not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    profile = str(data.get("profile", ""))
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}; expected one of {sorted(VALID_PROFILES)}")

    top_k = int(data.get("top_k", 7))
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    precision_denominator = str(data.get("precision_denominator", "k"))
    if precision_denominator not in VALID_PRECISION_DENOMINATORS:
        raise ValueError(
            f"precision_denominator must be in {sorted(VALID_PRECISION_DENOMINATORS)}, "
            f"got {precision_denominator!r}"
        )

    protocol_rel = Path(str(data.get("protocol_path", "protocol.yml")))
    if protocol_rel.is_absolute():
        protocol_path = protocol_rel
    else:
        # Relative to the profile file first (packaged layout), then to base_dir (legacy layout).
        candidates = [cfg_path.resolve().parent / protocol_rel]
        if base_dir is not None:
            candidates.append(Path(base_dir) / protocol_rel)
        protocol_path = next((c for c in candidates if c.exists()), candidates[0])
    protocol = load_protocol(protocol_path)

    return RunConfig(
        profile=profile,
        data_kind=str(data.get("data_kind", "UNKNOWN")),
        execution_engine=str(data.get("execution_engine", "local_pandas_fallback")),
        seed=int(data.get("seed", protocol.seed)),
        top_k=top_k,
        precision_denominator=precision_denominator,
        protocol=protocol,
        raw=data,
    )


def load_profile(profile: str) -> RunConfig:
    """Load a packaged profile by name (``local-smoke``, ``databricks-dev``, ...)."""
    if profile not in PROFILE_CONFIG_FILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(PROFILE_CONFIG_FILES)}")
    return load_run_config(packaged_config_path(PROFILE_CONFIG_FILES[profile]))


def uses_spark(cfg: RunConfig) -> bool:
    """Whether the profile reads its snapshots from Spark/Delta tables."""
    return cfg.execution_engine in SPARK_ENGINES
