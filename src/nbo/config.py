"""Validated configuration loader for protocol and execution profiles."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


VALID_PRECISION_DENOMINATORS = {"k", "returned"}
VALID_PROFILES = {"local-smoke", "local-competition", "databricks-dev", "full"}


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

    root = Path(base_dir) if base_dir is not None else cfg_path.resolve().parent.parent
    protocol_rel = data.get("protocol_path", "configs/protocol.yml")
    protocol_path = Path(protocol_rel)
    if not protocol_path.is_absolute():
        protocol_path = root / protocol_path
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
