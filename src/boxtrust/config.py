"""Experiment settings: typed, immutable and strict about missing or misspelt keys."""
import hashlib
import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import get_type_hints

import yaml


@dataclass(frozen=True)
class SampleConfig:
    per_finding: int
    n_normal: int


@dataclass(frozen=True)
class ModelConfig:
    id: str
    revision: str | None
    load_in_8bit: bool
    report_max_new_tokens: int
    locate_max_new_tokens: int


@dataclass(frozen=True)
class QuestionConfig:
    n_absent: int


@dataclass(frozen=True)
class RunConfig:
    max_hours: float
    stop_after_initial_failures: int


@dataclass(frozen=True)
class GateConfig:
    min_claims: int
    min_findings: int


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    sample: SampleConfig
    model: ModelConfig
    questions: QuestionConfig
    run: RunConfig
    gate: GateConfig

    def settings_id(self) -> str:
        """Fingerprint of the settings that change what the model outputs.

        Sample size, time limits and decision thresholds are left out: changing them does
        not make existing records incompatible with new ones.
        """
        relevant = {"seed": self.seed, "model": asdict(self.model), "questions": asdict(self.questions)}
        return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:12]


def load_config(path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        return _build(ExperimentConfig, yaml.safe_load(f), where="config")


def _build(cls, raw, where):
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a group of settings, got {raw!r}")
    expected = {f.name for f in fields(cls)}
    if missing := expected - set(raw):
        raise ValueError(f"{where}: missing {sorted(missing)}")
    if unknown := set(raw) - expected:
        raise ValueError(f"{where}: unknown {sorted(unknown)}")
    types = get_type_hints(cls)
    values = {k: _build(types[k], v, f"{where}.{k}") if is_dataclass(types[k]) else _check(types[k], v, f"{where}.{k}")
              for k, v in raw.items()}
    return cls(**values)


def _check(expected, value, where):
    if expected is float and type(value) is int:
        return float(value)
    # bool is a subclass of int, so "n_normal: true" would otherwise pass.
    if not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool):
        raise ValueError(f"{where}: expected {getattr(expected, '__name__', expected)}, got {value!r}")
    return value
