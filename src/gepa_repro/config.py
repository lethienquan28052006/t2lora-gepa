"""Shared typed experiment validation without credentials in artifacts."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PAPER_BUDGETS = {
    "aime_2025": 1839,
    "livebench_math": 1839,
    "ifbench": 3593,
    "pupa": 2426,
}
VARIANTS = ("baseline", "gepa", "gepa_merge")
_SECRET_KEYS = {"api_key", "authorization", "token", "password", "secret"}


class ConfigError(ValueError):
    """A configuration or endpoint environment error."""


@dataclass
class LLMConfig:
    model: str
    base_url_env: str = "GEPA_LLM_BASE_URL"
    api_key_env: str = "GEPA_LLM_API_KEY"
    temperature: float = 1.0
    max_tokens: int = 16384
    cache: bool = False
    num_retries: int = 3

    def validate(self, label="llm") -> None:
        if not self.model.strip():
            raise ConfigError(f"{label}.model must name a model served by the configured endpoint")
        for name in (self.base_url_env, self.api_key_env):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ConfigError(f"Invalid environment variable name: {name!r}")
        if self.max_tokens <= 0:
            raise ConfigError(f"{label}.max_tokens must be positive")
        if self.num_retries < 0:
            raise ConfigError(f"{label}.num_retries cannot be negative")


@dataclass
class AppConfig:
    run_name: str
    mode: str
    benchmarks: tuple[str, ...]
    llm: LLMConfig
    reflection_llm: LLMConfig | None = None
    seed: int = 0
    output_dir: Path = Path("runs")
    variants: tuple[str, ...] = VARIANTS
    dataset_revisions: dict[str, str] = field(default_factory=dict)
    smoke_examples_per_split: int = 2
    smoke_max_metric_calls: int = 24
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def budgets(self) -> dict[str, int]:
        return {name: PAPER_BUDGETS[name] for name in self.benchmarks}

    def metric_budget(self, benchmark: str) -> int:
        if self.mode == "smoke":
            return self.smoke_max_metric_calls
        return PAPER_BUDGETS[benchmark]

    def resolved_base_url(self, environ: Mapping[str, str] | None = None) -> str:
        from .models import resolve_base_url

        return resolve_base_url(self, environ)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a mapping")
    return value


def load_config(
    path: str | Path,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load and validate an experiment definition without requiring credentials yet."""
    del environ  # Reserved for API symmetry; secrets are resolved only when constructing LMs.
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text())
    except OSError as exc:
        raise ConfigError(f"Cannot read config {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    return config_from_raw(raw)


def config_from_raw(raw: Mapping[str, Any]) -> AppConfig:
    raw = _mapping(raw, "config")
    llm_raw = _mapping(raw.get("llm"), "llm")
    known_llm = set(LLMConfig.__dataclass_fields__)
    unknown_llm = set(llm_raw) - known_llm
    if unknown_llm:
        raise ConfigError(f"Unknown llm fields: {sorted(unknown_llm)}")
    llm = LLMConfig(**llm_raw)
    llm.validate()

    reflection_llm = None
    if raw.get("reflection_llm") is not None:
        reflection_raw = _mapping(raw["reflection_llm"], "reflection_llm")
        unknown_reflection = set(reflection_raw) - known_llm
        if unknown_reflection:
            raise ConfigError(f"Unknown reflection_llm fields: {sorted(unknown_reflection)}")
        reflection_values = {
            "base_url_env": "GEPA_REFLECTION_BASE_URL",
            "api_key_env": "GEPA_REFLECTION_API_KEY",
            **reflection_raw,
        }
        reflection_llm = LLMConfig(**reflection_values)
        reflection_llm.validate(label="reflection_llm")

    benchmarks = tuple(raw.get("benchmarks", ()))
    if not benchmarks or len(set(benchmarks)) != len(benchmarks):
        raise ConfigError("benchmarks must be a non-empty list without duplicates")
    unknown_benchmarks = set(benchmarks) - set(PAPER_BUDGETS)
    if unknown_benchmarks:
        raise ConfigError(f"Unsupported benchmarks: {sorted(unknown_benchmarks)}")

    mode = raw.get("mode", "paper")
    if mode not in {"paper", "smoke"}:
        raise ConfigError("mode must be 'paper' or 'smoke'")
    seed = raw.get("seed", 0)
    if seed != 0:
        raise ConfigError("This reproduction scope uses seed 0")
    run_name = raw.get("run_name", "")
    if not isinstance(run_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ConfigError("run_name must be a non-empty filesystem-safe name")

    variants = tuple(raw.get("variants", VARIANTS))
    if not variants or set(variants) - set(VARIANTS) or len(set(variants)) != len(variants):
        raise ConfigError(f"variants must be selected from {VARIANTS}")

    revisions = _mapping(raw.get("dataset_revisions", {}), "dataset_revisions")
    if mode == "paper" and "livebench_math" in benchmarks:
        revision = revisions.get("livebench_math", "")
        if not isinstance(revision, str) or not revision.strip():
            raise ConfigError("dataset_revisions.livebench_math is required in paper mode")

    known = {
        "run_name",
        "mode",
        "benchmarks",
        "llm",
        "reflection_llm",
        "seed",
        "output_dir",
        "variants",
        "dataset_revisions",
        "smoke_examples_per_split",
        "smoke_max_metric_calls",
    }
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"Unknown config fields: {sorted(unknown)}")

    config = AppConfig(
        run_name=run_name,
        mode=mode,
        benchmarks=benchmarks,
        llm=llm,
        reflection_llm=reflection_llm,
        seed=seed,
        output_dir=Path(raw.get("output_dir", "runs")),
        variants=variants,
        dataset_revisions=revisions,
        smoke_examples_per_split=raw.get("smoke_examples_per_split", 2),
        smoke_max_metric_calls=raw.get("smoke_max_metric_calls", 24),
    )
    if config.smoke_examples_per_split <= 0 or config.smoke_max_metric_calls <= 0:
        raise ConfigError("Smoke limits must be positive")
    return config


def resolve_api_key(
    config: AppConfig,
    environ: Mapping[str, str] | None = None,
    llm_config: LLMConfig | None = None,
) -> str:
    environ = os.environ if environ is None else environ
    profile = llm_config or config.llm
    value = environ.get(profile.api_key_env, "")
    if not value.strip():
        raise ConfigError(f"Missing API key in environment variable {profile.api_key_env}")
    return value


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: ("***REDACTED***" if str(key).lower() in _SECRET_KEYS else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(_redact(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    return value


def redacted_config(config: AppConfig) -> dict[str, Any]:
    """Return serializable config metadata with credential-shaped fields redacted."""
    return _redact(asdict(config))
