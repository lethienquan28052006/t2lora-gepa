"""Dotenv experiment configuration with process-environment overrides."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import AppConfig, ConfigError, config_from_raw

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _dotenv_value(raw_value: str, path: Path, line_number: int) -> str:
    if not raw_value.startswith(("'", '"')):
        return re.split(r"\s+#", raw_value, maxsplit=1)[0].rstrip()

    quote = raw_value[0]
    value = []
    escapes = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "\\": "\\", '"': '"'}
    index = 1
    while index < len(raw_value):
        character = raw_value[index]
        if character == quote:
            trailing = raw_value[index + 1:].lstrip()
            if trailing and not trailing.startswith("#"):
                raise ConfigError(f"Unexpected trailing dotenv value at {path}, line {line_number}")
            return "".join(value)
        if quote == '"' and character == "\\":
            if index + 1 >= len(raw_value):
                break
            escaped = raw_value[index + 1]
            value.append(escapes.get(escaped, f"\\{escaped}"))
            index += 2
            continue
        value.append(character)
        index += 1
    raise ConfigError(f"Unterminated quoted dotenv value at {path}, line {line_number}")


def _read_dotenv(path: Path, environ: Mapping[str, str] | None) -> dict[str, str]:
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ConfigError(f"Cannot read environment file {path}: {exc}") from exc

    process_values = dict(os.environ if environ is None else environ)
    file_values = {}
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            raise ConfigError(f"Malformed dotenv assignment at {path}, line {line_number}")
        name, raw_value = stripped.split("=", 1)
        name = name.strip()
        if not _NAME.fullmatch(name):
            raise ConfigError(f"Invalid environment name at {path}, line {line_number}")
        value = _dotenv_value(raw_value.strip(), path, line_number)
        file_values[name] = value
    return {**file_values, **process_values}


def _required(values: Mapping[str, str], name: str) -> str:
    value = values.get(name, "").strip()
    if not value:
        raise ConfigError(f"{name} is required")
    return value


def _integer(values: Mapping[str, str], name: str, default: int) -> int:
    raw = values.get(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc


def _number(values: Mapping[str, str], name: str, default: float) -> float:
    raw = values.get(name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite")
    return value


def _boolean(values: Mapping[str, str], name: str, default: bool) -> bool:
    raw = values.get(name, str(default)).strip().lower()
    if raw in {"true", "1"}:
        return True
    if raw in {"false", "0"}:
        return False
    raise ConfigError(f"{name} must be true or false")


def _profile(values: Mapping[str, str], prefix: str, *, optional: bool) -> dict[str, Any] | None:
    model = values.get(f"{prefix}_MODEL", "").strip()
    if optional and not model:
        return None
    if not model:
        raise ConfigError(f"{prefix}_MODEL is required")
    return {
        "model": model,
        "base_url_env": f"{prefix}_BASE_URL",
        "api_key_env": f"{prefix}_API_KEY",
        "temperature": _number(values, f"{prefix}_TEMPERATURE", 1.0),
        "max_tokens": _integer(values, f"{prefix}_MAX_TOKENS", 16384),
        "cache": _boolean(values, f"{prefix}_CACHE", False),
        "num_retries": _integer(values, f"{prefix}_NUM_RETRIES", 3),
    }


def load_env(
    path: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
) -> tuple[AppConfig, dict[str, str]]:
    """Load a typed experiment and the environment used to resolve its credentials."""
    path = Path(path)
    values = _read_dotenv(path, environ)
    _required(values, "GEPA_LLM_MODEL")
    mode = values.get("GEPA_MODE", "smoke")
    run_name = values.get("GEPA_RUN_NAME", mode)
    benchmarks = values.get(
        "GEPA_BENCHMARKS", "aime_2025,livebench_math,ifbench,pupa"
    ).split(",")
    variants = values.get(
        "GEPA_VARIANTS", "baseline,gepa,gepa_merge"
    ).split(",")
    raw = {
        "run_name": run_name,
        "mode": mode,
        "seed": _integer(values, "GEPA_SEED", 0),
        "output_dir": values.get("GEPA_OUTPUT_DIR", "runs"),
        "benchmarks": [value.strip() for value in benchmarks if value.strip()],
        "variants": [value.strip() for value in variants if value.strip()],
        "llm": _profile(values, "GEPA_LLM", optional=False),
        "reflection_llm": _profile(values, "GEPA_REFLECTION", optional=True),
        "dataset_revisions": {
            "livebench_math": values.get("GEPA_LIVEBENCH_REVISION", ""),
        },
        "smoke_examples_per_split": _integer(values, "GEPA_SMOKE_EXAMPLES_PER_SPLIT", 2),
        "smoke_max_metric_calls": _integer(values, "GEPA_SMOKE_MAX_METRIC_CALLS", 24),
    }
    return config_from_raw(raw), values
