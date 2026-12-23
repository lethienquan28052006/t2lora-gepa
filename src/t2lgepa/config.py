"""Typed configs. Unknown keys are errors, so a typo cannot silently change an experiment."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def _build(cls, raw: Any, where: str):
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping")
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


@dataclass(frozen=True)
class ModelConfig:
    backend: str  # "vllm" | "ollama"
    model: str
    base_url: str
    api_key_env: str | None = None
    concurrency: int = 16
    timeout_s: float = 600
    # vLLM only
    chat_template: str | None = None  # file name in src/t2lgepa/chat_templates
    bos_token: str = ""
    eos_token: str = ""
    max_model_len: int = 4096
    max_lora_rank: int = 8
    # Text-to-LoRA only
    t2l_checkpoint: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("vllm", "ollama"):
            raise ConfigError(f"unknown backend {self.backend!r}; use 'vllm' or 'ollama'")
        if self.backend == "vllm" and not self.chat_template:
            raise ConfigError("the vllm backend needs a chat_template")


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int = 42


@dataclass(frozen=True)
class Arm:
    name: str
    group: str = ""  # arms in one group are averaged in the report (e.g. three descriptions)
    instruction: str = ""  # system message; this is the text GEPA will optimise in direction 01
    description: str | None = None  # None = no adapter; otherwise the text given to T2L

    def __post_init__(self) -> None:
        if not self.group:
            object.__setattr__(self, "group", self.name)


@dataclass(frozen=True)
class Experiment:
    name: str
    model: ModelConfig
    task: str
    split: str
    arms: tuple[Arm, ...]
    sampling: Sampling = Sampling()
    prefill: str = ""
    # "alpha_over_r" reproduces the published numbers, "rslora" is what training used.
    lora_scaling: str = "alpha_over_r"
    baseline: str = "base"
    published: dict[str, float] = field(default_factory=dict)  # group -> accuracy (%)

    def __post_init__(self) -> None:
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            raise ConfigError(f"duplicate arm names in {self.name}")
        if self.baseline not in names:
            raise ConfigError(f"baseline {self.baseline!r} is not an arm of {self.name}")
        if self.lora_scaling not in ("alpha_over_r", "rslora"):
            raise ConfigError(f"unknown lora_scaling {self.lora_scaling!r}")
        if self.model.backend == "ollama":
            if any(arm.description for arm in self.arms):
                raise ConfigError("Ollama cannot serve T2L adapters; use a vllm model config")
            if self.prefill:
                raise ConfigError("the ollama backend does not support prefill")


def load_model(path: str | Path) -> ModelConfig:
    return _build(ModelConfig, yaml.safe_load(Path(path).read_text()), str(path))


def load_experiment(path: str | Path) -> Experiment:
    """One experiment has exactly one model config, so its arms can never mix backends."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), str):
        raise ConfigError(f"{path}: 'model' must be the path of a model config")
    raw["model"] = load_model(path.parent / raw["model"])
    raw["sampling"] = _build(Sampling, raw.get("sampling", {}), f"{path}: sampling")
    raw["arms"] = tuple(
        _build(Arm, arm, f"{path}: arms[{i}]") for i, arm in enumerate(raw.get("arms") or [])
    )
    return _build(Experiment, raw, str(path))
