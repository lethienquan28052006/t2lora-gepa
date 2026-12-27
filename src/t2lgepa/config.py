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
    base_url: str = ""  # Ollama only; vLLM addresses come from .env
    api_key_env: str | None = None
    concurrency: int = 16  # requests at a time, per server
    timeout_s: float = 600
    # vLLM only
    chat_template: str | None = None  # file name in src/t2lgepa/chat_templates
    bos_token: str = ""
    eos_token: str = ""
    max_model_len: int = 4096
    max_lora_rank: int = 8
    revision: str | None = None  # Hugging Face commit of `model`; pinned so weights cannot change
    # Text-to-LoRA only
    t2l_checkpoint: str | None = None
    # Doc-to-LoRA instead: an arm's `description` is then the document written into the adapter
    d2l_checkpoint: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("vllm", "ollama"):
            raise ConfigError(f"unknown backend {self.backend!r}; use 'vllm' or 'ollama'")
        if self.backend == "vllm" and not self.chat_template:
            raise ConfigError("the vllm backend needs a chat_template")
        if self.backend == "ollama" and not self.base_url:
            raise ConfigError("the ollama backend needs a base_url")
        if self.t2l_checkpoint and self.d2l_checkpoint:
            raise ConfigError("give either a t2l_checkpoint or a d2l_checkpoint, not both")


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
    prompt_file: str | None = None  # result of `t2lgepa optimize`; replaces `instruction` at run

    def __post_init__(self) -> None:
        if not self.group:
            object.__setattr__(self, "group", self.name)
        if self.prompt_file and self.instruction:
            raise ConfigError(f"arm {self.name}: give either an instruction or a search, not both")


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
    comparisons: tuple[tuple[str, str], ...] = ()  # pairs of groups [a, b], reported as a - b

    def __post_init__(self) -> None:
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            raise ConfigError(f"duplicate arm names in {self.name}")
        if self.baseline not in names:
            raise ConfigError(f"baseline {self.baseline!r} is not an arm of {self.name}")
        groups = {arm.group for arm in self.arms}
        for pair in self.comparisons:
            if len(pair) != 2 or not set(pair) <= groups:
                raise ConfigError(f"comparison {pair} must name two groups of {self.name}")
        _check_target(self, any(arm.description for arm in self.arms))


def _check_target(cfg: Experiment | Search, uses_adapter: bool) -> None:
    if cfg.lora_scaling not in ("alpha_over_r", "rslora"):
        raise ConfigError(f"unknown lora_scaling {cfg.lora_scaling!r}")
    if cfg.model.d2l_checkpoint and cfg.lora_scaling != "alpha_over_r":
        raise ConfigError("lora_scaling is a choice for T2L only; D2L has one fixed scale")
    if cfg.model.backend == "ollama":
        if uses_adapter:
            raise ConfigError("Ollama cannot serve T2L adapters; use a vllm model config")
        if cfg.prefill:
            raise ConfigError("the ollama backend does not support prefill")


@dataclass(frozen=True)
class Search:
    """One GEPA search for the best instruction. Always learns on opt_train and opt_val."""

    name: str
    model: ModelConfig  # the model whose prompt is optimised
    reflection_model: ModelConfig  # the LLM that reads the errors and rewrites the prompt
    task: str
    seed_instruction: str
    description: str | None = None  # T2L adapter attached to `model` during the whole search
    sampling: Sampling = Sampling()
    prefill: str = ""
    lora_scaling: str = "alpha_over_r"
    budget: int = 6000  # evaluated answers of `model`; GEPA may exceed it by one validation pass
    minibatch: int = 10
    reflection_max_tokens: int = 8192
    max_instruction_chars: int = 6000  # longer prompts would not fit the context with the question

    def __post_init__(self) -> None:
        if not self.seed_instruction.strip():
            raise ConfigError(f"{self.name}: GEPA needs a non-empty seed_instruction")
        _check_target(self, bool(self.description))


def load_model(path: str | Path) -> ModelConfig:
    return _build(ModelConfig, yaml.safe_load(Path(path).read_text()), str(path))


def _load(cls, path: str | Path, model_keys: tuple[str, ...], raw: dict | None = None):
    path = Path(path)
    raw = raw if raw is not None else yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    for key in model_keys:
        if not isinstance(raw.get(key), str):
            raise ConfigError(f"{path}: {key!r} must be the path of a model config")
        raw[key] = load_model(path.parent / raw[key])
    raw["sampling"] = _build(Sampling, raw.get("sampling", {}), f"{path}: sampling")
    return _build(cls, raw, str(path))


def prompt_file(search: str, seed: int) -> str:
    return f"prompts/{search}/seed{seed}.json"


def _expand_searches(raw_arms: list) -> list:
    """`search: X, seeds: [0, 1]` on an arm means one arm per seed, averaged as a group."""
    arms = []
    for arm in raw_arms:
        if isinstance(arm, dict) and "search" in arm:
            rest = {k: v for k, v in arm.items() if k not in ("search", "seeds")}
            for seed in arm.get("seeds") or [0]:
                arms.append({
                    **rest,
                    "name": f"{rest['name']}_seed{seed}",
                    "group": rest.get("group", rest["name"]),
                    "prompt_file": prompt_file(arm["search"], seed),
                })  # fmt: skip
        else:
            arms.append(arm)
    return arms


def load_experiment(path: str | Path) -> Experiment:
    """One experiment has exactly one model config, so its arms can never mix backends."""
    raw = yaml.safe_load(Path(path).read_text())
    if isinstance(raw, dict):
        raw["arms"] = tuple(
            _build(Arm, arm, f"{path}: arms[{i}]")
            for i, arm in enumerate(_expand_searches(raw.get("arms") or []))
        )
        raw["comparisons"] = tuple(tuple(pair) for pair in raw.get("comparisons") or ())
    return _load(Experiment, path, ("model",), raw)


def load_search(path: str | Path) -> Search:
    return _load(Search, path, ("model", "reflection_model"))
