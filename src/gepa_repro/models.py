"""One OpenAI-compatible model profile, shared by every GEPA role."""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

import dspy

from .config import AppConfig, ConfigError, LLMConfig, resolve_api_key


def normalize_base_url(url: str) -> str:
    raw = url.strip().rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError("LLM base URL must be an absolute http(s) URL")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ConfigError("LLM base URL cannot contain credentials, query parameters, or fragments")
    if parsed.path.rstrip("/").endswith("/chat/completions"):
        raise ConfigError("LLM base URL should end at the API root, not /chat/completions")
    return raw


def resolve_base_url(
    config: AppConfig,
    environ: Mapping[str, str] | None = None,
    llm_config: LLMConfig | None = None,
) -> str:
    environ = os.environ if environ is None else environ
    profile = llm_config or config.llm
    value = environ.get(profile.base_url_env, "")
    if not value.strip():
        raise ConfigError(f"Missing base URL in environment variable {profile.base_url_env}")
    return normalize_base_url(value)


_history_lock = threading.Lock()


class ArtifactLM(dspy.LM):
    """DSPy LM with an optional credential-free per-response usage sink."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.usage_sink = None

    def _process_lm_response(self, response, prompt, messages, **kwargs):
        # dspy appends the history entry inside the base implementation; reading
        # history[-1] afterwards is only safe when concurrent completions cannot
        # interleave between the append and this read.
        with _history_lock:
            outputs = super()._process_lm_response(response, prompt, messages, **kwargs)
            if self.usage_sink is not None and self.history:
                self.usage_sink(self.history[-1])
        return outputs


@dataclass
class ModelRoles:
    task: dspy.LM
    reflection: dspy.LM

    @property
    def judge(self) -> dspy.LM:
        return self.task

    @property
    def untrusted(self) -> dspy.LM:
        return self.task

    def public_dict(self) -> dict[str, object]:
        def public_lm(lm):
            return {
                "model": lm.model,
                "api_base": lm.kwargs.get("api_base"),
                "temperature": lm.kwargs.get("temperature"),
                "max_tokens": lm.kwargs.get("max_tokens"),
            }

        return {**public_lm(self.task), "reflection": public_lm(self.reflection)}


def build_lms(
    config: AppConfig,
    environ: Mapping[str, str] | None = None,
) -> ModelRoles:
    def build_profile(profile: LLMConfig) -> ArtifactLM:
        model = profile.model
        if not model.startswith("openai/"):
            model = f"openai/{model}"
        return ArtifactLM(
            model=model,
            api_base=resolve_base_url(config, environ, profile),
            api_key=resolve_api_key(config, environ, profile),
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            cache=profile.cache,
            num_retries=profile.num_retries,
        )

    task = build_profile(config.llm)
    reflection = task if config.reflection_llm is None else build_profile(config.reflection_llm)
    return ModelRoles(task=task, reflection=reflection)
