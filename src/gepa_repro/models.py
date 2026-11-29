"""One OpenAI-compatible model profile, shared by every GEPA role."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

import dspy

from .config import AppConfig, ConfigError, resolve_api_key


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


def resolve_base_url(config: AppConfig, environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    value = environ.get(config.llm.base_url_env, "")
    if not value.strip():
        raise ConfigError(f"Missing base URL in environment variable {config.llm.base_url_env}")
    return normalize_base_url(value)


class ArtifactLM(dspy.LM):
    """DSPy LM with an optional credential-free per-response usage sink."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.usage_sink = None

    def _process_lm_response(self, response, prompt, messages, **kwargs):
        outputs = super()._process_lm_response(response, prompt, messages, **kwargs)
        if self.usage_sink is not None and self.history:
            self.usage_sink(self.history[-1])
        return outputs


@dataclass
class ModelRoles:
    task: dspy.LM

    @property
    def reflection(self) -> dspy.LM:
        return self.task

    @property
    def judge(self) -> dspy.LM:
        return self.task

    @property
    def untrusted(self) -> dspy.LM:
        return self.task

    def public_dict(self) -> dict[str, object]:
        return {
            "model": self.task.model,
            "api_base": self.task.kwargs.get("api_base"),
            "temperature": self.task.kwargs.get("temperature"),
            "max_tokens": self.task.kwargs.get("max_tokens"),
        }


def build_lms(
    config: AppConfig,
    environ: Mapping[str, str] | None = None,
) -> ModelRoles:
    model = config.llm.model
    if not model.startswith("openai/"):
        model = f"openai/{model}"
    lm = ArtifactLM(
        model=model,
        api_base=resolve_base_url(config, environ),
        api_key=resolve_api_key(config, environ),
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
        cache=config.llm.cache,
        num_retries=config.llm.num_retries,
    )
    return ModelRoles(task=lm)
