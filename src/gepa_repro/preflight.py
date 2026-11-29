"""Fail fast against a user-provided OpenAI-compatible endpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import httpx

from .config import AppConfig, resolve_api_key
from .models import ModelRoles, build_lms, resolve_base_url


class PreflightError(RuntimeError):
    """The configured endpoint could not complete a minimal request."""


def validate_environment(
    config: AppConfig,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    environ = os.environ if environ is None else environ
    base_url = resolve_base_url(config, environ)
    resolve_api_key(config, environ)
    environment = {
        "base_url": base_url,
        "model": config.llm.model,
        "api_key_env": config.llm.api_key_env,
    }
    if config.reflection_llm is not None:
        environment["reflection"] = {
            "base_url": resolve_base_url(config, environ, config.reflection_llm),
            "model": config.reflection_llm.model,
            "api_key_env": config.reflection_llm.api_key_env,
        }
        resolve_api_key(config, environ, config.reflection_llm)
    return environment


def _usage_value(usage: Any, *names: str) -> int | None:
    if usage is None:
        return None
    if not isinstance(usage, dict):
        usage = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
    for name in names:
        value = usage.get(name)
        if value is not None:
            return int(value)
    return None


def check_llm(roles: ModelRoles, lm=None) -> dict[str, Any]:
    lm = roles.task if lm is None else lm
    kwargs = lm.kwargs
    payload = {
        "model": lm.model.removeprefix("openai/"),
        "messages": [{
            "role": "user",
            "content": "Reply with exactly OK. This is a connectivity check.",
        }],
        "temperature": kwargs["temperature"],
        "max_tokens": kwargs["max_tokens"],
    }
    try:
        response = httpx.post(
            f"{kwargs['api_base']}/chat/completions",
            headers={"Authorization": f"Bearer {kwargs['api_key']}"},
            json=payload,
            timeout=60,
            trust_env=False,
        )
        response.raise_for_status()
        body = response.json()
        if body.get("model") != payload["model"]:
            raise ValueError("Preflight response model does not match the requested model")
        outputs = [choice["message"]["content"] for choice in body["choices"]]
        if not outputs or any(not isinstance(output, str) or not output.strip() for output in outputs):
            raise ValueError("Preflight endpoint returned no usable completion")
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise PreflightError(f"LLM preflight failed with {type(exc).__name__}") from exc

    usage = body.get("usage")
    return {
        "status": "ok",
        "outputs": outputs,
        "response_model": body.get("model"),
        "usage": {
            "input_tokens": _usage_value(usage, "prompt_tokens", "input_tokens"),
            "output_tokens": _usage_value(usage, "completion_tokens", "output_tokens"),
            "total_tokens": _usage_value(usage, "total_tokens"),
        },
    }


def _same_effective_profile(task, reflection) -> bool:
    keys = ("api_base", "api_key", "temperature", "max_tokens")
    return (
        task.model == reflection.model
        and all(task.kwargs.get(key) == reflection.kwargs.get(key) for key in keys)
        and task.cache == reflection.cache
        and task.num_retries == reflection.num_retries
    )


def run_preflight(
    config: AppConfig,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    environment = validate_environment(config, environ)
    roles = build_lms(config, environ)
    report = {"environment": environment, "completion": check_llm(roles)}
    if (
        config.reflection_llm is not None
        and not _same_effective_profile(roles.task, roles.reflection)
    ):
        report["reflection_completion"] = check_llm(roles, roles.reflection)
    return report
