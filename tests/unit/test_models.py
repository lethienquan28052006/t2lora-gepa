from pathlib import Path

import pytest
import yaml

from gepa_repro.config import ConfigError, load_config
from gepa_repro.models import build_lms, normalize_base_url, resolve_base_url


def make_config(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "models",
        "mode": "smoke",
        "benchmarks": ["aime_2025"],
        "llm": {"model": "my-model", "temperature": 0.6, "max_tokens": 2048},
    }))
    return load_config(path, environ={})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
        ("https://example.com/openai", "https://example.com/openai"),
        (" https://example.com/v1/// ", "https://example.com/v1"),
    ],
)
def test_normalize_base_url(raw, expected):
    assert normalize_base_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "localhost:8000/v1",
        "ftp://localhost/v1",
        "http://localhost/v1/chat/completions",
        "http://localhost/v1?api-version=secret",
    ],
)
def test_normalize_base_url_rejects_non_endpoint_values(raw):
    with pytest.raises(ConfigError):
        normalize_base_url(raw)


def test_all_roles_share_one_openai_compatible_lm(tmp_path):
    config = make_config(tmp_path)
    environ = {
        "GEPA_LLM_BASE_URL": "http://localhost:8000/v1/",
        "GEPA_LLM_API_KEY": "test-key",
    }

    roles = build_lms(config, environ=environ)

    assert roles.task is roles.reflection
    assert roles.task is roles.judge
    assert roles.task is roles.untrusted
    assert roles.task.model == "openai/my-model"
    assert roles.task.kwargs["api_base"] == "http://localhost:8000/v1"
    assert roles.task.kwargs["api_key"] == "test-key"
    assert roles.task.kwargs["temperature"] == 0.6
    assert roles.task.kwargs["max_tokens"] == 2048
    assert "test-key" not in repr(roles.public_dict())


def test_model_names_do_not_accumulate_an_openai_provider_prefix(tmp_path):
    config = make_config(tmp_path)
    config.llm.model = "openai/already-prefixed"
    environ = {"GEPA_LLM_BASE_URL": "http://localhost/v1", "GEPA_LLM_API_KEY": "key"}

    assert build_lms(config, environ).task.model == "openai/already-prefixed"


def test_resolve_base_url_requires_the_named_environment_variable(tmp_path):
    config = make_config(tmp_path)

    with pytest.raises(ConfigError, match="GEPA_LLM_BASE_URL"):
        resolve_base_url(config, {"GEPA_LLM_API_KEY": "key"})
