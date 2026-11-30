import threading
import time
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
import yaml

from gepa_repro.config import ConfigError, load_config
from gepa_repro.models import ArtifactLM, build_lms, normalize_base_url, resolve_base_url


def make_config(tmp_path: Path, reflection_llm=None):
    path = tmp_path / "config.yaml"
    raw = {
        "run_name": "models",
        "mode": "smoke",
        "benchmarks": ["aime_2025"],
        "llm": {"model": "my-model", "temperature": 0.6, "max_tokens": 2048},
    }
    if reflection_llm is not None:
        raw["reflection_llm"] = reflection_llm
    path.write_text(yaml.safe_dump(raw))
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


def test_reflection_profile_constructs_an_independent_openai_compatible_lm(tmp_path):
    config = make_config(tmp_path, reflection_llm={
        "model": "teacher-model",
        "temperature": 0.2,
        "max_tokens": 512,
        "cache": True,
        "num_retries": 0,
    })
    environ = {
        "GEPA_LLM_BASE_URL": "http://task.local/v1",
        "GEPA_LLM_API_KEY": "task-secret",
        "GEPA_REFLECTION_BASE_URL": "http://reflection.local/v1",
        "GEPA_REFLECTION_API_KEY": "reflection-secret",
    }

    roles = build_lms(config, environ=environ)

    assert roles.reflection is not roles.task
    assert roles.task is roles.judge
    assert roles.task is roles.untrusted
    assert roles.reflection.model == "openai/teacher-model"
    assert roles.reflection.kwargs["api_base"] == "http://reflection.local/v1"
    assert roles.reflection.kwargs["api_key"] == "reflection-secret"
    assert roles.reflection.kwargs["temperature"] == 0.2
    assert roles.reflection.kwargs["max_tokens"] == 512
    assert roles.reflection.cache is True
    assert roles.reflection.num_retries == 0
    public = roles.public_dict()
    assert public["reflection"]["model"] == "openai/teacher-model"
    assert public["reflection"]["api_base"] == "http://reflection.local/v1"
    assert "task-secret" not in repr(public)
    assert "reflection-secret" not in repr(public)


def test_model_names_do_not_accumulate_an_openai_provider_prefix(tmp_path):
    config = make_config(tmp_path)
    config.llm.model = "openai/already-prefixed"
    environ = {"GEPA_LLM_BASE_URL": "http://localhost/v1", "GEPA_LLM_API_KEY": "key"}

    assert build_lms(config, environ).task.model == "openai/already-prefixed"


def test_resolve_base_url_requires_the_named_environment_variable(tmp_path):
    config = make_config(tmp_path)

    with pytest.raises(ConfigError, match="GEPA_LLM_BASE_URL"):
        resolve_base_url(config, {"GEPA_LLM_API_KEY": "key"})


def _lm_response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage={"prompt_tokens": 2, "completion_tokens": 3},
        model="served-model",
        _hidden_params={},
    )


def test_concurrent_responses_report_their_own_history_entry(monkeypatch):
    lm = ArtifactLM(model="openai/served-model", api_key="test-key")
    reported = []
    reported_lock = threading.Lock()

    def sink(entry):
        with reported_lock:
            reported.append(entry["uuid"])

    lm.usage_sink = sink

    original = dspy.LM._process_lm_response

    def slow_process(self, response, prompt, messages, **kwargs):
        outputs = original(self, response, prompt, messages, **kwargs)
        time.sleep(0.05)
        return outputs

    monkeypatch.setattr(dspy.LM, "_process_lm_response", slow_process)

    start = threading.Barrier(2)

    def complete():
        start.wait(timeout=5)
        lm._process_lm_response(_lm_response("out"), "prompt", [])

    threads = [threading.Thread(target=complete) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert sorted(reported) == sorted(entry["uuid"] for entry in lm.history)

