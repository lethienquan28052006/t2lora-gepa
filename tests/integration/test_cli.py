import json
import os
from pathlib import Path

import pytest
from tests.integration.test_preflight import openai_server

from gepa_repro.cli import main
from gepa_repro.runner import RunSummary


@pytest.fixture(autouse=True)
def isolate_experiment_environment(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("GEPA_"):
            monkeypatch.delenv(name, raising=False)


def make_env(tmp_path: Path, name="settings.env", task_url="http://task.local/v1", reflection_url="http://teacher.local/v1"):
    path = tmp_path / name
    path.write_text(f"""
GEPA_RUN_NAME=cli
GEPA_MODE=smoke
GEPA_OUTPUT_DIR={tmp_path / 'runs'}
GEPA_SEED=0
GEPA_BENCHMARKS=aime_2025
GEPA_VARIANTS=baseline,gepa
GEPA_LLM_MODEL=served-model
GEPA_LLM_BASE_URL={task_url}
GEPA_LLM_API_KEY=file-task-secret
GEPA_LLM_MAX_TOKENS=17
GEPA_REFLECTION_MODEL=teacher-model
GEPA_REFLECTION_BASE_URL={reflection_url}
GEPA_REFLECTION_API_KEY=file-reflection-secret
GEPA_REFLECTION_MAX_TOKENS=29
""")
    return path


def test_validate_default_dotenv_calls_only_preflight(tmp_path, monkeypatch, capsys):
    make_env(tmp_path, name=".env")
    monkeypatch.chdir(tmp_path)
    calls = []
    def fake_preflight(config, environment):
        calls.append((config, environment))
        return {"completion": {"status": "ok"}}

    monkeypatch.setattr("gepa_repro.cli.run_preflight", fake_preflight)
    result = main(["validate"])

    assert result == 0
    assert len(calls) == 1
    config, environment = calls[0]
    assert config.llm.model == "served-model"
    assert environment["GEPA_LLM_API_KEY"] == "file-task-secret"
    assert json.loads(capsys.readouterr().out)["completion"]["status"] == "ok"


def test_run_command_returns_failure_when_any_variant_failed(tmp_path, monkeypatch, capsys):
    path = make_env(tmp_path)
    environments = []

    def fake_run(config, environ):
        environments.append(environ)
        return RunSummary(results=[
            {"benchmark": "aime_2025", "variant": "baseline", "status": "completed"},
            {"benchmark": "aime_2025", "variant": "gepa", "status": "failed", "error_type": "RuntimeError"},
        ])

    monkeypatch.setattr("gepa_repro.cli.run_experiment", fake_run)
    result = main(["run", "--env-file", str(path)])

    assert result == 1
    assert environments[0]["GEPA_REFLECTION_API_KEY"] == "file-reflection-secret"
    assert json.loads(capsys.readouterr().out)["results"][1]["status"] == "failed"


def test_dotenv_cli_preflights_two_real_profile_endpoints(tmp_path, capsys):
    with openai_server() as (task_url, task_requests), openai_server() as (
        reflection_url, reflection_requests
    ):
        path = make_env(tmp_path, task_url=task_url, reflection_url=reflection_url)
        result = main(["validate", "--env-file", str(path)])

        output = capsys.readouterr().out
        report = json.loads(output)

    assert result == 0
    assert len(task_requests) == len(reflection_requests) == 1
    assert report["completion"]["response_model"] == "served-model"
    assert report["reflection_completion"]["response_model"] == "teacher-model"
    assert "file-task-secret" not in output
    assert "file-reflection-secret" not in output


def test_summarize_command_reads_persisted_run_without_api_access(tmp_path, capsys):
    root = tmp_path / "runs" / "paper"
    root.mkdir(parents=True)
    (root / "config.resolved.json").write_text(json.dumps({
        "mode": "smoke", "llm": {"model": "served-model"}
    }))
    (root / "summary.json").write_text(json.dumps({
        "mode": "smoke",
        "results": [{"benchmark": "aime_2025", "variant": "baseline", "status": "completed", "score": 1.0}],
    }))

    result = main(["summarize", "--run-dir", str(root)])

    assert result == 0
    assert (root / "report.csv").exists()
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
