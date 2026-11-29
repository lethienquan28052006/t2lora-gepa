import json
from pathlib import Path

import yaml

from gepa_repro.cli import main
from gepa_repro.runner import RunSummary


def make_config(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "cli",
        "mode": "smoke",
        "output_dir": str(tmp_path / "runs"),
        "benchmarks": ["aime_2025"],
        "llm": {"model": "served-model"},
    }))
    return path


def test_validate_command_calls_only_preflight(tmp_path, monkeypatch, capsys):
    path = make_config(tmp_path)
    calls = []
    monkeypatch.setattr("gepa_repro.cli.run_preflight", lambda config: calls.append(config) or {"completion": {"status": "ok"}})

    result = main(["validate", "--config", str(path)])

    assert result == 0
    assert len(calls) == 1
    assert json.loads(capsys.readouterr().out)["completion"]["status"] == "ok"


def test_run_command_returns_failure_when_any_variant_failed(tmp_path, monkeypatch, capsys):
    path = make_config(tmp_path)
    monkeypatch.setattr("gepa_repro.cli.run_experiment", lambda config: RunSummary(results=[
        {"benchmark": "aime_2025", "variant": "baseline", "status": "completed"},
        {"benchmark": "aime_2025", "variant": "gepa", "status": "failed", "error_type": "RuntimeError"},
    ]))

    result = main(["run", "--config", str(path)])

    assert result == 1
    assert json.loads(capsys.readouterr().out)["results"][1]["status"] == "failed"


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
