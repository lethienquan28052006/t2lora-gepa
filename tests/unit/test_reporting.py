import csv
import json
from pathlib import Path

from gepa_repro.reporting import write_reports


def make_run(tmp_path: Path):
    root = tmp_path / "runs" / "paper"
    root.mkdir(parents=True)
    (root / "config.resolved.json").write_text(json.dumps({
        "run_name": "paper",
        "mode": "paper",
        "llm": {"model": "org/served-model"},
    }))
    (root / "summary.json").write_text(json.dumps({
        "run_name": "paper",
        "mode": "paper",
        "results": [{
            "benchmark": "pupa",
            "variant": "gepa_merge",
            "status": "completed",
            "score": 0.625,
            "usage": {"input_tokens": 100, "output_tokens": 20, "cost": None},
            "paper_comparable": True,
            "trust_boundary": "custom_single_model_no_real_trust_boundary",
        }],
    }))
    return root


def test_reports_include_provenance_usage_and_custom_model_caveats(tmp_path):
    root = make_run(tmp_path)

    paths = write_reports(root)

    with paths["csv"].open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [{
        "benchmark": "pupa",
        "model": "org/served-model",
        "seed": "0",
        "variant": "gepa_merge",
        "mode": "paper",
        "status": "completed",
        "score": "0.625",
        "input_tokens": "100",
        "output_tokens": "20",
        "cost": "",
        "paper_comparable": "True",
        "trust_boundary": "custom_single_model_no_real_trust_boundary",
    }]
    report = json.loads(paths["json"].read_text())
    assert report["paper_score_comparison"] == "not_applicable_custom_model"
    assert report["results"][0]["usage"]["output_tokens"] == 20
    markdown = paths["markdown"].read_text()
    assert "PUPA" in markdown
    assert "not a real trust boundary" in markdown
    assert "not acceptance thresholds" in markdown
    assert paths["json"].parent == root
