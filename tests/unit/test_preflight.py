from pathlib import Path

import pytest
import yaml

from gepa_repro.config import ConfigError, load_config
from gepa_repro.preflight import validate_environment


def make_config(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "preflight",
        "mode": "smoke",
        "benchmarks": ["aime_2025"],
        "llm": {"model": "served-model"},
    }))
    return load_config(path, environ={})


def test_environment_report_contains_endpoint_metadata_but_not_the_key(tmp_path):
    config = make_config(tmp_path)

    report = validate_environment(config, {
        "GEPA_LLM_BASE_URL": "http://localhost:8000/v1/",
        "GEPA_LLM_API_KEY": "never-report-this",
    })

    assert report == {
        "base_url": "http://localhost:8000/v1",
        "model": "served-model",
        "api_key_env": "GEPA_LLM_API_KEY",
    }
    assert "never-report-this" not in str(report)


def test_environment_error_precedes_any_network_request(tmp_path):
    config = make_config(tmp_path)

    with pytest.raises(ConfigError, match="GEPA_LLM_BASE_URL"):
        validate_environment(config, {})
