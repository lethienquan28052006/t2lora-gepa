from pathlib import Path

import pytest
import yaml

from gepa_repro.config import (
    PAPER_BUDGETS,
    ConfigError,
    load_config,
    redacted_config,
    resolve_api_key,
)
from gepa_repro.env_config import load_env

ROOT = Path(__file__).parents[2]


def write_config(tmp_path: Path, **overrides) -> Path:
    config = {
        "run_name": "unit",
        "mode": "paper",
        "benchmarks": list(PAPER_BUDGETS),
        "dataset_revisions": {"livebench_math": "fixed-revision"},
        "llm": {"model": "served-model"},
    }
    config.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_repository_env_example_can_run_paper_scope_with_canonical_budgets(tmp_path):
    path = tmp_path / "paper.env"
    source = (ROOT / ".env.example").read_text()
    path.write_text(source.replace("GEPA_RUN_NAME=smoke", "GEPA_RUN_NAME=paper").replace(
        "GEPA_MODE=smoke", "GEPA_MODE=paper"
    ))

    config, environment = load_env(path, environ={})

    assert config.run_name == "paper"
    assert config.mode == "paper"
    assert config.seed == 0
    assert config.variants == ("baseline", "gepa", "gepa_merge")
    assert config.benchmarks == tuple(PAPER_BUDGETS)
    assert config.budgets == PAPER_BUDGETS
    assert config.llm.temperature == 1.0
    assert config.llm.max_tokens == 16384
    assert config.resolved_base_url(environment) == "http://127.0.0.1:8000/v1"


def test_optional_reflection_profile_is_independent_and_single_model_yaml_is_unchanged(tmp_path):
    single_model = load_config(write_config(tmp_path), environ={})
    assert single_model.reflection_llm is None

    config = load_config(write_config(tmp_path, reflection_llm={
        "model": "teacher-model",
        "temperature": 0.25,
        "max_tokens": 4096,
    }), environ={})

    assert config.reflection_llm.model == "teacher-model"
    assert config.reflection_llm.base_url_env == "GEPA_REFLECTION_BASE_URL"
    assert config.reflection_llm.api_key_env == "GEPA_REFLECTION_API_KEY"
    assert config.reflection_llm.temperature == 0.25
    assert config.reflection_llm.max_tokens == 4096
    assert config.reflection_llm.cache is False
    assert config.reflection_llm.num_retries == 3


def test_reflection_profile_rejects_unknown_fields_and_identifies_invalid_model(tmp_path):
    with pytest.raises(ConfigError, match="Unknown reflection_llm fields"):
        load_config(write_config(tmp_path, reflection_llm={
            "model": "teacher-model", "api_key": "must-not-be-accepted",
        }), environ={})
    with pytest.raises(ConfigError, match="reflection_llm.model"):
        load_config(write_config(tmp_path, reflection_llm={"model": ""}), environ={})


def test_missing_api_key_names_the_required_environment_variable(tmp_path):
    config = load_config(write_config(tmp_path), environ={"GEPA_LLM_BASE_URL": "http://localhost/v1"})

    with pytest.raises(ConfigError, match="GEPA_LLM_API_KEY"):
        resolve_api_key(config, {})


def test_missing_model_and_malformed_url_fail_before_model_construction(tmp_path):
    with pytest.raises(ConfigError, match="llm.model"):
        load_config(write_config(tmp_path, llm={"model": "  "}), environ={})

    config = load_config(write_config(tmp_path), environ={})
    with pytest.raises(ConfigError, match="http"):
        config.resolved_base_url({"GEPA_LLM_BASE_URL": "file:///tmp/model"})


def test_livebench_paper_mode_requires_an_explicit_dataset_revision(tmp_path):
    path = write_config(tmp_path, benchmarks=["livebench_math"], dataset_revisions={})

    with pytest.raises(ConfigError, match="dataset_revisions.livebench_math"):
        load_config(path, environ={})


def test_smoke_mode_allows_smaller_work_without_changing_paper_defaults(tmp_path):
    path = write_config(tmp_path, mode="smoke", benchmarks=["livebench_math"])
    config = load_config(path, environ={})

    assert config.smoke_examples_per_split == 2
    assert config.smoke_max_metric_calls > 0
    assert config.budgets["livebench_math"] == 1839


@pytest.mark.parametrize("key", ["api_key", "authorization", "token", "password", "secret"])
def test_redaction_is_recursive_and_does_not_expose_environment_values(tmp_path, key):
    config = load_config(
        write_config(tmp_path),
        environ={"GEPA_LLM_API_KEY": "extremely-sensitive-value"},
    )
    config.extra = {"outer": {key: "extremely-sensitive-value"}}

    rendered = str(redacted_config(config))

    assert "extremely-sensitive-value" not in rendered
    assert "GEPA_LLM_API_KEY" in rendered
    assert config.llm.api_key_env == "GEPA_LLM_API_KEY"
