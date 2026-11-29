import subprocess
from pathlib import Path

import pytest

from gepa_repro.config import PAPER_BUDGETS, ConfigError, redacted_config
from gepa_repro.env_config import load_env

ROOT = Path(__file__).parents[2]


BASE = {
    "GEPA_RUN_NAME": "env-smoke",
    "GEPA_MODE": "smoke",
    "GEPA_OUTPUT_DIR": "runs",
    "GEPA_SEED": "0",
    "GEPA_BENCHMARKS": "aime_2025,pupa",
    "GEPA_VARIANTS": "baseline,gepa_merge",
    "GEPA_LLM_MODEL": "task-model",
    "GEPA_LLM_BASE_URL": "http://task.local/v1",
    "GEPA_LLM_API_KEY": "file-task-secret",
    "GEPA_LLM_TEMPERATURE": "0.5",
    "GEPA_LLM_MAX_TOKENS": "2048",
    "GEPA_LLM_CACHE": "false",
    "GEPA_LLM_NUM_RETRIES": "2",
    "GEPA_REFLECTION_MODEL": "teacher-model",
    "GEPA_REFLECTION_BASE_URL": "http://teacher.local/v1",
    "GEPA_REFLECTION_API_KEY": "file-teacher-secret",
    "GEPA_REFLECTION_TEMPERATURE": "0.25",
    "GEPA_REFLECTION_MAX_TOKENS": "4096",
    "GEPA_REFLECTION_CACHE": "true",
    "GEPA_REFLECTION_NUM_RETRIES": "0",
    "GEPA_SMOKE_EXAMPLES_PER_SPLIT": "2",
    "GEPA_SMOKE_MAX_METRIC_CALLS": "24",
}


def env_file(tmp_path: Path, overrides=None, remove=(), mode="smoke"):
    values = {**BASE, **(overrides or {})}
    for key in remove:
        values.pop(key, None)
    lines = [f"{key}={value}" for key, value in values.items()]
    if mode == "paper":
        lines.append("GEPA_LIVEBENCH_REVISION=bb66571c8ccf32d3df9e6f48b920d3770ff4aacb")
    path = tmp_path / "settings.env"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_load_env_builds_complete_typed_config_and_merged_environment(tmp_path):
    path = env_file(tmp_path)

    config, environment = load_env(path, environ={})

    assert config.run_name == "env-smoke"
    assert config.mode == "smoke"
    assert config.benchmarks == ("aime_2025", "pupa")
    assert config.variants == ("baseline", "gepa_merge")
    assert config.llm.model == "task-model"
    assert config.llm.base_url_env == "GEPA_LLM_BASE_URL"
    assert config.llm.temperature == 0.5
    assert config.llm.max_tokens == 2048
    assert config.llm.num_retries == 2
    assert config.reflection_llm.model == "teacher-model"
    assert config.reflection_llm.base_url_env == "GEPA_REFLECTION_BASE_URL"
    assert config.reflection_llm.temperature == 0.25
    assert config.reflection_llm.max_tokens == 4096
    assert config.reflection_llm.cache is True
    assert config.reflection_llm.num_retries == 0
    assert environment["GEPA_LLM_API_KEY"] == "file-task-secret"
    assert environment["GEPA_REFLECTION_API_KEY"] == "file-teacher-secret"
    rendered = str(redacted_config(config))
    assert "file-task-secret" not in rendered
    assert "file-teacher-secret" not in rendered
    assert "task.local" not in rendered
    assert "teacher.local" not in rendered


def test_dotenv_syntax_and_process_environment_overrides(tmp_path):
    path = env_file(tmp_path, {"GEPA_REFLECTION_MODEL": '"teacher-#1"'})
    path.write_text(
        "# connection settings\n\n"
        + path.read_text().replace("GEPA_RUN_NAME=", "export GEPA_RUN_NAME=")
        + 'GEPA_LLM_MODEL="file-task-model"\n'
        + "GEPA_LLM_CACHE=false # inline comment\n"
    )

    config, environment = load_env(path, environ={
        "GEPA_LLM_MODEL": "process-model",
        "GEPA_LLM_API_KEY": "process-secret",
    })

    assert config.run_name == "env-smoke"
    assert config.llm.model == "process-model"
    assert config.reflection_llm.model == "teacher-#1"
    assert config.llm.cache is False
    assert environment["GEPA_LLM_API_KEY"] == "process-secret"
    assert environment["GEPA_REFLECTION_API_KEY"] == "file-teacher-secret"


def test_duplicate_file_values_last_wins_and_process_environment_still_wins(tmp_path):
    path = env_file(tmp_path)
    with path.open("a") as stream:
        stream.write("GEPA_LLM_MODEL=file-last-model\n")
        stream.write("GEPA_LLM_API_KEY=file-last-secret\n")

    config, environment = load_env(path, environ={})
    assert config.llm.model == "file-last-model"
    assert environment["GEPA_LLM_API_KEY"] == "file-last-secret"

    config, environment = load_env(path, environ={"GEPA_LLM_MODEL": "process-wins"})
    assert config.llm.model == "process-wins"
    assert environment["GEPA_LLM_API_KEY"] == "file-last-secret"


def test_single_quotes_are_literal_and_quoted_values_accept_trailing_comments(tmp_path):
    path = env_file(tmp_path, {
        "GEPA_LLM_API_KEY": r"'task-\n-$-key'",
        "GEPA_REFLECTION_MODEL": '"teacher-model" # production',
    })

    config, environment = load_env(path, environ={})

    assert config.reflection_llm.model == "teacher-model"
    assert environment["GEPA_LLM_API_KEY"] == r"task-\n-$-key"


@pytest.mark.parametrize("raw_value", ["'abc' 'def'", '"teacher"junk'])
def test_dotenv_rejects_adjacent_quotes_and_trailing_garbage(tmp_path, raw_value):
    path = tmp_path / "settings.env"
    path.write_text(f"GEPA_LLM_MODEL={raw_value}\n")

    with pytest.raises(ConfigError, match="line 1"):
        load_env(path, environ={})


def test_documented_custom_env_name_is_ignored_outside_example_exception():
    ignored = subprocess.run(["git", "check-ignore", "-q", ".env.custom"], cwd=ROOT, check=False)
    readme = " ".join((ROOT / "README.md").read_text().split())

    assert ignored.returncode == 0
    assert "--env-file .env.custom" in readme
    assert "arbitrary custom paths are not automatically ignored" in readme


def test_missing_file_and_required_task_model_are_config_errors(tmp_path):
    with pytest.raises(ConfigError, match="settings.env"):
        load_env(tmp_path / "settings.env", environ={})
    with pytest.raises(ConfigError, match="GEPA_LLM_MODEL"):
        load_env(env_file(tmp_path, remove=["GEPA_LLM_MODEL"]), environ={})


@pytest.mark.parametrize("line", ["not-an-assignment", "1INVALID=value"])
def test_malformed_dotenv_lines_are_rejected_with_line_numbers(tmp_path, line):
    path = tmp_path / "settings.env"
    path.write_text(line + "\n")
    with pytest.raises(ConfigError, match="line 1"):
        load_env(path, environ={})


@pytest.mark.parametrize(("key", "value"), [
    ("GEPA_LLM_MAX_TOKENS", "many"),
    ("GEPA_LLM_CACHE", "perhaps"),
    ("GEPA_LLM_NUM_RETRIES", "-1"),
    ("GEPA_SEED", "1"),
    ("GEPA_SMOKE_MAX_METRIC_CALLS", "0"),
])
def test_invalid_typed_or_protocol_values_are_rejected(tmp_path, key, value):
    path = env_file(tmp_path, {key: value})
    with pytest.raises(ConfigError):
        load_env(path, environ={})


def test_paper_revision_and_empty_reflection_fallback_are_validated(tmp_path):
    with pytest.raises(ConfigError, match="dataset_revisions.livebench_math"):
        load_env(env_file(tmp_path, {
            "GEPA_MODE": "paper", "GEPA_BENCHMARKS": "livebench_math",
        }), environ={})

    config, _ = load_env(env_file(tmp_path, {"GEPA_REFLECTION_MODEL": ""}), environ={})
    assert config.reflection_llm is None


def test_git_ignores_local_secrets_but_tracks_safe_example_template():
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", ".env"], cwd=ROOT, check=False
    )
    example_ignored = subprocess.run(
        ["git", "check-ignore", "-q", ".env.example"], cwd=ROOT, check=False
    )

    assert ignored.returncode == 0
    assert example_ignored.returncode != 0
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".env"], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    assert tracked.returncode != 0


def test_repository_example_loads_with_canonical_defaults():
    config, environment = load_env(ROOT / ".env.example", environ={})

    assert config.run_name == "smoke"
    assert config.mode == "smoke"
    assert config.budgets == PAPER_BUDGETS
    assert config.variants == ("baseline", "gepa", "gepa_merge")
    assert config.llm.temperature == 1.0
    assert config.llm.max_tokens == 16384
    assert config.dataset_revisions["livebench_math"] == "bb66571c8ccf32d3df9e6f48b920d3770ff4aacb"
    assert environment["GEPA_LLM_API_KEY"].startswith("replace-")
