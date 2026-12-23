from pathlib import Path

import pytest
import yaml

from t2lgepa.cli import serve_command
from t2lgepa.config import ConfigError, load_experiment, load_model

CONFIGS = Path(__file__).parents[1] / "configs"


def write(tmp_path, model: str, **changes):
    raw = {"name": "x", "model": str(CONFIGS / "models" / model), "task": "gsm8k",
           "split": "dev", "arms": [{"name": "base"}], **changes}  # fmt: skip
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("models/*.yaml")), ids=lambda p: p.stem)
def test_shipped_models_load(path):
    load_model(path)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("experiments/*.yaml")), ids=lambda p: p.stem)
def test_shipped_experiments_load(path):
    exp = load_experiment(path)
    assert exp.name == path.stem
    assert set(exp.published) <= {arm.group for arm in exp.arms}


def test_ollama_cannot_be_used_with_t2l(tmp_path):
    arms = [{"name": "base"}, {"name": "t2l", "description": "Solve math problems."}]
    with pytest.raises(ConfigError, match="cannot serve T2L"):
        load_experiment(write(tmp_path, "ollama_cloud.yaml", arms=arms))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"splt": "dev"}, "unknown keys"),
        ({"arms": [{"name": "base"}, {"name": "base"}]}, "duplicate"),
        ({"arms": [{"name": "other"}]}, "baseline"),
        ({"sampling": {"temprature": 1}}, "unknown keys"),
    ],
)
def test_mistakes_are_errors(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(write(tmp_path, "mistral_7b.yaml", **changes))


def test_serve_listens_only_where_the_config_points():
    command = serve_command(load_model(CONFIGS / "models/mistral_7b.yaml"), "vllm", 0.5)
    assert command[:3] == ["vllm", "serve", "mistralai/Mistral-7B-Instruct-v0.2"]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "--enable-lora" in command
    assert len(command[command.index("--revision") + 1]) == 40
