from pathlib import Path

import pytest
import yaml

from t2lgepa import cli, weights
from t2lgepa.config import ConfigError, load_model
from t2lgepa.weights import PAPER_ARGS, WeightsError, ensure_checkpoint

MODELS = Path(__file__).parents[1] / "configs/models"
MISTRAL = "mistralai/Mistral-7B-Instruct-v0.2"


@pytest.fixture
def cfg():
    return load_model(MODELS / "mistral_7b.yaml")


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A fake T2L release: folder name -> training args."""
    release, fetched = {}, []

    class Api:
        def list_repo_files(self, repo, revision):
            names = ("hypermod.pt", "args.yaml", "adapter_config.json")
            return [f"trained_t2l/{f}/{n}" for f in release for n in names]

    def download(repo, name, revision, local_dir=None):
        fetched.append((name, local_dir is not None))
        path = Path(local_dir or tmp_path / "cache") / name
        path.parent.mkdir(parents=True, exist_ok=True)
        folder = name.split("/")[1]
        path.write_text(yaml.safe_dump(release[folder]) if name.endswith("yaml") else "x")
        return str(path)

    monkeypatch.setattr(weights, "HfApi", Api)
    monkeypatch.setattr(weights, "hf_hub_download", download)
    return release, fetched


def test_downloads_the_configured_folder_once(cfg, hub, tmp_path, capsys):
    release, fetched = hub
    release["mistral_7b_t2l"] = {**PAPER_ARGS, "model_dir": MISTRAL + "/", "extra": 1}
    release["gemma_2b_t2l"] = {**PAPER_ARGS, "model_dir": "google/gemma-2-2b-it"}
    path = ensure_checkpoint(cfg, tmp_path)
    assert path == tmp_path / "trained_t2l/mistral_7b_t2l" and (path / "hypermod.pt").exists()
    assert "match the paper" in capsys.readouterr().out
    assert len(fetched) == 3 and not any("gemma" in name for name, _ in fetched)
    ensure_checkpoint(cfg, tmp_path)
    assert len(fetched) == 3


def test_finds_the_paper_checkpoint_under_another_name(cfg, hub, tmp_path):
    release, fetched = hub
    release["demo"] = {**PAPER_ARGS, "model_dir": MISTRAL, "epochs": 10}
    release["mistral_t2l_v2"] = {**PAPER_ARGS, "model_dir": MISTRAL}
    assert ensure_checkpoint(cfg, tmp_path).name == "mistral_t2l_v2"
    assert ("trained_t2l/demo/hypermod.pt", True) not in fetched


def test_never_guesses(cfg, hub, tmp_path):
    release, _ = hub
    release["demo"] = {**PAPER_ARGS, "model_dir": MISTRAL, "epochs": 10}
    with pytest.raises(WeightsError, match=r"demo: .*epochs"):
        ensure_checkpoint(cfg, tmp_path)
    release["mistral_7b_t2l"] = {**PAPER_ARGS, "model_dir": "google/gemma-2-2b-it"}
    with pytest.raises(WeightsError, match="another model"):
        ensure_checkpoint(cfg, tmp_path)


def test_other_settings_than_the_paper_are_reported(cfg, hub, tmp_path, capsys):
    hub[0]["mistral_7b_t2l"] = {
        **PAPER_ARGS,
        "model_dir": MISTRAL,
        "n_train_ds": 10,
        "lr": "2.5e-5",
    }
    ensure_checkpoint(cfg, tmp_path)
    out = capsys.readouterr().out
    assert "n_train_ds = 10, paper 479" in out and "lr" not in out


def test_vram_cap_is_in_gb_on_any_card(cfg):
    assert cli.memory_fraction(cfg, total=80, free=79) == 0.5
    with pytest.raises(ConfigError, match="only 30 GB free"):
        cli.memory_fraction(cfg, total=80, free=30)
    with pytest.raises(ConfigError, match="does not fit"):
        cli.memory_fraction(cfg, total=24, free=24)


def test_scheduler_gpu_selection_is_respected(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cli.gpu_id(1) == "1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7")
    assert cli.gpu_id(1) == "7"
    with pytest.raises(ConfigError):
        cli.gpu_id(2)


def test_serve_downloads_before_starting(cfg, monkeypatch, tmp_path):
    steps = []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(cli, "gpu_memory", lambda gpu: (80.0, 80.0))
    monkeypatch.setattr(cli, "ensure_base_model", lambda c: steps.append(c.model))
    monkeypatch.setattr(cli.os, "execvpe", lambda *a: steps.append(a))
    binary = tmp_path / "vllm"
    binary.touch()
    cli.serve(cfg, str(binary), gpu=1, dry_run=True)
    assert steps == []
    cli.serve(cfg, str(binary), gpu=1, dry_run=False)
    model, (_, command, env) = steps
    assert model == MISTRAL and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.5"
