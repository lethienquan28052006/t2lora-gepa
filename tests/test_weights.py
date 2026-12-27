from pathlib import Path

import pytest
import yaml

from t2lgepa import weights
from t2lgepa.config import load_model
from t2lgepa.settings import Settings
from t2lgepa.weights import PAPER_ARGS, WeightsError, ensure_base_model, ensure_checkpoint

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

    def download(repo, name, revision, local_dir=None, cache_dir=None):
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
    path = ensure_checkpoint(cfg, Settings(weights_dir=tmp_path))
    assert path == tmp_path / "trained_t2l/mistral_7b_t2l" and (path / "hypermod.pt").exists()
    assert "match the paper" in capsys.readouterr().out
    assert len(fetched) == 3 and not any("gemma" in name for name, _ in fetched)
    ensure_checkpoint(cfg, Settings(weights_dir=tmp_path))
    assert len(fetched) == 3


def test_finds_the_paper_checkpoint_under_another_name(cfg, hub, tmp_path):
    release, fetched = hub
    release["demo"] = {**PAPER_ARGS, "model_dir": MISTRAL, "epochs": 10}
    release["mistral_t2l_v2"] = {**PAPER_ARGS, "model_dir": MISTRAL}
    assert ensure_checkpoint(cfg, Settings(weights_dir=tmp_path)).name == "mistral_t2l_v2"
    assert ("trained_t2l/demo/hypermod.pt", True) not in fetched


def test_never_guesses(cfg, hub, tmp_path):
    release, _ = hub
    release["demo"] = {**PAPER_ARGS, "model_dir": MISTRAL, "epochs": 10}
    with pytest.raises(WeightsError, match=r"demo: .*epochs"):
        ensure_checkpoint(cfg, Settings(weights_dir=tmp_path))
    release["mistral_7b_t2l"] = {**PAPER_ARGS, "model_dir": "google/gemma-2-2b-it"}
    with pytest.raises(WeightsError, match="another model"):
        ensure_checkpoint(cfg, Settings(weights_dir=tmp_path))


def test_other_settings_than_the_paper_are_reported(cfg, hub, tmp_path, capsys):
    hub[0]["mistral_7b_t2l"] = {
        **PAPER_ARGS,
        "model_dir": MISTRAL,
        "n_train_ds": 10,
        "lr": "2.5e-5",
    }
    ensure_checkpoint(cfg, Settings(weights_dir=tmp_path))
    out = capsys.readouterr().out
    assert "n_train_ds = 10, paper 479" in out and "lr" not in out


def test_own_copy_of_the_base_model_is_used(cfg, tmp_path):
    settings = Settings(model_path=tmp_path)
    with pytest.raises(WeightsError, match="safetensors"):
        ensure_base_model(cfg, settings)
    (tmp_path / "config.json").touch()
    (tmp_path / "model.safetensors").touch()
    assert ensure_base_model(cfg, settings) == tmp_path


def test_downloads_the_pinned_version_into_weights_dir(cfg, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        weights, "snapshot_download", lambda name, **kw: seen.update(name=name, **kw) or "/x"
    )
    ensure_base_model(cfg, Settings(weights_dir=tmp_path))
    assert seen["name"] == MISTRAL and seen["revision"] == cfg.revision
    assert seen["cache_dir"] == tmp_path / "hub"


def test_a_copy_of_another_model_is_not_used(tmp_path, monkeypatch, capsys):
    """MODEL_PATH often holds Mistral; serving it under the name Qwen would go unnoticed."""
    qwen = load_model(MODELS / "qwen3_4b.yaml")
    monkeypatch.setattr(weights, "snapshot_download", lambda name, **kw: f"/hub/{name}")
    (tmp_path / "model.safetensors").touch()
    settings = Settings(model_path=tmp_path)
    (tmp_path / "config.json").write_text('{"model_type": "mistral"}')
    assert ensure_base_model(qwen, settings) == Path("/hub/Qwen/Qwen3-4B-Instruct-2507")
    assert "holds a mistral model" in capsys.readouterr().out
    assert ensure_base_model(load_model(MODELS / "mistral_7b.yaml"), settings) == tmp_path
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}')
    assert ensure_base_model(qwen, settings) == tmp_path
