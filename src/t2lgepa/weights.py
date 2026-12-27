"""Download the base model and the T2L checkpoint, and check the checkpoint against the paper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError

from t2lgepa.config import ConfigError, ModelConfig
from t2lgepa.settings import Settings

T2L_REPO = "SakanaAI/text-to-lora"
T2L_REVISION = "6e571eda2188b216f027263cd28c99c0fdcf2fa3"  # the release everything here refers to

D2L_REPO = "SakanaAI/doc-to-lora"
D2L_REVISION = "7514da3cf18439265aef805f2a00170199e44456"

# The embedding model of the T2L checkpoints. The next commit (2026-11-21) moved to a format that
# T2L's transformers 4.46 cannot read.
EMB_REVISION = "104333d6af6f97649377c2afbde10a7704870c7b"
EMB_CODE_REVISION = "40ced75c3017eb27626c9d4ea981bde21a2662f4"  # of Alibaba-NLP/new-impl

# Same weights a second time, in formats that neither vLLM nor T2L reads.
DUPLICATES = ["consolidated*", "original/*", "*.bin", "*.pt", "*.pth", "*.gguf"]

# scripts/train_t2l_mistral.sh of the official repo, commit 8ba7749.
PAPER_ARGS: dict[str, Any] = {
    "emb_model": "Alibaba-NLP/gte-large-en-v1.5",
    "exp_setup": "hyper_lora",
    "encoder_type": "linear",
    "warmup_frac": 0.2,
    "lr": 2.5e-5,
    "n_tasks_per_batch": 8,
    "n_points_per_task": 1,
    "grad_accum_steps": 1,
    "epochs": 20000,
    "n_descs_per_ds": 128,
    "n_train_ds": 479,
    "l2_reg_generated_w": 1e-3,
    "label_smoothing": 0.1,
    "neftune_noise_alpha": 5,
    "weight_decay": 1e-2,
}


class WeightsError(RuntimeError):
    pass


def _hub(what: str, call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except GatedRepoError as exc:
        raise WeightsError(
            f"{what} is gated: accept its terms at https://huggingface.co/{what}, then run "
            "`uvx --from huggingface_hub hf auth login`"
        ) from exc
    except Exception as exc:  # the HTTP library behind the hub changes between versions
        raise WeightsError(f"cannot download {what}: {exc}") from exc


def ensure_base_model(cfg: ModelConfig, settings: Settings) -> Path:
    """Folder with the base model: MODEL_PATH, or downloaded into WEIGHTS_DIR once."""
    if cfg.backend != "vllm":
        raise ConfigError("only vllm model configs have weights to download")
    if settings.model_path and _holds(settings.model_path, cfg.model):
        path = settings.model_path.resolve()
        if not (path / "config.json").exists() or not any(path.glob("*.safetensors")):
            raise WeightsError(f"MODEL_PATH={path} needs config.json and *.safetensors files")
        print(f"base model: {path} (your copy, version not checked)", flush=True)
        return path
    print(f"base model: {cfg.model} in {settings.hub}", flush=True)
    return Path(
        _hub(
            cfg.model,
            snapshot_download,
            cfg.model,
            revision=cfg.revision,
            ignore_patterns=DUPLICATES,
            cache_dir=settings.hub.resolve(),
        )
    )


def _holds(path: Path, model: str) -> bool:
    """False if MODEL_PATH clearly holds another kind of model, e.g. Mistral when Qwen is needed."""
    try:
        kind = json.loads((path / "config.json").read_text())["model_type"]
    except (OSError, ValueError, KeyError):
        return True  # unknown: the checks that follow decide
    if kind.replace("_", "") in model.lower().replace("-", "").replace("_", ""):
        return True
    print(f"MODEL_PATH holds a {kind} model, so it is not used for {model}", flush=True)
    return False


def ensure_d2l_checkpoint(cfg: ModelConfig, settings: Settings) -> Path:
    """The Doc-to-LoRA file named in the config, downloaded if needed."""
    print(f"D2L checkpoint: {D2L_REPO}/{cfg.d2l_checkpoint}", flush=True)
    name = f"{cfg.d2l_checkpoint.strip('/')}/pytorch_model.bin"
    root = settings.weights_dir.resolve() / "trained_d2l"
    return Path(
        _hub(D2L_REPO, hf_hub_download, D2L_REPO, name, local_dir=root, revision=D2L_REVISION)
    )


def differences(args: dict[str, Any], model: str) -> dict[str, str]:
    """Training settings of a checkpoint that differ from the authors' script."""
    expected = {"model_dir": model, **PAPER_ARGS}
    out = {}
    for key, want in expected.items():
        got = args.get(key)
        same = str(got).rstrip("/") == want if isinstance(want, str) else _number(got) == want
        if not same:
            out[key] = f"{got!r}, paper {want!r}"
    return out


def _number(value: Any) -> float | None:
    try:  # YAML reads "2.5e-05" as a number but "1e-3" as text
        return float(value)
    except (TypeError, ValueError):
        return None


def ensure_checkpoint(cfg: ModelConfig, settings: Settings) -> Path:
    """The folder with hypermod.pt for `cfg.model`, downloaded if needed.

    Uses the folder named in the config. If the release has no folder of that name, takes the only
    one that was trained on this model with the paper's settings, and refuses to guess otherwise.
    """
    if not cfg.t2l_checkpoint:
        raise ConfigError(f"{cfg.model}: the model config has no t2l_checkpoint")
    root = settings.weights_dir.resolve()
    folder = cfg.t2l_checkpoint.strip("/")
    needed = ("hypermod.pt", "args.yaml", "adapter_config.json")
    if not all((root / folder / name).exists() for name in needed):
        files = set(_hub(T2L_REPO, HfApi().list_repo_files, T2L_REPO, revision=T2L_REVISION))
        if f"{folder}/hypermod.pt" not in files:
            folder = _find_folder(files, cfg.model, folder, settings.hub.resolve())
        print(f"T2L checkpoint: {T2L_REPO}/{folder}", flush=True)
        for name in needed:
            _hub(
                T2L_REPO,
                hf_hub_download,
                T2L_REPO,
                f"{folder}/{name}",
                local_dir=root,
                revision=T2L_REVISION,
            )

    args = yaml.safe_load((root / folder / "args.yaml").read_text())
    diff = differences(args, cfg.model)
    if "model_dir" in diff:
        raise WeightsError(f"{folder} was trained for another model: {diff['model_dir']}")
    for key, text in diff.items():
        print(f"warning: {folder} differs from the paper's settings: {key} = {text}", flush=True)
    if not diff:
        print(f"{folder}: training settings match the paper", flush=True)
    return root / folder


def _find_folder(files: set[str], model: str, configured: str, cache: Path) -> str:
    seen, matches = [], []
    for file in sorted(files):
        folder, _, name = file.rpartition("/")
        if name != "hypermod.pt" or f"{folder}/args.yaml" not in files:
            continue
        path = _hub(
            T2L_REPO, hf_hub_download, T2L_REPO, f"{folder}/args.yaml", revision=T2L_REVISION
        )
        diff = differences(yaml.safe_load(Path(path).read_text()), model)
        seen.append(f"  {folder}: {diff or 'matches'}")
        if not diff:
            matches.append(folder)
    if len(matches) != 1:
        raise WeightsError(
            f"{T2L_REPO} has no {configured}, and {len(matches)} folders match {model} with the "
            "paper's settings. Set t2l_checkpoint in the model config to one of:\n"
            + "\n".join(seen)
        )
    return matches[0]
