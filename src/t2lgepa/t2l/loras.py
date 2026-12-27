"""Naming, generating and checking T2L adapters."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from t2lgepa.config import ConfigError, Experiment, Search
from t2lgepa.settings import Settings, gpu_env, memory_fraction
from t2lgepa.weights import (
    EMB_CODE_REVISION,
    EMB_REVISION,
    PAPER_ARGS,
    ensure_base_model,
    ensure_checkpoint,
    ensure_d2l_checkpoint,
)

# Part of every adapter name. Raise it when the script changes what it generates.
GENERATOR = 2  # generate.py
D2L_GENERATOR = 1  # generate_d2l.py

VENDOR = Path("vendor/text-to-lora")
D2L_VENDOR = Path("vendor/doc-to-lora")


class AdapterError(RuntimeError):
    pass


def adapter_name(exp: Experiment | Search, description: str) -> str:
    """Same checkpoint, description and scaling: same adapter, whichever experiment asks."""
    if exp.model.d2l_checkpoint:
        key = json.dumps([exp.model.d2l_checkpoint, description.strip(), D2L_GENERATOR])
        return "d2l_" + hashlib.sha256(key.encode()).hexdigest()[:12]
    if not exp.model.t2l_checkpoint:
        raise ConfigError(f"{exp.name}: the model config has no t2l_checkpoint or d2l_checkpoint")
    key = json.dumps([exp.model.t2l_checkpoint, description.strip(), exp.lora_scaling, GENERATOR])
    return "t2l_" + hashlib.sha256(key.encode()).hexdigest()[:12]


def adapter_path(exp: Experiment | Search, description: str, root: str | Path = "adapters") -> Path:
    """Path of a finished adapter, checked against what the experiment asks for."""
    path = Path(root) / adapter_name(exp, description)
    if not (path / "t2l_job.json").exists():
        raise AdapterError(f"adapter {path} does not exist; run `t2lgepa loras` first")
    use_rslora = json.loads((path / "adapter_config.json").read_text()).get("use_rslora", False)
    if use_rslora != (exp.lora_scaling == "rslora"):
        raise AdapterError(f"{path}: use_rslora={use_rslora} but config says {exp.lora_scaling}")
    return path


def generate_missing(
    cfg: Experiment | Search,
    settings: Settings,
    root: str | Path = "adapters",
    device: str = "cuda",
) -> int:
    """Generate the adapters that do not exist yet, on the first GPU. Returns how many."""
    root = Path(root).resolve()
    arms = cfg.arms if isinstance(cfg, Experiment) else [cfg]
    jobs = {}
    for description in (arm.description for arm in arms):
        if description:
            out = root / adapter_name(cfg, description)
            if not (out / "t2l_job.json").exists():
                jobs[out] = {
                    "description": description.strip(),
                    "out": str(out),
                    "scaling": cfg.lora_scaling,
                }
    if not jobs:
        return 0
    d2l = bool(cfg.model.d2l_checkpoint)
    vendor = D2L_VENDOR if d2l else VENDOR
    # Absolute, not resolved: a venv's python is a symlink that must be kept.
    python = settings.d2l_python if d2l else settings.t2l_python
    python = str(Path(python).absolute()) if "/" in python else python
    if not (vendor / "src").exists():
        raise AdapterError(f"{vendor}/src not found; see 'Cài đặt' in README.md")
    if "/" in python and not Path(python).exists():  # before downloading anything
        raise AdapterError(f"{python} not found; see 'Cài đặt' in README.md")
    env = {**os.environ, "HF_HUB_CACHE": str(settings.hub.resolve())}
    fraction = 0.0
    if device == "cuda":
        gpu = settings.need_gpus()[0]
        fraction = memory_fraction(gpu)
        env |= gpu_env(gpu)
    ensure = ensure_d2l_checkpoint if d2l else ensure_checkpoint
    checkpoint = ensure(cfg.model, settings)
    # T2L loads it for its layer shapes, D2L reads the document with it.
    base = ensure_base_model(cfg.model, settings)
    pins = {
        cfg.model.model: {"path": str(base)},
        PAPER_ARGS["emb_model"]: {"revision": EMB_REVISION, "code_revision": EMB_CODE_REVISION},
    }
    print(f"generating {len(jobs)} adapters", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file = Path(tmp) / "jobs.json"
        jobs_file.write_text(json.dumps(list(jobs.values())))
        name = "generate_d2l.py" if d2l else "generate.py"
        script = Path(__file__).with_name(name).resolve()
        try:
            done = subprocess.run(
                [python, str(script), "--checkpoint", str(checkpoint), "--jobs", str(jobs_file),
                 "--device", device, "--memory-fraction", str(fraction),
                 "--pins", json.dumps(pins)],
                cwd=vendor, env=env, check=False,
            )  # fmt: skip
        except OSError as exc:
            raise AdapterError(f"cannot run {python}: {exc}; see 'Cài đặt' in README.md") from exc
    if done.returncode:
        raise AdapterError(
            f"{'D2L' if d2l else 'T2L'} failed to generate the adapters; its error is printed above"
        )
    return len(jobs)
