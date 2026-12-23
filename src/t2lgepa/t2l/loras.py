"""Naming, generating and checking T2L adapters."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from t2lgepa.config import ConfigError, Experiment, Search
from t2lgepa.weights import EMB_REVISION, PAPER_ARGS, ensure_base_model, ensure_checkpoint

VENDOR = Path("vendor/text-to-lora")


class AdapterError(RuntimeError):
    pass


def adapter_name(exp: Experiment | Search, description: str) -> str:
    """Same checkpoint, description and scaling: same adapter, whichever experiment asks."""
    if not exp.model.t2l_checkpoint:
        raise ConfigError(f"{exp.name}: the model config has no t2l_checkpoint")
    key = json.dumps([exp.model.t2l_checkpoint, description.strip(), exp.lora_scaling])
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
    exp: Experiment, t2l_python: str, root: str | Path = "adapters", device: str = "cuda"
) -> int:
    """Generate the experiment's adapters that do not exist yet. Returns how many."""
    root = Path(root).resolve()
    jobs = {}
    for arm in exp.arms:
        if arm.description:
            out = root / adapter_name(exp, arm.description)
            if not (out / "t2l_job.json").exists():
                jobs[out] = {
                    "description": arm.description.strip(),
                    "out": str(out),
                    "scaling": exp.lora_scaling,
                }
    if not jobs:
        return 0
    if not (VENDOR / "src").exists():
        raise AdapterError(f"{VENDOR}/src not found; see 'Cài đặt' in README.md")
    checkpoint = ensure_checkpoint(exp.model)
    ensure_base_model(exp.model)  # T2L loads it for its layer shapes
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file = Path(tmp) / "jobs.json"
        jobs_file.write_text(json.dumps(list(jobs.values())))
        revisions = {PAPER_ARGS["emb_model"]: EMB_REVISION, exp.model.model: exp.model.revision}
        # absolute() and not resolve(): a venv's python is a symlink that must be kept
        python = str(Path(t2l_python).absolute()) if "/" in t2l_python else t2l_python
        script = Path(__file__).with_name("generate.py").resolve()
        done = subprocess.run(
            [python, str(script), "--checkpoint", str(checkpoint), "--jobs", str(jobs_file),
             "--device", device, "--revisions", json.dumps(revisions)],
            cwd=VENDOR, check=False,
        )  # fmt: skip
    if done.returncode:
        raise AdapterError("T2L failed to generate the adapters; its error is printed above")
    return len(jobs)
