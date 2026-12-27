"""Machine settings from .env: where weights live, which GPUs, how much memory on each.

Nothing here may change an answer, so none of it belongs in configs/.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from t2lgepa.config import ConfigError


@dataclass(frozen=True)
class Gpu:
    id: str  # the number nvidia-smi shows
    memory_gb: float  # most VRAM one of our processes may take on it


@dataclass(frozen=True)
class Settings:
    weights_dir: Path = Path("weights")
    model_path: Path | None = None  # base model already on disk; nothing is downloaded then
    gpus: tuple[Gpu, ...] = ()
    port: int = 8000  # first server; the next GPU gets the next port
    vllm_bin: str = ".venv-vllm/bin/vllm"
    t2l_python: str = "vendor/text-to-lora/.venv/bin/python"
    d2l_python: str = ".venv-d2l/bin/python"

    @property
    def hub(self) -> Path:
        return self.weights_dir / "hub"

    def need_gpus(self) -> tuple[Gpu, ...]:
        if not self.gpus:
            raise ConfigError("no GPU chosen: copy .env.example to .env and set GPUS")
        return self.gpus


def load_settings(env: Mapping[str, str] = os.environ, only_gpus: str | None = None) -> Settings:
    """`only_gpus` (--gpus) picks other GPUs for one command, e.g. "6"."""

    def get(name: str) -> str | None:
        return env.get(name, "").strip() or None

    ids = _split(get("GPUS"))
    limits = _split(get("GPU_MEMORY_GB"))
    try:
        values = [float(v) for v in limits]
        port = int(get("SERVER_PORT") or 8000)
    except ValueError as exc:
        raise ConfigError(f"GPU_MEMORY_GB and SERVER_PORT must be numbers: {exc}") from exc
    if any(v <= 0 for v in values):
        raise ConfigError("GPU_MEMORY_GB must be positive")
    if len(values) not in (0, 1, len(ids)):
        raise ConfigError(f"GPU_MEMORY_GB has {len(values)} values for {len(ids)} GPUS")
    by_id = dict(zip(ids, values * len(ids) if len(values) == 1 else values))

    chosen = _split(only_gpus) or ids
    if len(set(chosen)) != len(chosen):
        raise ConfigError(f"the same GPU is listed twice: {chosen}")
    allowed = get("CUDA_VISIBLE_DEVICES")
    if allowed and not set(chosen) <= set(_split(allowed)):
        raise ConfigError(f"GPUS={','.join(chosen)} but CUDA_VISIBLE_DEVICES={allowed}")
    gpus = []
    for gpu in chosen:
        limit = by_id.get(gpu, values[0] if len(values) == 1 else None)
        if limit is None:
            raise ConfigError(f"no memory limit for GPU {gpu}: set GPU_MEMORY_GB in .env")
        gpus.append(Gpu(gpu, limit))
    return Settings(
        weights_dir=Path(get("WEIGHTS_DIR") or "weights").expanduser(),
        model_path=Path(get("MODEL_PATH")).expanduser() if get("MODEL_PATH") else None,
        gpus=tuple(gpus),
        port=port,
        vllm_bin=get("VLLM_BIN") or Settings.vllm_bin,
        t2l_python=get("T2L_PYTHON") or Settings.t2l_python,
        d2l_python=get("D2L_PYTHON") or Settings.d2l_python,
    )


def _split(text: str | None) -> list[str]:
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def gpu_memory(gpu: str) -> tuple[float, float]:
    """(total, free) in GB, from nvidia-smi."""
    query = ["nvidia-smi", "-i", gpu, "--query-gpu=memory.total,memory.free",
             "--format=csv,noheader,nounits"]  # fmt: skip
    try:
        out = subprocess.run(query, capture_output=True, text=True, check=True).stdout
        total, free = (float(value) / 1024 for value in out.strip().split(","))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or exc
        raise ConfigError(f"cannot read GPU {gpu} with nvidia-smi: {str(detail).strip()}") from exc
    return total, free


def memory_fraction(gpu: Gpu) -> float:
    """vLLM and torch take a fraction of the card; the limit is in GB."""
    total, free = gpu_memory(gpu.id)
    if gpu.memory_gb > 0.95 * total:
        raise ConfigError(f"GPU {gpu.id}: {gpu.memory_gb:g} GB does not fit a {total:.0f} GB card")
    if gpu.memory_gb > free:
        raise ConfigError(
            f"GPU {gpu.id}: only {free:.0f} GB free but GPU_MEMORY_GB={gpu.memory_gb:g}. "
            "Someone else may be using it; lower the limit or pick another GPU"
        )
    return round(gpu.memory_gb / total, 4)


def gpu_env(gpu: Gpu) -> dict[str, str]:
    # PCI order is the numbering nvidia-smi uses; CUDA's own default may differ.
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu.id}
