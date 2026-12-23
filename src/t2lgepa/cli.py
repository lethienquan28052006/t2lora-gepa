"""t2lgepa serve | download | check | loras | optimize | run | report"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from urllib.parse import urlsplit

from t2lgepa.backends import BackendError, Request, make_backend
from t2lgepa.config import (
    ConfigError,
    ModelConfig,
    Sampling,
    load_experiment,
    load_model,
    load_search,
)
from t2lgepa.t2l.loras import AdapterError, generate_missing
from t2lgepa.weights import WeightsError, ensure_base_model, ensure_checkpoint


def gpu_id(index: int) -> str:
    """The physical GPU behind `index`, respecting a CUDA_VISIBLE_DEVICES set by a scheduler."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(index)
    ids = [i.strip() for i in visible.split(",") if i.strip()]
    if index >= len(ids):
        raise ConfigError(f"gpu {index} is not in CUDA_VISIBLE_DEVICES={visible!r}")
    return ids[index]


def gpu_memory(gpu: str) -> tuple[float, float]:
    """(total, free) in GB, from nvidia-smi."""
    query = ["nvidia-smi", "-i", gpu, "--query-gpu=memory.total,memory.free",
             "--format=csv,noheader,nounits"]  # fmt: skip
    try:
        out = subprocess.run(query, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or exc
        raise ConfigError(f"cannot read GPU {gpu} with nvidia-smi: {str(detail).strip()}") from exc
    total, free = (float(value) / 1024 for value in out.strip().split(","))
    return total, free


def memory_fraction(cfg: ModelConfig, total: float, free: float) -> float:
    """vLLM takes a fraction of the card; the config gives GB, so any card gets the same cap."""
    if cfg.gpu_memory_gb > 0.95 * total:
        raise ConfigError(f"gpu_memory_gb={cfg.gpu_memory_gb:g} does not fit a {total:.0f} GB GPU")
    if cfg.gpu_memory_gb > free:
        raise ConfigError(
            f"only {free:.0f} GB free on the GPU, gpu_memory_gb={cfg.gpu_memory_gb:g}; "
            "free it, lower the cap or choose another card with --gpu"
        )
    return round(cfg.gpu_memory_gb / total, 3)


def serve_command(cfg: ModelConfig, vllm_bin: str, fraction: float) -> list[str]:
    if cfg.backend != "vllm":
        raise ConfigError("serve is for vllm model configs; start Ollama with `ollama serve`")
    url = urlsplit(cfg.base_url)
    pin = ["--revision", cfg.revision, "--tokenizer-revision", cfg.revision] if cfg.revision else []
    return [
        vllm_bin, "serve", cfg.model, *pin,
        # Runtime adapter loading is unsafe on an open port, so listen where base_url points.
        "--host", url.hostname or "127.0.0.1", "--port", str(url.port or 8000),
        "--max-model-len", str(cfg.max_model_len), "--seed", "42",
        "--generation-config", "vllm", "--gpu-memory-utilization", str(fraction),
        "--enable-lora", "--max-lora-rank", str(cfg.max_lora_rank),
    ]  # fmt: skip


def serve(cfg: ModelConfig, vllm_bin: str, gpu: int | None, dry_run: bool) -> None:
    device = gpu_id(cfg.gpu if gpu is None else gpu)
    command = serve_command(cfg, vllm_bin, memory_fraction(cfg, *gpu_memory(device)))
    extra = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # the numbering nvidia-smi uses
        "CUDA_VISIBLE_DEVICES": device,
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
    }
    print(" ".join(f"{k}={v}" for k, v in extra.items()), shlex.join(command), flush=True)
    if dry_run:
        return
    if not os.path.exists(vllm_bin):
        raise ConfigError(f"{vllm_bin} not found; see 'Cài đặt' in README.md")
    ensure_base_model(cfg)
    os.execvpe(command[0], command, {**os.environ, **extra})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t2lgepa")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="self-host a model with vLLM (GPU machine)")
    p.add_argument("model_config")
    p.add_argument("--vllm-bin", default=".venv-vllm/bin/vllm")
    p.add_argument("--gpu", type=int, help="overrides `gpu` in the config")
    p.add_argument("--dry-run", action="store_true", help="print the command, download nothing")
    p = sub.add_parser("download", help="fetch base model and T2L checkpoint without a GPU")
    p.add_argument("model_config")
    p = sub.add_parser("check", help="send one question to a backend")
    p.add_argument("model_config")
    p = sub.add_parser("loras", help="generate an experiment's T2L adapters (GPU machine)")
    p.add_argument("experiment")
    p.add_argument("--t2l-python", default="vendor/text-to-lora/.venv/bin/python")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("optimize", help="search for the best instruction with GEPA")
    p.add_argument("search")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true", help="tiny search, not saved in prompts/")
    p = sub.add_parser("run", help="run an experiment")
    p.add_argument("experiment")
    p.add_argument("--limit", type=int, help="smoke test on N items; kept out of the README table")
    sub.add_parser("report", help="rebuild the results table of README.md")
    args = parser.parse_args(argv)

    try:
        if args.cmd == "serve":
            serve(load_model(args.model_config), args.vllm_bin, args.gpu, args.dry_run)
        elif args.cmd == "download":
            cfg = load_model(args.model_config)
            ensure_base_model(cfg)
            if cfg.t2l_checkpoint:
                ensure_checkpoint(cfg)
        elif args.cmd == "check":
            backend = make_backend(load_model(args.model_config))
            request = Request("What is 17 + 25? Answer with the number only.")
            print(backend.generate([request], Sampling(max_tokens=2048))[0])
        elif args.cmd == "loras":
            count = generate_missing(
                load_experiment(args.experiment), args.t2l_python, device=args.device
            )
            print(f"{count} adapters generated")
        elif args.cmd == "optimize":
            from t2lgepa.optimize import optimize

            print("result:", optimize(load_search(args.search), args.seed, smoke=args.smoke))
        elif args.cmd == "run":
            from t2lgepa.run import run

            print("summary:", run(load_experiment(args.experiment), limit=args.limit))
        else:
            from t2lgepa.report import update_readme

            update_readme()
    except (ConfigError, BackendError, AdapterError, WeightsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
