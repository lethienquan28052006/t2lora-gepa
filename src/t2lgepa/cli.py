"""t2lgepa serve | check | loras | optimize | run | report"""

from __future__ import annotations

import argparse
import os
import shlex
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


def serve_command(cfg: ModelConfig, vllm_bin: str) -> list[str]:
    if cfg.backend != "vllm":
        raise ConfigError("serve is for vllm model configs; start Ollama with `ollama serve`")
    url = urlsplit(cfg.base_url)
    return [
        vllm_bin, "serve", cfg.model,
        # Runtime adapter loading is unsafe on an open port, so listen where base_url points.
        "--host", url.hostname or "127.0.0.1", "--port", str(url.port or 8000),
        "--max-model-len", str(cfg.max_model_len), "--seed", "42",
        "--generation-config", "vllm",
        "--enable-lora", "--max-lora-rank", str(cfg.max_lora_rank),
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t2lgepa")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="self-host a model with vLLM (GPU machine)")
    p.add_argument("model_config")
    p.add_argument("--vllm-bin", default=".venv-vllm/bin/vllm")
    p.add_argument("--dry-run", action="store_true", help="print the command only")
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
            command = serve_command(load_model(args.model_config), args.vllm_bin)
            print("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True " + shlex.join(command), flush=True)
            if not args.dry_run:
                env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
                os.execvpe(command[0], command, env)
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
    except (ConfigError, BackendError, AdapterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
