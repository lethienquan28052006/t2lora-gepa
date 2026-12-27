"""t2lgepa run | optimize | report | rescore | serve | down | loras | download | check"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, replace

from dotenv import load_dotenv

from t2lgepa.backends import BackendError, Request, make_backend
from t2lgepa.checkpoint import Paused, Stopper
from t2lgepa.config import (
    ConfigError,
    ModelConfig,
    Sampling,
    load_experiment,
    load_model,
    load_search,
)
from t2lgepa.servers import ServerError, down, plan, running, show
from t2lgepa.settings import Settings, load_settings
from t2lgepa.t2l.loras import AdapterError, generate_missing
from t2lgepa.weights import (
    WeightsError,
    ensure_base_model,
    ensure_checkpoint,
    ensure_d2l_checkpoint,
)

MISTRAL = "configs/models/mistral_7b.yaml"
PAUSED = 75  # exit code, so that `run ... && report` does not go on after a pause


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="t2lgepa", description="Machine settings come from .env")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gpus = argparse.ArgumentParser(add_help=False)
    gpus.add_argument("--gpus", help='use only these GPUs this time, e.g. "6"')
    timed = argparse.ArgumentParser(add_help=False)
    timed.add_argument(
        "--max-hours", type=float, help="then save progress, stop the servers and exit"
    )
    fresh = argparse.ArgumentParser(add_help=False)
    fresh.add_argument("--fresh", action="store_true", help="start over instead of resuming")

    p = sub.add_parser("run", parents=[gpus, timed, fresh], help="run or resume experiments")
    p.add_argument("experiments", nargs="+")
    p.add_argument("--limit", type=int, help="smoke test on N items; kept out of the README table")
    p = sub.add_parser("optimize", parents=[gpus, timed, fresh], help="run or resume GEPA searches")
    p.add_argument("searches", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--smoke", action="store_true", help="tiny search, not saved in prompts/")
    sub.add_parser("report", help="rebuild the results table of README.md")
    p = sub.add_parser("rescore", help="score saved answers again; needs no GPU")
    p.add_argument("--samples", help="also write answers to this file, to check the scorer")
    p = sub.add_parser("serve", parents=[gpus, timed], help="only start the servers")
    p.add_argument("model_config", nargs="?", default=MISTRAL)
    p.add_argument("--dry-run", action="store_true", help="print the commands, start nothing")
    sub.add_parser("down", help="stop servers left behind by this repo")
    p = sub.add_parser("loras", parents=[gpus], help="only generate an experiment's T2L adapters")
    p.add_argument("experiment")
    p = sub.add_parser("download", help="only fetch the weights; needs no GPU")
    p.add_argument("model_config", nargs="?", default=MISTRAL)
    p = sub.add_parser("check", help="send one question to Ollama")
    p.add_argument("model_config")
    return parser


def _servers(cfg: ModelConfig, settings: Settings, stop: Stopper):
    return running(cfg, settings, stop) if cfg.backend == "vllm" else nullcontext([])


def _runtime(settings: Settings, urls: list[str]) -> dict:
    return {
        "servers": len(urls),
        "gpus": [asdict(g) for g in settings.gpus],
        "local_weights": str(settings.model_path) if settings.model_path else None,
    }


def run_command(args: argparse.Namespace, settings: Settings, stop: Stopper) -> None:
    from t2lgepa.run import finished_run, run, with_prompts

    experiments = [load_experiment(path) for path in args.experiments]
    if len({exp.model for exp in experiments}) != 1:
        raise ConfigError("experiments run together must use the same model")
    for exp in experiments:
        with_prompts(exp)  # fail before starting anything if GEPA has not finished
    todo = experiments
    if len(experiments) > 1 and not args.fresh:
        # Repeating the command after a pause must not measure the finished ones again.
        todo = [exp for exp in experiments if not finished_run(exp, args.limit)]
        for exp in experiments:
            if exp not in todo:
                print(f"{exp.name}: already finished; run it alone to repeat it", flush=True)
    if not todo:
        return
    for exp in todo:
        generate_missing(exp, settings)
    with _servers(todo[0].model, settings, stop) as urls:
        backend = make_backend(todo[0].model, urls)
        for exp in todo:
            path = run(
                exp,
                args.limit,
                backend=backend,
                stop=stop,
                fresh=args.fresh,
                runtime=_runtime(settings, urls),
            )
            print("summary:", path, flush=True)


def optimize_command(args: argparse.Namespace, settings: Settings, stop: Stopper) -> None:
    from t2lgepa.optimize import discard, finished, optimize

    searches = [load_search(path) for path in args.searches]
    if len({cfg.model for cfg in searches}) != 1:
        raise ConfigError("searches run together must use the same model")
    todo = [(cfg, seed) for seed in args.seeds for cfg in searches]
    model = searches[0].model
    # Before anything is started or moved aside: a missing API key must not cost a server start.
    writers = {}
    for cfg in searches:
        writer = cfg.reflection_model
        if writer.backend != "vllm":
            writers[cfg.name] = make_backend(writer)
        elif (writer.model, writer.revision) != (model.model, model.revision):
            raise ConfigError("a self-hosted reflection_model must be the optimised model itself")
        else:  # both use the same servers, so these need the longer context of the two
            longest = max(model.max_model_len, writer.max_model_len)
            model = replace(model, max_model_len=longest)
    if args.fresh:
        for cfg, seed in todo:
            discard(cfg, seed, args.smoke)
    todo = [(cfg, seed) for cfg, seed in todo if not finished(cfg, seed, args.smoke)]
    if not todo:
        print("all searches are already finished; --fresh starts them over")
        return
    for cfg, _ in todo:
        generate_missing(cfg, settings)
    with _servers(model, settings, stop) as urls:
        backend = make_backend(searches[0].model, urls)
        for cfg, seed in todo:
            path = optimize(
                cfg,
                seed,
                args.smoke,
                backend=backend,
                reflection_backend=writers.get(cfg.name)
                or make_backend(cfg.reflection_model, urls),
                stop=stop,
                runtime=_runtime(settings, urls),
            )
            print("result:", path, flush=True)


def serve_command(args: argparse.Namespace, settings: Settings, stop: Stopper) -> None:
    cfg = load_model(args.model_config)
    if args.dry_run:
        print(show(plan(cfg, settings, settings.model_path or cfg.model)))
        return
    with running(cfg, settings, stop):
        print("Ctrl-C to stop", flush=True)
        while not stop():
            time.sleep(1)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(".env")  # variables already set in the shell win
    try:
        settings = load_settings(only_gpus=getattr(args, "gpus", None))
        stop = Stopper(getattr(args, "max_hours", None))
        if args.cmd in ("run", "optimize", "serve"):
            stop.listen()
        if args.cmd == "run":
            run_command(args, settings, stop)
        elif args.cmd == "optimize":
            optimize_command(args, settings, stop)
        elif args.cmd == "serve":
            serve_command(args, settings, stop)
        elif args.cmd == "rescore":
            from t2lgepa.run import rescore

            rescore(samples=args.samples)
        elif args.cmd == "down":
            print(f"{down()} servers stopped")
        elif args.cmd == "loras":
            print(generate_missing(load_experiment(args.experiment), settings), "generated")
        elif args.cmd == "download":
            cfg = load_model(args.model_config)
            print(ensure_base_model(cfg, settings))
            ensure = ensure_d2l_checkpoint if cfg.d2l_checkpoint else ensure_checkpoint
            print(ensure(cfg, settings))
        elif args.cmd == "check":
            cfg = load_model(args.model_config)
            if cfg.backend != "ollama":
                raise ConfigError("check is for Ollama; for vLLM use `run ... --limit 20`")
            request = Request("What is 17 + 25? Answer with the number only.")
            print(make_backend(cfg).generate([request], Sampling(max_tokens=2048))[0])
        else:
            from t2lgepa.report import update_readme

            update_readme()
    except Paused as exc:
        print(f"paused: {exc}. Run the same command again to continue.", file=sys.stderr)
        return PAUSED
    except (ConfigError, BackendError, AdapterError, WeightsError, ServerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
