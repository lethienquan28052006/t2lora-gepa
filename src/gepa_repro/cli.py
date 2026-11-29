"""Console interface for validation, experiments, and offline reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError
from .env_config import load_env
from .preflight import PreflightError, run_preflight
from .reporting import write_reports
from .runner import run_experiment
from .storage import ResumeError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gepa-repro")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate YAML and make one LLM completion")
    validate.add_argument("--env-file", default=".env")
    run = commands.add_parser("run", help="run or resume all configured variants")
    run.add_argument("--env-file", default=".env")
    summarize = commands.add_parser("summarize", help="write reports without API access")
    summarize.add_argument("--run-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "summarize":
            paths = write_reports(args.run_dir)
            print(json.dumps({"status": "ok", "reports": {key: str(path) for key, path in paths.items()}}))
            return 0

        config, environment = load_env(args.env_file)
        if args.command == "validate":
            print(json.dumps(run_preflight(config, environment), indent=2))
            return 0

        summary = run_experiment(config, environ=environment)
        run_dir = Path(config.output_dir) / config.run_name
        if (run_dir / "summary.json").exists():
            write_reports(run_dir)
        print(json.dumps({"results": summary.results}, indent=2))
        return 1 if any(result["status"] != "completed" for result in summary.results) else 0
    except (ConfigError, PreflightError, ResumeError, OSError, ValueError) as exc:
        print(f"gepa-repro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
