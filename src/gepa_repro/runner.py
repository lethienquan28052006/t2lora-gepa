"""Baseline/GEPA/merge execution with strict optimization/test separation."""

from __future__ import annotations

import copy
import json
import math
import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dspy

from gepa_artifact.gepa.gepa import GEPA

from .config import AppConfig
from .datasets import (
    BenchmarkBundle,
    assert_paper_split,
    build_split_manifest,
    example_hash,
    load_benchmark,
)
from .models import build_lms
from .preflight import run_preflight
from .storage import (
    ResumeError,
    RunContext,
    append_jsonl,
    create_run,
    load_completed_work,
    read_jsonl,
    write_json_atomic,
)
from .upstream import (
    JSONLLogger,
    build_feedback_map,
    export_optimizer_state,
    save_program_without_secrets,
)

EVAL_CONCURRENCY_ENV = "GEPA_EVAL_CONCURRENCY"
DEFAULT_EVAL_CONCURRENCY = 8
OPTIMIZER_THREADS_ENV = "GEPA_NUM_THREADS"


def _positive_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _eval_concurrency(environ: Mapping[str, str]) -> int:
    return _positive_int(environ, EVAL_CONCURRENCY_ENV, DEFAULT_EVAL_CONCURRENCY)


def _optimizer_threads(environ: Mapping[str, str]) -> int:
    return _positive_int(environ, OPTIMIZER_THREADS_ENV, os.cpu_count() or 1)


class _UsageSink:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def __deepcopy__(self, memo):
        return self

    def __call__(self, history_entry: dict[str, Any]) -> None:
        delta = _usage_delta([history_entry])
        record = {
            "usage": {
                "prompt_tokens": delta["input_tokens"],
                "completion_tokens": delta["output_tokens"],
            },
            "cost": delta["cost"],
            "model_calls": 1,
            "call_uuid": history_entry.get("uuid"),
        }
        with self.lock:
            append_jsonl(self.path, record)


@dataclass
class RunSummary:
    results: list[dict[str, Any]]


def configure_program(bundle: BenchmarkBundle, roles) -> dspy.Module:
    program = copy.deepcopy(bundle.program)
    if hasattr(program, "set_lm"):
        program.set_lm(roles.task)
    if bundle.name == "pupa":
        from gepa_artifact.benchmarks.papillon import papillon_utils

        program.untrusted_model = roles.untrusted
        papillon_utils.llm_judge.set_lm(roles.judge)
    return program


def run_baseline(program, bundle: BenchmarkBundle, roles):
    del bundle, roles
    return program


def run_gepa(
    program,
    bundle: BenchmarkBundle,
    roles,
    config: AppConfig,
    run_dir: Path,
    *,
    merge: bool,
    optimizer_cls=GEPA,
    num_threads: int | None = None,
):
    optimizer = optimizer_cls(
        named_predictor_to_feedback_fn_map=build_feedback_map(program, bundle),
        knowledgebase_qe=None,
        metric=bundle.metric,
        logger=JSONLLogger(
            run_dir / "run_log.jsonl",
            redactions={
                role.kwargs.get("api_key")
                for role in (roles.task, roles.reflection, roles.judge, roles.untrusted)
                if hasattr(role, "kwargs")
            },
        ),
        run_dir=str(run_dir),
        run_linearized_gepa=False,
        teacher_lm=roles.reflection,
        use_wandb=False,
        seed=config.seed,
        use_merge=merge,
        max_merge_invocations=5,
        num_dspy_examples_per_gepa_step=3,
        max_metric_calls=config.metric_budget(bundle.name),
        set_for_merge_minibatch="val",
        track_scores_on="val",
        num_threads=num_threads,
    )
    with dspy.context(lm=roles.task):
        optimized_program = optimizer.compile(
            program,
            trainset=bundle.train,
            valset=bundle.val,
        )
    export_optimizer_state(optimizer, run_dir)
    return optimized_program, optimizer


def _prediction_dict(prediction) -> dict[str, Any]:
    if hasattr(prediction, "toDict"):
        return prediction.toDict()
    if isinstance(prediction, dict):
        return prediction
    return {"value": str(prediction)}


def _usage_delta(history: list[dict[str, Any]]) -> dict[str, Any]:
    def tokens(*names: str) -> int | None:
        total = 0
        for entry in history:
            usage = entry.get("usage") or {}
            value = next((usage.get(name) for name in names if usage.get(name) is not None), None)
            if value is None or value == 0:
                # LiteLLM normalizes an absent usage object to zero-valued fields.
                return None
            total += int(value)
        return total

    costs = [entry.get("cost") for entry in history]
    return {
        "input_tokens": tokens("prompt_tokens", "input_tokens"),
        "output_tokens": tokens("completion_tokens", "output_tokens"),
        "cost": (
            sum(costs)
            if costs and all(isinstance(cost, (int, float)) for cost in costs)
            else None
        ),
        "model_calls": len(history),
    }


def _variant_usage(run_dir: Path, history: list[dict[str, Any]]) -> dict[str, Any]:
    journal = run_dir / "usage.jsonl"
    if journal.exists():
        records = read_jsonl(journal)
        if records:
            return _usage_delta(records)
    return _usage_delta(history)


def _score_example(bundle: BenchmarkBundle, program, roles, example) -> dict[str, Any]:
    with dspy.context(lm=roles.task):
        try:
            prediction = program(**example.inputs().toDict())
            raw_score = bundle.metric(example, prediction, None)
            score = raw_score.score if hasattr(raw_score, "score") else raw_score
            error_type = None
        except Exception as exc:  # noqa: BLE001 - mirror dspy.Evaluate failure scoring.
            prediction = dspy.Prediction()
            score = 0.0
            error_type = type(exc).__name__
    return {
        "id": example["_repro_id"],
        "example_sha256": example_hash(example),
        "input": example.inputs().toDict(),
        "prediction": _prediction_dict(prediction),
        "score": float(score),
        "error_type": error_type,
    }


def evaluate_test(
    bundle: BenchmarkBundle,
    program,
    roles,
    run_dir: Path,
    allowed_ids: set[str] | None,
    concurrency: int = DEFAULT_EVAL_CONCURRENCY,
) -> dict[str, Any]:
    if concurrency < 1:
        raise ValueError("concurrency must be positive")

    for example in bundle.test:
        example_id = example.get("_repro_id", "")
        if not example_id.startswith("test:"):
            raise RuntimeError(f"Refusing to score an example outside the test split: {example_id}")
        if allowed_ids is not None and example_id not in allowed_ids:
            raise RuntimeError(f"Test example is absent from the frozen split manifest: {example_id}")

    expected_examples = {example["_repro_id"]: example for example in bundle.test}
    records = read_jsonl(run_dir / "predictions.jsonl")
    records_by_id = {}
    for record in records:
        example_id = record.get("id")
        if example_id not in expected_examples or example_id in records_by_id:
            raise ResumeError(f"Unexpected or duplicate prediction ID: {example_id!r}")
        if record.get("example_sha256") != example_hash(expected_examples[example_id]):
            raise ResumeError(f"Prediction example changed for {example_id}")
        score_value = record.get("score")
        if (
            isinstance(score_value, bool)
            or not isinstance(score_value, (int, float))
            or not math.isfinite(score_value)
        ):
            raise ResumeError(f"Invalid prediction score for {example_id}")
        records_by_id[example_id] = record

    history_start = len(roles.task.history)
    pending = [
        example for example in bundle.test if example["_repro_id"] not in records_by_id
    ]
    if pending:
        # Keep at most `concurrency` requests in flight and only submit the next
        # example after one completes, so an interrupt stops the batch promptly.
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            remaining = iter(pending)
            in_flight = {}

            def submit_next() -> bool:
                example = next(remaining, None)
                if example is None:
                    return False
                future = executor.submit(_score_example, bundle, program, roles, example)
                in_flight[future] = example
                return True

            for _ in range(min(concurrency, len(pending))):
                submit_next()

            while in_flight:
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    in_flight.pop(future)
                    try:
                        record = future.result()
                    except BaseException:
                        for outstanding in in_flight:
                            outstanding.cancel()
                        raise
                    append_jsonl(run_dir / "predictions.jsonl", record)
                    records_by_id[record["id"]] = record
                    submit_next()

    score = sum(records_by_id[example["_repro_id"]]["score"] for example in bundle.test) / len(bundle.test)
    result = {
        "score": score,
        "num_examples": len(bundle.test),
        "concurrency": concurrency,
        "usage": _usage_delta(roles.task.history[history_start:]),
    }
    write_json_atomic(run_dir / "evaluation.json", result)
    return result


def _failure_result(benchmark: str, variant: str, error: Exception) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "variant": variant,
        "status": "failed",
        "error_type": type(error).__name__,
    }


def _write_summary(context: RunContext, config: AppConfig, results: list[dict[str, Any]]) -> None:
    write_json_atomic(context.root / "summary.json", {
        "run_name": config.run_name,
        "mode": config.mode,
        "results": results,
    })


def run_experiment(
    config: AppConfig,
    *,
    environ: Mapping[str, str] | None = None,
    roles=None,
    loader: Callable[[str, AppConfig], BenchmarkBundle] = load_benchmark,
    preflight: Callable[[AppConfig, Mapping[str, str] | None], dict] = run_preflight,
    optimizer_cls=GEPA,
) -> RunSummary:
    """Run all requested variants, preserving failures and resumable artifacts."""
    environ = os.environ if environ is None else environ
    eval_concurrency = _eval_concurrency(environ)
    optimizer_threads = _optimizer_threads(environ)
    preflight_report = preflight(config, environ)
    if roles is None:
        roles = build_lms(config, environ)
    environment = preflight_report.get("environment", {})
    base_url = environment.get("base_url")
    reflection_base_url = environment.get("reflection", {}).get("base_url")
    context = create_run(
        config,
        base_url=base_url,
        reflection_base_url=reflection_base_url,
    )
    write_json_atomic(context.root / "preflight.json", preflight_report)
    completed = load_completed_work(context)
    results = []

    for benchmark_name in config.benchmarks:
        pending_variants = [variant for variant in config.variants if (benchmark_name, variant) not in completed]
        for variant in config.variants:
            if (benchmark_name, variant) in completed:
                results.append({**completed[(benchmark_name, variant)], "resumed": True})
        if not pending_variants:
            continue

        try:
            bundle = loader(benchmark_name, config)
            if config.mode == "paper":
                assert_paper_split(benchmark_name, bundle)
            manifest = build_split_manifest(bundle)
            benchmark_root = context.root / benchmark_name / context.model_slug / "seed_0"
            manifest_path = benchmark_root / "split_manifest.json"
            if manifest_path.exists():
                try:
                    existing_manifest = json.loads(manifest_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    raise ResumeError(f"Cannot read split manifest {manifest_path}") from exc
                if existing_manifest != manifest:
                    raise ResumeError(
                        f"Dataset split changed for {benchmark_name}; choose a new run_name"
                    )
            else:
                write_json_atomic(manifest_path, manifest)
            allowed_test_ids = {item["id"] for item in manifest["splits"]["test"]}

            for variant in pending_variants:
                run_dir = context.variant_dir(benchmark_name, variant)
                usage_sink = _UsageSink(run_dir / "usage.jsonl")
                if hasattr(roles.task, "usage_sink"):
                    roles.task.usage_sink = usage_sink
                if roles.reflection is not roles.task and hasattr(roles.reflection, "usage_sink"):
                    roles.reflection.usage_sink = usage_sink
                history_start = len(roles.task.history)
                write_json_atomic(run_dir / "status.json", {
                    "benchmark": benchmark_name,
                    "variant": variant,
                    "status": "running",
                })
                try:
                    program = configure_program(bundle, roles)
                    if variant == "baseline":
                        optimized_program = run_baseline(program, bundle, roles)
                        optimizer = None
                    else:
                        write_json_atomic(run_dir / "status.json", {
                            "benchmark": benchmark_name,
                            "variant": variant,
                            "status": "optimizing",
                        })
                        optimized_program, optimizer = run_gepa(
                            program,
                            bundle,
                            roles,
                            config,
                            run_dir,
                            merge=variant == "gepa_merge",
                            optimizer_cls=optimizer_cls,
                            num_threads=optimizer_threads,
                        )
                    write_json_atomic(run_dir / "status.json", {
                        "benchmark": benchmark_name,
                        "variant": variant,
                        "status": "testing",
                    })
                    evaluation = evaluate_test(
                        bundle,
                        optimized_program,
                        roles,
                        run_dir,
                        allowed_test_ids,
                        concurrency=eval_concurrency,
                    )
                    save_program_without_secrets(optimized_program, run_dir / "optimized_program")
                    usage = _variant_usage(run_dir, roles.task.history[history_start:])
                    write_json_atomic(run_dir / "usage.json", usage)
                    if optimizer is not None:
                        export_optimizer_state(optimizer, run_dir)
                    status = {
                        "benchmark": benchmark_name,
                        "variant": variant,
                        "status": "completed",
                        "mode": config.mode,
                        "score": evaluation["score"],
                        "usage": usage,
                        "paper_comparable": config.mode == "paper",
                        "trust_boundary": (
                            "custom_single_model_no_real_trust_boundary"
                            if benchmark_name == "pupa" else None
                        ),
                    }
                    write_json_atomic(run_dir / "status.json", status)
                    results.append(status)
                except Exception as exc:  # noqa: BLE001 - isolate failures per variant.
                    usage = _variant_usage(run_dir, roles.task.history[history_start:])
                    write_json_atomic(run_dir / "usage.json", usage)
                    status = _failure_result(benchmark_name, variant, exc)
                    write_json_atomic(run_dir / "status.json", status)
                    results.append(status)
        except Exception as exc:  # noqa: BLE001 - isolate failures per benchmark.
            for variant in pending_variants:
                run_dir = context.variant_dir(benchmark_name, variant)
                status = _failure_result(benchmark_name, variant, exc)
                write_json_atomic(run_dir / "status.json", status)
                results.append(status)

    results.sort(key=lambda result: (
        config.benchmarks.index(result["benchmark"]),
        config.variants.index(result["variant"]),
    ))
    _write_summary(context, config, results)
    return RunSummary(results=results)
