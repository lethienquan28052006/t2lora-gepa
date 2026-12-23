"""Run every arm of an experiment on the same items and record the result."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from t2lgepa.backends import Backend, Request, make_backend
from t2lgepa.config import ConfigError, Experiment
from t2lgepa.stats import paired_bootstrap
from t2lgepa.t2l.loras import adapter_name, adapter_path
from t2lgepa.tasks import get_task


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def uncommitted_code() -> bool:
    """Ignores files that runs write themselves (prompts/, results/, README.md)."""
    return bool(git("status", "--porcelain", "--", "src", "configs", "pyproject.toml", "uv.lock"))


def with_prompts(exp: Experiment, root: str | Path = ".") -> Experiment:
    """Fill in the instructions found by GEPA, refusing prompts found under other conditions."""
    arms = []
    for arm in exp.arms:
        if arm.prompt_file:
            path = Path(root) / arm.prompt_file
            if not path.exists():
                raise ConfigError(f"{path} does not exist; run `t2lgepa optimize` first")
            found = json.loads(path.read_text(encoding="utf-8"))
            now = asdict(exp)
            for key in ("task", "prefill", "sampling", "lora_scaling"):
                if found["config"][key] != now[key]:
                    raise ConfigError(f"{path} was optimised with another {key}")
            if found["config"]["model"]["model"] != exp.model.model:
                raise ConfigError(f"{path} was optimised for {found['config']['model']['model']}")
            arm = replace(arm, instruction=found["best_instruction"], prompt_file=None)
        arms.append(arm)
    return replace(exp, arms=tuple(arms))


def summarise(exp: Experiment, scores: dict[str, list[dict]]) -> dict:
    """Accuracy per arm, and per group against the baseline arm on the same items."""
    arms = {
        name: {
            "accuracy": 100 * sum(r["correct"] for r in rows) / len(rows),
            "accuracy_official": 100 * sum(r["correct_official"] for r in rows) / len(rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
        }
        for name, rows in scores.items()
    }
    groups: dict[str, list[str]] = {}
    for arm in exp.arms:
        groups.setdefault(arm.group, []).append(arm.name)
    # per group and item, the mean over the arms of the group
    item_means = {
        group: [
            sum(r["correct"] for r in same_item) / len(names)
            for same_item in zip(*(scores[n] for n in names))
        ]
        for group, names in groups.items()
    }
    base = [float(r["correct"]) for r in scores[exp.baseline]]
    out = {}
    for group, names in groups.items():
        entry = {
            "arms": names,
            "accuracy": sum(arms[n]["accuracy"] for n in names) / len(names),
            "accuracy_official": sum(arms[n]["accuracy_official"] for n in names) / len(names),
            "published": exp.published.get(group),
        }
        if names != [exp.baseline]:
            entry["delta_vs_baseline"] = _delta(item_means[group], base)
        out[group] = entry
    comparisons = [
        {"a": a, "b": b, "delta": _delta(item_means[a], item_means[b])} for a, b in exp.comparisons
    ]
    return {"arms": arms, "groups": out, "comparisons": comparisons}


def _delta(a: list[float], b: list[float]) -> list[float]:
    return [100 * value for value in paired_bootstrap(a, b)]


def run(
    exp: Experiment,
    limit: int | None = None,
    root: str | Path = ".",
    backend: Backend | None = None,
) -> Path:
    """Returns the path of the summary. Any failed call aborts the run and writes no summary."""
    root = Path(root)
    exp = with_prompts(exp, root)
    task = get_task(exp.task)
    # Check adapters before spending time on the arms that do not need them.
    paths = {
        arm.name: adapter_path(exp, arm.description, root / "adapters")
        for arm in exp.arms
        if arm.description
    }
    examples = task.load(exp.split, root / "data")[:limit]
    backend = backend or make_backend(exp.model)
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ")
    raw_dir = root / "runs" / exp.name / run_id
    raw_dir.mkdir(parents=True)

    scores: dict[str, list[dict]] = {}
    for arm in exp.arms:
        adapter = None
        if arm.name in paths:
            adapter = adapter_name(exp, arm.description)
            backend.load_adapter(adapter, paths[arm.name])
        requests = [
            Request(user=task.prompt(ex), system=arm.instruction, prefill=exp.prefill)
            for ex in examples
        ]
        outputs = backend.generate(requests, exp.sampling, adapter)
        if adapter:
            backend.unload_adapter(adapter)
        rows = [
            {
                "id": ex.id,
                "output": out.text,
                "finish_reason": out.finish_reason,
                "completion_tokens": out.completion_tokens,
                "correct": task.score(ex, out.text),
                "correct_official": task.score_official(ex, out.text),
            }
            for ex, out in zip(examples, outputs)
        ]
        with (raw_dir / f"{arm.name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        scores[arm.name] = rows
        accuracy = 100 * sum(r["correct"] for r in rows) / len(rows)
        print(f"{arm.name}: {accuracy:.2f}% on {len(rows)} items", flush=True)

    summary = {
        "experiment": exp.name,
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": uncommitted_code(),
        "backend_version": backend.version(),
        "n": len(examples),
        "partial": limit is not None,
        "config": asdict(exp),
        **summarise(exp, scores),
    }
    path = root / "results" / exp.name / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
