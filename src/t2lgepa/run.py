"""Run every arm of an experiment on the same items and record the result."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from t2lgepa.backends import Backend, Request, make_backend
from t2lgepa.config import Experiment
from t2lgepa.stats import paired_bootstrap
from t2lgepa.t2l.loras import adapter_name, adapter_path
from t2lgepa.tasks import get_task


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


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
    base = [float(r["correct"]) for r in scores[exp.baseline]]
    out = {}
    for group, names in groups.items():
        # per item, the mean over the arms of the group
        item_means = [
            sum(r["correct"] for r in same_item) / len(names)
            for same_item in zip(*(scores[n] for n in names))
        ]
        entry = {
            "arms": names,
            "accuracy": sum(arms[n]["accuracy"] for n in names) / len(names),
            "accuracy_official": sum(arms[n]["accuracy_official"] for n in names) / len(names),
            "published": exp.published.get(group),
        }
        if names != [exp.baseline]:
            delta, low, high = paired_bootstrap(item_means, base)
            entry["delta_vs_baseline"] = [100 * delta, 100 * low, 100 * high]
        out[group] = entry
    return {"arms": arms, "groups": out}


def run(
    exp: Experiment,
    limit: int | None = None,
    root: str | Path = ".",
    backend: Backend | None = None,
) -> Path:
    """Returns the path of the summary. Any failed call aborts the run and writes no summary."""
    root = Path(root)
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
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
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
