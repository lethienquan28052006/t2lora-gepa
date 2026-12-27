"""Run every arm of an experiment on the same items and record the result."""

from __future__ import annotations

import json
import random
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from t2lgepa.backends import Backend, Request, make_backend
from t2lgepa.checkpoint import AnswerLog, Stopper, attached, fingerprint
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
            **(
                {"unreadable": sum(r["unreadable"] for r in rows)}
                if "unreadable" in rows[0]
                else {}
            ),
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


def finished_run(exp: Experiment, limit: int | None = None, root: str | Path = ".") -> bool:
    """Whether the latest run of this very experiment is complete."""
    root = Path(root)
    files = sorted((root / "runs" / exp.name).glob("*/state.json"))
    runs = [(file.parent.name, json.loads(file.read_text())) for file in files]
    runs = [(i, s) for i, s in runs if s["limit"] == limit and s["status"] != "abandoned"]
    if not runs or runs[-1][1]["status"] != "done":
        return False
    run_id, state = runs[-1]
    summary = root / "results" / exp.name / f"{run_id}.json"
    if not summary.exists():
        return False
    # The number of items too: the splits may have grown since.
    n = len(get_task(exp.task).load(exp.split, root / "data")[:limit])
    same = state["fingerprint"] == fingerprint(with_prompts(exp, root), limit=limit)
    return same and json.loads(summary.read_text(encoding="utf-8"))["n"] == n


def _scores(task: Any, example: Any, output: str) -> dict[str, bool]:
    scores = {
        "correct": task.score(example, output),
        "correct_official": task.score_official(example, output),
    }
    if hasattr(task, "read"):
        scores["unreadable"] = task.read(output) is None
    return scores


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def rescore(root: str | Path = ".", samples: str | Path | None = None) -> None:
    """Score the saved answers of every result again, after a change to a scorer.

    `samples` is a file for answers that are easy to misread, to check the scorer by eye.
    """
    root = Path(root)
    shown = []
    for path in sorted((root / "results").glob("*/*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        raw_dir = root / "runs" / summary["experiment"] / summary["run_id"]
        files = {arm: raw_dir / f"{arm}.jsonl" for arm in summary["arms"]}
        if not all(file.exists() for file in files.values()):
            print(f"{path}: skipped, its answers are not on this machine")
            continue
        cfg = summary["config"]
        task = get_task(cfg["task"])
        examples = {ex.id: ex for ex in task.load(cfg["split"], root / "data")}
        scores = {}
        for arm, file in files.items():
            rows = [json.loads(line) for line in file.open(encoding="utf-8")]
            scores[arm] = [{**r, **_scores(task, examples[r["id"]], r["output"])} for r in rows]
        exp = SimpleNamespace(
            arms=[SimpleNamespace(**arm) for arm in cfg["arms"]],
            baseline=cfg["baseline"],
            published=cfg["published"],
            comparisons=cfg["comparisons"],
        )
        new = summarise(exp, scores)
        if hasattr(task, "read"):
            wordy = [r for r in scores[exp.baseline] if len(r["output"].strip()) > 12]
            for r in random.Random(0).sample(wordy, min(40, len(wordy))):
                read = task.read(r["output"])
                shown.append(f"{cfg['task']} | read {read} | {r['output'].strip()[:600]!r}")
        for arm, rows in scores.items():
            _write_rows(files[arm], rows)
        for arm, entry in new["arms"].items():
            old = summary["arms"][arm]["accuracy"]
            unread = f", {entry['unreadable']} unreadable" if "unreadable" in entry else ""
            print(f"{summary['experiment']} {arm}: {old:.2f} -> {entry['accuracy']:.2f}{unread}")
        write_json(path, {**summary, **new, "rescored_commit": git("rev-parse", "HEAD")})
    if samples:
        Path(samples).write_text("\n".join(shown) + "\n", encoding="utf-8")


def open_run(
    exp: Experiment, limit: int | None, version: str, root: Path, fresh: bool
) -> tuple[Path, dict]:
    """The unfinished run to continue, or a new one."""
    home = root / "runs" / exp.name
    identity = fingerprint(exp, limit=limit)
    unfinished = []
    for file in sorted(home.glob("*/state.json")):
        state = json.loads(file.read_text())
        if state["status"] == "running" and state["limit"] == limit:
            unfinished.append((file, state))
    if fresh:
        for file, state in unfinished:  # kept on disk, but never resumed again
            _save_state(file.parent, {**state, "status": "abandoned"})
        unfinished = []
    if unfinished:
        file, state = unfinished[-1]
        for key, now in (("fingerprint", identity), ("backend_version", version)):
            if state[key] != now:
                raise ConfigError(
                    f"unfinished run {file.parent} has another {key.replace('_', ' ')} "
                    f"({state[key]}, now {now}); its answers cannot be mixed with new ones. "
                    "Restore the config, or start over with --fresh"
                )
        return file.parent, state
    now = datetime.now(timezone.utc)
    run_dir = home / now.strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    return run_dir, {
        "status": "running",
        "date": now.isoformat(timespec="seconds"),
        "limit": limit,
        "fingerprint": identity,
        "backend_version": version,
        "sessions": [],
    }


def _save_state(run_dir: Path, state: dict) -> None:
    write_json(run_dir / "state.json", state)


def write_json(path: Path, data: dict) -> None:
    """Whole file or nothing, also when killed halfway."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def add_session(state: dict, runtime: dict | None) -> None:
    """One entry per start, so a result shows which code and GPUs produced it."""
    commit = git("rev-parse", "HEAD")
    if state["sessions"] and state["sessions"][-1]["commit"] != commit:
        print("warning: the code changed since this run was started", flush=True)
    state["sessions"].append(
        {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": commit,
            "uncommitted_changes": uncommitted_code(),
            **(runtime or {}),
        }
    )


def run(
    exp: Experiment,
    limit: int | None = None,
    root: str | Path = ".",
    backend: Backend | None = None,
    stop: Stopper | None = None,
    fresh: bool = False,
    runtime: dict | None = None,
) -> Path:
    """Returns the path of the summary. Continues an unfinished run unless `fresh`.

    A failed call or a stop raises; saved answers stay and no summary is written.
    """
    root = Path(root)
    stop = stop or Stopper()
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
    raw_dir, state = open_run(exp, limit, backend.version(), root, fresh)
    log = AnswerLog(raw_dir / "answers.jsonl")
    try:
        add_session(state, runtime)
        _save_state(raw_dir, state)
        total = len(exp.arms) * len(examples)
        print(f"run {raw_dir}: {log.resumed}/{total} answers already saved", flush=True)

        scores: dict[str, list[dict]] = {}
        for arm in exp.arms:
            keys = [f"{arm.name}/{ex.id}" for ex in examples]
            requests = [
                Request(user=task.prompt(ex), system=arm.instruction, prefill=exp.prefill)
                for ex in examples
            ]
            adapter = None
            if arm.name in paths and any(k not in log.answers for k in keys):
                adapter = adapter_name(exp, arm.description)
            with attached(backend, adapter, paths.get(arm.name)):
                outputs = log.complete(backend, keys, requests, exp.sampling, adapter, stop)
            rows = [
                {
                    "id": ex.id,
                    "output": out.text,
                    "finish_reason": out.finish_reason,
                    "completion_tokens": out.completion_tokens,
                    **_scores(task, ex, out.text),
                }
                for ex, out in zip(examples, outputs)
            ]
            _write_rows(raw_dir / f"{arm.name}.jsonl", rows)
            scores[arm.name] = rows
            accuracy = 100 * sum(r["correct"] for r in rows) / len(rows)
            print(f"{arm.name}: {accuracy:.2f}% on {len(rows)} items", flush=True)

        summary = {
            "experiment": exp.name,
            "run_id": raw_dir.name,
            "date": state["date"],
            "commit": state["sessions"][-1]["commit"],
            "uncommitted_changes": any(s["uncommitted_changes"] for s in state["sessions"]),
            "sessions": state["sessions"],
            "backend_version": state["backend_version"],
            "n": len(examples),
            "partial": limit is not None,
            "config": asdict(exp),
            **summarise(exp, scores),
        }
        path = root / "results" / exp.name / f"{raw_dir.name}.json"
        write_json(path, summary)
        _save_state(raw_dir, {**state, "status": "done"})
    finally:
        log.close()
    return path
