"""GEPA search for the best instruction, using the authors' `gepa` library.

The candidate is the system message. Every answer comes from the target model, with the T2L
adapter attached when the search has a description, so reflection sees the adapted model's errors.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gepa
from gepa import EvaluationBatch

from t2lgepa.backends import Backend, BackendError, Request, make_backend
from t2lgepa.checkpoint import AnswerLog, Stopper, attached, fingerprint
from t2lgepa.config import ConfigError, Sampling, Search, prompt_file
from t2lgepa.run import add_session, write_json
from t2lgepa.t2l.loras import adapter_name, adapter_path
from t2lgepa.tasks import get_task

COMPONENT = "instruction"


class InstructionAdapter:
    """Connects GEPA to our prompt, backend and scorer."""

    propose_new_texts = None  # use the library's own reflection prompt, as in the paper

    def __init__(
        self, cfg: Search, backend: Backend, lora: str | None, log: AnswerLog, stop: Stopper
    ) -> None:
        self.cfg, self.backend, self.lora = cfg, backend, lora
        self.log, self.stop = log, stop
        self.task = get_task(cfg.task)

    def evaluate(
        self, batch: list, candidate: dict[str, str], capture_traces: bool = False
    ) -> EvaluationBatch:
        instruction = candidate[COMPONENT]
        limit = self.cfg.max_instruction_chars
        if len(instruction) > limit:
            note = f"Not run: the instruction has {len(instruction)} characters, limit {limit}."
            outputs = [{"text": "", "feedback": note, "correct": False} for _ in batch]
        else:
            requests = [
                Request(self.task.prompt(ex), system=instruction, prefill=self.cfg.prefill)
                for ex in batch
            ]
            prompt_id = hashlib.sha256(instruction.encode()).hexdigest()[:16]
            keys = [f"{prompt_id}/{ex.id}" for ex in batch]
            answers = self.log.complete(
                self.backend, keys, requests, self.cfg.sampling, self.lora, self.stop
            )
            outputs = [
                {
                    "text": self.cfg.prefill + out.text,
                    "feedback": self.task.feedback(ex, out.text, out.finish_reason),
                    "correct": self.task.score(ex, out.text),
                }
                for ex, out in zip(batch, answers)
            ]
        return EvaluationBatch(
            outputs=outputs,
            scores=[float(o["correct"]) for o in outputs],
            trajectories=list(zip(batch, outputs)) if capture_traces else None,
        )

    def make_reflective_dataset(
        self, candidate: dict[str, str], eval_batch: EvaluationBatch, components: Sequence[str]
    ) -> dict[str, list[dict[str, Any]]]:
        rows = [
            {
                "Inputs": self.task.prompt(ex).strip(),
                "Generated Outputs": out["text"],
                "Feedback": out["feedback"],
            }
            for ex, out in eval_batch.trajectories or []
        ]
        return {name: rows for name in components}


class Reflector:
    """The LLM that rewrites the prompt.

    The gepa library logs and swallows exceptions raised here, then spends the rest of its budget
    and returns the seed prompt as if nothing better existed. So the error is kept, `stop` ends
    the search at once, and `optimize` raises.
    """

    def __init__(
        self,
        backend: Backend,
        max_tokens: int,
        seed: int,
        log: AnswerLog,
        stop: Stopper,
        attempts: int = 10,
    ) -> None:
        self.backend, self.max_tokens = backend, max_tokens
        self.seed, self.attempts = seed, attempts
        self.log, self.should_stop = log, stop
        self.calls = 0
        self.error: BackendError | None = None

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if self.error:
            raise self.error
        if not isinstance(prompt, str):
            prompt = "\n\n".join(m["content"] for m in prompt)
        self.calls += 1
        key = f"{self.calls}/{hashlib.sha256(prompt.encode()).hexdigest()[:16]}"
        if key in self.log.answers:
            return self.log.answers[key].text
        problem = ""
        for attempt in range(self.attempts):
            self.should_stop.check()
            # A new seed per attempt, or a retry could return the very same text.
            seed = self.seed * 100_000 + self.calls * 10 + attempt
            sampling = Sampling(temperature=1.0, max_tokens=self.max_tokens, seed=seed)
            try:
                out = self.backend.generate([Request(prompt)], sampling)[0]
            except BackendError as exc:
                problem = str(exc)
                continue
            if out.finish_reason != "length":
                self.log.add(key, out)
                return out.text
            problem = f"rewritten prompt cut off at {self.max_tokens} tokens"
        self.error = BackendError(f"reflection failed {self.attempts} times: {problem}")
        raise self.error

    def stop(self, _state: Any) -> bool:
        return self.error is not None


def smoke_version(cfg: Search) -> Search:
    return replace(cfg, budget=100)


def search_dir(cfg: Search, seed: int, smoke: bool, root: Path) -> Path:
    return root / "runs/gepa" / cfg.name / f"{'smoke-' if smoke else ''}seed{seed}"


def finished(cfg: Search, seed: int, smoke: bool = False, root: str | Path = ".") -> Path | None:
    """The saved result of this very search, if there is one."""
    root = Path(root)
    cfg = smoke_version(cfg) if smoke else cfg
    target = _target(cfg, seed, smoke, root)
    if not target.exists():
        return None
    if json.loads(target.read_text(encoding="utf-8"))["fingerprint"] != fingerprint(cfg, seed=seed):
        raise ConfigError(f"{target} was made with another config; use --fresh to replace it")
    return target


def _target(cfg: Search, seed: int, smoke: bool, root: Path) -> Path:
    if smoke:
        return search_dir(cfg, seed, smoke, root) / "result.json"
    return root / prompt_file(cfg.name, seed)


def discard(cfg: Search, seed: int, smoke: bool = False, root: str | Path = ".") -> None:
    """For --fresh. Moves the old search and its result aside instead of deleting them."""
    root = Path(root)
    home, target = search_dir(cfg, seed, smoke, root), _target(cfg, seed, smoke, root)
    old = home.with_name(f"{home.name}.old-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}")
    if home.exists():
        home.rename(old)
    if target.exists():
        old.mkdir(exist_ok=True)
        target.rename(old / target.name)


def optimize(
    cfg: Search,
    seed: int,
    smoke: bool = False,
    root: str | Path = ".",
    backend: Backend | None = None,
    reflection_backend: Backend | None = None,
    stop: Stopper | None = None,
    runtime: dict | None = None,
) -> Path:
    """Returns the path of the result. A stopped search continues where it was.

    GEPA is always run from its first step, with the saved answers replayed. Its own saved state
    lacks the random generator, so resuming from that would search along another path.
    """
    root = Path(root)
    stop = stop or Stopper()
    if done := finished(cfg, seed, smoke, root):
        print(f"{done}: already finished", flush=True)
        return done
    task = get_task(cfg.task)
    train, val = task.load("opt_train", root / "data"), task.load("opt_val", root / "data")
    if smoke:
        cfg, train, val = smoke_version(cfg), train[:20], val[:20]
    lora = path = None
    if cfg.description:
        lora = adapter_name(cfg, cfg.description)
        path = adapter_path(cfg, cfg.description, root / "adapters")
    backend = backend or make_backend(cfg.model)
    reflection_backend = reflection_backend or make_backend(cfg.reflection_model)

    home = search_dir(cfg, seed, smoke, root)
    identity, version = fingerprint(cfg, seed=seed), backend.version()
    state = {"fingerprint": identity, "backend_version": version, "sessions": []}
    if (home / "state.json").exists():
        state = json.loads((home / "state.json").read_text())
        for key, now in (("fingerprint", identity), ("backend_version", version)):
            if state[key] != now:
                raise ConfigError(
                    f"unfinished search {home} has another {key.replace('_', ' ')} ({state[key]}, "
                    f"now {now}); restore the config, or start over with --fresh"
                )
    with (
        closing(AnswerLog(home / "answers.jsonl")) as log,
        closing(AnswerLog(home / "reflections.jsonl")) as reflection_log,
    ):
        add_session(state, runtime)
        write_json(home / "state.json", state)
        print(f"search {home}: {log.resumed} answers and {reflection_log.resumed} rewrites already "
              "saved", flush=True)  # fmt: skip
        reflector = Reflector(
            reflection_backend, cfg.reflection_max_tokens, seed, reflection_log, stop
        )
        with attached(backend, lora, path):
            result = gepa.optimize(
                seed_candidate={COMPONENT: cfg.seed_instruction},
                trainset=train,
                valset=val,
                adapter=InstructionAdapter(cfg, backend, lora, log, stop),
                reflection_lm=reflector,
                reflection_minibatch_size=cfg.minibatch,
                max_metric_calls=cfg.budget,
                stop_callbacks=[reflector.stop],
                # A new folder each time, or gepa would load its own state from it.
                run_dir=str(home / f"gepa-session{len(state['sessions'])}"),
                seed=seed,
            )
        if reflector.error:
            raise reflector.error

    scores = [100 * s for s in result.val_aggregate_scores]
    best = result.best_idx
    record = {
        "search": cfg.name,
        "seed": seed,
        "fingerprint": identity,
        "date": state["sessions"][0]["date"],
        "commit": state["sessions"][-1]["commit"],
        "uncommitted_changes": any(s["uncommitted_changes"] for s in state["sessions"]),
        "sessions": state["sessions"],
        "backend_version": version,
        "best_instruction": result.candidates[best][COMPONENT],
        "found_better_than_seed": best != 0,
        # Optimistic: the best of several candidates on the set used to choose it.
        "best_val_accuracy": scores[best],
        "seed_val_accuracy": scores[0],
        "metric_calls": result.total_metric_calls,
        "reflection_calls": reflector.calls,
        "candidates": [
            {"instruction": c[COMPONENT], "val_accuracy": s, "parents": p}
            for c, s, p in zip(result.candidates, scores, result.parents)
        ],
        "config": asdict(cfg),
    }
    target = _target(cfg, seed, smoke, root)
    write_json(target, record)
    print(f"validation: seed {scores[0]:.2f}% -> best {scores[best]:.2f}%, "
          f"{len(scores)} candidates")  # fmt: skip
    if best == 0:
        print("warning: GEPA found nothing better than the seed instruction")
    return target
