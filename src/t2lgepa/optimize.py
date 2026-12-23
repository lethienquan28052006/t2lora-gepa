"""GEPA search for the best instruction, using the authors' `gepa` library.

The candidate is the system message. Every answer comes from the target model, with the T2L
adapter attached when the search has a description, so reflection sees the adapted model's errors.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gepa
from gepa import EvaluationBatch

from t2lgepa.backends import Backend, BackendError, Request, make_backend
from t2lgepa.config import Sampling, Search, prompt_file
from t2lgepa.run import git, uncommitted_code
from t2lgepa.t2l.loras import adapter_name, adapter_path
from t2lgepa.tasks import get_task

COMPONENT = "instruction"


class InstructionAdapter:
    """Connects GEPA to our prompt, backend and scorer."""

    propose_new_texts = None  # use the library's own reflection prompt, as in the paper

    def __init__(self, cfg: Search, backend: Backend, lora: str | None) -> None:
        self.cfg, self.backend, self.lora = cfg, backend, lora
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
            answers = self.backend.generate(requests, self.cfg.sampling, self.lora)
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

    def __init__(self, backend: Backend, max_tokens: int, seed: int, attempts: int = 3) -> None:
        self.backend, self.max_tokens = backend, max_tokens
        self.seed, self.attempts = seed, attempts
        self.calls = 0
        self.error: BackendError | None = None

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if self.error:
            raise self.error
        if not isinstance(prompt, str):
            prompt = "\n\n".join(m["content"] for m in prompt)
        problem = ""
        for _ in range(self.attempts):
            # A new seed per call, or a retry could return the very same text.
            sampling = Sampling(
                temperature=1.0, max_tokens=self.max_tokens, seed=self.seed * 100_000 + self.calls
            )
            self.calls += 1
            try:
                out = self.backend.generate([Request(prompt)], sampling)[0]
            except BackendError as exc:
                problem = str(exc)
                continue
            if out.finish_reason != "length":
                return out.text
            problem = f"rewritten prompt cut off at {self.max_tokens} tokens"
        self.error = BackendError(f"reflection failed {self.attempts} times: {problem}")
        raise self.error

    def stop(self, _state: Any) -> bool:
        return self.error is not None


def optimize(
    cfg: Search,
    seed: int,
    smoke: bool = False,
    root: str | Path = ".",
    backend: Backend | None = None,
    reflection_backend: Backend | None = None,
    engine: Callable[..., Any] = gepa.optimize,
) -> Path:
    """Returns the path of the saved result. A failed search raises and saves nothing."""
    root = Path(root)
    now = datetime.now(timezone.utc)
    run_dir = root / "runs/gepa" / cfg.name / f"seed{seed}" / now.strftime("%Y%m%dT%H%M%S%fZ")
    target = run_dir / "smoke.json" if smoke else root / prompt_file(cfg.name, seed)
    if target.exists():
        raise BackendError(f"{target} already exists; delete it if you want to search again")

    task = get_task(cfg.task)
    train, val = task.load("opt_train", root / "data"), task.load("opt_val", root / "data")
    if smoke:
        cfg = replace(cfg, budget=100)
        train, val = train[:20], val[:20]

    lora = path = None
    if cfg.description:
        lora, path = (
            adapter_name(cfg, cfg.description),
            adapter_path(cfg, cfg.description, root / "adapters"),
        )
    backend = backend or make_backend(cfg.model)
    reflector = Reflector(
        reflection_backend or make_backend(cfg.reflection_model), cfg.reflection_max_tokens, seed
    )
    run_dir.mkdir(parents=True)
    if lora:
        backend.load_adapter(lora, path)
    try:
        result = engine(
            seed_candidate={COMPONENT: cfg.seed_instruction},
            trainset=train,
            valset=val,
            adapter=InstructionAdapter(cfg, backend, lora),
            reflection_lm=reflector,
            reflection_minibatch_size=cfg.minibatch,
            max_metric_calls=cfg.budget,
            stop_callbacks=[reflector.stop],
            run_dir=str(run_dir),
            seed=seed,
        )
    finally:
        if lora:
            backend.unload_adapter(lora)
    if reflector.error:
        raise reflector.error

    scores = [100 * s for s in result.val_aggregate_scores]
    best = result.best_idx
    record = {
        "search": cfg.name,
        "seed": seed,
        "date": now.isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": uncommitted_code(),
        "backend_version": backend.version(),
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
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"validation: seed {scores[0]:.2f}% -> best {scores[best]:.2f}%, "
          f"{len(scores)} candidates")  # fmt: skip
    if best == 0:
        print("warning: GEPA found nothing better than the seed instruction")
    return target
