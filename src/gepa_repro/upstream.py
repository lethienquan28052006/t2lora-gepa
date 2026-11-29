"""Small adapters at the boundary of the vendored optimizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .datasets import BenchmarkBundle
from .storage import append_jsonl, write_json_atomic


class JSONLLogger:
    def __init__(self, path: Path, redactions=()):
        self.path = path
        self.redactions = [str(value) for value in redactions if value]

    def log(self, *values: Any) -> None:
        message = " ".join(str(value) for value in values)
        for secret in self.redactions:
            message = message.replace(secret, "***REDACTED***")
        append_jsonl(self.path, {"message": message})


def build_feedback_map(program, bundle: BenchmarkBundle) -> dict[str, Any]:
    named_predictors = program.named_predictors() if hasattr(program, "named_predictors") else []
    if bundle.feedback_fn_maps is not None:
        feedback_map = bundle.feedback_fn_maps[0]
        assert all(name in feedback_map for name, _ in named_predictors)
        return feedback_map

    def feedback_func(
        predictor_output,
        predictor_inputs,
        module_inputs,
        module_outputs,
        captured_trace,
    ):
        prediction = bundle.metric_with_feedback(module_inputs, module_outputs, None)
        return {"feedback_score": prediction.score, "feedback_text": prediction.feedback}

    return {name: feedback_func for name, _ in named_predictors}


def save_program_without_secrets(program, path: Path) -> None:
    """Save architecture and prompt state, never serialized endpoint credentials."""
    untrusted_model = getattr(program, "untrusted_model", None)
    had_untrusted_model = hasattr(program, "untrusted_model")
    lm = program.get_lm() if hasattr(program, "get_lm") else None
    try:
        if had_untrusted_model:
            program.untrusted_model = None
        if hasattr(program, "set_lm"):
            program.set_lm(None)
        program.save(path, save_program=True)
    finally:
        if had_untrusted_model:
            program.untrusted_model = untrusted_model
        if hasattr(program, "set_lm"):
            program.set_lm(lm)


def export_optimizer_state(optimizer, run_dir: Path) -> None:
    state = getattr(optimizer, "gepa_state", None)
    if state is None:
        return
    candidates = []
    for index, program in enumerate(state.program_candidates):
        instructions = {}
        for name, predictor in program.named_predictors():
            instructions[name] = predictor.signature.instructions
        candidates.append({
            "index": index,
            "parents": state.parent_program_for_candidate[index],
            "validation_score": state.program_full_scores_val_set[index],
            "tracked_score": state.per_program_tracked_scores[index],
            "validation_subscores": state.prog_candidate_val_subscores[index],
            "instructions": instructions,
            "metric_calls_at_discovery": state.num_metric_calls_by_discovery[index],
        })
    write_json_atomic(run_dir / "candidates.json", candidates)
    write_json_atomic(run_dir / "pareto.json", {
        "validation": state.pareto_front_valset,
        "programs_by_validation_example": [
            sorted(programs) for programs in state.program_at_pareto_front_valset
        ],
        "total_metric_calls": state.total_num_evals,
        "full_trace": state.full_program_trace,
    })
