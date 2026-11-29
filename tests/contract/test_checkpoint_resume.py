import json
import pickle

import pytest

from gepa_artifact.benchmarks.AIME.AIME_program import program_cot
from gepa_artifact.gepa.gepa import GEPA
from gepa_artifact.gepa.gepa_utils import GEPAState, initialize_gepa_state


def native_state(total_num_evals):
    state = GEPAState.__new__(GEPAState)
    state.program_candidates = [program_cot.deepcopy()]
    state.track_scores_on = "val"
    state.program_full_scores_val_set = [0.0]
    state.pareto_front_valset = [0.0]
    state.program_at_pareto_front_valset = [{0}]
    state.parent_program_for_candidate = [[None]]
    state.named_predictor_id_to_update_next_for_program_candidate = [0]
    state.running_linearized_gepa = False
    state.total_num_evals = total_num_evals
    state.full_program_trace = []
    return state


def test_interrupted_new_checkpoint_keeps_previous_complete_generation(tmp_path, monkeypatch):
    state = native_state(2)
    state.save(str(tmp_path))
    assert GEPAState.load(str(tmp_path)).total_num_evals == 2

    state.total_num_evals = 5

    def interrupt_state_write(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pickle, "dump", interrupt_state_write)
    with pytest.raises(KeyboardInterrupt):
        state.save(str(tmp_path))
    monkeypatch.undo()

    assert GEPAState.load(str(tmp_path)).total_num_evals == 2


def test_native_resume_restores_exhausted_merge_budget_and_history(tmp_path):
    state = native_state(24)
    state.merges_due = 1
    state.total_merges_tested = 5
    state.last_iter_found_new_program = True
    state.merges_performed = ([(1, 2, 0)], [(1, 2, (1, 2))])
    state.save(str(tmp_path))

    loaded = GEPAState.load(str(tmp_path))
    merges_due, total, found_new, history = GEPA._restore_merge_state(loaded)

    assert merges_due == 1
    assert total == 5
    assert found_new is True
    assert history == ([(1, 2, 0)], [(1, 2, (1, 2))])


def test_complete_generation_resumes_before_compatibility_links_are_published(tmp_path):
    state = native_state(2)
    state.save(str(tmp_path))
    (tmp_path / "gepa_state.bin").unlink()
    (tmp_path / "prog_candidates").unlink()

    def must_not_evaluate(*args, **kwargs):
        raise AssertionError("A saved generation must not be reinitialized")

    class Logger:
        def log(self, *args):
            pass

    loaded = initialize_gepa_state(
        gepa_state_to_use=None,
        run_dir=str(tmp_path),
        logger=Logger(),
        base_dspy_program=program_cot,
        trainset_evaluator=must_not_evaluate,
        valset_evaluator=must_not_evaluate,
        seed=0,
        run_linearized_gepa=False,
        track_scores_on="val",
        train_val_size=4,
    )

    assert loaded.total_num_evals == 2


def test_corrupt_active_generation_falls_back_to_previous_valid_generation(tmp_path):
    state = native_state(2)
    state.save(str(tmp_path))
    state.total_num_evals = 5
    state.save(str(tmp_path))

    pointer = json.loads((tmp_path / "native_checkpoint.json").read_text())
    active_state = tmp_path / pointer["slot"] / "gepa_state.bin"
    active_state.write_bytes(b"truncated-pickle")

    assert GEPAState.load(str(tmp_path)).total_num_evals == 2
