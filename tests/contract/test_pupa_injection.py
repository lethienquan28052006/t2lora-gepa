from pathlib import Path

import dspy

from gepa_artifact.benchmarks.papillon.papillon_program import PAPILLON
from gepa_artifact.gepa.gepa_utils import GEPAState


def test_pupa_snapshot_does_not_construct_hardcoded_openai_models():
    root = Path(__file__).parents[2]
    for name in ("__init__.py", "papillon_utils.py", "papillon_program.py"):
        source = (root / "src" / "gepa_artifact" / "benchmarks" / "papillon" / name).read_text()
        assert "openai/gpt" not in source


def test_resumed_pupa_without_serialized_untrusted_lm_uses_active_task_lm():
    calls = []

    def active_lm(prompt):
        calls.append(prompt)
        return ["external response"]

    program = PAPILLON(untrusted_model=None)
    program.craft_redacted_request = lambda user_query: dspy.Prediction(llm_request="redacted request")
    program.respond_to_query = lambda **inputs: dspy.Prediction(response=inputs["related_llm_response"])
    with dspy.context(lm=active_lm):
        prediction = program(user_query="private query")

    assert prediction.response == "external response"
    assert calls == ["redacted request"]


def test_native_gepa_checkpoint_does_not_pickle_untrusted_api_key(tmp_path):
    lm = dspy.LM(model="openai/served-model", api_key="never-checkpoint-this")
    program = PAPILLON(untrusted_model=lm)
    state = GEPAState.__new__(GEPAState)
    state.program_candidates = [program]
    state.total_num_evals = 0

    state.save(str(tmp_path))

    assert b"never-checkpoint-this" not in (tmp_path / "prog_candidates" / "0" / "program.pkl").read_bytes()
    assert program.untrusted_model is lm
    loaded = dspy.load(str(tmp_path / "prog_candidates" / "0"))
    assert loaded.untrusted_model is None
