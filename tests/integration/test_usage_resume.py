import json

import dspy
import pytest
from tests.integration.test_preflight import openai_server
from tests.integration.test_runner import FakeBundle, make_config

from gepa_repro.runner import run_experiment


class OneCallProgram(dspy.Module):
    def __init__(self, interrupt_after_response=False):
        super().__init__()
        self.predict = dspy.Predict("problem -> answer")
        self.interrupt_after_response = interrupt_after_response
        self.interrupted = False

    def forward(self, problem):
        dspy.settings.lm(problem)
        if self.interrupt_after_response and not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt
        return dspy.Prediction(answer=1)


def test_per_call_usage_survives_restart_before_prediction_checkpoint(tmp_path):
    config = make_config(tmp_path, variants=["baseline"])
    config.llm.num_retries = 0
    bundle = FakeBundle.create()
    bundle.program = OneCallProgram(interrupt_after_response=True)
    with openai_server() as (base_url, requests):
        environment = {"GEPA_LLM_BASE_URL": base_url, "GEPA_LLM_API_KEY": "usage-test-key"}
        with pytest.raises(KeyboardInterrupt):
            run_experiment(config, environ=environment, loader=lambda name, config: bundle)

        run_dir = tmp_path / "runs" / config.run_name / "aime_2025" / "served-model" / "seed_0" / "baseline"
        assert not (run_dir / "predictions.jsonl").exists()
        journal = run_dir / "usage.jsonl"
        assert len(journal.read_text().splitlines()) == 1

        bundle.program = OneCallProgram()
        summary = run_experiment(config, environ=environment, loader=lambda name, config: bundle)

    assert summary.results[0]["status"] == "completed"
    assert summary.results[0]["usage"] == {
        "input_tokens": 9,
        "output_tokens": 3,
        "cost": None,
        "model_calls": 3,
    }
    assert len(requests) == 5  # Two preflights plus three task calls.
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(records) == 3
    assert {record["model_calls"] for record in records} == {1}
