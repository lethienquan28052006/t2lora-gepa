import json
from typing import ClassVar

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
        environment = {
            "GEPA_LLM_BASE_URL": base_url,
            "GEPA_LLM_API_KEY": "usage-test-key",
            # This test pins the crash point to a single in-flight request.
            "GEPA_EVAL_CONCURRENCY": "1",
        }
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


class ReflectionCallingOptimizer:
    instances: ClassVar[list] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.teacher_lm = kwargs["teacher_lm"]
        self.gepa_state = None
        self.__class__.instances.append(self)

    def compile(self, program, trainset, valset):
        self.teacher_lm("reflection request")
        return program


def test_reflection_calls_use_their_endpoint_and_share_cumulative_usage_journal(tmp_path):
    config = make_config(tmp_path, variants=["gepa"], reflection_llm={
        "model": "teacher-model", "max_tokens": 47, "num_retries": 0,
    })
    config.llm.num_retries = 0
    bundle = FakeBundle.create()
    bundle.program = OneCallProgram()
    ReflectionCallingOptimizer.instances = []

    with openai_server() as (task_url, task_requests), openai_server(include_usage=False) as (
        reflection_url, reflection_requests
    ):
        environment = {
            "GEPA_LLM_BASE_URL": task_url,
            "GEPA_LLM_API_KEY": "task-secret",
            "GEPA_REFLECTION_BASE_URL": reflection_url,
            "GEPA_REFLECTION_API_KEY": "reflection-secret",
        }
        summary = run_experiment(
            config,
            environ=environment,
            loader=lambda name, config: bundle,
            optimizer_cls=ReflectionCallingOptimizer,
        )

    assert summary.results[0]["status"] == "completed"
    optimizer = ReflectionCallingOptimizer.instances[0]
    assert optimizer.teacher_lm.model == "openai/teacher-model"
    assert len(task_requests) == 3  # Preflight plus two test examples.
    assert len(reflection_requests) == 2  # Preflight plus optimizer reflection.
    assert reflection_requests[1]["json"]["model"] == "teacher-model"
    assert reflection_requests[1]["json"]["max_tokens"] == 47
    reflection_headers = {key.lower(): value for key, value in reflection_requests[1]["headers"].items()}
    assert reflection_headers["authorization"] == "Bearer reflection-secret"
    assert summary.results[0]["usage"] == {
        "input_tokens": None,
        "output_tokens": None,
        "cost": None,
        "model_calls": 3,
    }
    run_dir = tmp_path / "runs" / config.run_name / "aime_2025" / "served-model" / "seed_0" / "gepa"
    assert len((run_dir / "usage.jsonl").read_text().splitlines()) == 3
