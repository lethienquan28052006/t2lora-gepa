import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import dspy
import pytest
import yaml

from gepa_artifact.benchmarks.papillon import papillon_utils
from gepa_artifact.benchmarks.papillon.papillon_program import PAPILLON
from gepa_repro.config import load_config
from gepa_repro.datasets import BenchmarkBundle
from gepa_repro.runner import configure_program, evaluate_test, run_experiment
from gepa_repro.upstream import build_feedback_map, save_program_without_secrets


class FakeLM:
    def __init__(self):
        self.history = []


class FakeRoles:
    def __init__(self):
        self.task = self.reflection = self.judge = self.untrusted = FakeLM()


class FakeProgram:
    def __init__(self):
        self.calls = []
        self.lm = None
        self.untrusted_model = None

    def set_lm(self, lm):
        self.lm = lm

    def __call__(self, **inputs):
        self.calls.append(inputs)
        self.lm.history.append({"usage": {"prompt_tokens": 2, "completion_tokens": 3}})
        return dspy.Prediction(answer=1, response="answer", llm_request="redacted")

    def save(self, path, save_program=False):
        assert save_program
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "program.txt").write_text("fake-program")


class ConcurrencyTrackingProgram(FakeProgram):
    """Blocks until the expected number of calls overlap, then records the peak."""

    def __init__(self, expected_in_flight):
        super().__init__()
        self.expected_in_flight = expected_in_flight
        self._lock = threading.Lock()
        self._in_flight = 0
        self._release = threading.Event()
        self.peak_in_flight = 0

    def __deepcopy__(self, memo):
        return self

    def __call__(self, **inputs):
        with self._lock:
            self._in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self._in_flight)
            if self._in_flight >= self.expected_in_flight:
                self._release.set()
        self._release.wait(timeout=0.5)
        with self._lock:
            self._in_flight -= 1
        return dspy.Prediction(answer=1, response="answer")


class FakeBundle(BenchmarkBundle):
    @classmethod
    def create(cls, name="aime_2025", metric=None, test_count=2):
        def example(split, index):
            value = dspy.Example(
                problem=f"{split}-{index}", answer=1, _repro_id=f"{split}:{index:03d}:0"
            )
            return value.with_inputs("problem")

        return cls(
            name=name,
            mode="smoke",
            revision=None,
            train=[example("train", index) for index in range(2)],
            val=[example("val", index) for index in range(2)],
            test=[example("test", index) for index in range(test_count)],
            program=FakeProgram(),
            metric=metric or (lambda example, prediction, trace=None: float(prediction.answer == example.answer)),
            metric_with_feedback=lambda example, prediction, trace=None: dspy.Prediction(
                score=1.0, feedback="correct"
            ),
            feedback_fn_maps=None,
        )


class FakeOptimizer:
    instances: ClassVar[list] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.gepa_state = None
        self.compile_calls = []
        self.__class__.instances.append(self)

    def compile(self, program, trainset, valset):
        self.compile_calls.append((program, trainset, valset))
        return program


def make_config(tmp_path: Path, benchmarks=None, variants=None, reflection_llm=None):
    path = tmp_path / "config.yaml"
    raw = {
        "run_name": "runner",
        "mode": "smoke",
        "output_dir": str(tmp_path / "runs"),
        "benchmarks": benchmarks or ["aime_2025"],
        "variants": variants or ["baseline", "gepa", "gepa_merge"],
        "llm": {"model": "served-model"},
    }
    if reflection_llm is not None:
        raw["reflection_llm"] = reflection_llm
    path.write_text(yaml.safe_dump(raw))
    return load_config(path, environ={})


def test_orchestration_uses_train_val_then_test_and_resumes(tmp_path):
    config = make_config(tmp_path)
    bundle = FakeBundle.create()
    FakeOptimizer.instances = []
    roles = FakeRoles()
    preflight_calls = []

    summary = run_experiment(
        config,
        roles=roles,
        loader=lambda name, config: bundle,
        preflight=lambda config, environ: preflight_calls.append("preflight") or {"status": "ok"},
        optimizer_cls=FakeOptimizer,
    )

    assert [result["status"] for result in summary.results] == ["completed"] * 3
    assert [result["variant"] for result in summary.results] == ["baseline", "gepa", "gepa_merge"]
    assert len(preflight_calls) == 1
    assert len(FakeOptimizer.instances) == 2
    for optimizer, merge in zip(FakeOptimizer.instances, [False, True], strict=True):
        assert optimizer.kwargs["use_merge"] is merge
        assert optimizer.kwargs["max_merge_invocations"] == 5
        assert optimizer.kwargs["num_dspy_examples_per_gepa_step"] == 3
        assert optimizer.kwargs["max_metric_calls"] == 24
        assert optimizer.kwargs["track_scores_on"] == "val"
        assert optimizer.kwargs["set_for_merge_minibatch"] == "val"
        assert optimizer.kwargs["run_linearized_gepa"] is False
        assert optimizer.kwargs["use_wandb"] is False
        _, trainset, valset = optimizer.compile_calls[0]
        assert {example["_repro_id"].split(":")[0] for example in trainset + valset} == {"train", "val"}

    root = Path(config.output_dir) / "paper"
    run_root = Path(config.output_dir) / config.run_name
    for result in summary.results:
        variant_dir = run_root / "aime_2025" / "served-model" / "seed_0" / result["variant"]
        predictions = [json.loads(line) for line in (variant_dir / "predictions.jsonl").read_text().splitlines()]
        assert [prediction["id"].split(":")[0] for prediction in predictions] == ["test", "test"]
        assert result["score"] == 1.0
        assert result["usage"]["input_tokens"] == 4
        assert result["usage"]["output_tokens"] == 6
        assert json.loads((variant_dir / "status.json").read_text())["status"] == "completed"
        assert (variant_dir / "usage.json").exists()
        assert (variant_dir / "optimized_program" / "program.txt").exists()
    assert (run_root / "summary.json").exists()
    assert not root.exists()

    optimizer_count = len(FakeOptimizer.instances)
    resumed = run_experiment(
        config,
        roles=roles,
        loader=lambda name, config: (_ for _ in ()).throw(AssertionError("completed runs must not reload data")),
        preflight=lambda config, environ: {"status": "ok"},
        optimizer_cls=FakeOptimizer,
    )
    assert len(FakeOptimizer.instances) == optimizer_count
    assert [result.get("resumed") for result in resumed.results] == [True, True, True]


def test_test_set_ids_are_enforced_at_scoring_boundary(tmp_path):
    bundle = FakeBundle.create()
    bundle.test[0]["_repro_id"] = "train:not-a-test:0"
    roles = FakeRoles()
    bundle.program.set_lm(roles.task)

    with pytest.raises(RuntimeError, match="test split"):
        evaluate_test(bundle, bundle.program, roles, tmp_path, allowed_ids=None)


def test_evaluate_test_overlaps_requests_up_to_the_default_eight(tmp_path):
    bundle = FakeBundle.create(test_count=12)
    program = ConcurrencyTrackingProgram(expected_in_flight=8)
    roles = FakeRoles()
    program.set_lm(roles.task)

    result = evaluate_test(bundle, program, roles, tmp_path, allowed_ids=None)

    assert program.peak_in_flight == 8
    assert result["score"] == 1.0
    predictions = [
        json.loads(line)
        for line in (tmp_path / "predictions.jsonl").read_text().splitlines()
    ]
    assert {prediction["id"] for prediction in predictions} == {
        example["_repro_id"] for example in bundle.test
    }


def test_run_experiment_reads_eval_concurrency_from_environment(tmp_path):
    config = make_config(tmp_path, variants=["baseline"])
    bundle = FakeBundle.create(test_count=6)
    program = ConcurrencyTrackingProgram(expected_in_flight=2)
    bundle.program = program
    roles = FakeRoles()
    program.set_lm(roles.task)

    summary = run_experiment(
        config,
        environ={"GEPA_EVAL_CONCURRENCY": "2"},
        roles=roles,
        loader=lambda name, config: bundle,
        preflight=lambda config, environ: {"status": "ok"},
    )

    assert summary.results[0]["status"] == "completed"
    assert program.peak_in_flight == 2


def test_run_experiment_reads_optimizer_concurrency_from_environment(tmp_path):
    config = make_config(tmp_path, variants=["gepa"])
    bundle = FakeBundle.create()
    FakeOptimizer.instances = []

    summary = run_experiment(
        config,
        environ={"GEPA_NUM_THREADS": "3"},
        roles=FakeRoles(),
        loader=lambda name, config: bundle,
        preflight=lambda config, environ: {"status": "ok"},
        optimizer_cls=FakeOptimizer,
    )

    assert summary.results[0]["status"] == "completed"
    assert FakeOptimizer.instances[0].kwargs["num_threads"] == 3


def test_run_experiment_rejects_invalid_optimizer_concurrency(tmp_path):
    config = make_config(tmp_path, variants=["gepa"])
    bundle = FakeBundle.create()

    with pytest.raises(ValueError, match="GEPA_NUM_THREADS"):
        run_experiment(
            config,
            environ={"GEPA_NUM_THREADS": "0"},
            roles=FakeRoles(),
            loader=lambda name, config: bundle,
            preflight=lambda config, environ: {"status": "ok"},
            optimizer_cls=FakeOptimizer,
        )


def test_pupa_program_and_judge_receive_the_injected_roles():
    original_untrusted = object()
    program = PAPILLON(untrusted_model=original_untrusted)
    bundle = FakeBundle.create(name="pupa")
    bundle.program = program
    roles = SimpleNamespace(task="task", judge="judge", untrusted="untrusted")

    configured = configure_program(bundle, roles)

    assert configured.untrusted_model == "untrusted"
    assert papillon_utils.llm_judge.get_lm() == "judge"


def test_failed_variant_is_persisted_and_other_benchmarks_continue(tmp_path):
    config = make_config(tmp_path, benchmarks=["aime_2025", "pupa"], variants=["gepa"])
    bundles = {name: FakeBundle.create(name=name) for name in config.benchmarks}

    class BrokenOptimizer(FakeOptimizer):
        def compile(self, program, trainset, valset):
            raise ValueError("sensitive-server-response-should-not-be-persisted")

    summary = run_experiment(
        config,
        roles=FakeRoles(),
        loader=lambda name, config: bundles[name],
        preflight=lambda config, environ: {"status": "ok"},
        optimizer_cls=BrokenOptimizer,
    )

    assert [result["status"] for result in summary.results] == ["failed", "failed"]
    aime_status = json.loads((Path(config.output_dir) / config.run_name / "aime_2025" / "served-model" / "seed_0" / "gepa" / "status.json").read_text())
    pupa_status = json.loads((Path(config.output_dir) / config.run_name / "pupa" / "served-model" / "seed_0" / "gepa" / "status.json").read_text())
    assert aime_status["error_type"] == "ValueError"
    assert pupa_status["error_type"] == "ValueError"
    assert "sensitive-server-response" not in json.dumps(summary.results)
    assert (Path(config.output_dir) / config.run_name / "pupa" / "served-model" / "seed_0" / "gepa" / "status.json").exists()


def test_default_feedback_map_uses_official_metric_feedback():
    bundle = FakeBundle.create()
    program = SimpleNamespace(named_predictors=lambda: [("predict", object())])
    feedback_map = build_feedback_map(program, bundle)

    feedback = feedback_map["predict"](
        predictor_output={"answer": 1},
        predictor_inputs={},
        module_inputs=bundle.train[0],
        module_outputs=dspy.Prediction(answer=1),
        captured_trace=None,
    )

    assert feedback == {"feedback_score": 1.0, "feedback_text": "correct"}


def test_saving_pupa_program_does_not_embed_endpoint_credentials(tmp_path):
    bundle = FakeBundle.create(name="pupa")
    bundle.program = PAPILLON(untrusted_model=object())
    lm = dspy.LM(model="openai/served-model", api_key="never-pickle-this", temperature=1.0)
    roles = SimpleNamespace(task=lm, judge=lm, untrusted=lm)
    program = configure_program(bundle, roles)

    save_program_without_secrets(program, tmp_path / "saved")

    assert b"never-pickle-this" not in (tmp_path / "saved" / "program.pkl").read_bytes()
    assert program.untrusted_model is lm
