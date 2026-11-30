import dspy
from dspy.utils.dummies import DummyLM

from gepa_artifact.gepa.gepa import GEPA


class _Logger:
    def __init__(self):
        self.messages = []

    def log(self, message):
        self.messages.append(str(message))


class _Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict("problem -> answer")

    def forward(self, problem):
        return self.predict(problem=problem)


def _metric(example, prediction, trace=None):
    return 0.0 if example["problem"] == "bad" else 1.0


def _feedback(**kwargs):
    return {"feedback_score": 0.0, "feedback_text": "try again"}


def test_teacher_lm_does_not_break_the_optimization_iteration(tmp_path):
    lm = DummyLM([{"answer": "1"}] * 50)
    teacher = DummyLM([{"improved_instruction_doc": "Better instructions."}] * 50)
    program = _Program()
    program.set_lm(lm)
    examples = [
        dspy.Example(problem=problem, answer="1").with_inputs("problem")
        for problem in ("good", "bad", "good")
    ]
    logger = _Logger()
    run_dir = tmp_path / "gepa"
    run_dir.mkdir()

    optimizer = GEPA(
        named_predictor_to_feedback_fn_map={"predict": _feedback},
        knowledgebase_qe=None,
        metric=_metric,
        logger=logger,
        run_dir=str(run_dir),
        teacher_lm=teacher,
        use_wandb=False,
        seed=0,
        use_merge=False,
        num_dspy_examples_per_gepa_step=3,
        max_metric_calls=10,
        set_for_merge_minibatch="val",
        track_scores_on="val",
        num_threads=1,
    )

    optimizer.compile(program, trainset=examples, valset=examples)

    failures = [message for message in logger.messages if "Optimization failed" in message]
    assert not failures, failures
    assert any("Proposed new instruction" in message for message in logger.messages)
