import pytest

from t2lgepa.config import load_experiment, load_search
from t2lgepa.tasks import TASKS, choice
from t2lgepa.tasks.choice import Example, boolq, hellaswag, winogrande


def ex(gold):
    return Example("x", "q", gold, "text", "g")


@pytest.mark.parametrize(
    "task, output, read",
    [
        (winogrande, " 1", "1"),
        (winogrande, "Option 2: backyard", "2"),
        (winogrande, "**2**", "2"),
        (winogrande, "`1`\n\nExplanation: option 2 is too large.", "1"),
        (winogrande, "Option 1 is too large, so it must be 2.", "2"),
        (winogrande, "1: does not fit. 2: fits. The answer is 2", "2"),
        (winogrande, "The correct answer is: option 1.", "1"),
        (winogrande, "The answer is not clear, 12 or 1.5", None),
        (hellaswag, "3.", "3"),
        (hellaswag, "Ending 0", "0"),
        (boolq, "True", "true"),
        (boolq, "false.", "false"),
        (boolq, "No.", "false"),
        (boolq, "Yes, in 1990.", "true"),
        (boolq, "There is no doubt that this is true", "true"),
        (boolq, "It is true in most cases, but the answer is **false**", "false"),
        (boolq, "unclear", None),
        (boolq, "", None),
    ],
)
def test_read(task, output, read):
    assert task.read(output) == read
    for gold in task.labels:
        assert task.score(ex(gold), output) is (read == gold)
        assert task.feedback(ex(gold), output, "stop").startswith(
            "Correct" if read == gold else "Wrong"
        )


def test_official_scorers_keep_their_faults():
    assert winogrande.score_official(ex("1"), " 1. garage")
    assert not winogrande.score_official(ex("1"), "Option 1")
    assert boolq.score_official(ex("true"), "True")
    assert boolq.score_official(ex("true"), "False since 1990")
    assert not boolq.score_official(ex("true"), "I know it is true")


def test_splits_do_not_share_a_group(monkeypatch):
    rows = [Example(f"train-{i}", "", "1", "", f"g{i // 2}") for i in range(9000)]
    monkeypatch.setattr(choice.ChoiceTask, "_rows", lambda self, part, d: rows)
    splits = {s: winogrande.load(s) for s in ("opt_train", "opt_val", "dev")}
    assert [len(v) for v in splits.values()] == [500, 500, 3000]
    groups = [{e.group for e in v} for v in splits.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert splits["dev"] == winogrande.load("dev")
    with pytest.raises(ValueError, match="unknown split"):
        winogrande.load("train")


@pytest.mark.parametrize("task", [t for t in TASKS if t != "gsm8k"])
def test_configs_of_one_dataset_agree(task):
    """The arms of direction 01 are comparable only if searches and experiment match."""
    exp = load_experiment(f"configs/experiments/01_gepa_on_t2l_mistral_7b_{task}.yaml")
    arms = {a.name.rsplit("_seed", 1)[0]: a for a in exp.arms}
    for kind, arm in (("base", arms["a_base"]), ("t2l", arms["c_t2l"])):
        cfg = load_search(f"configs/searches/01_gepa_{kind}_mistral_7b_{task}.yaml")
        assert cfg.task == exp.task == task and cfg.sampling == exp.sampling
        assert (cfg.seed_instruction, cfg.description) == (arm.instruction, arm.description)
