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
        (winogrande, "Option 1 is too large, so it must be 2.", None),
        # real answers of Mistral-7B
        (winogrande, "Based on this, option 1 (phone) would be the correct answer. Not 2", "1"),
        (winogrande, "The correct answer is:\n\nOption 2: Felicia\n\nOption 1 is Monica.", "2"),
        (winogrande, "Therefore, the correct answer is `1: vinegar`. The other", "1"),
        (winogrande, "It is not possible to determine which option is correct. Option 2 ...", None),
        (hellaswag, "I cannot determine which ending (0, 1, 2, 3) is correct.", None),
        (hellaswag, "None of the given endings (0, 1, 2, 3) are correct.", None),
        (hellaswag, "1 or 2. The passages do not mention it.", None),
        (hellaswag, "Therefore, the correct answer is 0, 1, or 2 based on the passage.", None),
        (hellaswag, "The correct ending is 0: Add 2 cups of flour.", "0"),
        (hellaswag, "The correct answer is 4.", None),
        (hellaswag, "She adds 2 cups.", None),
        (hellaswag, "The man leaves.\n\n3", "3"),
        (boolq, "The singular they is not true or false.", None),
        (boolq, "Michigan was a state with no war.", None),
        (boolq, "The claim is not entirely true.", "false"),
        (boolq, "True. It is no longer false that", "true"),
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


def test_code_words_count_only_alone():
    read = TASKS["boolq_codes"].read
    assert read("ZEBRA") == "ZEBRA" and read("**Maple**.") == "MAPLE"
    assert read("Yes") is None and read("ZEBRA or MAPLE") is None and read("zebras") is None
    row = {"passage": "P.", "question": "is it", "answer": True}
    example = choice._boolq_codes("a", row)
    assert example.gold == "ZEBRA" and "true" not in example.question
    assert example.group == choice._boolq("a", row).group  # so both have the same splits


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


@pytest.mark.parametrize("task", ["boolq", "hellaswag", "winogrande"])
def test_configs_of_one_dataset_agree(task):
    """The arms of direction 01 are comparable only if searches and experiment match."""
    exp = load_experiment(f"configs/experiments/01_gepa_on_t2l_mistral_7b_{task}.yaml")
    arms = {a.name.rsplit("_seed", 1)[0]: a for a in exp.arms}
    for kind, arm in (("base", arms["a_base"]), ("t2l", arms["c_t2l"])):
        cfg = load_search(f"configs/searches/01_gepa_{kind}_mistral_7b_{task}.yaml")
        assert cfg.task == exp.task == task and cfg.sampling == exp.sampling
        writer = cfg.reflection_model  # self-hosted: the same weights, on the same servers
        assert (writer.backend, writer.model) == ("vllm", cfg.model.model)
        assert writer.revision == cfg.model.revision
        assert (cfg.seed_instruction, cfg.description) == (arm.instruction, arm.description)
    quick = load_experiment(f"configs/experiments/01_prompt_test_mistral_7b_{task}.yaml")
    assert (quick.task, quick.split, quick.sampling) == (task, exp.split, exp.sampling)
    test = {a.name: a for a in quick.arms}
    assert test["a_base"] == arms["a_base"] and test["c_t2l"] == arms["c_t2l"]
    assert test["a_prompt"].instruction == test["c_t2l_prompt"].instruction
    assert test["c_t2l_prompt"].description == test["c_t2l"].description


@pytest.mark.parametrize("task", sorted(TASKS))
def test_doc_to_lora_arms_get_the_text_of_the_prompt_arm(task):
    exp = load_experiment(f"configs/experiments/05_d2l_instruction_qwen3_4b_{task}.yaml")
    arms = {a.name: a for a in exp.arms}
    assert exp.task == task and exp.split == "dev"
    assert arms["prompt"].instruction == arms["d2l_right"].description
    assert not arms["d2l_right"].instruction and arms["prompt"].description is None
    wrong = [a.description for a in exp.arms if a.group == "d2l_wrong"]
    assert len(wrong) >= 3 and arms["d2l_right"].description not in wrong
