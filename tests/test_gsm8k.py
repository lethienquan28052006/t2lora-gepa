import pytest

from t2lgepa.tasks import gsm8k
from t2lgepa.tasks.gsm8k import Example


def example(gold):
    return Example("x", "q", f"Some 3+4=7 reasoning.\n#### {gold}")


@pytest.mark.parametrize(
    "gold, output, correct",
    [
        ("18", "She makes $18.", True),
        ("18", "18 dollars, so 9 * 2 = 18.00", True),
        ("1,200", "The total is 1200.", True),
        ("1200", "The total is $1,200.", True),
        ("1,200", "The total is 200.", False),
        ("-5", "The change is -5", True),
        ("-5", "It drops by $5, that is -$5.", True),
        ("7", "so 9-2=7", True),
        ("2", "it is 9-2", True),
        ("5", "between 3-5", True),
        ("5", "The answer is -5", False),
        ("0.5", "He has .5 left", True),
        ("18", "no idea", False),
    ],
)
def test_score(gold, output, correct):
    assert gsm8k.score(example(gold), output) is correct


def test_official_scorer_keeps_its_thousands_bug():
    assert gsm8k.score_official(example("1,200"), "it is 1,200")
    assert not gsm8k.score_official(example("1,200"), "it is 1200")


def test_splits_are_disjoint_and_stable(monkeypatch):
    monkeypatch.setattr(
        gsm8k, "_rows", lambda part, d: [Example(f"{part}-{i}", "", "") for i in range(7473)]
    )
    ids = {s: [e.id for e in gsm8k.load(s)] for s in ("opt_train", "opt_val", "dev")}
    assert [len(v) for v in ids.values()] == [500, 500, 3000]
    assert len({i for v in ids.values() for i in v}) == 4000
    assert ids["dev"] == [e.id for e in gsm8k.load("dev")]
    with pytest.raises(ValueError, match="unknown split"):
        gsm8k.load("train")


def test_corrupt_download_is_rejected(tmp_path):
    (tmp_path / "gsm8k").mkdir()
    (tmp_path / "gsm8k/test.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="corrupt"):
        gsm8k.load("test", tmp_path)
