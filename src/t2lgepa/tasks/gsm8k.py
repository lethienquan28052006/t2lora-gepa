"""GSM8K: data, splits, prompt and scoring."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/{part}.jsonl"
)
_SHA256 = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
# Disjoint slices of the shuffled official train file. "test" is the untouched official test file.
_TRAIN_SPLITS = {"opt_train": (0, 500), "opt_val": (500, 1000), "dev": (1000, 2000)}
_SPLIT_SEED = 0
SPLITS = (*_TRAIN_SPLITS, "test")


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    solution: str  # reference reasoning, the source of GEPA's textual feedback


def _rows(part: str, data_dir: Path) -> list[Example]:
    path = data_dir / "gsm8k" / f"{part}.jsonl"
    if not path.exists():
        resp = httpx.get(_URL.format(part=part), timeout=60, follow_redirects=True)
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != _SHA256[part]:
        raise ValueError(f"{path} is corrupt or not the expected version; delete it and retry")
    rows = [json.loads(line) for line in content.decode("utf-8").split("\n") if line.strip()]
    return [Example(f"{part}-{i}", r["question"], r["answer"]) for i, r in enumerate(rows)]


def load(split: str, data_dir: str | Path = "data") -> list[Example]:
    if split == "test":
        return _rows("test", Path(data_dir))
    if split not in _TRAIN_SPLITS:
        raise ValueError(f"unknown split {split!r}; available: {SPLITS}")
    rows = list(_rows("train", Path(data_dir)))
    random.Random(_SPLIT_SEED).shuffle(rows)
    start, stop = _TRAIN_SPLITS[split]
    return rows[start:stop]


def prompt(example: Example) -> str:
    """Official T2L evaluation prompt, trailing newlines included."""
    return f"Please answer the following question: {example.question}\n\n"


def _last_number_official(text: str) -> float | None:
    matches = re.findall(r"\d*\.?\d+", text)
    return float(matches[-1]) if matches else None


def score_official(example: Example, output: str) -> bool:
    """The T2L repo's scorer, kept as is to compare with its published numbers.

    It cuts numbers at the thousands separator ("1,200" becomes 200) in both the gold answer and
    the output, so a correct "1200" is marked wrong. Use `score` for our own conclusions.
    """
    gold = _last_number_official(example.solution)
    return gold is not None and int(gold) == _last_number_official(output)


_NUMBER = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")


def _last_number(text: str) -> float | None:
    matches = list(_NUMBER.finditer(text))
    if not matches:
        return None
    last = matches[-1]
    value = float(last.group().replace(",", ""))
    # A minus is a sign only when it does not follow an operand: "= -5" but not "9-5".
    before = text[: last.start()].removesuffix("$")
    negative = re.search(r"(?:^|[^\w)\]%.-])-$", before) is not None
    return -value if negative else value


def feedback(example: Example, output: str, finish_reason: str) -> str:
    """What GEPA's reflection LLM is told about one answer."""
    gold = example.solution.rpartition("####")[2].strip()
    if score(example, output):
        return f"Correct. The final answer is {gold}."
    if finish_reason == "length":
        problem = "The answer was cut off at the length limit before it was finished."
    else:
        problem = "The answer is graded by the last number it contains."
    read = _last_number(output)
    got = "no number was found" if read is None else f"the last number is {read:g}"
    return (
        f"Wrong: {got}, but the correct answer is {gold}. {problem}\n"
        f"Reference solution:\n{example.solution}"
    )


def score(example: Example, output: str) -> bool:
    """Last number of the output against the number after '####', thousands separators handled."""
    gold = _last_number(example.solution.rpartition("####")[2])
    if gold is None:
        raise ValueError(f"{example.id} has no gold answer")
    predicted = _last_number(output)
    return predicted is not None and abs(predicted - gold) < 1e-6
