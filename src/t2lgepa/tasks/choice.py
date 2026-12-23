"""BoolQ, HellaSwag and WinoGrande: questions answered with one label.

Prompts, data files and `score_official` follow the T2L evaluation code. The "test" split is the
official validation file, as in the T2L paper; the labels of the real test files are not public.
"""

from __future__ import annotations

import io
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from t2lgepa.tasks.data import fetch

# Taken from the official train file, in this order.
SPLIT_SIZES = {"opt_train": 500, "opt_val": 500, "dev": 3000}
SPLITS = (*SPLIT_SIZES, "test")
_SPLIT_SEED = 0


@dataclass(frozen=True)
class Example:
    id: str
    question: str  # the complete user message
    gold: str  # one of the task's labels
    gold_text: str  # what that label stands for, for GEPA's feedback
    group: str  # items about the same text; never spread over two splits


_BOOL = {"true": "true", "yes": "true", "false": "false", "no": "false"}


@dataclass(frozen=True)
class ChoiceTask:
    name: str
    labels: tuple[str, ...]
    url: str  # with {part}: "train" or "validation"
    sha256: dict[str, str]
    convert: Callable[[str, dict], Example]
    official: Callable[[str, str], bool]  # (gold, output) -> correct

    def _rows(self, part: str, data_dir: Path) -> list[Example]:
        path = data_dir / self.name / f"{part}.parquet"
        content = fetch(path, self.url.format(part=part), self.sha256[part])
        rows = pq.read_table(io.BytesIO(content)).to_pylist()
        return [self.convert(f"{part}-{i}", row) for i, row in enumerate(rows)]

    def load(self, split: str, data_dir: str | Path = "data") -> list[Example]:
        if split == "test":
            return self._rows("validation", Path(data_dir))
        if split not in SPLIT_SIZES:
            raise ValueError(f"unknown split {split!r}; available: {SPLITS}")
        groups: dict[str, list[Example]] = {}
        for example in self._rows("train", Path(data_dir)):
            groups.setdefault(example.group, []).append(example)
        order = list(groups.values())
        random.Random(_SPLIT_SEED).shuffle(order)
        remaining = iter(order)
        for name, size in SPLIT_SIZES.items():
            rows: list[Example] = []
            while len(rows) < size:
                rows += next(remaining)
            if name == split:
                return rows[:size]
        raise AssertionError("unreachable")

    def prompt(self, example: Example) -> str:
        return example.question

    def score_official(self, example: Example, output: str) -> bool:
        """The T2L repo's scorer, kept as is to compare with its published numbers."""
        return self.official(example.gold, output)

    def score(self, example: Example, output: str) -> bool:
        return self.read(output) == example.gold

    def read(self, output: str) -> str | None:
        """The label an answer gives, whether it is bare, explained, or at the end of reasoning."""
        words = _BOOL if self.labels == ("true", "false") else {x: x for x in self.labels}
        label = rf"[\s*`'\"(\[]*(?:(?:option|ending|choice|number)\s+)?[\s*`'\"(\[]*({'|'.join(words)})\b(?!\.\d)"
        text = output.strip().lower()
        stated = re.findall(rf"\b(?:answer|option|ending|choice)(?:\s+is|\s*:)\s*:?{label}", text)
        if stated:
            return words[stated[-1]]
        # Alone at the start: "1", "Option 1: garage", but not "Option 1 is wrong".
        if first := re.match(rf"{label}(?=\s*(?:[^\w\s]|\n|$))", text):
            return words[first.group(1)]
        found = re.findall(rf"(?<![\w.,-])({'|'.join(words)})\b(?!\.\d)", text)
        # "no" and "yes" are ordinary words, so they count only without a true or false.
        found = [w for w in found if w in self.labels] or found
        return words[found[-1]] if found else None

    def feedback(self, example: Example, output: str, finish_reason: str) -> str:
        """What GEPA's reflection LLM is told about one answer."""
        gold = f"`{example.gold}`" + (f" ({example.gold_text})" if example.gold_text else "")
        read = self.read(output)
        if read == example.gold:
            return f"Correct. The answer is {gold}."
        if read is not None:
            return f"Wrong: the answer given is `{read}`, but the correct answer is {gold}."
        problem = "no answer could be found in the output"
        if finish_reason == "length":
            problem = "the answer was cut off at the length limit before it was finished"
        options = ", ".join(f"`{x}`" for x in self.labels)
        return f"Wrong: {problem}. It must state one of {options}. The correct answer is {gold}."


def _official_choice(gold: str, output: str) -> bool:
    """Only the first character counts, so "Option 1" is marked wrong."""
    return output.strip().strip(":`'\"(.) ").lower()[:1] == gold


def _official_bool(gold: str, output: str) -> bool:
    """Looks for these strings anywhere, so "not true" or a year such as 1990 is misread."""
    text = output.lower()
    for found, value in (("1", "true"), ("0", "false"), ("yes", "true"), ("no", "false"),
                         ("true", "true"), ("false", "false"), ("positive", "true"),
                         ("negative", "false"), ("valid", "true")):  # fmt: skip
        if found in text:
            return value == gold
    return False


def _boolq(id: str, row: dict) -> Example:
    question = (
        f"{row['passage']}\n\nQuestion: {row['question']}?\n\n"
        "Please answer with either `true` or `false` without any explanation."
    )
    return Example(id, question, "true" if row["answer"] else "false", "", row["passage"])


def _hellaswag(id: str, row: dict) -> Example:
    endings = "\n".join(f"{i}: {ending}" for i, ending in enumerate(row["endings"]))
    question = (
        "You are provided with an incomplete passage below as well as 4 choices of continuation "
        "with only one of them being the correct ending. "
        "Treat the endings as being labelled 0, 1, 2, 3 in order.\n\n"
        f"Passage: {row['ctx']}\n\n{endings}\n\n"
        "You must respond with the only number corresponding to the correct ending (0,1,2,3) for "
        "the passage without any explanation."
    )
    gold = row["label"]
    return Example(id, question, gold, row["endings"][int(gold)].strip(), row["source_id"])


def _winogrande(id: str, row: dict) -> Example:
    question = (
        f"Given the following situation:\n\n{row['sentence']}\n\nWhich option is correct?\n\n"
        f"Option 1: {row['option1']}\n\nOption 2: {row['option2']}\n\n"
        "You must respond with either `1` or `2` without any explanation."
    )
    gold = row["answer"]
    # Sentences come in pairs that differ in a few words and share their two options.
    group = "|".join(sorted((row["option1"].lower(), row["option2"].lower())))
    return Example(id, question, gold, row[f"option{gold}"], group)


_HF = "https://huggingface.co/datasets/{}/resolve/{}/{}-00000-of-00001.parquet"

boolq = ChoiceTask(
    name="boolq",
    labels=("true", "false"),
    url=_HF.format("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", "data/{part}"),
    sha256={
        "train": "4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623",
        "validation": "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
    },
    convert=_boolq,
    official=_official_bool,
)
hellaswag = ChoiceTask(
    name="hellaswag",
    labels=("0", "1", "2", "3"),
    url=_HF.format("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/{part}"),
    sha256={
        "train": "cacb12587faa63d7f723a72d61d12bfa94b140446f5a6a0a2e1c6906ab88bf02",
        "validation": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    },
    convert=_hellaswag,
    official=_official_choice,
)
winogrande = ChoiceTask(
    name="winogrande",
    labels=("1", "2"),
    url=_HF.format(
        "allenai/winogrande",
        "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "winogrande_debiased/{part}",
    ),
    sha256={
        "train": "b69a6e9c13a64d33d482ab201e6cfdd90740febe3b986ab641bdd33a98d7ead3",
        "validation": "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
    },
    convert=_winogrande,
    official=_official_choice,
)
