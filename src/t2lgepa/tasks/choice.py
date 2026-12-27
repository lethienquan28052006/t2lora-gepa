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


_REFUSAL = re.compile(
    r"not (?:provide |contain |give |have )?(?:enough|sufficient)|cannot|can't|not possible"
    r"|impossible|unable|not clear|unclear|none of|neither|(?:both|all)\b[^.]* incorrect"
)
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
        """The label an answer commits to; None for a refusal or several labels.

        Labels in passing do not count ("none of the endings (0, 1, 2, 3)", "2 cups"), because a
        guess from those is sometimes right by luck.
        """
        boolean = self.labels == ("true", "false")
        words = _BOOL if boolean else {x: x for x in self.labels}
        one = "|".join(words)
        text = output.strip().lower().replace("’", "'")
        # "0, 1, or 2" and "true or false" name the choices and pick none.
        text = re.sub(rf"\b(?:{one})\b(?:\W{{1,4}}(?:(?:or|and)\W{{1,3}})?(?:option )?(?:{one})\b)+",
                      "_", text) if not boolean else re.sub(
                      r"\b(?:true|yes)\W{1,3}(?:or|/)?\W{0,3}(?:false|no)\b", "_", text)  # fmt: skip
        if boolean:
            text = re.sub(r"(?:\bnot|n't) (?:\w+ )?(true|false)\b",
                          lambda m: "false" if m[1] == "true" else "true", text)  # fmt: skip
        mark = r"[\s*`'\"(\[]*"
        noun = r"(?:option|ending|choice|number)"
        label = rf"{mark}(?:{noun}\s+)?{mark}({one})\b(?!\.\d)"
        be = r"(?:is|would be|should be|must be)"
        stated = [
            (m.start(), m[1])
            for pattern in (
                rf"\b(?:answer|{noun})(?:\s+{be}|\s*:)\s*:?{label}",
                # "option 1 (phone) would be the correct answer"
                (
                    rf"(?<![\w.,-])({one})\b[^\w.]{{0,3}}(?:\s*\([^)]*\))?\s+{be}\s+the\s+"
                    r"(?:\w+\s+)?(?:correct|best|right|answer)"
                ),
            )
            for m in re.finditer(pattern, text)
        ]
        if stated:
            return words[max(stated)[1]]
        # Alone at the start ("1", "Option 1: garage", not "Option 1 is wrong"), or as last line.
        if first := re.match(rf"{label}(?=\s*(?:[^\w\s]|\n|$))", text):
            return words[first[1]]
        if last := re.search(rf"\n{label}\W*$", text):
            return words[last[1]]
        if _REFUSAL.search(text):
            return None
        # Otherwise one label, named as such, in the last sentence that names any.
        named = (
            r"\b(true|false)\b" if boolean else rf"(?:\b{noun}\s+{mark}|[`*'\"])({one})\b(?!\.\d)"
        )
        for sentence in reversed(re.split(r"[.!?]\s+|\n+", text)):
            if found := set(re.findall(named, sentence)):
                every = found if boolean else set(re.findall(rf"\b({one})\b(?!\.\d)", sentence))
                return found.pop() if len(every) == 1 else None
        return None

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


@dataclass(frozen=True)
class CodeTask(ChoiceTask):
    """Answers are code words that the question does not mention, so only a model that got the rule
    (in its prompt or in its adapter) can be right. Measures whether an instruction arrives at all.
    """

    def read(self, output: str) -> str | None:
        found = {x for x in self.labels if re.search(rf"\b{x}\b", output, re.IGNORECASE)}
        return found.pop() if len(found) == 1 else None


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


def _boolq_codes(id: str, row: dict) -> Example:
    question = f"{row['passage']}\n\nQuestion: {row['question']}?"
    return Example(id, question, "ZEBRA" if row["answer"] else "MAPLE", "", row["passage"])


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
# The same questions and splits as boolq.
boolq_codes = CodeTask(
    name="boolq_codes",
    labels=("ZEBRA", "MAPLE"),
    url=boolq.url,
    sha256=boolq.sha256,
    convert=_boolq_codes,
    official=lambda gold, output: boolq_codes.read(output) == gold,  # not a T2L benchmark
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
