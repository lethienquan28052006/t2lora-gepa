"""Adapter around the official benchmark loaders and their frozen splits."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import dspy

from .config import AppConfig

PAPER_SPLITS = {
    "aime_2025": {"train": 45, "val": 45, "test": 150},
    "livebench_math": {"train": 121, "val": 121, "test": 126},
    "ifbench": {"train": 150, "val": 300, "test": 294},
    "pupa": {"train": 111, "val": 111, "test": 221},
}
_MODULES = {
    "aime_2025": "gepa_artifact.benchmarks.AIME",
    "livebench_math": "gepa_artifact.benchmarks.livebench_math",
    "ifbench": "gepa_artifact.benchmarks.IFBench",
    "pupa": "gepa_artifact.benchmarks.papillon",
}
_LOADERS = {
    "livebench_math": "gepa_artifact.benchmarks.livebench_math.livebenchmath_data.load_dataset",
}


@dataclass
class BenchmarkBundle:
    name: str
    mode: str
    revision: str | None
    train: list[dspy.Example]
    val: list[dspy.Example]
    test: list[dspy.Example]
    program: dspy.Module
    metric: Callable
    metric_with_feedback: Callable
    feedback_fn_maps: list[dict] | None


def _tag_split(name: str, split: str, examples: list[dspy.Example]) -> list[dspy.Example]:
    tagged = []
    occurrences: dict[int, int] = {}
    occurrence_width = len(examples) // 5 if name == "aime_2025" and split == "test" else len(examples)
    for index, example in enumerate(examples):
        source_index = index % occurrence_width if occurrence_width else index
        occurrence = occurrences.get(source_index, 0)
        occurrences[source_index] = occurrence + 1
        copied = copy.deepcopy(example)
        input_keys = tuple(copied._input_keys or ())
        copied["_repro_id"] = f"{split}:{source_index:03d}:{occurrence}"
        copied = copied.with_inputs(*input_keys)
        tagged.append(copied)
    return tagged


def load_benchmark(name: str, config: AppConfig) -> BenchmarkBundle:
    module = importlib.import_module(_MODULES[name])
    meta = module.benchmark[0]
    revision = config.dataset_revisions.get(name)
    loader_patch = _LOADERS.get(name)
    if loader_patch:
        original = importlib.import_module(loader_patch.rsplit(".", 1)[0]).load_dataset

        def pinned_loader(*args, **kwargs):
            if revision:
                kwargs["revision"] = revision
            return original(*args, **kwargs)

        with patch(loader_patch, new=pinned_loader):
            dataset = meta.benchmark(dataset_mode=meta.dataset_mode)
    else:
        dataset = meta.benchmark(dataset_mode=meta.dataset_mode)

    splits = {
        split: _tag_split(name, split, list(getattr(dataset, f"{split}_set")))
        for split in ("train", "val", "test")
    }
    if config.mode == "smoke":
        splits = {
            split: examples[: config.smoke_examples_per_split]
            for split, examples in splits.items()
        }
    return BenchmarkBundle(
        name=name,
        mode=config.mode,
        revision=revision,
        **splits,
        program=copy.deepcopy(meta.program[0]),
        metric=meta.metric,
        metric_with_feedback=meta.metric_with_feedback,
        feedback_fn_maps=meta.feedback_fn_maps,
    )


def assert_paper_split(name: str, bundle: BenchmarkBundle) -> None:
    if bundle.mode != "paper":
        raise ValueError("Paper split sizes can only be asserted for paper-mode bundles")
    actual = {split: len(getattr(bundle, split)) for split in ("train", "val", "test")}
    expected = PAPER_SPLITS[name]
    if actual != expected:
        raise ValueError(f"Unexpected {name} split sizes: expected {expected}, got {actual}")


def example_hash(example: dspy.Example) -> str:
    serialized = json.dumps(
        example.toDict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def build_split_manifest(bundle: BenchmarkBundle) -> dict[str, Any]:
    return {
        "benchmark": bundle.name,
        "mode": bundle.mode,
        "revision": bundle.revision,
        "counts": {split: len(getattr(bundle, split)) for split in ("train", "val", "test")},
        "splits": {
            split: [
                {"id": example["_repro_id"], "sha256": example_hash(example)}
                for example in getattr(bundle, split)
            ]
            for split in ("train", "val", "test")
        },
    }
