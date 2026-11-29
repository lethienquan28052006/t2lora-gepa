from pathlib import Path

import dspy
import pytest
import yaml

from gepa_repro.config import load_config
from gepa_repro.datasets import (
    assert_paper_split,
    build_split_manifest,
    load_benchmark,
)

EXPECTED_PAPER_SPLITS = {
    "aime_2025": (45, 45, 150),
    "livebench_math": (121, 121, 126),
    "ifbench": (150, 300, 294),
    "pupa": (111, 111, 221),
}


def make_config(tmp_path: Path, benchmark: str, mode: str = "paper"):
    path = tmp_path / f"{benchmark}-{mode}.yaml"
    path.write_text(yaml.safe_dump({
        "run_name": "splits",
        "mode": mode,
        "benchmarks": [benchmark],
        "llm": {"model": "served-model"},
        "dataset_revisions": {"livebench_math": "frozen-livebench-revision"},
    }))
    return load_config(path, environ={})


def aime_rows(kind: str, count: int):
    return [
        {
            "problem": f"problem-{kind}-{index}",
            "solution": f"solution-{index}",
            "answer": index,
        }
        for index in range(count)
    ]


def fake_hf_loader(monkeypatch, benchmark: str, calls: list):
    def fake_load_dataset(name, *args, **kwargs):
        calls.append((name, kwargs))
        if name == "AI-MO/aimo-validation-aime":
            return {"train": aime_rows("validation", 90)}
        if name == "MathArena/aime_2025":
            return {"train": aime_rows("test", 30)}
        if name == "livebench/math":
            return {"test": [
                {
                    "question_id": f"live-{index}",
                    "turns": [f"question-{index}"],
                    "ground_truth": str(index),
                    "task": "olympiad",
                    "category": "math",
                }
                for index in range(368)
            ]}
        if name == "Columbia-NLP/PUPA":
            config = args[0]
            count = 443 if config == "pupa_new" else 0
            return {"train": [
                {
                    "user_query": f"query-{index}",
                    "target_response": f"target-{index}",
                    "pii_units": f"pii-{index}",
                }
                for index in range(count)
            ]}
        raise AssertionError(name)

    targets = {
        "aime_2025": "gepa_artifact.benchmarks.AIME.AIME_data.load_dataset",
        "livebench_math": "gepa_artifact.benchmarks.livebench_math.livebenchmath_data.load_dataset",
        "pupa": "gepa_artifact.benchmarks.papillon.papillon_data.load_dataset",
    }
    if benchmark in targets:
        monkeypatch.setattr(targets[benchmark], fake_load_dataset)


@pytest.mark.parametrize("benchmark", EXPECTED_PAPER_SPLITS)
def test_official_loaders_produce_the_paper_split_sizes(tmp_path, monkeypatch, benchmark):
    calls = []
    fake_hf_loader(monkeypatch, benchmark, calls)

    bundle = load_benchmark(benchmark, make_config(tmp_path, benchmark))

    counts = tuple(len(getattr(bundle, split)) for split in ("train", "val", "test"))
    assert counts == EXPECTED_PAPER_SPLITS[benchmark]
    assert_paper_split(benchmark, bundle)
    assert bundle.metric is not None
    assert bundle.metric_with_feedback is not None
    assert bundle.program is not None


def test_livebench_loader_uses_the_pinned_revision(tmp_path, monkeypatch):
    calls = []
    fake_hf_loader(monkeypatch, "livebench_math", calls)

    load_benchmark("livebench_math", make_config(tmp_path, "livebench_math"))

    assert calls == [("livebench/math", {"revision": "frozen-livebench-revision"})]


def test_aime_repeated_evaluation_occurrences_have_stable_unique_ids(tmp_path, monkeypatch):
    fake_hf_loader(monkeypatch, "aime_2025", [])

    first = load_benchmark("aime_2025", make_config(tmp_path, "aime_2025"))
    second = load_benchmark("aime_2025", make_config(tmp_path, "aime_2025"))

    ids = [example["_repro_id"] for example in first.test]
    assert len(ids) == len(set(ids)) == 150
    assert ids == [example["_repro_id"] for example in second.test]
    assert ids[0] == "test:000:0"
    assert ids[30] == "test:000:1"
    assert ids[31] == "test:001:1"
    assert len({id(example) for example in first.test}) == 150


def test_split_ids_do_not_overlap_and_manifest_hashes_resolved_examples(tmp_path, monkeypatch):
    fake_hf_loader(monkeypatch, "aime_2025", [])
    bundle = load_benchmark("aime_2025", make_config(tmp_path, "aime_2025"))

    manifest = build_split_manifest(bundle)

    all_ids = [item["id"] for split in manifest["splits"].values() for item in split]
    assert len(all_ids) == len(set(all_ids))
    assert manifest["counts"] == {"train": 45, "val": 45, "test": 150}
    assert all(len(item["sha256"]) == 64 for split in manifest["splits"].values() for item in split)
    assert build_split_manifest(bundle) == manifest
    assert "answer" not in bundle.train[0].inputs()


def test_smoke_mode_caps_each_split_after_the_official_split(tmp_path, monkeypatch):
    fake_hf_loader(monkeypatch, "aime_2025", [])

    bundle = load_benchmark("aime_2025", make_config(tmp_path, "aime_2025", mode="smoke"))

    assert (len(bundle.train), len(bundle.val), len(bundle.test)) == (2, 2, 2)
    with pytest.raises(ValueError, match="paper"):
        assert_paper_split("aime_2025", bundle)


def test_example_inputs_remain_unchanged_when_adding_ids(tmp_path, monkeypatch):
    fake_hf_loader(monkeypatch, "aime_2025", [])

    bundle = load_benchmark("aime_2025", make_config(tmp_path, "aime_2025"))

    assert isinstance(bundle.train[0], dspy.Example)
    assert bundle.train[0].inputs().toDict() == {"problem": bundle.train[0]["problem"]}
