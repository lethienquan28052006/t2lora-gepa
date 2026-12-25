"""Runs the real gepa library against fake models."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from t2lgepa.backends.base import BackendError, Generation
from t2lgepa.checkpoint import Paused, Stopper
from t2lgepa.config import Arm, ConfigError, load_experiment, load_search
from t2lgepa.optimize import discard, finished, optimize
from t2lgepa.run import run, with_prompts
from t2lgepa.t2l import loras
from t2lgepa.tasks import gsm8k
from t2lgepa.tasks.gsm8k import Example

ROOT = Path(__file__).parents[1]
GOOD = "MAGIC: add carefully."


@pytest.fixture(autouse=True)
def data(monkeypatch):
    items = [Example(f"train-{i}", f"What is {i}?", f"It is.\n#### {i}") for i in range(3000)]
    monkeypatch.setattr(gsm8k, "_rows", lambda part, d: items)


def search(kind="t2l", **changes):
    cfg = load_search(ROOT / f"configs/searches/01_gepa_{kind}_mistral_7b.yaml")
    return replace(cfg, **{"budget": 1200, **changes})


def add_adapter(cfg, root):
    path = root / "adapters" / loras.adapter_name(cfg, cfg.description)
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text('{"use_rslora": false}')
    (path / "t2l_job.json").write_text("{}")


class Target:
    """Right on every third question, or on all of them when the instruction has the magic word."""

    def __init__(self, fail_after=None):
        self.calls, self.loaded, self.fail_after = [], [], fail_after

    def generate(self, requests, sampling, adapter=None):
        self.calls.append((len(requests), adapter))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise BackendError("server died")
        out = []
        for r in requests:
            n = int(r.user.split("What is ")[1].split("?")[0])
            right = "MAGIC" in r.system or n % 3 == 0
            out.append(Generation(f" It is {n if right else n + 1}.", "stop", 5))
        return out

    def stream(self, requests, sampling, adapter=None, stop=lambda: False):
        for i, request in enumerate(requests):
            if stop():
                return
            yield i, self.generate([request], sampling, adapter)[0]

    def load_adapter(self, name, path):
        self.loaded.append(name)

    def unload_adapter(self, name):
        self.loaded.remove(name)

    def version(self):
        return "test"


class Writer:
    def __init__(self, text=f"```\n{GOOD}\n```", finish="stop"):
        self.prompts, self.seeds, self.text, self.finish = [], [], text, finish

    def generate(self, requests, sampling, adapter=None):
        self.prompts.append(requests[0].user)
        self.seeds.append(sampling.seed)
        if self.text is None:
            raise BackendError("no quota")
        return [Generation(self.text, self.finish, 5)]


def test_finds_the_better_instruction_with_the_adapter_attached(tmp_path):
    cfg, target, writer = search(), Target(), Writer()
    add_adapter(cfg, tmp_path)
    path = optimize(cfg, 1, root=tmp_path, backend=target, reflection_backend=writer)
    assert path == tmp_path / "prompts/01_gepa_t2l_mistral_7b/seed1.json"
    found = json.loads(path.read_text())
    assert found["best_instruction"] == GOOD and found["found_better_than_seed"]
    assert found["best_val_accuracy"] == 100 and 25 < found["seed_val_accuracy"] < 42
    name = loras.adapter_name(cfg, cfg.description)
    assert {adapter for _, adapter in target.calls} == {name}
    assert target.loaded == []
    # Answers GEPA asks for again come from the log.
    assert found["metric_calls"] >= sum(n for n, _ in target.calls) > 1000
    # The LLM saw the current instruction, the model's answers and the reference solutions.
    first = writer.prompts[0]
    assert cfg.seed_instruction in first and "Wrong: the last number is" in first
    assert "Reference solution" in first and "Let's think step by step. It is" in first
    asked = len(target.calls)
    assert optimize(cfg, 1, root=tmp_path, backend=target, reflection_backend=writer) == path
    assert len(target.calls) == asked
    with pytest.raises(ConfigError, match="--fresh"):
        optimize(replace(cfg, budget=9), 1, root=tmp_path, backend=target)


@pytest.mark.parametrize(
    "writer, message", [(Writer(None), "no quota"), (Writer("```\nMAG", "length"), "cut off")]
)
def test_reflection_failure_stops_the_search_and_saves_nothing(tmp_path, writer, message):
    target = Target()
    with pytest.raises(BackendError, match=message):
        optimize(search("base"), 0, root=tmp_path, backend=target, reflection_backend=writer)
    assert len(writer.prompts) == 10 and len(set(writer.seeds)) == 10
    assert not (tmp_path / "prompts").exists()


def test_target_failure_is_not_scored_as_wrong(tmp_path):
    cfg, target = search(), Target(fail_after=600)
    add_adapter(cfg, tmp_path)
    with pytest.raises(BackendError, match="server died"):
        optimize(cfg, 0, root=tmp_path, backend=target, reflection_backend=Writer())
    assert target.loaded == [] and not (tmp_path / "prompts").exists()


def test_overlong_instructions_are_rejected_without_calling_the_model(tmp_path):
    writer = Writer(f"```\nMAGIC {'x' * 7000}\n```")
    cfg = search("base", budget=600)
    path = optimize(cfg, 0, root=tmp_path, backend=Target(), reflection_backend=writer)
    assert json.loads(path.read_text())["best_instruction"] == cfg.seed_instruction


def test_smoke_run_is_kept_out_of_prompts(tmp_path):
    cfg = search("base")
    path = optimize(
        cfg, 0, smoke=True, root=tmp_path, backend=Target(), reflection_backend=Writer()
    )
    assert (
        path == tmp_path / "runs/gepa/01_gepa_base_mistral_7b/smoke-seed0/result.json"
        and not (tmp_path / "prompts").exists()
    )


class Variants(Writer):
    """A different text each time, so that the path of the search depends on every step."""

    def generate(self, requests, sampling, adapter=None):
        self.prompts.append(requests[0].user)
        self.seeds.append(sampling.seed)
        return [Generation(f"```\nLEVEL{sampling.seed % 97} try\n```", "stop", 5)]


class Graded(Target):
    """Better or worse depending on the LEVEL number in the instruction."""

    def generate(self, requests, sampling, adapter=None):
        self.calls.append((len(requests), adapter))
        out = []
        for r in requests:
            n = int(r.user.split("What is ")[1].split("?")[0])
            level = int(r.system.split("LEVEL")[1].split()[0]) if "LEVEL" in r.system else 30
            right = (n * 7919 + level) % 100 < level
            out.append(Generation(f" It is {n if right else n + 1}.", "stop", 5))
        return out


class StopAt(Stopper):
    def __init__(self, target, count):
        super().__init__()
        self.target, self.count = target, count

    def __call__(self):
        return len(self.target.calls) >= self.count


def test_stopped_search_continues_on_exactly_the_same_path(tmp_path):
    cfg = search("base", budget=3000)

    def result(root, target, writer, **kwargs):
        path = optimize(cfg, 0, root=root, backend=target, reflection_backend=writer, **kwargs)
        found = json.loads(path.read_text())
        return {k: found[k] for k in ("candidates", "metric_calls", "reflection_calls")}

    whole_target, whole_writer = Graded(), Variants()
    whole = result(tmp_path / "whole", whole_target, whole_writer)
    assert len(whole["candidates"]) > 2 and whole["reflection_calls"] > 5

    target, writer, pauses = Graded(), Variants(), 0
    while True:
        try:  # stops during the first validation, in mini-batches and in later validations
            stopped = result(
                tmp_path / "parts", target, writer, stop=StopAt(target, len(target.calls) + 333)
            )
            break
        except Paused:
            pauses += 1
    assert pauses >= 3
    assert stopped == whole
    assert len(target.calls) == len(whole_target.calls)
    assert writer.prompts == whole_writer.prompts and writer.seeds == whole_writer.seeds


def test_fresh_moves_the_old_search_aside(tmp_path):
    cfg = search("base", budget=600)
    path = optimize(cfg, 0, root=tmp_path, backend=Target(), reflection_backend=Writer())
    assert finished(cfg, 0, root=tmp_path) == path
    discard(cfg, 0, root=tmp_path)
    assert finished(cfg, 0, root=tmp_path) is None
    old = next(tmp_path.glob("runs/gepa/*/seed0.old-*"))
    assert (old / "seed0.json").exists() and (old / "answers.jsonl").exists()
    target = Target()
    optimize(cfg, 0, root=tmp_path, backend=target, reflection_backend=Writer())
    assert len(target.calls) > 500


def test_experiment_and_searches_agree():
    """Every arm must differ from its comparison only in what it is meant to test."""
    name = "mistral_7b"
    exp = load_experiment(ROOT / f"configs/experiments/01_gepa_on_t2l_{name}.yaml")
    searches = {k: load_search(ROOT / f"configs/searches/01_gepa_{k}_{name}.yaml")
                for k in ("base", "t2l")}  # fmt: skip
    arms = {a.name: a for a in exp.arms}
    assert len(arms) == 11
    for key, cfg in searches.items():
        assert cfg.name == f"01_gepa_{key}_{name}" and cfg.model == exp.model
        assert (cfg.sampling, cfg.prefill, cfg.lora_scaling) == (
            exp.sampling, exp.prefill, exp.lora_scaling)  # fmt: skip
        assert arms["a_base"].instruction == arms["c_t2l"].instruction == cfg.seed_instruction
    assert searches["base"].description is None
    assert replace(searches["base"], name="", description="") == replace(
        searches["t2l"], name="", description=""
    )
    assert (
        searches["t2l"].description
        == arms["c_t2l"].description
        == arms["d_t2l_gepa_seed0"].description
        == arms["e_t2l_base_prompt_seed2"].description
    )
    assert arms["b_gepa_seed1"].description is None
    assert arms["d_t2l_gepa_seed1"].prompt_file == f"prompts/01_gepa_t2l_{name}/seed1.json"
    assert arms["e_t2l_base_prompt_seed1"].prompt_file == arms["b_gepa_seed1"].prompt_file


def test_whole_direction_end_to_end(tmp_path):
    exp = load_experiment(ROOT / "configs/experiments/01_gepa_on_t2l_mistral_7b.yaml")
    with pytest.raises(ConfigError, match="t2lgepa optimize"):
        with_prompts(exp, tmp_path)
    add_adapter(search(), tmp_path)
    for kind in ("base", "t2l"):
        for seed in range(3):
            optimize(search(kind), seed, root=tmp_path, backend=Target(),
                     reflection_backend=Writer())  # fmt: skip
    summary = json.loads(run(exp, root=tmp_path, backend=Target()).read_text())
    assert summary["groups"]["d_t2l_gepa"]["accuracy"] == 100
    assert len(summary["groups"]["d_t2l_gepa"]["arms"]) == 3
    deltas = {(c["a"], c["b"]): c["delta"][0] for c in summary["comparisons"]}
    assert deltas["d_t2l_gepa", "b_gepa"] == 0 and deltas["d_t2l_gepa", "c_t2l"] > 50
    used = {a["name"]: a["instruction"] for a in summary["config"]["arms"]}
    assert used["d_t2l_gepa_seed0"] == GOOD
    with pytest.raises(ConfigError, match="another prefill"):
        with_prompts(replace(exp, prefill=""), tmp_path)


def test_bad_configs(tmp_path):
    with pytest.raises(ConfigError, match="not both"):
        Arm("x", instruction="a", prompt_file="b")
    raw = yaml.safe_load((ROOT / "configs/searches/01_gepa_base_mistral_7b.yaml").read_text())
    for key in ("model", "reflection_model"):
        raw[key] = str(ROOT / "configs/models/ollama_cloud.yaml")
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="prefill"):
        load_search(path)
