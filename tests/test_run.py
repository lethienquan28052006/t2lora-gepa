import dataclasses
import json
import sys
import time
import types
from pathlib import Path

import httpx
import pytest

from t2lgepa import report
from t2lgepa.backends.base import BackendError, Generation
from t2lgepa.backends.vllm import VLLMBackend
from t2lgepa.checkpoint import AnswerLog, Paused, Stopper, fingerprint
from t2lgepa.config import ConfigError, load_experiment
from t2lgepa.run import finished_run, rescore, run
from t2lgepa.settings import Gpu, Settings
from t2lgepa.stats import paired_bootstrap
from t2lgepa.t2l import loras
from t2lgepa.t2l.generate import pin_models
from t2lgepa.tasks import gsm8k
from t2lgepa.tasks.gsm8k import Example

ROOT = Path(__file__).parents[1]


@pytest.fixture
def exp():
    return load_experiment(ROOT / "configs/experiments/00_reproduce_mistral_7b.yaml")


@pytest.fixture(autouse=True)
def data(monkeypatch):
    items = [Example(f"test-{i}", f"What is {i}?", f"#### {i}") for i in range(20)]
    monkeypatch.setattr(gsm8k, "_rows", lambda part, d: items)


def fake_adapters(exp, root, use_rslora=False):
    for arm in exp.arms:
        if arm.description:
            path = root / "adapters" / loras.adapter_name(exp, arm.description)
            path.mkdir(parents=True)
            (path / "adapter_config.json").write_text(json.dumps({"use_rslora": use_rslora}))
            (path / "t2l_job.json").write_text("{}")


class FakeServer:
    """vLLM where the base model gets even items right and every adapter gets all of them."""

    def __init__(self, base, fail_adapters=False):
        self.models, self.base, self.fail = {base}, base, fail_adapters
        self.answered = 0

    def __call__(self, request):
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        if path == "/version":
            return httpx.Response(200, json={"version": "0.test"})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": m} for m in self.models]})
        if path == "/v1/load_lora_adapter":
            self.models.add(body["lora_name"])
            return httpx.Response(200, text="ok")
        if path == "/v1/unload_lora_adapter":
            self.models.remove(body["lora_name"])
            return httpx.Response(200, text="ok")
        if body["model"] not in self.models or (self.fail and body["model"] != self.base):
            return httpx.Response(404, text="no such model")
        n = int(body["prompt"].split("What is ")[1].split("?")[0])
        right = body["model"] != self.base or n % 2 == 0
        self.answered += 1
        choice = {"text": f" It is {n if right else n + 1}.", "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice], "usage": {"completion_tokens": 5}})


def backend(exp, **kwargs):
    server = FakeServer(exp.model.model, **kwargs)
    return VLLMBackend(exp.model, ["http://a:1"], httpx.MockTransport(server), backoff_s=0)


def test_finished_run_is_recognised(exp, tmp_path, monkeypatch):
    fake_adapters(exp, tmp_path)
    assert not finished_run(exp, root=tmp_path)
    run(exp, limit=5, root=tmp_path, backend=backend(exp))
    assert not finished_run(exp, root=tmp_path)  # a smoke test is not the real run
    run(exp, root=tmp_path, backend=backend(exp))
    assert finished_run(exp, root=tmp_path) and finished_run(exp, 5, tmp_path)
    assert not finished_run(dataclasses.replace(exp, prefill="other"), root=tmp_path)
    items = [Example(f"test-{i}", f"What is {i}?", f"#### {i}") for i in range(30)]
    monkeypatch.setattr(gsm8k, "_rows", lambda part, d: items)
    assert not finished_run(exp, root=tmp_path)  # the split has grown


def test_rescore_uses_saved_answers(exp, tmp_path, monkeypatch):
    fake_adapters(exp, tmp_path)
    path = run(exp, root=tmp_path, backend=backend(exp))
    before = json.loads(path.read_text())
    rescore(tmp_path)
    after = json.loads(path.read_text())
    after.pop("rescored_commit")
    assert after == before
    monkeypatch.setattr(gsm8k, "score", lambda example, output: True)
    rescore(tmp_path)
    after = json.loads(path.read_text())
    assert after["groups"]["base"]["accuracy"] == 100
    assert after["groups"]["base"]["accuracy_official"] == 50
    assert after["groups"]["t2l"]["delta_vs_baseline"][0] == 0


def test_full_run_and_report(exp, tmp_path):
    fake_adapters(exp, tmp_path)
    summary = json.loads(run(exp, root=tmp_path, backend=backend(exp)).read_text())
    assert summary["n"] == 20 and summary["partial"] is False
    assert summary["groups"]["base"]["accuracy"] == 50
    t2l = summary["groups"]["t2l"]
    assert len(t2l["arms"]) == 3 and t2l["accuracy"] == 100
    assert t2l["delta_vs_baseline"][0] == 50
    assert summary["config"]["model"]["model"] == exp.model.model
    raw = tmp_path / "runs" / exp.name / summary["run_id"] / "base.jsonl"
    assert len(raw.read_text().splitlines()) == 20

    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{report.START}\nold\n{report.END}\nafter\n")
    report.update_readme(readme, tmp_path / "results")
    text = readme.read_text()
    assert text.startswith("before\n") and text.endswith("\nafter\n") and "old" not in text
    assert "+50.00 [" in text and "44.11" in text


def test_smoke_runs_stay_out_of_the_table(exp, tmp_path):
    fake_adapters(exp, tmp_path)
    run(exp, limit=5, root=tmp_path, backend=backend(exp))
    assert "Chưa có" in report.table(tmp_path / "results")


def test_failed_calls_abort_without_a_summary(exp, tmp_path):
    fake_adapters(exp, tmp_path)
    with pytest.raises(BackendError):
        run(exp, root=tmp_path, backend=backend(exp, fail_adapters=True))
    assert not (tmp_path / "results").exists()


def test_missing_or_wrongly_scaled_adapters_are_refused(exp, tmp_path):
    with pytest.raises(loras.AdapterError, match="does not exist"):
        run(exp, root=tmp_path, backend=backend(exp))
    fake_adapters(exp, tmp_path, use_rslora=True)
    with pytest.raises(loras.AdapterError, match="use_rslora=True"):
        run(exp, root=tmp_path, backend=backend(exp))


def test_adapter_name_depends_on_text_and_scaling(exp):
    other = dataclasses.replace(exp, lora_scaling="rslora")
    names = {loras.adapter_name(e, d) for e in (exp, other) for d in ("Solve A.", "Solve B.")}
    assert len(names) == 4
    assert loras.adapter_name(exp, "Solve A.\n") == loras.adapter_name(exp, "Solve A.")


FAKE_VENDOR = {
    "torch.py": """
import contextlib
long = "long"
class Device:
    def __init__(self, text):
        name, _, index = text.partition(":")
        self.type = name
        self.index = int(index) if index else None
device = Device
class Cuda:
    def current_device(self):
        return 0
    def set_per_process_memory_fraction(self, fraction, index):
        assert isinstance(index, int), index
        open("memory_fraction.txt", "w").write(f"{fraction} {index}")
cuda = Cuda()
no_grad = contextlib.nullcontext
load = lambda *a, **k: {"mixer.0.weight": 0, "heads.v_proj.weight": 0, "heads.v_proj.bias": 0, "heads.q_proj.weight": 0}
arange = lambda n, dtype, device: list(range(n))
""",
    "peft.py": """
import json, types
class PeftConfig:
    from_json_file = staticmethod(lambda p: json.load(open(p)))
get_peft_config = lambda raw: types.SimpleNamespace(**raw)
""",
    "hyper_llm_modulator/__init__.py": "",
    "hyper_llm_modulator/utils/__init__.py": """
embed_texts = lambda texts, *rest: texts[0]
get_layers = lambda model: [0, 1]
""",
    "hyper_llm_modulator/utils/model_loading.py": "AutoModel = AutoModelForCausalLM = AutoTokenizer = 1",
    "hyper_llm_modulator/hyper_modulator.py": """
import json, os
class Emb(str):
    detach = lambda self: self
class Hyper:
    module_to_int = {"q_proj": 0, "v_proj": 1}
    task_encoder = staticmethod(lambda emb: {"encoded_task_emb": Emb(emb)})
    gen_lora = staticmethod(lambda layers, emb: {"order": Hyper.module_to_int})
def get_model_and_tokenizer(use_flash_attn=True):
    assert not use_flash_attn
    return "model"
def load_hypermod_checkpoint(path, device):
    assert os.path.exists(path)
    return None, Hyper, get_model_and_tokenizer(), None, None, None, None, None
def save_lora(state, cfg, out):
    os.makedirs(out)
    json.dump(vars(cfg), open(out + "/adapter_config.json", "w"))
    json.dump(state, open(out + "/state.json", "w"))
""",
}


def test_generate_missing_runs_the_script_in_the_vendor_folder(exp, tmp_path, monkeypatch):
    """The real script, with stand-ins for torch, peft and the T2L package."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loras, "ensure_base_model", lambda cfg, settings: tmp_path)
    settings = Settings(weights_dir=tmp_path / "w", t2l_python=sys.executable)
    for name, code in FAKE_VENDOR.items():
        path = tmp_path / "vendor/text-to-lora/src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    checkpoint = tmp_path / "w" / exp.model.t2l_checkpoint
    checkpoint.mkdir(parents=True)
    (checkpoint / "hypermod.pt").write_text("")
    (checkpoint / "adapter_config.json").write_text('{"use_rslora": true}')
    (checkpoint / "args.yaml").write_text(f"model_dir: {exp.model.model}/")

    assert loras.generate_missing(exp, settings, device="cpu") == 3
    for arm in exp.arms[1:]:
        path = loras.adapter_path(exp, arm.description)  # also checks the scaling
        assert json.loads((path / "t2l_job.json").read_text())["description"] == arm.description
        # numbered as in the checkpoint, not as the current process happened to order them
        assert json.loads((path / "state.json").read_text())["order"] == {"v_proj": 0, "q_proj": 1}
    assert loras.generate_missing(exp, settings, device="cpu") == 0


def test_generate_missing_limits_memory_on_an_indexed_gpu(exp, tmp_path, monkeypatch):
    """torch 2.4 rejects torch.device("cuda") for set_per_process_memory_fraction."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loras, "ensure_base_model", lambda cfg, settings: tmp_path)
    monkeypatch.setattr(loras, "memory_fraction", lambda gpu: 0.25)
    settings = Settings(
        weights_dir=tmp_path / "w",
        t2l_python=sys.executable,
        gpus=(Gpu("6", 20),),
    )
    for name, code in FAKE_VENDOR.items():
        path = tmp_path / "vendor/text-to-lora/src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    checkpoint = tmp_path / "w" / exp.model.t2l_checkpoint
    checkpoint.mkdir(parents=True)
    (checkpoint / "hypermod.pt").write_text("")
    (checkpoint / "adapter_config.json").write_text('{"use_rslora": true}')
    (checkpoint / "args.yaml").write_text(f"model_dir: {exp.model.model}/")

    assert loras.generate_missing(exp, settings, device="cuda") == 3
    assert (tmp_path / "vendor/text-to-lora/memory_fraction.txt").read_text() == "0.25 0"


def test_doc_to_lora_has_its_own_script_folder_and_python(exp, tmp_path, monkeypatch):
    d2l = load_experiment(ROOT / "configs/experiments/05_d2l_instruction_qwen3_4b_boolq.yaml")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loras, "ensure_base_model", lambda cfg, settings: tmp_path / "qwen")
    monkeypatch.setattr(loras, "ensure_d2l_checkpoint", lambda cfg, settings: tmp_path / "d2l.bin")
    (tmp_path / "vendor/doc-to-lora/src").mkdir(parents=True)
    calls = []

    def fake_run(command, cwd, **_):
        jobs = json.loads(Path(command[command.index("--jobs") + 1]).read_text())
        calls.append((command, cwd, jobs))
        return types.SimpleNamespace(returncode=0)

    with pytest.raises(loras.AdapterError, match="missing/python not found"):
        loras.generate_missing(d2l, Settings(d2l_python="missing/python"), device="cpu")
    monkeypatch.setattr(loras.subprocess, "run", fake_run)
    assert loras.generate_missing(d2l, Settings(d2l_python=sys.executable), device="cpu") == 5
    command, cwd, jobs = calls[0]
    assert command[0] == sys.executable and command[1].endswith("t2l/generate_d2l.py")
    assert str(cwd) == "vendor/doc-to-lora" and str(tmp_path / "d2l.bin") in command
    assert jobs[0]["description"] == d2l.arms[1].instruction
    names = {loras.adapter_name(d2l, a.description) for a in d2l.arms if a.description}
    assert len(names) == 5 and all(n.startswith("d2l_") for n in names)
    with pytest.raises(ConfigError, match="fixed scale"):
        dataclasses.replace(d2l, lora_scaling="rslora")


def test_settings_added_later_do_not_invalidate_finished_runs():
    exp = load_experiment(ROOT / "configs/experiments/02_description_test_mistral_7b.yaml")
    assert fingerprint(exp, limit=None) == "7f99ff8f1f4e8cfc"


def test_t2l_loads_the_pinned_versions():
    calls = []

    class Auto:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))

    module = types.SimpleNamespace(AutoModel=Auto, AutoModelForCausalLM=Auto, AutoTokenizer=Auto)
    pin_models(module, {"org/a": {"revision": "abc"}, "org/b": {"path": "/disk/b"}})
    module.AutoModel.from_pretrained(pretrained_model_name_or_path="org/a/", device_map="cpu")
    module.AutoTokenizer.from_pretrained("org/b", padding_side="left")
    module.AutoTokenizer.from_pretrained("org/c")
    assert calls == [
        ("org/a/", {"device_map": "cpu", "revision": "abc"}),
        ("/disk/b", {"padding_side": "left"}),
        ("org/c", {}),
    ]


class StopAfter(Stopper):
    """Fires once `count` answers were given."""

    def __init__(self, server, count):
        super().__init__()
        self.server, self.count = server, count

    def __call__(self):
        return self.server.answered >= self.count


def slow_backend(exp, server):
    def handler(request):
        time.sleep(0.003)
        return server(request)

    model = dataclasses.replace(exp.model, concurrency=2)
    return VLLMBackend(model, ["http://a:1"], httpx.MockTransport(handler), backoff_s=0)


def test_stopped_run_continues_without_asking_twice(exp, tmp_path):
    fake_adapters(exp, tmp_path)
    server = FakeServer(exp.model.model)
    with pytest.raises(Paused):  # in the middle of the second arm
        run(exp, root=tmp_path, backend=slow_backend(exp, server), stop=StopAfter(server, 27))
    assert not (tmp_path / "results").exists()
    assert server.models == {exp.model.model}
    done = server.answered
    assert 27 <= done < 35
    resumed = json.loads(run(exp, root=tmp_path, backend=slow_backend(exp, server)).read_text())
    assert server.answered == 80
    assert len(resumed["sessions"]) == 2 and resumed["n"] == 20

    other = tmp_path / "uninterrupted"
    fake_adapters(exp, other)
    whole = json.loads(run(exp, root=other, backend=backend(exp)).read_text())
    assert resumed["groups"] == whole["groups"]
    # finished, so the next start is a new run
    run(exp, root=tmp_path, backend=slow_backend(exp, server))
    assert server.answered == 160


def test_fresh_and_changed_configs_never_reuse_answers(exp, tmp_path):
    fake_adapters(exp, tmp_path)

    def pause(**kwargs):
        server = FakeServer(exp.model.model)
        with pytest.raises(Paused):
            run(exp, root=tmp_path, backend=slow_backend(exp, server),
                stop=StopAfter(server, 5), **kwargs)  # fmt: skip

    pause()
    changed = dataclasses.replace(exp, prefill="")
    with pytest.raises(ConfigError, match="--fresh"):
        run(changed, root=tmp_path, backend=backend(exp))
    # speed settings are not part of the experiment
    faster = dataclasses.replace(exp, model=dataclasses.replace(exp.model, concurrency=9))
    assert fingerprint(faster) == fingerprint(exp) != fingerprint(changed)

    pause(fresh=True)
    server = FakeServer(exp.model.model)
    run(exp, root=tmp_path, backend=slow_backend(exp, server), fresh=True)
    assert server.answered == 80
    states = [json.loads(p.read_text())["status"] for p in tmp_path.glob("runs/*/*/state.json")]
    assert sorted(states) == ["abandoned", "abandoned", "done"]


def test_answer_log_survives_a_crash_and_odd_characters(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AnswerLog(path)
    log.add("é", Generation("line\u2028sep\x85 and ñ\n", "stop", 3))
    with pytest.raises(ConfigError, match="another process"):
        AnswerLog(path)
    log.close()
    with path.open("a") as handle:
        handle.write('{"key": "b", "text": "cut')
    log = AnswerLog(path)
    assert list(log.answers) == ["é"] and log.answers["é"].text == "line\u2028sep\x85 and ñ\n"
    log.add("c", Generation("x", "stop", 1))
    log.close()
    log = AnswerLog(path)
    assert list(log.answers) == ["é", "c"]
    log.close()


def test_time_limit():
    now = [0.0]
    stop = Stopper(2, clock=lambda: now[0])
    assert not stop()
    now[0] = 7200
    with pytest.raises(Paused, match="time limit"):
        stop.check()


def test_paired_bootstrap():
    mean, low, high = paired_bootstrap([1, 1, 0, 1] * 50, [1, 0, 0, 0] * 50)
    assert mean == 0.5 and 0.4 < low < 0.5 < high < 0.6
    assert paired_bootstrap([1, 0], [1, 0]) == (0, 0, 0)
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 0])
