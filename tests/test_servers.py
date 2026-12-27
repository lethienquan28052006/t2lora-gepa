"""Real processes, with a small HTTP server in place of vLLM."""

import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from t2lgepa import servers, settings
from t2lgepa.checkpoint import Paused, Stopper
from t2lgepa.config import ConfigError, load_model
from t2lgepa.settings import Gpu, Settings, load_settings, memory_fraction

ROOT = Path(__file__).parents[1]
CFG = load_model(ROOT / "configs/models/mistral_7b.yaml")

FAKE_VLLM = f"""#!{sys.executable}
import http.server, json, os, subprocess, sys, time
args = sys.argv
name = args[args.index("--served-model-name") + 1]
port = int(args[args.index("--port") + 1])
if os.environ["CUDA_VISIBLE_DEVICES"] == os.environ.get("BROKEN_GPU"):
    sys.exit("CUDA out of memory")
child = subprocess.Popen(["sleep", "600"])  # vLLM's engine is a child process too
open(args[0] + f".child{{os.environ['CUDA_VISIBLE_DEVICES']}}", "w").write(str(child.pid))
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({{"data": [{{"id": name}}]}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass
time.sleep(0.3)
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


@pytest.fixture
def machine(tmp_path, monkeypatch, unused_port):
    binary = tmp_path / "vllm"
    binary.write_text(FAKE_VLLM)
    binary.chmod(0o755)
    monkeypatch.setattr(settings, "gpu_memory", lambda gpu: (80.0, 79.0))
    monkeypatch.setattr(servers, "ensure_base_model", lambda cfg, s: tmp_path)
    return Settings(gpus=(Gpu("6", 20), Gpu("7", 40)), port=unused_port, vllm_bin=str(binary))


@pytest.fixture
def unused_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


def children(machine):
    return [int(p.read_text()) for p in Path(machine.vllm_bin).parent.glob("vllm.child*")]


def test_one_server_per_gpu_and_nothing_left_afterwards(machine, tmp_path):
    state = tmp_path / "state"
    with servers.running(CFG, machine, Stopper(), state) as urls:
        assert urls == [f"http://127.0.0.1:{machine.port + i}" for i in range(2)]
        pids = [s["pid"] for s in servers.recorded(state)] + children(machine)
        assert len(pids) == 4 and all(alive(p) for p in pids)
        with servers.running(CFG, machine, Stopper(), state) as again:  # reused, not stopped
            assert again == urls
        assert all(alive(p) for p in pids)
    time.sleep(0.2)
    assert not any(alive(p) for p in pids) and servers.recorded(state) == []


def test_servers_stop_when_the_experiment_fails_or_pauses(machine, tmp_path):
    for error in (RuntimeError, Paused, KeyboardInterrupt):
        with pytest.raises(error), servers.running(CFG, machine, Stopper(), tmp_path / "s"):
            pids = children(machine)
            raise error
        time.sleep(0.2)
        assert not any(alive(p) for p in pids)


def test_a_server_that_cannot_start_is_reported_and_the_other_stopped(
    machine, tmp_path, monkeypatch
):
    monkeypatch.setenv("BROKEN_GPU", "7")
    with (
        pytest.raises(servers.ServerError, match=r"GPU 7(.|\n)*out of memory"),
        servers.running(CFG, machine, Stopper(), tmp_path / "s"),
    ):
        pass
    time.sleep(0.2)
    assert not any(alive(p) for p in children(machine))


def test_running_servers_with_a_short_context_are_refused(machine, tmp_path):
    """GEPA's prompt writer reads more text than the experiments do."""
    writer = replace(CFG, max_model_len=16384)
    state = tmp_path / "s"
    with (
        servers.running(CFG, machine, Stopper(), state),
        pytest.raises(ConfigError, match="t2lgepa down"),
        servers.running(writer, machine, Stopper(), state),
    ):
        pass
    with (
        servers.running(writer, machine, Stopper(), state),
        servers.running(CFG, machine, Stopper(), state) as urls,
    ):
        assert len(urls) == 2


def test_running_servers_with_another_model_are_refused(machine, tmp_path):
    other = replace(CFG, model="org/other")
    with (
        servers.running(CFG, machine, Stopper(), tmp_path / "s"),
        pytest.raises(ConfigError, match="not org/other"),
        servers.running(other, machine, Stopper(), tmp_path / "s"),
    ):
        pass


def test_a_foreign_program_on_the_port_is_never_used(machine, tmp_path):
    command = [sys.executable, "-m", "http.server", str(machine.port), "--bind", "127.0.0.1"]
    other = subprocess.Popen(command, cwd=tmp_path, stderr=subprocess.DEVNULL)
    try:
        while servers._answers(f"http://127.0.0.1:{machine.port}") is None:
            time.sleep(0.05)
        with (
            pytest.raises(ConfigError, match="SERVER_PORT"),
            servers.running(CFG, machine, Stopper(), tmp_path / "s"),
        ):
            pass
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_plan_gives_each_gpu_its_own_limit(machine):
    first, second = servers.plan(CFG, machine, "/w")
    assert first["env"]["CUDA_VISIBLE_DEVICES"] == "6"
    assert second["env"]["CUDA_VISIBLE_DEVICES"] == "7"
    fractions = [
        s["command"][s["command"].index("--gpu-memory-utilization") + 1] for s in (first, second)
    ]
    assert fractions == ["0.25", "0.5"]
    assert first["env"]["VLLM_CACHE_ROOT"] != second["env"]["VLLM_CACHE_ROOT"]
    assert "127.0.0.1" in first["command"]
    (only,) = servers.plan(CFG, replace(machine, gpus=machine.gpus[1:]), "/w")
    assert only["env"]["CUDA_VISIBLE_DEVICES"] == "7" and only["url"] == first["url"]


def test_env_settings():
    env = {"GPUS": "6, 7", "GPU_MEMORY_GB": "20", "WEIGHTS_DIR": "/data/w", "MODEL_PATH": ""}
    s = load_settings(env)
    assert s.gpus == (Gpu("6", 20), Gpu("7", 20)) and s.hub == Path("/data/w/hub")
    assert s.model_path is None
    env["GPU_MEMORY_GB"] = "20,30"
    assert load_settings(env).gpus == (Gpu("6", 20), Gpu("7", 30))
    assert load_settings(env, only_gpus="7").gpus == (Gpu("7", 30),)
    with pytest.raises(ConfigError, match="no memory limit for GPU 5"):
        load_settings(env, only_gpus="5")
    with pytest.raises(ConfigError, match="3 values"):
        load_settings({**env, "GPU_MEMORY_GB": "1,2,3"})
    with pytest.raises(ConfigError, match="CUDA_VISIBLE_DEVICES"):
        load_settings({**env, "CUDA_VISIBLE_DEVICES": "0,1"})
    with pytest.raises(ConfigError, match=r"\.env"):
        load_settings({}).need_gpus()


def test_shipped_env_example_is_valid():
    from dotenv import dotenv_values

    s = load_settings(dotenv_values(ROOT / ".env.example"))
    assert s.gpus == (Gpu("6", 20), Gpu("7", 20)) and s.weights_dir == Path("weights")


def test_memory_limit_is_checked_against_the_card(monkeypatch):
    monkeypatch.setattr(settings, "gpu_memory", lambda gpu: (80.0, 15.0))
    with pytest.raises(ConfigError, match="only 15 GB free"):
        memory_fraction(Gpu("6", 20))
    with pytest.raises(ConfigError, match="does not fit"):
        memory_fraction(Gpu("6", 80))


def test_first_signal_pauses_second_interrupts():
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        stop = Stopper()
        stop.listen()
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1)
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)
