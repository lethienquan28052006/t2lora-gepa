"""Start and stop vLLM: one independent server per GPU, each with its own memory limit."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from t2lgepa.checkpoint import Stopper
from t2lgepa.config import ConfigError, ModelConfig
from t2lgepa.settings import Settings, gpu_env, memory_fraction
from t2lgepa.weights import ensure_base_model

STATE = Path("runs/servers")
START_TIMEOUT_S = 1800


class ServerError(RuntimeError):
    pass


def serve_command(
    cfg: ModelConfig, settings: Settings, weights: str | Path, port: int, fraction: float
) -> list[str]:
    return [
        settings.vllm_bin, "serve", str(weights), "--served-model-name", cfg.model,
        # Runtime adapter loading is unsafe on an open port.
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(cfg.max_model_len), "--seed", "42",
        "--generation-config", "vllm", "--gpu-memory-utilization", str(fraction),
        "--enable-lora", "--max-lora-rank", str(cfg.max_lora_rank),
    ]  # fmt: skip


def plan(cfg: ModelConfig, settings: Settings, weights: str | Path) -> list[dict]:
    if cfg.backend != "vllm":
        raise ConfigError("only vllm model configs can be served; start Ollama with `ollama serve`")
    servers = []
    for i, gpu in enumerate(settings.need_gpus()):
        port = settings.port + i
        command = serve_command(cfg, settings, weights, port, memory_fraction(gpu))
        # Separate compile caches: concurrent servers write the same files otherwise.
        cache = Path("runs/cache/vllm").resolve() / f"gpu{gpu.id}"
        env = {
            **gpu_env(gpu),
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VLLM_CACHE_ROOT": str(cache),
        }
        servers.append(
            {
                "gpu": gpu.id,
                "url": f"http://127.0.0.1:{port}",
                "command": command,
                "env": env,
                "max_model_len": cfg.max_model_len,
            }
        )
    return servers


def show(servers: list[dict]) -> str:
    return "\n".join(
        " ".join(f"{k}={v}" for k, v in s["env"].items()) + " " + shlex.join(s["command"])
        for s in servers
    )


def recorded(state: Path = STATE) -> list[dict]:
    """Servers this repo started that are still running."""
    file = state / "servers.json"
    return [s for s in json.loads(file.read_text()) if _is_ours(s["pid"])] if file.exists() else []


def _is_ours(pid: int) -> bool:
    try:  # the pid could belong to an unrelated process by now
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return b"serve" in words and b"--served-model-name" in words


def _answers(url: str) -> list[str] | None:
    """Names of the served models, or None when nothing listens yet."""
    try:
        reply = httpx.get(f"{url}/v1/models", timeout=10, trust_env=False)
        return [m["id"] for m in reply.json()["data"]] if reply.is_success else []
    except httpx.TransportError:
        return None
    except (ValueError, KeyError, TypeError):
        return []


def _wait_ready(servers: list[dict], model: str, stop: Stopper) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    waiting = list(servers)
    while waiting:
        stop.check()
        for server in list(waiting):
            if model in (_answers(server["url"]) or []):
                print(f"GPU {server['gpu']}: ready at {server['url']}", flush=True)
                waiting.remove(server)
            elif not _alive(server):
                raise ServerError(f"vLLM on GPU {server['gpu']} exited:\n{_tail(server['log'])}")
        if waiting and time.monotonic() > deadline:
            raise ServerError(f"vLLM not ready after {START_TIMEOUT_S} s, see {waiting[0]['log']}")
        if waiting:
            time.sleep(1)


def _alive(server: dict) -> bool:
    process = server.get("process")
    return process.poll() is None if process else _is_ours(server["pid"])


def _tail(log: str, lines: int = 25) -> str:
    return "\n".join(Path(log).read_text(errors="replace").splitlines()[-lines:])


def stop_servers(servers: list[dict], grace_s: float = 30) -> None:
    """vLLM starts child processes that hold the GPU, so the whole process group is stopped."""
    for server in servers:
        _signal(server["pid"], signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    for server in servers:
        while _alive(server) and time.monotonic() < deadline:
            time.sleep(0.2)
        _signal(server["pid"], signal.SIGKILL)
        if server.get("process"):
            server["process"].wait()
        print(f"GPU {server['gpu']}: server stopped", flush=True)


def _signal(group: int, sig: int) -> None:
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        pass


@contextmanager
def running(
    cfg: ModelConfig, settings: Settings, stop: Stopper, state: Path = STATE
) -> Iterator[list[str]]:
    """URLs of ready servers. Uses the ones already started by `t2lgepa serve`; otherwise starts
    them and always stops them again, also when the experiment fails or runs out of time."""
    servers = recorded(state)
    if servers:
        if any(s.get("max_model_len", 0) < cfg.max_model_len for s in servers):
            raise ConfigError(
                f"the running servers have a context shorter than {cfg.max_model_len} tokens; "
                "stop them with `t2lgepa down` and run this again"
            )
        for server in servers:
            names = _answers(server["url"])
            if names and cfg.model not in names:
                raise ConfigError(
                    f"the running servers have {names[0]}, not {cfg.model}; stop them with "
                    "`t2lgepa down` and run this again"
                )
        print(f"using running servers on GPU {', '.join(s['gpu'] for s in servers)}", flush=True)
        _wait_ready(servers, cfg.model, stop)
        yield [s["url"] for s in servers]
        return

    if not os.path.exists(settings.vllm_bin):
        raise ConfigError(f"{settings.vllm_bin} not found; see 'Cài đặt' in README.md")
    servers = plan(cfg, settings, ensure_base_model(cfg, settings))
    for server in servers:
        if _answers(server["url"]) is not None:
            raise ConfigError(f"{server['url']} is used by another program; change SERVER_PORT")
    state.mkdir(parents=True, exist_ok=True)
    started: list[dict] = []
    try:
        for server in servers:
            stop.check()
            log = state / f"gpu{server['gpu']}.log"
            with log.open("w") as handle:
                process = subprocess.Popen(
                    server["command"], env={**os.environ, **server["env"]}, stdout=handle,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True,  # Ctrl-C must reach us first, not vLLM
                )  # fmt: skip
            started.append({**server, "pid": process.pid, "process": process, "log": str(log)})
            keep = ("pid", "gpu", "url", "log", "max_model_len")
            (state / "servers.json").write_text(
                json.dumps([{k: s[k] for k in keep} for s in started])
            )
            print(f"GPU {server['gpu']}: starting vLLM, log in {log}", flush=True)
        _wait_ready(started, cfg.model, stop)
        yield [s["url"] for s in started]
    finally:
        stop_servers(started)
        (state / "servers.json").unlink(missing_ok=True)


def down(state: Path = STATE) -> int:
    servers = recorded(state)
    stop_servers(servers)
    (state / "servers.json").unlink(missing_ok=True)
    return len(servers)
