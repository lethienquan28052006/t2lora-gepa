"""Stopping and resuming. Every answer is saved as soon as it arrives, so a run can stop anywhere."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import signal
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from t2lgepa.backends import Backend, BackendError, Generation, Request
from t2lgepa.config import ConfigError, Sampling


class Paused(BaseException):
    """Time is up or the user asked to stop. Progress is on disk.

    Not an Exception, like KeyboardInterrupt: the gepa library catches every Exception.
    """


class Stopper:
    """True once the time limit has passed or Ctrl-C / kill was received.

    A second Ctrl-C interrupts at once; saved answers are still safe.
    """

    def __init__(self, max_hours: float | None = None, clock: Callable[[], float] = time.monotonic):
        if max_hours is not None and max_hours <= 0:
            raise ConfigError("--max-hours must be positive")
        self.clock = clock
        self.deadline = None if max_hours is None else clock() + 3600 * max_hours
        self.signalled = False

    def __call__(self) -> bool:
        return self.signalled or (self.deadline is not None and self.clock() >= self.deadline)

    def check(self) -> None:
        if self():
            raise Paused("stopped by signal" if self.signalled else "time limit reached")

    def listen(self) -> None:
        def on_signal(*_: Any) -> None:
            if self.signalled:
                raise KeyboardInterrupt
            self.signalled = True
            print("\nstopping: saving progress (Ctrl-C again to force)", flush=True)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:  # nohup ignores SIGHUP on purpose
                signal.signal(sig, on_signal)


# Where and how fast a model runs, which does not decide what it answers.
_NOT_IDENTITY = ("base_url", "api_key_env", "concurrency", "timeout_s")


def fingerprint(cfg: Any, **extra: Any) -> str:
    """Two sessions may share answers only when this is equal."""
    data = asdict(cfg)
    for key in ("model", "reflection_model"):
        if key in data:
            data[key] = {k: v for k, v in data[key].items() if k not in _NOT_IDENTITY}
            if data[key]["d2l_checkpoint"] is None:  # added later; keeps older runs valid
                del data[key]["d2l_checkpoint"]
    for key in ("published", "comparisons"):  # used only when reporting
        data.pop(key, None)
    text = json.dumps([data, extra], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class AnswerLog:
    """Append-only file of answers by key. One process at a time."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise ConfigError(f"{path} is in use by another process") from exc
        self.answers: dict[str, Generation] = {}
        self.handle.seek(0)
        good = 0
        # not splitlines(): it also splits at characters that may occur inside an answer
        for line in re.findall(r"[^\n]*\n|[^\n]+$", self.handle.read()):
            try:
                row = json.loads(line) if line.endswith("\n") else None
            except json.JSONDecodeError:
                row = None
            if row is None:  # cut off by a crash: drop it and everything after
                self.handle.truncate(good)
                break
            key = row.pop("key")
            self.answers[key] = Generation(**row)
            good += len(line.encode())
        self.resumed = len(self.answers)

    def add(self, key: str, answer: Generation) -> None:
        self.answers[key] = answer
        self.handle.write(json.dumps({"key": key, **asdict(answer)}, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()

    def complete(
        self,
        backend: Backend,
        keys: Sequence[str],
        requests: Sequence[Request],
        sampling: Sampling,
        adapter: str | None,
        stop: Stopper,
    ) -> list[Generation]:
        """Answers for all requests, asking the model only for those not saved yet."""
        missing = {k: r for k, r in zip(keys, requests, strict=True) if k not in self.answers}
        if missing:
            stop.check()
            names = list(missing)
            for i, answer in backend.stream(list(missing.values()), sampling, adapter, stop):
                self.add(names[i], answer)
            if any(k not in self.answers for k in names):
                stop.check()
                raise BackendError("the backend returned fewer answers than requests")
        return [self.answers[k] for k in keys]


@contextmanager
def attached(backend: Backend, name: str | None, path: Path | None) -> Iterator[None]:
    """Adapter loaded inside the block. A dead server must not hide the error that killed it."""
    if name is None:
        yield
        return
    backend.load_adapter(name, path)
    try:
        yield
    except BaseException:
        try:
            backend.unload_adapter(name)
        except BackendError:
            pass
        raise
    backend.unload_adapter(name)
