"""What every backend shares: HTTP, retries and concurrency."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

import httpx

from t2lgepa.config import ModelConfig, Sampling

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class BackendError(RuntimeError):
    """A call failed for good. Never scored as a wrong answer: the run stops instead."""


@dataclass(frozen=True)
class Request:
    user: str
    system: str = ""
    prefill: str = ""  # start of the assistant's answer, supplied by us


@dataclass(frozen=True)
class Generation:
    text: str  # excludes the prefill
    finish_reason: str
    completion_tokens: int


class Backend:
    def __init__(
        self,
        cfg: ModelConfig,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 4,
        backoff_s: float = 2.0,
    ) -> None:
        self.cfg = cfg
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        headers = {}
        if cfg.api_key_env:
            key = os.environ.get(cfg.api_key_env)
            if not key:
                raise BackendError(f"environment variable {cfg.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self.http = httpx.Client(
            headers=headers,
            timeout=cfg.timeout_s,
            transport=transport,
            # httpx's default of 100 connections is below our 128 workers; requests queued
            # in the pool can be left waiting. Worker threads already bound concurrency.
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
        )

    def version(self) -> str:
        return "unknown"

    def generate(
        self, requests: Sequence[Request], sampling: Sampling, adapter: str | None = None
    ) -> list[Generation]:
        """Answers in the order of `requests`. `adapter` is the name of a loaded LoRA."""
        answers = dict(self.stream(requests, sampling, adapter))
        return [answers[i] for i in range(len(requests))]

    @property
    def workers(self) -> int:
        return self.cfg.concurrency

    def stream(
        self,
        requests: Sequence[Request],
        sampling: Sampling,
        adapter: str | None = None,
        stop: Callable[[], bool] = lambda: False,
    ) -> Iterator[tuple[int, Generation]]:
        """(index, answer) as answers arrive. After `stop` or an error no new request is sent, but
        those already sent are still waited for, so their answers are not lost."""
        if not requests:
            return
        pool = ThreadPoolExecutor(self.workers)
        futures = {pool.submit(self._one, r, sampling, adapter): i for i, r in enumerate(requests)}
        pending, error = set(futures), None
        try:
            while pending:
                if error or stop():
                    pending = {f for f in pending if not f.cancel()}
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in done:
                    if future.exception():
                        error = error or future.exception()
                    else:
                        yield futures[future], future.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if error:
            raise error

    def _one(self, request: Request, sampling: Sampling, adapter: str | None) -> Generation:
        raise NotImplementedError

    def _call(
        self, method: str, path: str, json: dict | None = None, base: str = ""
    ) -> httpx.Response:
        url = (base or self.cfg.base_url).rstrip("/") + path
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.http.request(method, url, json=json)
            except httpx.TransportError as exc:
                problem = f"{type(exc).__name__}: {exc}"
            else:
                if resp.is_success:
                    return resp
                problem = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code not in RETRY_STATUS:
                    break
            if attempt < self.max_retries:
                time.sleep(self.backoff_s * 2**attempt)
        raise BackendError(f"{method} {url} failed: {problem}")
