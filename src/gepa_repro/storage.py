"""Atomic run artifacts and conservative resume behavior."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig, redacted_config
from .provenance import upstream_provenance


class ResumeError(RuntimeError):
    """An artifact cannot safely be resumed or contains a credential."""


@dataclass(frozen=True)
class RunContext:
    root: Path
    fingerprint: str
    model_slug: str
    benchmarks: tuple[str, ...]
    variants: tuple[str, ...]

    def variant_dir(self, benchmark: str, variant: str) -> Path:
        if benchmark not in self.benchmarks or variant not in self.variants:
            raise ValueError(f"Unknown run target: {benchmark}/{variant}")
        path = self.root / benchmark / self.model_slug / "seed_0" / variant
        path.mkdir(parents=True, exist_ok=True)
        return path


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def config_fingerprint(
    config: AppConfig,
    base_url: str | None = None,
    reflection_base_url: str | None = None,
) -> str:
    payload = {
        "config": redacted_config(config),
        "base_url": base_url,
        "reflection_base_url": reflection_base_url,
        "upstream": upstream_provenance(),
    }
    return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()


def write_json_atomic(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (_canonical_json(record) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    records = []
    for index, line in enumerate(lines):
        line_number = index + 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            is_torn_tail = index == len(lines) - 1 and not raw.endswith(b"\n")
            if not is_torn_tail:
                raise ResumeError(f"Malformed JSONL at {path}, line {line_number}") from exc
            quarantine = path.with_name(f"{path.name}.corrupt-{uuid.uuid4().hex}")
            quarantine.write_bytes(line)
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            try:
                with temporary.open("wb") as stream:
                    stream.writelines(lines[:index])
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            break
        if not isinstance(record, dict):
            raise ResumeError(f"Expected a JSON object at {path}, line {line_number}")
        records.append(record)
    return records


def create_run(
    config: AppConfig,
    base_url: str | None = None,
    reflection_base_url: str | None = None,
) -> RunContext:
    root = config.output_dir / config.run_name
    fingerprint = config_fingerprint(config, base_url, reflection_base_url)
    fingerprint_path = root / "fingerprint.json"
    if fingerprint_path.exists():
        try:
            existing = json.loads(fingerprint_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ResumeError(f"Cannot read existing run fingerprint at {fingerprint_path}") from exc
        if existing.get("sha256") != fingerprint:
            raise ResumeError(
                f"Run fingerprint changed for {root}; choose a new run_name instead of resuming"
            )

    context = RunContext(
        root=root,
        fingerprint=fingerprint,
        model_slug=re.sub(r"[^A-Za-z0-9_.-]+", "__", config.llm.model),
        benchmarks=config.benchmarks,
        variants=config.variants,
    )
    root.mkdir(parents=True, exist_ok=True)
    metadata = redacted_config(config)
    metadata["runtime"] = {
        "base_url": base_url,
        "reflection_base_url": reflection_base_url,
    }
    write_json_atomic(root / "config.resolved.json", metadata)
    write_json_atomic(root / "provenance.json", upstream_provenance())
    write_json_atomic(fingerprint_path, {"schema_version": 1, "sha256": fingerprint})
    return context


def load_completed_work(context: RunContext) -> dict[tuple[str, str], dict[str, Any]]:
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    for benchmark in context.benchmarks:
        for variant in context.variants:
            path = context.root / benchmark / context.model_slug / "seed_0" / variant / "status.json"
            if not path.exists():
                continue
            try:
                status = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ResumeError(f"Cannot read status artifact {path}") from exc
            if status.get("status") == "completed":
                completed[(benchmark, variant)] = status
    return completed


def assert_no_secrets(path: str | Path, secrets: list[str]) -> None:
    root = Path(path)
    candidates = [root] if root.is_file() else root.rglob("*")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        for secret in secrets:
            if secret and secret in text:
                raise ResumeError(f"credential material detected in artifact {candidate}")
