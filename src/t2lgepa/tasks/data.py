"""Pinned downloads."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import httpx


def fetch(path: Path, url: str, sha256: str, attempts: int = 5, wait_s: float = 15) -> bytes:
    """The file's content, downloaded once and checked on every use."""
    if not path.exists():
        for attempt in range(1, attempts + 1):
            resp = httpx.get(url, timeout=120, follow_redirects=True)
            # Hugging Face limits anonymous downloads for a short while.
            if resp.status_code != 429 or attempt == attempts:
                break
            time.sleep(wait_s)
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(resp.content)
        temporary.replace(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"{path} is corrupt or not the expected version; delete it and retry")
    return content
