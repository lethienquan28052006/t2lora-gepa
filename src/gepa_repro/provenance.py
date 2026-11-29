"""Machine-readable provenance for the vendored reproduction protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def upstream_provenance() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "gepa_artifact" / "UPSTREAM.json"
    return json.loads(path.read_text())
