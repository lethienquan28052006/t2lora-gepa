"""Custom-model reports; published paper scores are never quality gates."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .storage import write_json_atomic

COLUMNS = [
    "benchmark",
    "model",
    "seed",
    "variant",
    "mode",
    "status",
    "score",
    "input_tokens",
    "output_tokens",
    "cost",
    "paper_comparable",
    "trust_boundary",
]


def _cell(value: Any) -> Any:
    return "" if value is None else value


def write_reports(run_dir: str | Path) -> dict[str, Path]:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    config = json.loads((run_dir / "config.resolved.json").read_text())
    model = config["llm"]["model"]
    mode = summary.get("mode", config.get("mode"))
    enriched = []
    for original in summary["results"]:
        result = {**original, "model": model, "seed": 0, "mode": mode}
        result.setdefault("usage", {})
        enriched.append(result)

    report = {
        "run_name": summary.get("run_name", run_dir.name),
        "model": model,
        "mode": mode,
        "paper_score_comparison": "not_applicable_custom_model",
        "note": "Published paper scores are references, not acceptance thresholds.",
        "results": enriched,
    }
    json_path = run_dir / "report.json"
    write_json_atomic(json_path, report)

    csv_path = run_dir / "report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for result in enriched:
            usage = result.get("usage") or {}
            writer.writerow({
                "benchmark": result["benchmark"],
                "model": model,
                "seed": 0,
                "variant": result["variant"],
                "mode": mode,
                "status": result["status"],
                "score": _cell(result.get("score")),
                "input_tokens": _cell(usage.get("input_tokens")),
                "output_tokens": _cell(usage.get("output_tokens")),
                "cost": _cell(usage.get("cost")),
                "paper_comparable": _cell(result.get("paper_comparable")),
                "trust_boundary": _cell(result.get("trust_boundary")),
            })

    markdown_path = run_dir / "report.md"
    lines = [
        f"# GEPA reproduction report: {run_dir.name}",
        "",
        f"Model: `{model}`  ",
        f"Mode: `{mode}`  ",
        "Published paper scores are references, not acceptance thresholds; this custom model is not scored against them as a pass/fail gate.",
        "",
        "| Benchmark | Variant | Status | Score | Input tokens | Output tokens |",
        "|---|---|---|---:|---:|---:|",
    ]
    for result in enriched:
        usage = result.get("usage") or {}
        lines.append(
            f"| {result['benchmark'].upper()} | {result['variant']} | {result['status']} | "
            f"{_cell(result.get('score'))} | {_cell(usage.get('input_tokens'))} | "
            f"{_cell(usage.get('output_tokens'))} |"
        )
    if any(result.get("trust_boundary") for result in enriched):
        lines.extend([
            "",
            "> PUPA uses the configured model in both trusted and untrusted roles; this is not a real trust boundary.",
        ])
    markdown_path.write_text("\n".join(lines) + "\n")
    return {"json": json_path, "csv": csv_path, "markdown": markdown_path}
