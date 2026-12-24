"""Rebuild the results table of README.md from results/**/*.json."""

from __future__ import annotations

import json
from pathlib import Path

START = "<!-- results:start (sinh tự động bởi `t2lgepa report`, đừng sửa tay) -->"
END = "<!-- results:end -->"


def table(results_dir: str | Path = "results") -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(results_dir).glob("*/*.json")]
    runs = [r for r in runs if not r["partial"]]
    if not runs:
        return "Chưa có lần chạy đầy đủ nào."
    lines = [
        (
            "| Thí nghiệm | Lần chạy | Model | Tập (n) | Nhánh | Acc | So với baseline, 95% CI "
            "| Không chọn đáp án | Acc (cách chấm của T2L) | T2L công bố |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in sorted(runs, key=lambda r: (r["experiment"], r["run_id"])):
        cfg = run["config"]
        run_id = run["run_id"] + (" ⚠️" if run["uncommitted_changes"] else "")
        for name, group in run["groups"].items():
            delta = group.get("delta_vs_baseline")
            shown = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*delta) if delta else "baseline"
            published = "" if group["published"] is None else f"{group['published']:.2f}"
            each = [run["arms"][arm]["accuracy"] for arm in group["arms"]]
            unread = [run["arms"][arm].get("unreadable") for arm in group["arms"]]
            unread = "" if None in unread else f"{100 * sum(unread) / len(unread) / run['n']:.1f}%"
            arms = name
            if len(each) > 1:
                arms += f" (TB {len(each)} nhánh, {min(each):.2f}–{max(each):.2f})"
            lines.append(
                f"| {run['experiment']} | {run_id} | {cfg['model']['model']} "
                f"| {cfg['task']}/{cfg['split']} ({run['n']}) | {arms} "
                f"| {group['accuracy']:.2f} | {shown} "
                f"| {unread} | {group['accuracy_official']:.2f} | {published} |"
            )
    pairs = [(r, c) for r in runs for c in r.get("comparisons", [])]
    if pairs:
        lines += [
            "",
            "| Thí nghiệm | Lần chạy | So sánh cặp | Chênh lệch, 95% CI |",
            "|---|---|---|---|",
        ]
        for run, c in sorted(pairs, key=lambda p: (p[0]["experiment"], p[0]["run_id"])):
            shown = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*c["delta"])
            lines.append(
                f"| {run['experiment']} | {run['run_id']} | {c['a']} − {c['b']} | {shown} |"
            )
    if any(r["uncommitted_changes"] for r in runs):
        lines += ["", "⚠️ = chạy khi code chưa commit, có thể không tái lập được."]
    return "\n".join(lines)


def update_readme(readme: str | Path = "README.md", results_dir: str | Path = "results") -> None:
    path = Path(readme)
    text = path.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"{readme} must contain the results markers exactly once")
    head, rest = text.split(START)
    tail = rest.split(END)[1]
    path.write_text(f"{head}{START}\n{table(results_dir)}\n{END}{tail}", encoding="utf-8")
