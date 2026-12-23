"""Publication-ready comparison charts for World A vs World B vs zero-shot."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WORLD_STYLES: dict[str, dict[str, Any]] = {
    "zero_shot": {"label": "Zero-shot baseline", "color": "#6b7280", "marker": "o", "linestyle": "--"},
    "world_a": {"label": "World A: pre-train from scratch", "color": "#b45309", "marker": "s", "linestyle": "-"},
    "world_b": {"label": "World B: fine-tune SLM", "color": "#1d4ed8", "marker": "D", "linestyle": "-"},
}


def load_metric_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        rows = []
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(_normalize_row(json.loads(line)))
        return rows
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [_normalize_row(row) for row in reader]


def write_summary_csv(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["world", "checkpoint_cu", "compile_rate", "pass_at_1", "gpu_tier", "n_tasks"]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            normalized = _normalize_row(row)
            writer.writerow({key: normalized.get(key, "") for key in fieldnames})
    return destination


def plot_comparison(results_path: str | Path, output_dir: str | Path) -> list[Path]:
    rows = load_metric_rows(results_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written = [
        _plot_metric(rows, "compile_rate", "Compile Rate", destination / "compile_rate_vs_cu.png"),
        _plot_metric(rows, "pass_at_1", "Pass@1", destination / "pass_at_1_vs_cu.png"),
    ]
    return written


def _plot_metric(rows: list[dict[str, Any]], metric: str, ylabel: str, path: Path) -> Path:
    fig, axis = plt.subplots(figsize=(8.5, 5.2), dpi=140)
    worlds = []
    for row in rows:
        if row["world"] not in worlds:
            worlds.append(row["world"])
    for world in worlds:
        series = sorted(
            (row for row in rows if row["world"] == world),
            key=lambda item: float(item["checkpoint_cu"]),
        )
        style = WORLD_STYLES.get(
            world,
            {"label": world, "color": "#111827", "marker": "o", "linestyle": "-"},
        )
        xs = [float(item["checkpoint_cu"]) for item in series]
        ys = [float(item[metric]) for item in series]
        axis.plot(
            xs,
            ys,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            markersize=7,
        )
    axis.set_xlabel("Compute Units (CU)")
    axis.set_ylabel(ylabel)
    axis.set_title(f"{ylabel} vs. Compute Units")
    axis.set_xlim(left=-1)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "world": str(row.get("world", "")),
        "checkpoint_cu": float(row.get("checkpoint_cu", 0) or 0),
        "compile_rate": float(row.get("compile_rate", 0) or 0),
        "pass_at_1": float(row.get("pass_at_1", 0) or 0),
        "gpu_tier": str(row.get("gpu_tier", "")),
        "n_tasks": int(float(row.get("n_tasks", 0) or 0)),
    }
