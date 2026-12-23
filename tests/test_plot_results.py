import csv
from pathlib import Path

from csharp_slm_eval.plot_results import (
    load_metric_rows,
    plot_comparison,
    write_summary_csv,
)


def _write_rows(path: Path) -> None:
    rows = [
        {
            "world": "zero_shot",
            "checkpoint_cu": 0,
            "compile_rate": 0.40,
            "pass_at_1": 0.10,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_a",
            "checkpoint_cu": 0,
            "compile_rate": 0.00,
            "pass_at_1": 0.00,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_a",
            "checkpoint_cu": 5,
            "compile_rate": 0.05,
            "pass_at_1": 0.00,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_a",
            "checkpoint_cu": 15,
            "compile_rate": 0.10,
            "pass_at_1": 0.00,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_a",
            "checkpoint_cu": 40,
            "compile_rate": 0.20,
            "pass_at_1": 0.05,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_a",
            "checkpoint_cu": 85,
            "compile_rate": 0.30,
            "pass_at_1": 0.08,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_b",
            "checkpoint_cu": 0,
            "compile_rate": 0.40,
            "pass_at_1": 0.10,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_b",
            "checkpoint_cu": 5,
            "compile_rate": 0.55,
            "pass_at_1": 0.20,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_b",
            "checkpoint_cu": 15,
            "compile_rate": 0.70,
            "pass_at_1": 0.35,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_b",
            "checkpoint_cu": 40,
            "compile_rate": 0.80,
            "pass_at_1": 0.45,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
        {
            "world": "world_b",
            "checkpoint_cu": 85,
            "compile_rate": 0.85,
            "pass_at_1": 0.50,
            "gpu_tier": "L4",
            "n_tasks": 12,
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_load_metric_rows_from_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    _write_rows(csv_path)
    rows = load_metric_rows(csv_path)
    assert len(rows) == 11
    assert rows[0]["world"] == "zero_shot"
    assert rows[0]["compile_rate"] == 0.40


def test_load_metric_rows_from_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        '{"world":"world_a","checkpoint_cu":5,"compile_rate":0.1,"pass_at_1":0.0}\n',
        encoding="utf-8",
    )
    rows = load_metric_rows(path)
    assert rows[0]["checkpoint_cu"] == 5.0


def test_plot_comparison_writes_png_files(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    _write_rows(csv_path)
    output_dir = tmp_path / "figures"
    written = plot_comparison(csv_path, output_dir)
    assert written
    for image in written:
        assert image.is_file()
        assert image.stat().st_size > 100
        assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    names = {path.name for path in written}
    assert "compile_rate_vs_cu.png" in names
    assert "pass_at_1_vs_cu.png" in names


def test_write_summary_csv_roundtrip(tmp_path: Path) -> None:
    rows = [
        {
            "world": "world_b",
            "checkpoint_cu": 15,
            "compile_rate": 0.7,
            "pass_at_1": 0.3,
            "gpu_tier": "L4",
            "n_tasks": 12,
        }
    ]
    path = tmp_path / "summary.csv"
    write_summary_csv(rows, path)
    loaded = load_metric_rows(path)
    assert loaded[0]["world"] == "world_b"
    assert loaded[0]["pass_at_1"] == 0.3
