import json
from pathlib import Path

from csharp_slm_eval.cli import main


def test_cli_validate_dataset_succeeds(capsys) -> None:
    code = main(["validate-dataset", "--dataset", "starter"])
    captured = capsys.readouterr()
    assert code == 0
    assert "starter" in captured.out.lower() or "tasks" in captured.out.lower()


def test_cli_plot_writes_figures(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.csv"
    metrics.write_text(
        "world,checkpoint_cu,compile_rate,pass_at_1,gpu_tier,n_tasks\n"
        "zero_shot,0,0.4,0.1,L4,12\n"
        "world_a,85,0.3,0.08,L4,12\n"
        "world_b,85,0.85,0.5,L4,12\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "figures"
    code = main(["plot", "--results", str(metrics), "--output-dir", str(output_dir)])
    assert code == 0
    assert (output_dir / "compile_rate_vs_cu.png").is_file()
    assert (output_dir / "pass_at_1_vs_cu.png").is_file()


def test_cli_evaluate_with_mocked_harness(tmp_path: Path, monkeypatch) -> None:
    completions = tmp_path / "completions.jsonl"
    completions.write_text(
        json.dumps({"task_id": "placeholder", "completion": "return 0;"}) + "\n",
        encoding="utf-8",
    )

    def fake_evaluate_completions(tasks, completion_map, config=None):
        from csharp_slm_eval.models import TaskResult

        return [
            TaskResult(
                task_id=tasks[0].task_id,
                compiled=True,
                passed=False,
                compile_log="ok",
                test_log="fail",
                extracted_code="x",
                duration_seconds=0.01,
            )
        ]

    monkeypatch.setattr("csharp_slm_eval.cli.evaluate_completions", fake_evaluate_completions)
    output = tmp_path / "results.jsonl"
    code = main(
        [
            "evaluate",
            "--dataset",
            "starter",
            "--completions",
            str(completions),
            "--output",
            str(output),
            "--limit",
            "1",
        ]
    )
    assert code == 0
    assert output.is_file()
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["compiled"] is True
    assert "compile_rate" in json.loads((tmp_path / "results.summary.json").read_text(encoding="utf-8"))
