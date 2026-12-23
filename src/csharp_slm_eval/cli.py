"""Command-line interface for evaluation, dataset validation, and plotting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from csharp_slm_eval.datasets import (
    load_jsonl,
    load_multipl_e_humaneval_cs,
    load_starter_tasks,
)
from csharp_slm_eval.harness import EvalConfig, evaluate_completions, summarize_results
from csharp_slm_eval.models import CsharpTask
from csharp_slm_eval.plot_results import plot_comparison, write_summary_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="csharp_slm_eval",
        description="Evaluate C# completions and plot 200 CU benchmark results.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate = sub.add_parser("evaluate", help="Compile and test generated C# completions")
    evaluate.add_argument("--dataset", choices=["starter", "multipl-e"], default="starter")
    evaluate.add_argument("--tasks", type=Path, default=None, help="Optional JSONL task file")
    evaluate.add_argument("--completions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--timeout", type=float, default=60.0)
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--keep-workdir", action="store_true")
    evaluate.add_argument("--world", default="")
    evaluate.add_argument("--checkpoint-cu", type=float, default=None)
    evaluate.add_argument("--gpu-tier", default="L4")

    validate = sub.add_parser("validate-dataset", help="Validate a bundled or JSONL dataset")
    validate.add_argument("--dataset", choices=["starter", "multipl-e"], default="starter")
    validate.add_argument("--tasks", type=Path, default=None)
    validate.add_argument("--limit", type=int, default=None)

    plot = sub.add_parser("plot", help="Plot Compile Rate and Pass@1 against compute units")
    plot.add_argument("--results", type=Path, required=True)
    plot.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    if args.command == "validate-dataset":
        return _cmd_validate(args)
    if args.command == "plot":
        return _cmd_plot(args)
    parser.error(f"Unknown command {args.command}")
    return 2


def _load_tasks(dataset: str, tasks_path: Path | None, limit: int | None) -> list[CsharpTask]:
    if tasks_path is not None:
        tasks = load_starter_tasks(tasks_path)
    elif dataset == "multipl-e":
        tasks = load_multipl_e_humaneval_cs(limit=limit)
        return tasks
    else:
        tasks = load_starter_tasks()
    if limit is not None:
        return tasks[:limit]
    return tasks


def _cmd_evaluate(args: argparse.Namespace) -> int:
    tasks = _load_tasks(args.dataset, args.tasks, args.limit)
    completions = {
        str(row["task_id"]): str(row.get("completion", "")) for row in load_jsonl(args.completions) if "task_id" in row
    }
    # Allow a single-task smoke file that used a placeholder id.
    if len(tasks) == 1 and tasks[0].task_id not in completions and completions:
        only_completion = next(iter(completions.values()))
        completions[tasks[0].task_id] = only_completion
    config = EvalConfig(timeout_seconds=args.timeout, keep_workdir=args.keep_workdir)
    results = evaluate_completions(tasks, completions, config=config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            payload = result.to_dict()
            if args.world:
                payload["world"] = args.world
            if args.checkpoint_cu is not None:
                payload["checkpoint_cu"] = args.checkpoint_cu
            payload["gpu_tier"] = args.gpu_tier
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    summary = summarize_results(results)
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.suffix == ".jsonl":
        summary_path = args.output.with_name(args.output.stem + ".summary.json")
    summary_payload = {
        **summary,
        "world": args.world,
        "checkpoint_cu": args.checkpoint_cu,
        "gpu_tier": args.gpu_tier,
        "dataset": args.dataset,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Evaluated {summary['n_tasks']} tasks: "
        f"compile_rate={summary['compile_rate']:.3f} pass_at_1={summary['pass_at_1']:.3f}"
    )
    print(f"Wrote {args.output} and {summary_path}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    tasks = _load_tasks(args.dataset, args.tasks, args.limit)
    print(f"Validated {len(tasks)} {args.dataset} tasks")
    for task in tasks:
        print(f"- {task.task_id} [{task.category or task.test_framework}]")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    written = plot_comparison(args.results, args.output_dir)
    # Also persist a normalized CSV next to the figures for the article.
    rows_path = args.output_dir / "metrics.normalized.csv"
    from csharp_slm_eval.plot_results import load_metric_rows

    write_summary_csv(load_metric_rows(args.results), rows_path)
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
