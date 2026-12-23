import json
from pathlib import Path

import pytest

from csharp_slm_eval.datasets import (
    MULTIPL_E_REVISION,
    REQUIRED_TASK_FIELDS,
    adapt_multipl_e_record,
    load_jsonl,
    load_multipl_e_humaneval_cs,
    load_starter_tasks,
    load_training_examples,
    validate_task_record,
)
from csharp_slm_eval.models import CsharpTask

STARTER_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "starter_csharp_tasks.jsonl"
TRAIN_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "train_csharp_functions.jsonl"


def test_starter_file_exists() -> None:
    assert STARTER_PATH.is_file()


def test_load_jsonl_reads_objects(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    rows = load_jsonl(path)
    assert rows == [{"a": 1}, {"a": 2}]


def test_validate_task_record_requires_fields() -> None:
    with pytest.raises(ValueError, match="missing"):
        validate_task_record({"task_id": "x"})


def test_starter_tasks_are_valid_and_in_range() -> None:
    tasks = load_starter_tasks()
    assert 10 <= len(tasks) <= 15
    ids = [task.task_id for task in tasks]
    assert len(ids) == len(set(ids))
    categories = {task.category for task in tasks}
    assert "algorithms" in categories
    assert "linq" in categories
    assert "strings" in categories
    assert "edge_cases" in categories
    for task in tasks:
        assert isinstance(task, CsharpTask)
        assert task.test_framework == "xunit"
        assert "Fact" in task.test_code or "Theory" in task.test_code
        assert task.canonical_solution.strip()
        assert task.prompt.strip()
        for field in REQUIRED_TASK_FIELDS:
            assert getattr(task, field if field != "task_id" else "task_id")


def test_training_examples_do_not_overlap_eval_ids() -> None:
    eval_ids = {task.task_id for task in load_starter_tasks()}
    train = load_training_examples()
    assert len(train) >= 8
    train_ids = {row["task_id"] for row in train}
    assert eval_ids.isdisjoint(train_ids)
    for row in train:
        assert row["instruction"]
        assert row["response"]


def test_adapt_multipl_e_record_builds_console_task() -> None:
    record = {
        "name": "HumanEval_0_has_close_elements",
        "language": "cs",
        "prompt": "class Problem {\n    public static bool HasCloseElements(List<float> numbers, float threshold) {\n",
        "tests": "    }\n    public static void Main(string[] args) {\n    Debug.Assert(true);\n    }\n}\n",
        "stop_tokens": ["\n    }\n"],
    }
    task = adapt_multipl_e_record(record)
    assert task.task_id == "multipl_e/HumanEval_0_has_close_elements"
    assert task.test_framework == "console"
    assert "HasCloseElements" in task.prompt
    assert "Debug.Assert" in task.test_code
    assert task.entry_point == "HasCloseElements"


def test_adapt_multipl_e_rejects_non_csharp() -> None:
    with pytest.raises(ValueError, match="C#"):
        adapt_multipl_e_record({"name": "x", "language": "py", "prompt": "", "tests": ""})


def test_load_multipl_e_uses_hf_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    def fake_load_dataset(name: str, config: str, split: str, revision: str) -> list[dict[str, str]]:
        captured["name"] = name
        captured["config"] = config
        captured["split"] = split
        captured["revision"] = revision
        return [
            {
                "name": "HumanEval_0_has_close_elements",
                "language": "cs",
                "prompt": "class Problem {\n    public static bool HasCloseElements() {\n",
                "tests": "    }\n}\n",
            }
        ]

    monkeypatch.setattr(
        "csharp_slm_eval.datasets._import_hf_load_dataset",
        lambda: fake_load_dataset,
    )
    tasks = load_multipl_e_humaneval_cs(split="test", limit=1)
    assert len(tasks) == 1
    assert captured["name"] == "nuprl/MultiPL-E"
    assert captured["revision"] == MULTIPL_E_REVISION


def test_load_starter_from_explicit_path(tmp_path: Path) -> None:
    record = {
        "task_id": "tmp/one",
        "category": "algorithms",
        "prompt": "Add",
        "canonical_solution": "public static class Solution { public static int Add(int a, int b) { return a + b; } }",
        "test_code": "public class T { [Fact] public void Ok() { Assert.Equal(3, Solution.Add(1,2)); } }",
        "entry_point": "Add",
        "class_name": "Solution",
        "method_signature": "public static int Add(int a, int b)",
        "test_framework": "xunit",
    }
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    tasks = load_starter_tasks(path)
    assert len(tasks) == 1
    assert tasks[0].task_id == "tmp/one"
