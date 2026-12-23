import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from csharp_slm_eval.datasets import load_starter_tasks
from csharp_slm_eval.harness import EvalConfig, evaluate_task, summarize_results
from csharp_slm_eval.models import CsharpTask, TaskResult


def _add_task() -> CsharpTask:
    return CsharpTask(
        task_id="unit/add",
        category="algorithms",
        prompt="Add",
        canonical_solution=("public static class Solution { public static int Add(int a, int b) { return a + b; } }"),
        test_code=(
            "public class SolutionTests { "
            "[Xunit.Fact] public void Adds() { Xunit.Assert.Equal(3, Solution.Add(1, 2)); } }"
        ),
        entry_point="Add",
        class_name="Solution",
        method_signature="public static int Add(int a, int b)",
        test_framework="xunit",
    )


class FakeCompleted:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_summarize_results_computes_rates() -> None:
    results = [
        TaskResult(
            "a", compiled=True, passed=True, compile_log="", test_log="", extracted_code="", duration_seconds=0.1
        ),
        TaskResult(
            "b", compiled=True, passed=False, compile_log="", test_log="", extracted_code="", duration_seconds=0.1
        ),
        TaskResult(
            "c", compiled=False, passed=False, compile_log="", test_log="", extracted_code="", duration_seconds=0.1
        ),
    ]
    summary = summarize_results(results)
    assert summary["n_tasks"] == 3
    assert summary["compile_rate"] == pytest.approx(2 / 3)
    assert summary["pass_at_1"] == pytest.approx(1 / 3)


def test_mocked_compile_failure_skips_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> FakeCompleted:
        calls.append(cmd)
        return FakeCompleted(1, stdout="", stderr="error CS1002: ; expected")

    monkeypatch.setattr("csharp_slm_eval.harness.subprocess.run", fake_run)
    result = evaluate_task(
        _add_task(),
        "this is not valid C# {{{",
        EvalConfig(timeout_seconds=5, work_root=tmp_path),
    )
    assert result.compiled is False
    assert result.passed is False
    assert any(cmd[1] == "build" for cmd in calls)
    assert not any(len(cmd) > 1 and cmd[1] == "test" for cmd in calls)
    leftover = list(tmp_path.glob("csharp-slm-eval-*"))
    assert leftover == []


def test_mocked_successful_build_and_test(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> FakeCompleted:
        if cmd[1] == "build":
            return FakeCompleted(0, stdout="Build succeeded.")
        if cmd[1] == "test":
            return FakeCompleted(0, stdout="Passed!")
        return FakeCompleted(0)

    monkeypatch.setattr("csharp_slm_eval.harness.subprocess.run", fake_run)
    result = evaluate_task(
        _add_task(),
        "```csharp\npublic static class Solution { public static int Add(int a, int b) { return a + b; } }\n```",
        EvalConfig(timeout_seconds=5, work_root=tmp_path),
    )
    assert result.compiled is True
    assert result.passed is True
    assert "return a + b;" in result.extracted_code


def test_timeout_is_recorded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> FakeCompleted:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1))

    monkeypatch.setattr("csharp_slm_eval.harness.subprocess.run", fake_run)
    result = evaluate_task(
        _add_task(),
        "public static class Solution { public static int Add(int a, int b) { return a + b; } }",
        EvalConfig(timeout_seconds=1, work_root=tmp_path),
    )
    assert result.compiled is False
    assert result.passed is False
    assert result.error is not None
    assert "timed out" in result.error.lower()


def test_keep_workdir_leaves_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> FakeCompleted:
        return FakeCompleted(1, stderr="fail")

    monkeypatch.setattr("csharp_slm_eval.harness.subprocess.run", fake_run)
    evaluate_task(
        _add_task(),
        "bad",
        EvalConfig(timeout_seconds=5, work_root=tmp_path, keep_workdir=True),
    )
    leftover = list(tmp_path.glob("csharp-slm-eval-*"))
    assert leftover
    shutil.rmtree(leftover[0])


dotnet_available = shutil.which("dotnet") is not None


@pytest.mark.dotnet
@pytest.mark.skipif(not dotnet_available, reason="dotnet SDK is not installed")
def test_canonical_starter_solutions_compile_and_pass() -> None:
    tasks = load_starter_tasks()
    failures: list[str] = []
    for task in tasks:
        result = evaluate_task(task, task.canonical_solution, EvalConfig(timeout_seconds=120))
        if not (result.compiled and result.passed):
            failures.append(
                f"{task.task_id}: compiled={result.compiled} passed={result.passed} "
                f"error={result.error} compile={result.compile_log[-400:]} test={result.test_log[-400:]}"
            )
    assert failures == []


@pytest.mark.dotnet
@pytest.mark.skipif(not dotnet_available, reason="dotnet SDK is not installed")
def test_wrong_solution_compiles_but_fails_tests() -> None:
    task = load_starter_tasks()[0]
    wrong = task.canonical_solution.replace("return", "return 0 *")
    if wrong == task.canonical_solution:
        wrong = f'public static class {task.class_name} {{ {task.method_signature} {{ throw new System.Exception("nope"); }} }}'
    result = evaluate_task(task, wrong, EvalConfig(timeout_seconds=120))
    assert result.compiled is True
    assert result.passed is False


@pytest.mark.dotnet
@pytest.mark.skipif(not dotnet_available, reason="dotnet SDK is not installed")
def test_invalid_csharp_does_not_compile() -> None:
    task = load_starter_tasks()[0]
    result = evaluate_task(task, "public static class Solution { this is broken", EvalConfig(timeout_seconds=120))
    assert result.compiled is False
    assert result.passed is False
