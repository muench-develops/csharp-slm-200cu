"""Evaluate C# completions with real `dotnet build` and `dotnet test`."""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from csharp_slm_eval.assemble import assemble_program
from csharp_slm_eval.extraction import extract_csharp
from csharp_slm_eval.models import CsharpTask, TaskResult

Runner = Callable[..., subprocess.CompletedProcess[str] | object]

XUNIT_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
    <PropertyGroup>
        <TargetFramework>net8.0</TargetFramework>
        <ImplicitUsings>enable</ImplicitUsings>
        <Nullable>enable</Nullable>
        <IsPackable>false</IsPackable>
        <IsTestProject>true</IsTestProject>
    </PropertyGroup>
    <ItemGroup>
        <PackageReference Include="Microsoft.NET.Test.Sdk" Version="17.11.1" />
        <PackageReference Include="xunit" Version="2.9.2" />
        <PackageReference Include="xunit.runner.visualstudio" Version="2.8.2">
            <IncludeAssets>runtime; build; native; contentfiles; analyzers; buildtransitive</IncludeAssets>
            <PrivateAssets>all</PrivateAssets>
        </PackageReference>
    </ItemGroup>
</Project>
"""

CONSOLE_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
    <PropertyGroup>
        <OutputType>Exe</OutputType>
        <TargetFramework>net8.0</TargetFramework>
        <ImplicitUsings>enable</ImplicitUsings>
        <Nullable>disable</Nullable>
    </PropertyGroup>
</Project>
"""


@dataclass
class EvalConfig:
    timeout_seconds: float = 60.0
    dotnet_bin: str = "dotnet"
    keep_workdir: bool = False
    work_root: str | Path | None = None
    configuration: str = "Debug"


def evaluate_task(
    task: CsharpTask,
    completion: str,
    config: EvalConfig | None = None,
) -> TaskResult:
    cfg = config or EvalConfig()
    started = time.time()
    extracted = extract_csharp(completion)
    work_root = Path(cfg.work_root) if cfg.work_root else None
    if work_root is not None:
        work_root.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="csharp-slm-eval-", dir=str(work_root) if work_root else None))
    compile_log = ""
    test_log = ""
    compiled = False
    passed = False
    error: str | None = None
    try:
        _write_project(workdir, task, extracted)
        build = _run_dotnet(
            cfg,
            ["build", "-c", cfg.configuration, "--nologo", "-v", "q"],
            workdir,
        )
        compile_log = _combine_output(build)
        if _timed_out(build):
            error = f"dotnet build timed out after {cfg.timeout_seconds} seconds"
        elif getattr(build, "returncode", 1) == 0:
            compiled = True
            if task.test_framework == "console":
                run = _run_console(cfg, workdir)
                test_log = _combine_output(run)
                if _timed_out(run):
                    error = f"console tests timed out after {cfg.timeout_seconds} seconds"
                else:
                    passed = getattr(run, "returncode", 1) == 0
            else:
                test = _run_dotnet(
                    cfg,
                    ["test", "-c", cfg.configuration, "--nologo", "--no-build", "-v", "q"],
                    workdir,
                )
                test_log = _combine_output(test)
                if _timed_out(test):
                    error = f"dotnet test timed out after {cfg.timeout_seconds} seconds"
                else:
                    passed = getattr(test, "returncode", 1) == 0
        else:
            error = "dotnet build failed"
    except FileNotFoundError:
        error = f"dotnet executable not found: {cfg.dotnet_bin}"
    except Exception as exc:  # noqa: BLE001 - harness must never crash a full eval sweep
        error = str(exc)
    finally:
        if not cfg.keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
    return TaskResult(
        task_id=task.task_id,
        compiled=compiled,
        passed=passed,
        compile_log=compile_log,
        test_log=test_log,
        extracted_code=extracted,
        duration_seconds=time.time() - started,
        error=error,
    )


def evaluate_completions(
    tasks: Iterable[CsharpTask],
    completions: Mapping[str, str],
    config: EvalConfig | None = None,
) -> list[TaskResult]:
    results: list[TaskResult] = []
    for task in tasks:
        completion = completions.get(task.task_id, "")
        results.append(evaluate_task(task, completion, config=config))
    return results


def summarize_results(results: Iterable[TaskResult]) -> dict[str, float | int]:
    items = list(results)
    n_tasks = len(items)
    if n_tasks == 0:
        return {
            "n_tasks": 0,
            "compile_rate": 0.0,
            "pass_at_1": 0.0,  # nosec B105
            "n_compiled": 0,
            "n_passed": 0,
        }
    n_compiled = sum(1 for item in items if item.compiled)
    n_passed = sum(1 for item in items if item.passed)
    return {
        "n_tasks": n_tasks,
        "n_compiled": n_compiled,
        "n_passed": n_passed,
        "compile_rate": n_compiled / n_tasks,
        "pass_at_1": n_passed / n_tasks,
    }


def _write_project(workdir: Path, task: CsharpTask, extracted: str) -> None:
    csproj = CONSOLE_CSPROJ if task.test_framework == "console" else XUNIT_CSPROJ
    (workdir / "Eval.csproj").write_text(csproj, encoding="utf-8")
    source = assemble_program(task, extracted)
    (workdir / "Program.cs").write_text(source, encoding="utf-8")


def _run_dotnet(cfg: EvalConfig, args: list[str], workdir: Path) -> object:
    env = os.environ.copy()
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    env["DOTNET_NOLOGO"] = "1"
    env["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] = "1"
    command = [cfg.dotnet_bin, *args]
    try:
        return subprocess.run(  # nosec B603
            command,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return _TimeoutResult(exc)


def _run_console(cfg: EvalConfig, workdir: Path) -> object:
    dll_candidates = list(workdir.glob(f"bin/{cfg.configuration}/net8.0/*.dll"))
    dll = next((path for path in dll_candidates if path.name == "Eval.dll"), None)
    if dll is None:
        return subprocess.CompletedProcess(
            args=["dotnet"],
            returncode=1,
            stdout="",
            stderr="Eval.dll not found after build",
        )
    env = os.environ.copy()
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    try:
        return subprocess.run(  # nosec B603
            [cfg.dotnet_bin, "exec", str(dll)],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return _TimeoutResult(exc)


class _TimeoutResult:
    def __init__(self, exc: subprocess.TimeoutExpired) -> None:
        self.returncode = 124
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        self.stdout = stdout
        self.stderr = (stderr + "\nprocess timed out").strip()
        self.timed_out = True


def _timed_out(result: object) -> bool:
    return bool(getattr(result, "timed_out", False))


def _combine_output(result: object) -> str:
    stdout = getattr(result, "stdout", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return (stdout + "\n" + stderr).strip()
