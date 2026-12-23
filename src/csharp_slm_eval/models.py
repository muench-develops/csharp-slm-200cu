"""Typed records shared by the dataset loader, harness, and CLI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CsharpTask:
    """One C# evaluation item: prompt, reference solution, and tests."""

    task_id: str
    prompt: str
    canonical_solution: str
    test_code: str
    entry_point: str
    class_name: str = "Solution"
    method_signature: str = ""
    category: str = ""
    test_framework: str = "xunit"
    usings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["usings"] = list(self.usings)
        return payload


@dataclass
class TaskResult:
    """Outcome of compiling and testing one generated completion."""

    task_id: str
    compiled: bool
    passed: bool
    compile_log: str
    test_log: str
    extracted_code: str
    duration_seconds: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
