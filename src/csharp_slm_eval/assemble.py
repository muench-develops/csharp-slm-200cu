"""Assemble a compilable C# program from a task and a model completion."""

from __future__ import annotations

import re

from csharp_slm_eval.models import CsharpTask

_CLASS_RE_TEMPLATE = r"\b(class|struct|record)\s+{name}\b"


def assemble_program(task: CsharpTask, extracted_code: str) -> str:
    """Build a single compilation unit for the task's test framework."""
    code = extracted_code.strip()
    if task.test_framework == "console":
        return _assemble_console(task, code)
    return _assemble_xunit(task, code)


def _assemble_console(task: CsharpTask, code: str) -> str:
    prompt = task.prompt.rstrip() + "\n"
    body = code if code else "        throw new System.NotImplementedException();\n"
    tests = task.test_code
    if not tests.startswith("\n") and not prompt.endswith("\n"):
        prompt += "\n"
    return f"{prompt}{body}\n{tests}"


def _assemble_xunit(task: CsharpTask, code: str) -> str:
    usings = _unique_usings(
        [
            "System",
            "System.Collections.Generic",
            "System.Linq",
            "System.Text",
            "Xunit",
            *task.usings,
        ]
    )
    solution = _normalize_solution(task, code)
    header = "\n".join(f"using {name};" for name in usings)
    return f"{header}\n\n{solution.rstrip()}\n\n{task.test_code.rstrip()}\n"


def _normalize_solution(task: CsharpTask, code: str) -> str:
    if not code:
        code = f"{task.method_signature}\n{{\n    throw new System.NotImplementedException();\n}}"
    class_pattern = re.compile(_CLASS_RE_TEMPLATE.format(name=re.escape(task.class_name)))
    if class_pattern.search(code):
        return code
    if _looks_like_method(task, code):
        return f"public static class {task.class_name}\n{{\n{code}\n}}\n"
    signature = task.method_signature or f"public static void {task.entry_point}()"
    body = code
    if not body.startswith("{"):
        body = "{\n" + "\n".join(f"    {line}" if line else "" for line in body.splitlines()) + "\n}"
    return f"public static class {task.class_name}\n{{\n    {signature}\n    {body}\n}}\n"


def _looks_like_method(task: CsharpTask, code: str) -> bool:
    if task.method_signature and task.method_signature.split("(")[0] in code:
        return "public " in code or "static " in code
    return bool(re.search(rf"\b{re.escape(task.entry_point)}\s*\(", code)) and ("public " in code or "static " in code)


def _unique_usings(names: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        cleaned = name.strip().rstrip(";")
        if cleaned.lower().startswith("using "):
            cleaned = cleaned[6:].strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered
