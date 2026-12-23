"""Load the bundled C# starter benchmark and optional MultiPL-E humaneval-cs."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from csharp_slm_eval.models import CsharpTask

# Public Hugging Face dataset commit for nuprl/MultiPL-E, not a credential.
MULTIPL_E_REVISION = "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2"  # DevSkim: ignore DS173237

REQUIRED_TASK_FIELDS: tuple[str, ...] = (
    "task_id",
    "prompt",
    "canonical_solution",
    "test_code",
    "entry_point",
    "class_name",
    "method_signature",
    "test_framework",
)

_ENTRY_POINT_RE = re.compile(r"public\s+static\s+[\w.<>,\[\]\?]+\s+(\w+)\s*\(")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_starter_path() -> Path:
    return repo_root() / "benchmarks" / "starter_csharp_tasks.jsonl"


def default_training_path() -> Path:
    return repo_root() / "benchmarks" / "train_csharp_functions.jsonl"


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Expected object on line {line_number} of {path}")
            records.append(payload)
    return records


def validate_task_record(record: dict[str, Any]) -> CsharpTask:
    missing = [field for field in REQUIRED_TASK_FIELDS if field not in record or record[field] in (None, "")]
    if missing:
        raise ValueError(f"Task record missing required fields: {', '.join(missing)}")
    usings = record.get("usings") or []
    if isinstance(usings, str):
        usings = [usings]
    return CsharpTask(
        task_id=str(record["task_id"]),
        prompt=str(record["prompt"]),
        canonical_solution=str(record["canonical_solution"]),
        test_code=str(record["test_code"]),
        entry_point=str(record["entry_point"]),
        class_name=str(record.get("class_name") or "Solution"),
        method_signature=str(record.get("method_signature") or ""),
        category=str(record.get("category") or ""),
        test_framework=str(record.get("test_framework") or "xunit"),
        usings=tuple(str(item) for item in usings),
    )


def load_starter_tasks(path: str | Path | None = None) -> list[CsharpTask]:
    source = Path(path) if path is not None else default_starter_path()
    if not source.is_file():
        raise FileNotFoundError(f"Starter benchmark not found: {source}")
    return [validate_task_record(record) for record in load_jsonl(source)]


def load_training_examples(path: str | Path | None = None) -> list[dict[str, Any]]:
    source = Path(path) if path is not None else default_training_path()
    if not source.is_file():
        raise FileNotFoundError(f"Training split not found: {source}")
    rows = load_jsonl(source)
    for row in rows:
        for field in ("task_id", "instruction", "response"):
            if not row.get(field):
                raise ValueError(f"Training example missing {field}: {row.get('task_id')}")
    return rows


def adapt_multipl_e_record(record: dict[str, Any]) -> CsharpTask:
    language = str(record.get("language") or "").lower()
    if language not in {"cs", "csharp", "c#"}:
        raise ValueError(f"MultiPL-E adapter only supports C# records, got language={language!r}")
    name = str(record.get("name") or record.get("task_id") or "unknown")
    prompt = str(record.get("prompt") or "")
    tests = str(record.get("tests") or "")
    match = _ENTRY_POINT_RE.search(prompt)
    entry_point = match.group(1) if match else name.split("_")[-1]
    return CsharpTask(
        task_id=f"multipl_e/{name}",
        prompt=prompt,
        canonical_solution="",
        test_code=tests,
        entry_point=entry_point,
        class_name="Problem",
        method_signature="",
        category="multipl_e",
        test_framework="console",
        usings=(),
    )


def load_multipl_e_humaneval_cs(
    split: str = "test",
    limit: int | None = None,
    records: Iterable[dict[str, Any]] | None = None,
) -> list[CsharpTask]:
    """Load Hugging Face MultiPL-E humaneval-cs, or adapt in-memory records."""
    if records is None:
        load_dataset = _import_hf_load_dataset()
        dataset = load_dataset(
            "nuprl/MultiPL-E",
            "humaneval-cs",
            split=split,
            revision=MULTIPL_E_REVISION,
        )
        records = (dict(row) for row in dataset)
    tasks = [adapt_multipl_e_record(record) for record in records]
    if limit is not None:
        return tasks[:limit]
    return tasks


def _import_hf_load_dataset() -> Callable[..., Any]:
    """Import Hugging Face `load_dataset` without colliding with this module name."""
    try:
        module = importlib.import_module("datasets")
    except ImportError as exc:
        raise ImportError("Install the hf extra to load MultiPL-E: pip install 'csharp-slm-eval[hf]'") from exc
    loader = getattr(module, "load_dataset", None)
    if not callable(loader):
        raise ImportError("Install the hf extra to load MultiPL-E: pip install 'csharp-slm-eval[hf]'")
    return loader
