from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_docs_and_ci_exist() -> None:
    required = [
        "README.md",
        "docs/experiment-protocol.md",
        ".editorconfig",
        ".gitignore",
        ".github/workflows/ci.yml",
        "pyproject.toml",
        "src/csharp_slm_eval/harness.py",
        "src/csharp_slm_eval/budget.py",
        "src/csharp_slm_eval/datasets.py",
        "src/csharp_slm_eval/plot_results.py",
        "benchmarks/starter_csharp_tasks.jsonl",
    ]
    missing = [path for path in required if not (ROOT / path).is_file()]
    assert missing == []


def test_ci_workflow_runs_required_jobs() -> None:
    text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8").lower()
    assert "pytest" in text
    assert "editorconfig-checker" in text
    assert "trivy" in text
    assert "megalinter" in text


def test_protocol_documents_budget_split() -> None:
    text = (ROOT / "docs/experiment-protocol.md").read_text(encoding="utf-8")
    assert "85" in text
    assert "30" in text
    assert "200" in text
    assert "L4" in text
    assert "A100" in text
