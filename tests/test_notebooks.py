import json
from pathlib import Path

import nbformat
import pytest

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
REQUIRED = [
    "01_world_a_pretrain_from_scratch.ipynb",
    "02_world_b_finetune_slm.ipynb",
    "03_evaluate_and_plot.ipynb",
]


@pytest.mark.parametrize("name", REQUIRED)
def test_notebook_is_valid_nbformat(name: str) -> None:
    path = NOTEBOOK_DIR / name
    assert path.is_file(), f"missing notebook {name}"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert raw["cells"]


@pytest.mark.parametrize("name", REQUIRED)
def test_notebook_documents_drive_and_budget(name: str) -> None:
    path = NOTEBOOK_DIR / name
    notebook = nbformat.read(path, as_version=4)
    text = "\n".join(cell.source if isinstance(cell.source, str) else "".join(cell.source) for cell in notebook.cells)
    lowered = text.lower()
    assert "google drive" in lowered or "drive.mount" in lowered
    assert "compute unit" in lowered or " cu" in lowered
    if name.startswith("01") or name.startswith("02"):
        assert "resume" in lowered
        assert "checkpoint" in lowered
        for marker in ("5", "15", "40", "85"):
            assert marker in text
    if name.startswith("03"):
        assert "dotnet" in lowered
        assert "csharp_slm_eval" in lowered


def test_world_a_mentions_tokenizer_and_125m() -> None:
    path = NOTEBOOK_DIR / "01_world_a_pretrain_from_scratch.ipynb"
    text = path.read_text(encoding="utf-8").lower()
    assert "tokenizer" in text
    assert "125" in text
    assert "llama" in text


def test_world_b_mentions_qwen_and_zero_shot() -> None:
    path = NOTEBOOK_DIR / "02_world_b_finetune_slm.ipynb"
    text = path.read_text(encoding="utf-8").lower()
    assert "qwen2.5-coder-1.5b" in text
    assert "zero-shot" in text or "zero shot" in text
    assert "lora" in text
