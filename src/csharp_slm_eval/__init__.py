"""C# evaluation harness and Colab compute-unit tracking for the 200 CU benchmark."""

from csharp_slm_eval.budget import BudgetTracker
from csharp_slm_eval.datasets import load_starter_tasks
from csharp_slm_eval.extraction import extract_csharp
from csharp_slm_eval.harness import (
    evaluate_completions,
    evaluate_task,
    summarize_results,
)

__all__ = [
    "BudgetTracker",
    "evaluate_completions",
    "evaluate_task",
    "extract_csharp",
    "load_starter_tasks",
    "summarize_results",
]

__version__ = "0.1.0"
