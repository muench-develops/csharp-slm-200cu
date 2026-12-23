from typing import Any

from csharp_slm_eval.assemble import assemble_program
from csharp_slm_eval.models import CsharpTask


def _task(**overrides: Any) -> CsharpTask:
    data: dict[str, Any] = {
        "task_id": "t",
        "category": "algorithms",
        "prompt": "Add two ints",
        "canonical_solution": "",
        "test_code": "public class SolutionTests { [Fact] public void Ok() { Assert.Equal(3, Solution.Add(1, 2)); } }",
        "entry_point": "Add",
        "class_name": "Solution",
        "method_signature": "public static int Add(int a, int b)",
        "test_framework": "xunit",
    }
    data.update(overrides)
    return CsharpTask(**data)


def test_wraps_method_body_with_signature() -> None:
    source = assemble_program(_task(), "return a + b;")
    assert "public static int Add(int a, int b)" in source
    assert "return a + b;" in source
    assert "class Solution" in source
    assert "SolutionTests" in source
    assert "using Xunit;" in source


def test_uses_full_class_completion_as_is() -> None:
    completion = """
public static class Solution
{
    public static int Add(int a, int b) { return a + b; }
}
"""
    source = assemble_program(_task(), completion)
    assert source.count("class Solution\n") + source.count("class Solution\r") + source.count("class Solution ") == 1
    assert "public static class Solution" in source
    assert "return a + b;" in source


def test_wraps_standalone_method_in_class() -> None:
    completion = "public static int Add(int a, int b) { return a + b; }"
    source = assemble_program(_task(), completion)
    assert "class Solution" in source
    assert completion in source


def test_console_framework_concatenates_prompt_completion_and_tests() -> None:
    task = _task(
        test_framework="console",
        prompt="class Problem {\n    public static int Id(int x) {\n",
        test_code="    }\n    public static void Main() { Debug.Assert(Id(1)==1); }\n}\n",
        class_name="Problem",
        entry_point="Id",
        method_signature="public static int Id(int x)",
    )
    source = assemble_program(task, "        return x;\n")
    assert source.startswith("class Problem")
    assert "return x;" in source
    assert "Debug.Assert" in source
