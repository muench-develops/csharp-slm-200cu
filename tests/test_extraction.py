from csharp_slm_eval.extraction import extract_csharp


def test_extracts_csharp_fence() -> None:
    completion = """Here is the solution:

```csharp
public static int Add(int a, int b)
{
    return a + b;
}
```

Hope that helps.
"""
    code = extract_csharp(completion)
    assert "return a + b;" in code
    assert "```" not in code
    assert "Hope that helps" not in code


def test_extracts_cs_and_csharp_aliases() -> None:
    for lang in ("cs", "C#", "CSharp"):
        completion = f"```{lang}\nreturn 1;\n```"
        assert extract_csharp(completion).strip() == "return 1;"


def test_extracts_unlabeled_fence_when_no_csharp_fence() -> None:
    completion = "```\npublic class Solution {}\n```"
    assert "public class Solution" in extract_csharp(completion)


def test_prefers_csharp_fence_over_unlabeled_fence() -> None:
    completion = """```
not csharp
```

```csharp
public static int Id(int x) { return x; }
```
"""
    code = extract_csharp(completion)
    assert "return x;" in code
    assert "not csharp" not in code


def test_returns_raw_code_when_no_fence() -> None:
    raw = "public static int Add(int a, int b) { return a + b; }"
    assert extract_csharp(raw) == raw


def test_strips_surrounding_whitespace() -> None:
    assert extract_csharp("  \nreturn 0;\n  ") == "return 0;"


def test_empty_completion_returns_empty_string() -> None:
    assert extract_csharp("") == ""
    assert extract_csharp("   ") == ""


def test_extracts_first_csharp_block_only() -> None:
    completion = """```csharp
int First() => 1;
```
```csharp
int Second() => 2;
```
"""
    code = extract_csharp(completion)
    assert "First" in code
    assert "Second" not in code
