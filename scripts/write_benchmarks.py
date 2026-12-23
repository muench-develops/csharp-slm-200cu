#!/usr/bin/env python3
"""Write the bundled starter evaluation tasks and fine-tuning split."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "benchmarks" / "starter_csharp_tasks.jsonl"
TRAIN = ROOT / "benchmarks" / "train_csharp_functions.jsonl"


def task(
    task_id: str,
    category: str,
    prompt: str,
    entry_point: str,
    method_signature: str,
    canonical_solution: str,
    test_code: str,
) -> dict[str, str]:
    return {
        "task_id": task_id,
        "category": category,
        "prompt": prompt.strip() + "\n",
        "canonical_solution": canonical_solution.strip() + "\n",
        "test_code": test_code.strip() + "\n",
        "entry_point": entry_point,
        "class_name": "Solution",
        "method_signature": method_signature,
        "test_framework": "xunit",
    }


STARTER_TASKS = [
    task(
        "csharp_starter/001_add_two_integers",
        "algorithms",
        """
Implement `Add` so it returns the sum of two 32-bit integers.

```csharp
public static class Solution
{
    public static int Add(int a, int b)
    {
        // Your code here
    }
}
```
""",
        "Add",
        "public static int Add(int a, int b)",
        """
public static class Solution
{
    public static int Add(int a, int b)
    {
        return a + b;
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void AddsPositiveNumbers() => Assert.Equal(5, Solution.Add(2, 3));

    [Fact]
    public void AddsNegativesAndZero()
    {
        Assert.Equal(-4, Solution.Add(-1, -3));
        Assert.Equal(7, Solution.Add(7, 0));
    }
}
""",
    ),
    task(
        "csharp_starter/002_binary_search",
        "algorithms",
        """
Implement iterative binary search over a sorted integer array.
Return the index of `target`, or -1 when the value is absent.
The input array may be empty.
""",
        "BinarySearch",
        "public static int BinarySearch(int[] values, int target)",
        """
public static class Solution
{
    public static int BinarySearch(int[] values, int target)
    {
        if (values == null || values.Length == 0)
        {
            return -1;
        }

        int low = 0;
        int high = values.Length - 1;
        while (low <= high)
        {
            int mid = low + ((high - low) / 2);
            if (values[mid] == target)
            {
                return mid;
            }
            if (values[mid] < target)
            {
                low = mid + 1;
            }
            else
            {
                high = mid - 1;
            }
        }
        return -1;
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void FindsPresentValues()
    {
        int[] values = { 1, 3, 5, 7, 9 };
        Assert.Equal(0, Solution.BinarySearch(values, 1));
        Assert.Equal(2, Solution.BinarySearch(values, 5));
        Assert.Equal(4, Solution.BinarySearch(values, 9));
    }

    [Fact]
    public void ReturnsMinusOneWhenMissingOrEmpty()
    {
        Assert.Equal(-1, Solution.BinarySearch(new[] { 1, 3, 5 }, 4));
        Assert.Equal(-1, Solution.BinarySearch(Array.Empty<int>(), 1));
        Assert.Equal(-1, Solution.BinarySearch(null!, 1));
    }
}
""",
    ),
    task(
        "csharp_starter/003_two_sum_indices",
        "algorithms",
        """
Given an integer array and a target, return the indices of two distinct
elements that add up to the target. Return an empty array when no pair exists.
Prefer the first valid pair in nested-loop order.
""",
        "TwoSum",
        "public static int[] TwoSum(int[] nums, int target)",
        """
public static class Solution
{
    public static int[] TwoSum(int[] nums, int target)
    {
        if (nums == null)
        {
            return Array.Empty<int>();
        }

        for (int i = 0; i < nums.Length; i++)
        {
            for (int j = i + 1; j < nums.Length; j++)
            {
                if (nums[i] + nums[j] == target)
                {
                    return new[] { i, j };
                }
            }
        }
        return Array.Empty<int>();
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void FindsPair()
    {
        Assert.Equal(new[] { 0, 1 }, Solution.TwoSum(new[] { 2, 7, 11, 15 }, 9));
        Assert.Equal(new[] { 1, 2 }, Solution.TwoSum(new[] { 3, 2, 4 }, 6));
    }

    [Fact]
    public void ReturnsEmptyWhenNoPair()
    {
        Assert.Empty(Solution.TwoSum(new[] { 1, 2, 3 }, 100));
        Assert.Empty(Solution.TwoSum(Array.Empty<int>(), 0));
    }
}
""",
    ),
    task(
        "csharp_starter/004_fibonacci",
        "algorithms",
        """
Return the n-th Fibonacci number using 0-based indexing:
F(0)=0, F(1)=1, F(2)=1, F(3)=2, and so on.
Throw ArgumentOutOfRangeException when n is negative.
""",
        "Fibonacci",
        "public static int Fibonacci(int n)",
        """
public static class Solution
{
    public static int Fibonacci(int n)
    {
        if (n < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(n));
        }
        if (n <= 1)
        {
            return n;
        }

        int previous = 0;
        int current = 1;
        for (int i = 2; i <= n; i++)
        {
            int next = previous + current;
            previous = current;
            current = next;
        }
        return current;
    }
}
""",
        """
public class SolutionTests
{
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(2, 1)]
    [InlineData(7, 13)]
    [InlineData(10, 55)]
    public void ComputesKnownValues(int n, int expected) =>
        Assert.Equal(expected, Solution.Fibonacci(n));

    [Fact]
    public void RejectsNegativeInput() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => Solution.Fibonacci(-1));
}
""",
    ),
    task(
        "csharp_starter/005_merge_sorted_lists",
        "algorithms",
        """
Merge two ascending integer lists into one ascending list.
Null inputs should be treated as empty lists. Preserve duplicates.
""",
        "MergeSorted",
        "public static List<int> MergeSorted(List<int> left, List<int> right)",
        """
public static class Solution
{
    public static List<int> MergeSorted(List<int> left, List<int> right)
    {
        left ??= new List<int>();
        right ??= new List<int>();
        var merged = new List<int>(left.Count + right.Count);
        int i = 0;
        int j = 0;
        while (i < left.Count && j < right.Count)
        {
            if (left[i] <= right[j])
            {
                merged.Add(left[i++]);
            }
            else
            {
                merged.Add(right[j++]);
            }
        }
        while (i < left.Count)
        {
            merged.Add(left[i++]);
        }
        while (j < right.Count)
        {
            merged.Add(right[j++]);
        }
        return merged;
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void MergesAndKeepsDuplicates()
    {
        var merged = Solution.MergeSorted(new List<int> { 1, 3, 3 }, new List<int> { 2, 3, 4 });
        Assert.Equal(new List<int> { 1, 2, 3, 3, 3, 4 }, merged);
    }

    [Fact]
    public void TreatsNullAsEmpty()
    {
        Assert.Equal(new List<int> { 1, 2 }, Solution.MergeSorted(null!, new List<int> { 1, 2 }));
        Assert.Empty(Solution.MergeSorted(null!, null!));
    }
}
""",
    ),
    task(
        "csharp_starter/006_is_palindrome",
        "strings",
        """
Return true when the string is a palindrome after ignoring case and
non-alphanumeric characters. Null or empty strings are palindromes.
""",
        "IsPalindrome",
        "public static bool IsPalindrome(string text)",
        """
public static class Solution
{
    public static bool IsPalindrome(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return true;
        }

        int left = 0;
        int right = text.Length - 1;
        while (left < right)
        {
            while (left < right && !char.IsLetterOrDigit(text[left]))
            {
                left++;
            }
            while (left < right && !char.IsLetterOrDigit(text[right]))
            {
                right--;
            }
            if (char.ToLowerInvariant(text[left]) != char.ToLowerInvariant(text[right]))
            {
                return false;
            }
            left++;
            right--;
        }
        return true;
    }
}
""",
        """
public class SolutionTests
{
    [Theory]
    [InlineData("Racecar", true)]
    [InlineData("A man, a plan, a canal: Panama", true)]
    [InlineData("hello", false)]
    [InlineData("", true)]
    public void DetectsPalindromes(string text, bool expected) =>
        Assert.Equal(expected, Solution.IsPalindrome(text));

    [Fact]
    public void NullIsPalindrome() => Assert.True(Solution.IsPalindrome(null!));
}
""",
    ),
    task(
        "csharp_starter/007_reverse_words",
        "strings",
        """
Reverse the order of words in a sentence. Words are separated by any
whitespace. Collapse repeated whitespace and trim the result.
Return an empty string for null or whitespace-only input.
""",
        "ReverseWords",
        "public static string ReverseWords(string sentence)",
        """
public static class Solution
{
    public static string ReverseWords(string sentence)
    {
        if (string.IsNullOrWhiteSpace(sentence))
        {
            return string.Empty;
        }

        string[] words = sentence.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        Array.Reverse(words);
        return string.Join(" ", words);
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void ReversesAndCollapsesWhitespace()
    {
        Assert.Equal("world hello", Solution.ReverseWords("hello world"));
        Assert.Equal("c b a", Solution.ReverseWords("  a  b c "));
    }

    [Fact]
    public void EmptyInputs()
    {
        Assert.Equal(string.Empty, Solution.ReverseWords(null!));
        Assert.Equal(string.Empty, Solution.ReverseWords("   "));
    }
}
""",
    ),
    task(
        "csharp_starter/008_parse_csv_line",
        "strings",
        """
Parse a single CSV line into fields. Support double-quoted fields that may
contain commas. A doubled quote inside a quoted field is an escaped quote.
Do not trim unquoted fields.
""",
        "ParseCsvLine",
        "public static List<string> ParseCsvLine(string line)",
        """
public static class Solution
{
    public static List<string> ParseCsvLine(string line)
    {
        var fields = new List<string>();
        if (line == null)
        {
            return fields;
        }

        var current = new System.Text.StringBuilder();
        bool inQuotes = false;
        for (int i = 0; i < line.Length; i++)
        {
            char ch = line[i];
            if (inQuotes)
            {
                if (ch == '"')
                {
                    if (i + 1 < line.Length && line[i + 1] == '"')
                    {
                        current.Append('"');
                        i++;
                    }
                    else
                    {
                        inQuotes = false;
                    }
                }
                else
                {
                    current.Append(ch);
                }
            }
            else if (ch == '"')
            {
                inQuotes = true;
            }
            else if (ch == ',')
            {
                fields.Add(current.ToString());
                current.Clear();
            }
            else
            {
                current.Append(ch);
            }
        }
        fields.Add(current.ToString());
        return fields;
    }
}
""",
        r"""
public class SolutionTests
{
    [Fact]
    public void ParsesPlainAndQuotedFields()
    {
        Assert.Equal(new List<string> { "a", "b", "c" }, Solution.ParseCsvLine("a,b,c"));
        Assert.Equal(new List<string> { "a", "b,c", "d" }, Solution.ParseCsvLine("a,\"b,c\",d"));
        Assert.Equal(new List<string> { "say \"hi\"" }, Solution.ParseCsvLine("\"say \"\"hi\"\"\""));
    }

    [Fact]
    public void EmptyAndNull()
    {
        Assert.Equal(new List<string> { "" }, Solution.ParseCsvLine(""));
        Assert.Empty(Solution.ParseCsvLine(null!));
    }
}
""",
    ),
    task(
        "csharp_starter/009_count_vowels",
        "strings",
        """
Count English vowels (a, e, i, o, u) in a string, ignoring case.
Return 0 for null or empty input. Do not count 'y'.
""",
        "CountVowels",
        "public static int CountVowels(string text)",
        """
public static class Solution
{
    public static int CountVowels(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return 0;
        }

        int count = 0;
        foreach (char ch in text)
        {
            char lower = char.ToLowerInvariant(ch);
            if (lower == 'a' || lower == 'e' || lower == 'i' || lower == 'o' || lower == 'u')
            {
                count++;
            }
        }
        return count;
    }
}
""",
        """
public class SolutionTests
{
    [Theory]
    [InlineData("Hello", 2)]
    [InlineData("AEIOU", 5)]
    [InlineData("rhythm", 0)]
    [InlineData("", 0)]
    public void CountsVowels(string text, int expected) =>
        Assert.Equal(expected, Solution.CountVowels(text));

    [Fact]
    public void NullIsZero() => Assert.Equal(0, Solution.CountVowels(null!));
}
""",
    ),
    task(
        "csharp_starter/010_filter_even_numbers",
        "linq",
        """
Return the even integers from the input sequence, preserving order.
Use LINQ. Null input should yield an empty list.
""",
        "FilterEven",
        "public static List<int> FilterEven(IEnumerable<int> values)",
        """
public static class Solution
{
    public static List<int> FilterEven(IEnumerable<int> values)
    {
        if (values == null)
        {
            return new List<int>();
        }
        return values.Where(value => value % 2 == 0).ToList();
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void KeepsEvenValuesInOrder()
    {
        Assert.Equal(new List<int> { 2, 4, 0, -6 }, Solution.FilterEven(new[] { 1, 2, 3, 4, 0, -6 }));
    }

    [Fact]
    public void NullAndEmpty()
    {
        Assert.Empty(Solution.FilterEven(null!));
        Assert.Empty(Solution.FilterEven(Array.Empty<int>()));
    }
}
""",
    ),
    task(
        "csharp_starter/011_group_by_length",
        "linq",
        """
Group strings by length. The dictionary key is the string length and the
value is the list of strings of that length in original order.
Null entries in the input should be ignored. Null input yields an empty dictionary.
""",
        "GroupByLength",
        "public static Dictionary<int, List<string>> GroupByLength(IEnumerable<string> values)",
        """
public static class Solution
{
    public static Dictionary<int, List<string>> GroupByLength(IEnumerable<string> values)
    {
        var groups = new Dictionary<int, List<string>>();
        if (values == null)
        {
            return groups;
        }

        foreach (var group in values.Where(item => item != null).GroupBy(item => item.Length))
        {
            groups[group.Key] = group.ToList();
        }
        return groups;
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void GroupsByLength()
    {
        var grouped = Solution.GroupByLength(new[] { "a", "bb", "c", "dd", "eee" });
        Assert.Equal(new List<string> { "a", "c" }, grouped[1]);
        Assert.Equal(new List<string> { "bb", "dd" }, grouped[2]);
        Assert.Equal(new List<string> { "eee" }, grouped[3]);
    }

    [Fact]
    public void IgnoresNulls()
    {
        var grouped = Solution.GroupByLength(new string[] { "a", null!, "bb" });
        Assert.Equal(2, grouped.Count);
        Assert.Empty(Solution.GroupByLength(null!));
    }
}
""",
    ),
    task(
        "csharp_starter/012_average_or_default",
        "linq",
        """
Return the arithmetic mean of the sequence as a double.
Return 0.0 when the sequence is null or empty.
""",
        "AverageOrDefault",
        "public static double AverageOrDefault(IEnumerable<int> values)",
        """
public static class Solution
{
    public static double AverageOrDefault(IEnumerable<int> values)
    {
        if (values == null)
        {
            return 0.0;
        }
        var list = values.ToList();
        if (list.Count == 0)
        {
            return 0.0;
        }
        return list.Average();
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void ComputesMean()
    {
        Assert.Equal(2.5, Solution.AverageOrDefault(new[] { 1, 2, 3, 4 }), 5);
    }

    [Fact]
    public void EmptyOrNullIsZero()
    {
        Assert.Equal(0.0, Solution.AverageOrDefault(Array.Empty<int>()));
        Assert.Equal(0.0, Solution.AverageOrDefault(null!));
    }
}
""",
    ),
    task(
        "csharp_starter/013_clamp_value",
        "edge_cases",
        """
Clamp `value` into the inclusive range [`min`, `max`].
If `min` is greater than `max`, swap them first.
""",
        "Clamp",
        "public static int Clamp(int value, int min, int max)",
        """
public static class Solution
{
    public static int Clamp(int value, int min, int max)
    {
        if (min > max)
        {
            (min, max) = (max, min);
        }
        if (value < min)
        {
            return min;
        }
        if (value > max)
        {
            return max;
        }
        return value;
    }
}
""",
        """
public class SolutionTests
{
    [Theory]
    [InlineData(5, 0, 10, 5)]
    [InlineData(-3, 0, 10, 0)]
    [InlineData(42, 0, 10, 10)]
    [InlineData(4, 10, 0, 4)]
    public void ClampsIntoRange(int value, int min, int max, int expected) =>
        Assert.Equal(expected, Solution.Clamp(value, min, max));
}
""",
    ),
    task(
        "csharp_starter/014_safe_divide",
        "edge_cases",
        """
Divide two doubles. Return null when the divisor is 0 or either operand is NaN.
Otherwise return the quotient.
""",
        "SafeDivide",
        "public static double? SafeDivide(double numerator, double denominator)",
        """
public static class Solution
{
    public static double? SafeDivide(double numerator, double denominator)
    {
        if (double.IsNaN(numerator) || double.IsNaN(denominator) || denominator == 0.0)
        {
            return null;
        }
        return numerator / denominator;
    }
}
""",
        """
public class SolutionTests
{
    [Fact]
    public void DividesNormally()
    {
        Assert.Equal(2.5, Solution.SafeDivide(5.0, 2.0));
    }

    [Fact]
    public void ReturnsNullForZeroOrNaN()
    {
        Assert.Null(Solution.SafeDivide(1.0, 0.0));
        Assert.Null(Solution.SafeDivide(double.NaN, 1.0));
        Assert.Null(Solution.SafeDivide(1.0, double.NaN));
    }
}
""",
    ),
]


TRAIN_EXAMPLES = [
    {
        "task_id": "csharp_train/001_multiply",
        "instruction": "Write a C# method Multiply that returns the product of two integers.",
        "response": "public static class Solution\n{\n    public static int Multiply(int a, int b) => a * b;\n}\n",
    },
    {
        "task_id": "csharp_train/002_max_of_three",
        "instruction": "Write a C# method MaxOfThree that returns the largest of three integers.",
        "response": "public static class Solution\n{\n    public static int MaxOfThree(int a, int b, int c) => Math.Max(a, Math.Max(b, c));\n}\n",
    },
    {
        "task_id": "csharp_train/003_is_even",
        "instruction": "Write a C# method IsEven that returns true when n is divisible by 2.",
        "response": "public static class Solution\n{\n    public static bool IsEven(int n) => n % 2 == 0;\n}\n",
    },
    {
        "task_id": "csharp_train/004_factorial",
        "instruction": "Write a C# method Factorial for n >= 0. Throw ArgumentOutOfRangeException for negative n.",
        "response": "public static class Solution\n{\n    public static int Factorial(int n)\n    {\n        if (n < 0) throw new ArgumentOutOfRangeException(nameof(n));\n        int result = 1;\n        for (int i = 2; i <= n; i++) result *= i;\n        return result;\n    }\n}\n",
    },
    {
        "task_id": "csharp_train/005_starts_with_vowel",
        "instruction": "Write a C# method StartsWithVowel that ignores case and returns false for null or empty strings.",
        "response": "public static class Solution\n{\n    public static bool StartsWithVowel(string text)\n    {\n        if (string.IsNullOrEmpty(text)) return false;\n        char c = char.ToLowerInvariant(text[0]);\n        return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';\n    }\n}\n",
    },
    {
        "task_id": "csharp_train/006_sum_linq",
        "instruction": "Write a C# method SumPositive that uses LINQ to sum only the positive integers. Null input returns 0.",
        "response": "public static class Solution\n{\n    public static int SumPositive(IEnumerable<int> values) => values == null ? 0 : values.Where(v => v > 0).Sum();\n}\n",
    },
    {
        "task_id": "csharp_train/007_distinct_sorted",
        "instruction": "Write a C# method DistinctSorted that returns distinct integers in ascending order.",
        "response": "public static class Solution\n{\n    public static List<int> DistinctSorted(IEnumerable<int> values) => values == null ? new List<int>() : values.Distinct().OrderBy(v => v).ToList();\n}\n",
    },
    {
        "task_id": "csharp_train/008_repeat_string",
        "instruction": "Write a C# method Repeat that concatenates text n times. Return empty string when n <= 0 or text is null.",
        "response": "public static class Solution\n{\n    public static string Repeat(string text, int n)\n    {\n        if (text == null || n <= 0) return string.Empty;\n        return string.Concat(Enumerable.Repeat(text, n));\n    }\n}\n",
    },
    {
        "task_id": "csharp_train/009_last_index",
        "instruction": "Write a C# method LastIndexOfValue that returns the last index of target in an array, or -1.",
        "response": "public static class Solution\n{\n    public static int LastIndexOfValue(int[] values, int target)\n    {\n        if (values == null) return -1;\n        for (int i = values.Length - 1; i >= 0; i--)\n        {\n            if (values[i] == target) return i;\n        }\n        return -1;\n    }\n}\n",
    },
    {
        "task_id": "csharp_train/010_title_case",
        "instruction": "Write a C# method ToTitleCase that capitalizes the first letter of each whitespace-separated word.",
        "response": 'public static class Solution\n{\n    public static string ToTitleCase(string text)\n    {\n        if (string.IsNullOrWhiteSpace(text)) return string.Empty;\n        var words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);\n        for (int i = 0; i < words.Length; i++)\n        {\n            string w = words[i].ToLowerInvariant();\n            words[i] = char.ToUpperInvariant(w[0]) + w.Substring(1);\n        }\n        return string.Join(" ", words);\n    }\n}\n',
    },
]


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    write_jsonl(STARTER, STARTER_TASKS)
    write_jsonl(TRAIN, TRAIN_EXAMPLES)
    print(f"Wrote {len(STARTER_TASKS)} starter tasks to {STARTER}")
    print(f"Wrote {len(TRAIN_EXAMPLES)} training examples to {TRAIN}")


if __name__ == "__main__":
    main()
