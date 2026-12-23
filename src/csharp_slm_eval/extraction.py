"""Extract C# source from model completions that may include markdown fences."""

from __future__ import annotations

import re

_CSHARP_FENCE = re.compile(
    r"```(?:csharp|cs|c#)\s*\n(.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_ANY_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def extract_csharp(completion: str) -> str:
    """Return the first C# code block, or the stripped raw completion.

    Preference order:
    1. Fenced block tagged csharp / cs / c#
    2. First unlabeled or otherwise tagged fenced block
    3. The raw completion with surrounding whitespace removed
    """
    if completion is None:
        return ""
    text = str(completion)
    csharp_match = _CSHARP_FENCE.search(text)
    if csharp_match:
        return csharp_match.group(1).strip()
    any_match = _ANY_FENCE.search(text)
    if any_match:
        return any_match.group(1).strip()
    return text.strip()
