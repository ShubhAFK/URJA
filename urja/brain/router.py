"""Decide LOCAL vs CLOUD for a user utterance. Pure function - easy to test/tune."""
from __future__ import annotations

import re

_HARD = re.compile(
    r"\b(explain|why|how (?:does|do|can|would|is|are)|compare|difference|versus|vs\.?|"
    r"write|code|program|script|essay|summari[sz]e|summary|analy[sz]e|plan|"
    r"step[- ]by[- ]step|in detail|detailed|pros and cons|translate|derive|prove|calculate)\b",
    re.I,
)
# Explanation-style openers usually want a longer answer -> cloud (when available).
_EXPLAIN_OPENER = re.compile(
    r"^(?:(?:hey |ok |okay )?urja[,!.]?\s+)?(?:how (?:does|do)|why|what is|what's|what are)\b",
    re.I,
)


def choose_route(text: str, cloud_available: bool, min_words: int = 18) -> tuple[str, str, str]:
    """Returns (route, reason, cleaned_text). route in {"local", "cloud"}."""
    t = text.strip()
    low = t.lower()
    if low.startswith("/local "):
        return "local", "forced", t[7:].strip()
    if low.startswith("/cloud "):
        t = t[7:].strip()
        return ("cloud", "forced", t) if cloud_available else ("local", "cloud unavailable", t)

    if not cloud_available:
        return "local", "cloud unavailable", t
    words = len(t.split())
    if words >= min_words:
        return "cloud", "long", t
    if _EXPLAIN_OPENER.search(t):
        return "cloud", "explain-question", t
    if words >= 5 and _HARD.search(t):
        return "cloud", "hard", t
    if t.count("?") >= 2:
        return "cloud", "multi-question", t
    return "local", "short", t
