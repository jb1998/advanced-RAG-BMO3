"""Page order fixes applied after retrieval: a causal year re-rank and a one-call page choice."""

from __future__ import annotations

import json
import re

_YEAR = re.compile(r"\b((?:19|20)\d\d)\b")

CHOICE_SYSTEM = (
    "You pick which annual-report page a question is about.\n"
    "- Several pages may be different years of the same company's report and repeat the same tables.\n"
    "- Use the conversation so far to resolve references. If the question or the conversation names a year, prefer "
    "the page whose figures cover that year.\n"
    "- Reply with JSON only: {\"page\": <number of the best page>}."
)


def years_in(text: str) -> list[int]:
    return [int(y) for y in _YEAR.findall(text)]


def year_rerank(found: list[str], seen_years: list[int], pages: dict, bonus: int) -> list[str]:
    """Pages whose report year equals the largest year named so far move up `bonus` places (stable)."""
    if not seen_years or bonus <= 0:
        return found
    target = max(seen_years)
    keyed = [(i - (bonus if int(pages[p].year) == target else 0), i, p) for i, p in enumerate(found)]
    return [p for _, _, p in sorted(keyed)]


def choice_prompt(page_texts: list[str], history: list[tuple[str, str]], question: str) -> str:
    docs = "\n\n---\n\n".join(f"PAGE {i}:\n{t}" for i, t in enumerate(page_texts, 1))
    convo = "\n".join(f"Q: {q}\nA: {a}" for q, a in history) or "(none)"
    return f"{docs}\n\nCONVERSATION SO FAR:\n{convo}\n\nQUESTION: {question}"


def apply_choice(found: list[str], reply: str, shown: int) -> list[str]:
    """Move the chosen page (1-based among the first `shown`) to the front. Unparseable reply: unchanged."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        n = int(json.loads(m.group(0))["page"]) if m else 0
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return found
    if not 1 <= n <= min(shown, len(found)):
        return found
    return [found[n - 1]] + found[: n - 1] + found[n:]
