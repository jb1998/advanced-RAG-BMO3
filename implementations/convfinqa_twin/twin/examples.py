"""Real-example retrieval: show the model a few SOLVED questions from other conversations, with the gold program and
which table row/column each number came from. The pool is built from the conversations passed in (tune only), and an
example is never drawn from the question's own conversation or from any conversation on the same page (no leakage)."""
import re

from .pointer import cell_value

_WORD = re.compile(r"[a-z][a-z&'-]+")
_NUM = re.compile(r"\d[\d,]*\.?\d*")
_STOP = set("the a an of in to and for was were is are what which this that these those its their by from on at as with or "
            "than between over during total value amount percent percentage change difference how much many did does do has "
            "have had so then after before year years".split())
_SKIP = {100.0, 1000.0, 1000000.0}


def _toks(text: str) -> set[str]:
    return {w.strip("'-")[:-1] if w.endswith("s") and len(w) > 4 else w.strip("'-")
            for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def _sources(page, program: str) -> list[str]:
    """'row label | column header = value' for each program number found as a cell of the page."""
    t = page.table or []
    out = []
    for m in (x.rstrip(",.") for x in _NUM.findall(re.sub(r"#\d+|const_\w+", "", program))):
        try:
            v = round(float(m.replace(",", "")), 4)
        except ValueError:
            continue
        if v in _SKIP:
            continue
        for r in t[1:]:
            hit = next((j for j, c in enumerate(r[1:], 1) if (cv := cell_value(c)) is not None and round(cv, 4) == v), None)
            if hit is not None:
                out.append(f"{m} = row '{r[0]}', column '{t[0][hit] if hit < len(t[0]) else ''}'")
                break
    return out


class ExamplePool:
    def __init__(self, conversations, pages, k: int = 3):
        self.k = k
        self.items = []
        for c in conversations:
            if c.is_null or c.page_id not in pages:
                continue
            for turn in c.turns:
                if turn.program and _toks(turn.question):
                    self.items.append((c.conv_id, c.page_id, c.company, _toks(turn.question), turn.question, turn.program,
                                       _sources(pages[c.page_id], turn.program)))

    def block(self, conv, question: str) -> str:
        q = _toks(question)
        scored = []
        for cid, pid, comp, toks, text, prog, src in self.items:
            if cid == conv.conv_id or pid == conv.page_id or not src:
                continue
            s = len(q & toks) / max(1, len(q | toks)) + (0.15 if comp == conv.company else 0.0)
            scored.append((s, text, prog, src))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return ""
        lines = ["\n\nSolved examples from other filings (for how to pick rows and columns; do not copy numbers):"]
        for _, text, prog, src in scored[: self.k]:
            lines.append(f"- Q: {text}\n  program: {prog}\n  numbers came from: " + "; ".join(src))
        return "\n".join(lines)
