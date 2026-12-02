"""--answer pointer: the model points at numbers by address; Python looks them up and runs the program.

Two ideas, from the gold audit (most first errors are a wrong number, not wrong arithmetic):

1. Every number on the pages has an address. Table cells are ``P{page}.R{row}C{col}`` (the grid keeps its markdown
   layout, only row and column numbers are added); numbers in the text are ``P{page}.T{k}``, tagged in brackets right
   after the number. The page prefix makes the page an operand comes from explicit.
2. The conversation is one growing program. Each turn adds steps ``#n = op(arg, arg)``; an argument is an address, an
   earlier step ``#n`` or a plain number (100, 1000). The model may also re-write an earlier step ("fix"), and later
   steps that use it are re-computed. Earlier answers are never re-scored.

Steps are stored with their addresses already resolved to (value, label), so a later turn that shows other pages can
still read and reuse them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .contracts import Operand, PriorTurn
from .data import ABSTAIN, Page

_ID = re.compile(r"^P(\d+)\.(?:R(\d+)C(\d+)|T(\d+))$")
_STEP = re.compile(r"^\s*(\w+)\s*\((.*)\)\s*$")
_CELL_NUM = re.compile(r"(\(\s*)?(-)?\s*\$?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)")
# a number in running text: not part of a word, not a bare year
_TEXT_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?![\w.]*\w)(\s*%)?")
OPS = ("add", "subtract", "multiply", "divide", "greater")


def cell_value(cell: str) -> float | None:
    """The number printed in a table cell, unsigned: '( 123 )' and '-123' give 123. None if there is none."""
    m = _CELL_NUM.search(cell)
    if not m:
        return None
    return float(m.group(3).replace(",", ""))  # the magnitude as printed; the model applies any sign itself


def _is_year(token: str) -> bool:
    return bool(re.fullmatch(r"(19|20)\d\d", token))


@dataclass
class Ref:
    value: float
    label: str  # "row | column" for a cell, the surrounding words for a text number


@dataclass
class AddressedPages:
    texts: list[str]
    refs: dict[str, Ref]


def _tag_text(text: str, p: int, start: int, refs: dict[str, Ref]) -> tuple[str, int]:
    out, k, last = [], start, 0
    for m in _TEXT_NUM.finditer(text):
        token = m.group(1)
        if _is_year(token):
            continue
        k += 1
        ident = f"P{p}.T{k}"
        before = text[max(0, m.start() - 40):m.start()].split()[-4:]
        refs[ident] = Ref(float(token.replace(",", "")), " ".join(before))
        out.append(text[last:m.end()] + f" [{ident}]")
        last = m.end()
    out.append(text[last:])
    return "".join(out), k


def address_page(page: Page, p: int, refs: dict[str, Ref]) -> str:
    """The page as the prompt shows it, with addresses; fills refs with every address's value."""
    pre, k = _tag_text(" ".join(page.pre_text), p, 0, refs)
    post, _ = _tag_text(" ".join(page.post_text), p, k, refs)
    grid = ""
    if page.table:
        width = max(len(r) for r in page.table)
        rows = [list(r) + [""] * (width - len(r)) for r in page.table]
        head = rows[0]
        lines = ["| R | " + " | ".join([head[0]] + [f"{h} [C{j}]" for j, h in enumerate(head[1:], 1)]) + " |",
                 "|" + "---|" * (width + 1)]
        for i, r in enumerate(rows[1:], 1):
            lines.append(f"| R{i} | " + " | ".join(r) + " |")
            for j, c in enumerate(r[1:], 1):
                v = cell_value(c)
                if v is not None:
                    refs[f"P{p}.R{i}C{j}"] = Ref(v, f"{r[0].strip()} | {head[j].strip()}")
        grid = "\n".join(lines)
    return "\n\n".join(x for x in (f"PAGE P{p} {page.header}", pre, grid, post) if x)


def address_pages(pages: list[Page]) -> AddressedPages:
    refs: dict[str, Ref] = {}
    return AddressedPages([address_page(pg, i, refs) for i, pg in enumerate(pages, 1)], refs)


# --------------------------------------------------------------------------- #
# The conversation's program
# --------------------------------------------------------------------------- #
@dataclass
class Step:
    op: str  # one of OPS, or "" for a bare value / reference
    args: list  # each ("ref", n) | ("num", value, label)
    turn: int
    value: float | str | None = None
    fixed: bool = False

    def render(self, n: int) -> str:
        def arg(a) -> str:
            if a[0] == "ref":
                return f"#{a[1]}"
            return f"{a[1]:g}" + (f" {{{a[2]}}}" if a[2] else "")

        body = ", ".join(arg(a) for a in self.args)
        expr = f"{self.op}({body})" if self.op else body
        val = "?" if self.value is None else (self.value if isinstance(self.value, str) else f"{self.value:.6g}")
        return f"#{n} = {expr} -> {val}" + (" (fixed)" if self.fixed else "")


class PointerError(ValueError):
    pass


@dataclass
class Program:
    steps: list[Step] = field(default_factory=list)

    def _arg(self, text: str, refs: dict[str, Ref], limit: int):
        t = text.strip().strip('"')
        if t.startswith("#"):
            n = int(t[1:])
            if not 0 <= n < limit:
                raise PointerError(f"step {t} does not exist yet")
            return ("ref", n)
        if t.startswith("const_"):
            return ("num", float(t[6:].replace("m", "-")), "")
        if _ID.match(t):
            if t not in refs:
                raise PointerError(f"no number at {t}")
            return ("num", refs[t].value, refs[t].label)
        try:
            return ("num", float(t.replace(",", "")), "")
        except ValueError:
            raise PointerError(f"bad argument {t!r}") from None

    def parse_step(self, text: str, refs: dict[str, Ref], limit: int, turn: int) -> Step:
        m = _STEP.match(text)
        if not m:
            return Step("", [self._arg(text, refs, limit)], turn)
        op = m.group(1).lower()
        if op not in OPS:
            raise PointerError(f"unknown operation {op}")
        args = [self._arg(a, refs, limit) for a in m.group(2).split(",") if a.strip()]
        if len(args) != 2 and not (op == "add" and len(args) > 2):
            raise PointerError(f"{op} needs two arguments")
        return Step(op, args, turn)

    def _value(self, a):
        if a[0] == "num":
            return a[1]
        v = self.steps[a[1]].value
        if not isinstance(v, float):
            raise PointerError(f"#{a[1]} has no numeric value")
        return v

    def evaluate(self, start: int = 0) -> None:
        for s in self.steps[start:]:
            vals = [self._value(a) for a in s.args]
            if not s.op:
                s.value = float(vals[0])
            elif s.op == "add":
                s.value = sum(vals)
            elif s.op == "subtract":
                s.value = vals[0] - vals[1]
            elif s.op == "multiply":
                s.value = vals[0] * vals[1]
            elif s.op == "divide":
                if vals[1] == 0:
                    raise PointerError("division by zero")
                s.value = vals[0] / vals[1]
            elif s.op == "greater":
                s.value = "yes" if vals[0] > vals[1] else "no"

    def apply(self, reply: dict, refs: dict[str, Ref], turn: int) -> tuple[float | str, list[Operand]]:
        """Add one turn's steps (and fixes). Returns (answer, operands used). Leaves the program unchanged on error."""
        if not isinstance(reply.get("steps"), list) or not reply["steps"]:
            raise PointerError("no steps")
        saved = [Step(s.op, list(s.args), s.turn, s.value, s.fixed) for s in self.steps]
        try:
            first_fix = len(self.steps)
            for key, text in (reply.get("fix") or {}).items():
                n = int(str(key).lstrip("#"))
                if not 0 <= n < len(self.steps):
                    raise PointerError(f"cannot fix #{n}")
                new = self.parse_step(str(text), refs, n, self.steps[n].turn)
                new.fixed = True
                self.steps[n] = new
                first_fix = min(first_fix, n)
            self.evaluate(first_fix)
            start = len(self.steps)
            for text in reply["steps"]:
                self.steps.append(self.parse_step(str(text), refs, len(self.steps), turn))
            self.evaluate(start)
        except (PointerError, ValueError, ZeroDivisionError, OverflowError, TypeError):
            self.steps = saved
            raise
        new_steps = self.steps[start:]
        operands = [Operand(item=a[2].split(" | ")[0], year=(a[2].split(" | ") + [None])[1], value=a[1])
                    for s in new_steps for a in s.args if a[0] == "num" and a[2]]
        return new_steps[-1].value, operands

    def render_turn(self, turn: int) -> str:
        return "\n".join("  " + s.render(n) for n, s in enumerate(self.steps) if s.turn == turn)


# --------------------------------------------------------------------------- #
# Prompt and reply
# --------------------------------------------------------------------------- #
POINTER_FORMAT = (
    "- Every number on the pages has an address. A table cell is P<page>.R<row>C<column>, using the R and C numbers "
    "in the grid. A number in the text is P<page>.T<k>, shown in brackets right after it.\n"
    "- An address gives the number as printed, without its sign. A bracketed or minus cell is still its printed "
    "number; apply a sign only if the question needs it.\n"
    "- Never type a number that is on a page; use its address. Plain numbers are only for constants such as 100 or "
    "1000, or a year.\n"
    "- The conversation so far is one program: each earlier answer is a step #n with its value.\n"
    "- Write this answer as new steps. A step is op(a, b) with op one of add, subtract, multiply, divide, greater, "
    "and a and b each an address, an earlier step #n, or a constant. add may take more than two arguments. A value read straight from a page is a single "
    "step that is just its address.\n"
    "- New steps are numbered from the NEXT STEP number given; a later step may use an earlier one. The last step is "
    "the answer.\n"
    "- If the page states a figure in thousands, millions or billions and the question needs another unit, multiply "
    "by the constant (1000, 1000000).\n"
    "- If an earlier step was wrong, put its corrected form in \"fix\", e.g. {\"#1\": \"subtract(P1.R2C1, P1.R2C2)\"}. "
    "Otherwise leave \"fix\" empty.\n"
    "- Return only the JSON object, with no words before or after it: {\"operation\": \"<one of: lookup, difference, ratio, percent_change, sum>\", "
    "\"steps\": [\"<step>\", ...], \"fix\": {}, \"abstain\": false}."
)


def pointer_prompt(addressed: AddressedPages, history: list[tuple[str, str]], program: Program, question: str) -> str:
    docs = "\n\n---\n\n".join(addressed.texts) or "(no pages found)"
    convo = []
    for t, (q, a) in enumerate(history):
        steps = program.render_turn(t)
        convo.append(PriorTurn(question=q, answer=a).render() + (f"\n{steps}" if steps else ""))
    return (f"PAGES:\n{docs}\n\nCONVERSATION SO FAR:\n{chr(10).join(convo) or '(none)'}\n\n"
            f"NEXT STEP: #{len(program.steps)}\n\nQUESTION: {question}")


def parse_pointer_reply(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def answer_turn(raw: str, addressed: AddressedPages, program: Program, turn: int) -> tuple[float | str, list[Operand]]:
    """Model reply -> (answer, operands), updating the program. Abstain, unparseable or unresolvable -> ABSTAIN."""
    from .answer import tidy

    reply = parse_pointer_reply(raw)
    if reply is None or reply.get("abstain") is True:
        return ABSTAIN, []
    try:
        value, operands = program.apply(reply, addressed.refs, turn)
    except (PointerError, ValueError, ZeroDivisionError, OverflowError, TypeError):
        return ABSTAIN, []
    return (tidy(value) if isinstance(value, float) else value), operands
