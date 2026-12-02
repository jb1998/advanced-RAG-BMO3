"""Gold-label audit, $0: how much of a run's error is the label's, not the model's.

For every scored turn it executes the gold program and checks it against the page and the question:

  gold_not_executable   the gold program does not reproduce the gold answer
  gold_operand_off_page a gold operand is on neither the table nor the text of the page
  gold_op_contradicts   the question's wording names one operation, the gold program does another
                        ("percentage change" but no divide, or "change"/"difference" but it divides)

Then, for one run's wrong turns, it says how the model's reply relates to the gold program:

  same_operands_other_op  the model used the gold numbers but combined them differently
  other_operands          at least one model operand is not a gold operand

Usage: uv run --with pydantic python gold_audit.py [run_tag ...]   (default abstain_retry6)
Writes outputs/gold_audit.json.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from twin import runinfo  # noqa: E402
from twin.answer import is_correct  # noqa: E402
from twin.contracts import ProgramReply, parse_reply  # noqa: E402
from twin.data import load  # noqa: E402

OUT = Path(__file__).parent / "outputs"
_STEP = re.compile(r"(\w+)\(([^)]*)\)")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _val(arg: str, results: list[float]) -> float:
    arg = arg.strip()
    if arg.startswith("#"):
        return results[int(arg[1:])]
    if arg.startswith("const_"):
        return float(arg[6:].replace("m", "-"))  # const_100 -> 100, const_m1 -> -1
    return float(arg.replace(",", "").replace("%", ""))


def run_program(program: str) -> float | str | None:
    """Execute a FinQA program (add/subtract/multiply/divide/exp/greater, #n references). None if unsupported."""
    results: list = []
    for op, args in _STEP.findall(program):
        parts = [a for a in args.split(",") if a.strip()]
        try:
            a, b = (_val(x, results) for x in parts[:2]) if len(parts) >= 2 else (_val(parts[0], results), None)
        except (ValueError, IndexError):
            return None
        if op == "add":
            r = a + b
        elif op == "subtract":
            r = a - b
        elif op == "multiply":
            r = a * b
        elif op == "divide":
            r = a / b if b else None
        elif op == "exp":
            r = a ** b
        elif op == "greater":
            r = "yes" if a > b else "no"
        else:
            return None
        if r is None:
            return None
        results.append(r)
    if not results:  # a bare number
        try:
            return float(program.replace(",", ""))
        except ValueError:
            return None
    return results[-1]


def _numbers(text: str) -> set[float]:
    out = set()
    for t in _NUM.findall(text.replace("$", "")):
        try:
            out.add(round(abs(float(t.replace(",", ""))), 4))
        except ValueError:
            pass
    return out


def gold_operands(program: str) -> list[float]:
    vals = []
    for _, args in _STEP.findall(program):
        for a in args.split(","):
            a = a.strip()
            if a and not a.startswith(("#", "const_")):
                try:
                    vals.append(round(abs(float(a.replace(",", ""))), 4))
                except ValueError:
                    pass
    if not vals and _NUM.fullmatch(program.strip() or "x"):
        vals.append(round(abs(float(program.replace(",", ""))), 4))
    return vals


_PCT = re.compile(r"percent(age)? (change|increase|decrease|growth|decline)|growth rate|% change|rate of (change|growth|decline)")
_DIFF = re.compile(r"\b(change|difference|increase|decrease)\b")


def op_contradicts(question: str, program: str) -> bool:
    q = question.lower()
    last = _STEP.findall(program)[-1][0] if _STEP.findall(program) else "lookup"
    divides = last == "divide"
    if _PCT.search(q):
        return not divides
    if _DIFF.search(q) and not re.search(r"percent|%|rate|portion|proportion|ratio|relative|relation|divid|over the|represent|quotient|per ", q):
        return divides
    return False


def label_flags(question: str, gold, program: str, page) -> list[str]:
    flags = []
    run = run_program(program)
    if run is None or not is_correct(run if isinstance(run, str) else float(run), gold, lenient=True):
        flags.append("gold_not_executable")
    on_page = _numbers(" ".join(page.pre_text + page.post_text)) | {
        v for r in page.table for c in r for v in _numbers(c)}
    if any(v not in on_page for v in gold_operands(program)):
        flags.append("gold_operand_off_page")
    if op_contradicts(question, program):
        flags.append("gold_op_contradicts")
    return flags


def main(tags: list[str]) -> None:
    pages, convs = load()
    by_id = {c.conv_id: c for c in convs}
    tune_ids = {c.conv_id for c in runinfo.split_conversations(convs, "tune")}

    every = Counter()
    for c in convs:
        for t in c.turns:
            every["turns"] += 1
            for f in label_flags(t.question, t.gold, t.program, pages[c.page_id]):
                every[f] += 1
    report = {"all_dev_turns": dict(every), "runs": {}}
    print("all dev turns:", dict(every))

    for tag in tags:
        rows = [r for r in json.loads((OUT / f"run_{tag}.json").read_text())["turns"] if not r["is_null"]]
        split = "tune" if all(r["conv_id"] in tune_ids for r in rows) else "heldout/all"
        wrong_before: dict[str, bool] = {}
        stats, detail = Counter(), []
        for r in sorted(rows, key=lambda r: (r["conv_id"], r["turn"])):
            conv = by_id[r["conv_id"]]
            turn = conv.turns[r["turn"]]
            flags = label_flags(turn.question, turn.gold, turn.program, pages[conv.page_id])
            first = not wrong_before.get(r["conv_id"], False)
            stats["turns"] += 1
            stats["label_suspect"] += bool(flags)
            if not r["correct"]:
                stats["wrong"] += 1
                stats["wrong_first" if first else "wrong_cascade"] += 1
                if flags:
                    stats["wrong_label_suspect"] += 1
                    stats["wrong_first_label_suspect"] += first
                reply = parse_reply(r["raw_reply"] or "", True)
                mine = sorted(round(abs(o.value), 4) for o in reply.operands if o.value is not None) \
                    if isinstance(reply, ProgramReply) else []
                gold_ops = sorted(set(gold_operands(turn.program)))
                if first:
                    kind = ("same_operands_other_op" if mine and set(mine) <= set(gold_ops) | {0.0}
                            else "other_operands" if mine else "no_operands")
                    stats[f"first_{kind}"] += 1
                detail.append({"conv_id": r["conv_id"], "turn": r["turn"], "first_error": first,
                               "question": turn.question, "gold": turn.gold, "gold_program": turn.program,
                               "pred": r["pred"], "model_operands": mine, "label_flags": flags})
                wrong_before[r["conv_id"]] = True
        n, w = stats["turns"], stats["wrong"]
        acc = (n - w) / n
        clean_n = n - stats["label_suspect"]
        clean_acc = (clean_n - (w - stats["wrong_label_suspect"])) / clean_n if clean_n else None
        summary = {**stats, "split": split, "turn_accuracy": round(acc, 4),
                   "accuracy_on_unflagged_turns": round(clean_acc, 4) if clean_acc is not None else None}
        report["runs"][tag] = {"summary": summary, "wrong_turns": detail}
        print(f"\n{tag}: {summary}")

    (OUT / "gold_audit.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"\nwrote {OUT / 'gold_audit.json'}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["abstain_retry6"])
