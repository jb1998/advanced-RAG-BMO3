"""Free: can plain word matching find the gold operand's ROW (and, by year, its column) on the gold page?

Per scored tune turn: take the gold program's numeric operands, find the table cells on the gold page holding them,
and ask whether the row whose label best matches the question (plus earlier questions) is one of those rows.
Reported for all turns, turns the model got right, and the model's cell-error turns (abstain_retry6).
"""
import json, math, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from twin.contracts import ProgramReply, parse_reply
from twin.data import load
from twin.pointer import cell_value
from twin.runinfo import split_conversations

pages, convs = load()
tune = split_conversations(convs, "tune")
gold_t = {(c.conv_id, t): tn for c in convs for t, tn in enumerate(c.turns)}
runs = {(r["conv_id"], int(r["turn"])): r for r in json.load(open("outputs/run_abstain_retry6.json"))["turns"]}

STOP = set("the a an of in to and for was were is are what which this that these those its their by from on at as with or "
           "than between over during total value values amount percent percentage change difference rate how much many "
           "did does do has have had so then after before year years".split())
WORD = re.compile(r"[a-z][a-z&'-]+")
YEAR = re.compile(r"\b((?:19|20)\d\d)\b")
NUM = re.compile(r"\d[\d,]*\.?\d*")
SKIP = {100.0, 1000.0, 1000000.0}

def toks(text):
    out = []
    for w in WORD.findall(text.lower()):
        w = w.strip("'-")
        if w in STOP or len(w) < 3: continue
        out.append(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out

def gold_values(program):
    vs = []
    for m in NUM.findall(re.sub(r"#\d+|const_\w+", "", program)):
        try: vs.append(round(float(m.replace(",", "")), 4))
        except ValueError: pass
    return [v for v in vs if v not in SKIP]

def cells(page):
    """(row index, col index, row label, column header, magnitude) for every numeric table cell."""
    t = page.table
    if not t: return []
    out = []
    for i, r in enumerate(t[1:], 1):
        for j, c in enumerate(r[1:], 1):
            v = cell_value(c)
            if v is not None:
                out.append((i, j, r[0], t[0][j] if j < len(t[0]) else "", round(v, 4)))
    return out

def row_scores(page, question_toks, hist_toks):
    t = page.table
    labels = [r[0] for r in t[1:]]
    df = Counter(w for l in labels for w in set(toks(l)))
    n = max(1, len(labels))
    sc = []
    for l in labels:
        lt = set(toks(l))
        if not lt: sc.append(0.0); continue
        s = sum(math.log(1 + n / df[w]) * (2.0 if w in question_toks else 1.0 if w in hist_toks else 0.0) for w in lt)
        sc.append(s / math.sqrt(len(lt)))
    return sc

def cell_error(r, g):
    reply = parse_reply(r["raw_reply"], True)
    expr = reply.expression if isinstance(reply, ProgramReply) else ""
    mv = {round(float(m.replace(",", "")), 4) for m in NUM.findall(expr) if m.replace(",", "").replace(".", "").isdigit()} - SKIP
    gv = set(gold_values(g.program))
    return bool(gv) and bool(mv) and not gv <= mv  # the model used a number the gold program does not (or missed one)

stats = {k: Counter() for k in ("all", "model right", "model wrong", "model cell-error")}
col = {k: Counter() for k in stats}
for c in tune:
    if c.is_null: continue
    page = pages[c.page_id]
    if not page.table: continue
    cl = cells(page)
    earlier = []
    seen_years = []
    for t, turn in enumerate(c.turns):
        r = runs.get((c.conv_id, t))
        q_toks = set(toks(turn.question)); h_toks = set(w for q in earlier for w in toks(q)) - q_toks
        seen_years += [int(y) for y in YEAR.findall(turn.question)]
        earlier.append(turn.question)
        if r is None or r.get("is_null") == "True" or r.get("is_null") is True: continue
        gv = gold_values(turn.program)
        if not gv: continue
        # rows (and columns) that hold each gold operand
        op_rows, op_cols = [], []
        for v in gv:
            hit = [x for x in cl if x[4] == v]
            if hit:
                op_rows.append({x[0] for x in hit}); op_cols.append({x[1] for x in hit})
        if not op_rows: continue
        sc = row_scores(page, q_toks, h_toks)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        ranked = [i + 1 for i in order]
        r1 = sum(1 for s in op_rows if ranked[0] in s) / len(op_rows)       # share of operands whose row is the top row
        a1 = all(ranked[0] in s or (len(ranked) > 1 and ranked[1] in s) for s in op_rows)  # each operand in top 2
        a3 = all(any(x in s for x in ranked[:3]) for s in op_rows)
        ok = bool(r["correct"] in (True, "True"))
        groups = ["all", "model right" if ok else "model wrong"]
        if not ok and r["in_prompt"] in (True, "True") and cell_error(r, turn): groups.append("model cell-error")
        # column by year: if a year is named, does a header containing it hold the operand's column?
        yc = None
        if seen_years:
            want = {j for j in range(1, len(page.table[0])) if any(str(y) in page.table[0][j] for y in set(seen_years))}
            if want: yc = any(s & want for s in op_cols)
        for g in groups:
            stats[g]["turns"] += 1; stats[g]["operand_row_at1"] += r1; stats[g]["each_in_top2"] += a1; stats[g]["each_in_top3"] += a3
            if yc is not None: col[g]["turns"] += 1; col[g]["year_col_has_operand"] += yc
print(f"{'group':18} {'turns':>5}  {'row@1 (share of operands)':>26} {'all operands in top2':>22} {'in top3':>8}   year-col holds an operand")
for g, s in stats.items():
    n = max(1, s["turns"]); m = max(1, col[g]["turns"])
    print(f"{g:18} {s['turns']:5d}  {s['operand_row_at1']/n:26.3f} {s['each_in_top2']/n:22.3f} {s['each_in_top3']/n:8.3f}   {col[g]['year_col_has_operand']/m:.3f} (n={col[g]['turns']})")
