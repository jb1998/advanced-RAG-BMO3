"""Free: for wrong tune turns with the gold page in the prompt, did the model use the gold program's numbers (operation error) or other numbers (cell error)?"""
import json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from twin.contracts import ProgramReply, parse_reply
from twin.data import load

pages, convs = load()
gold = {(c.conv_id, t): tn for c in convs for t, tn in enumerate(c.turns)}
rows = json.load(open("outputs/run_abstain_retry6.json"))["turns"]
NUM = re.compile(r"\d[\d,]*\.?\d*")
SKIP = {100.0, 1000.0, 1000000.0}

def vals(text):
    out = []
    for m in NUM.findall(text):
        try: out.append(round(float(m.replace(",", "")), 4))
        except ValueError: pass
    return [v for v in out if v not in SKIP]

kinds, ex = Counter(), {}
for r in rows:
    if r.get("is_null") or r["correct"] or not r["in_prompt"]: continue
    g = gold[(r["conv_id"], r["turn"])]
    reply = parse_reply(r["raw_reply"], True)
    expr = reply.expression if isinstance(reply, ProgramReply) else ""
    mv, gv = set(vals(expr)), set(vals(g.program))
    if not gv:
        k = "gold uses only earlier steps / constants"
    elif not mv:
        k = "model gave no numbers"
    elif mv == gv:
        k = "operation error (same numbers)"
    elif gv <= mv:
        k = "extra number added (gold numbers all used)"
    elif mv & gv:
        k = "cell error: some right, some wrong numbers"
    else:
        k = "cell error: none of the gold numbers"
    kinds[k] += 1
    ex.setdefault(k, []).append((r["question"][:70], g.program[:60], expr[:60], r["gold"], r["pred"]))
for k, n in kinds.most_common():
    print(f"{n:3} {k}")
    for e in ex[k][:3]: print("      ", e)
