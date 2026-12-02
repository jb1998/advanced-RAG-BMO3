"""Free: for wrong tune turns with the gold page in the prompt, is every number the gold program uses printed on the gold page?"""
import json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from twin.data import load

pages, convs = load()
gold = {(c.conv_id, t): (c, tn) for c in convs for t, tn in enumerate(c.turns)}
rows = json.load(open("outputs/run_abstain_retry6.json"))["turns"]
NUM = re.compile(r"(?<![#\w])-?\d[\d,]*\.?\d*")

def nums(text):
    out = set()
    for m in NUM.findall(text):
        try: out.add(round(abs(float(m.replace(",", ""))), 4))
        except ValueError: pass
    return out

tot = Counter(); first_wrong = Counter()
for r in rows:
    if r.get("is_null") or r["correct"] or not r["in_prompt"]: continue
    c, tn = gold[(r["conv_id"], r["turn"])]
    page = pages[c.page_id]
    on_page = nums(page.full_text())
    consts = [float(x) for x in re.findall(r"const_(m?\d[\d.]*)".replace("m?", "").replace("const_(", "const_m?("), "")]  # placeholder
    args = re.findall(r"[(,]\s*(-?\d[\d,.]*)\s*(?=[,)])", tn.program)
    vals = [round(abs(float(a.replace(",", ""))), 4) for a in args if a.strip(",.")]
    vals = [v for v in vals if v not in (100.0, 1000.0, 1000000.0)]
    missing = [v for v in vals if v not in on_page]
    key = "all gold numbers on gold page" if not missing else "some gold number not printed on page (derived / carried)"
    tot[key] += 1
    if not r["earlier_wrong"] if "earlier_wrong" in r else r["turn"] == 0:
        first_wrong[key] += 1
print("wrong turns, gold page in prompt:", sum(tot.values())); print(tot)
print("first-turn wrong:", sum(first_wrong.values())); print(first_wrong)
