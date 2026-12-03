import json, re, sys, collections
sys.path.insert(0, ".")
from twin.data import load
pages, convs = load(); by = {c.conv_id: c for c in convs}
rows = lambda t: [r for r in json.load(open(f"outputs/run_{t}.json"))["turns"] if not r["is_null"]]
T, H = rows("abstain_retry6"), rows("heldout_final_report")
conv = lambda r: by[r["conv_id"]]; acc = lambda x: sum(r["correct"] for r in x)/len(x) if x else float("nan")
# 1. gap decomposition by retrieval state: top1 / in prompt not top1 / not in prompt
def state(r): return "top1" if r["gold_page_rank"] == 1 else ("rank2-3" if 0 < r["gold_page_rank"] <= 3 else "not in prompt")
print("== decomposition: gap = sum over states share*acc")
tot = acc(T) - acc(H)
for s in ("top1", "rank2-3", "not in prompt"):
    t = [r for r in T if state(r) == s]; h = [r for r in H if state(r) == s]
    # contribution to gap from composition shift vs from accuracy shift
    comp = (len(t)/len(T) - len(h)/len(H)) * (acc(h) if h else 0)
    within = (len(t)/len(T)) * (acc(t) - acc(h))
    print(f"  {s:14s} share tune {len(t)/len(T):.3f} held {len(h)/len(H):.3f} | acc tune {acc(t):.3f} held {acc(h):.3f} | gap from composition {comp*100:+.1f} pts, from accuracy {within*100:+.1f} pts")
print(f"  total gap {tot*100:.1f} pts")
# 2. when gold page rank 2-3 and shown, why does held fail: model used which page?
wrong = [r for r in H if not r["correct"] and 1 < r["gold_page_rank"] <= 3]
print("\n== held-out wrong with gold at rank 2-3:", len(wrong), " causes:", collections.Counter(r.get("cause") for r in wrong).most_common())
# gold page vs top1 page: same company? other year? textual similarity of tables
def words(p): return set(re.findall(r"[a-z]{4,}", " ".join(c for row in p.table for c in row[:1]).lower()))
def jacc(a, b): return len(a & b) / len(a | b) if a | b else 0
def sim_top1(r):
    p0 = pages[r["pages_shown"][0]]; g = pages[r["gold_page"]]
    return jacc(words(p0), words(g)), p0.year == g.year
for lab, X in (("tune", T), ("held", H)):
    xs = [r for r in X if r["gold_page_rank"] > 1 and r["pages_shown"]]
    sims = [sim_top1(r)[0] for r in xs]
    print(lab, "turns with gold not top1:", len(xs), "mean row-label jaccard(top1,gold) %.2f" % (sum(sims)/len(sims)), "top1 same year as gold: %.2f" % (sum(sim_top1(r)[1] for r in xs)/len(xs)))
# 3. near-duplicate load: for each gold page, similarity to nearest other page of same company
comp_pages = collections.defaultdict(list)
for p in pages.values(): comp_pages[p.company].append(p)
def near(r):
    g = pages[r["gold_page"]]; gw = words(g)
    return max((jacc(gw, words(p)) for p in comp_pages[g.company] if p.page_id != g.page_id), default=0)
for lab, X in (("tune", T), ("held", H)):
    print(lab, "mean nearest-sibling jaccard %.3f" % (sum(near(r) for r in X)/len(X)), "share with sibling>=0.5: %.3f" % (sum(near(r) >= .5 for r in X)/len(X)))
b = lambda r: "sib>=.5" if near(r) >= .5 else "sib<.5"
for k in ("sib>=.5", "sib<.5"):
    print(" ", k, "tune n=%d acc=%.3f | held n=%d acc=%.3f" % (len([r for r in T if b(r)==k]), acc([r for r in T if b(r)==k]), len([r for r in H if b(r)==k]), acc([r for r in H if b(r)==k])))
# 4. per company contribution to held-out loss vs tune mean
cs = collections.defaultdict(list)
for r in H: cs[conv(r).company].append(r)
loss = sorted(((sum(not r["correct"] for r in v), len(v), round(acc(v), 3), k) for k, v in cs.items()), reverse=True)[:8]
print("\n== companies with most held-out wrong turns (wrong, n, acc, company):", loss)
print("   top-3 companies' share of all wrong turns:", round(sum(x[0] for x in loss[:3]) / sum(not r["correct"] for r in H), 3), " share of turns:", round(sum(x[1] for x in loss[:3]) / len(H), 3))
rest = [r for r in H if conv(r).company not in {x[3] for x in loss[:3]}]
print("   held-out acc excluding top-3 loss companies:", round(acc(rest), 3))
# 5. ETR deep dive
etr = cs["ETR"]
print("\n== ETR n=%d acc=%.3f in_prompt=%.2f top1=%.2f" % (len(etr), acc(etr), sum(r["in_prompt"] for r in etr)/len(etr), sum(r["gold_page_rank"]==1 for r in etr)/len(etr)))
print("   ETR distinct convs:", len({r['conv_id'] for r in etr}), " causes:", collections.Counter(r.get("cause") for r in etr if not r["correct"]).most_common())
print("   ETR pages in corpus:", len(comp_pages["ETR"]), "years:", sorted({p.year for p in comp_pages["ETR"]}))
# 6. 'total' questions & multiply & cols=2 tables: worst groups on held-out
print("\n== held-out worst slices by wrong-turn count:")
slices = {"total wording": lambda r: re.search(r"\btotal|sum|combined", conv(r).turns[r['turn']].question.lower()),
          "no year in question": lambda r: not re.search(r"\b(19|20)\d\d\b", conv(r).turns[r['turn']].question),
          "2-col table": lambda r: max((len(x) for x in pages[conv(r).page_id].table), default=0) == 2,
          "gold last op multiply": lambda r: re.findall(r"(\w+)\(", conv(r).turns[r['turn']].program)[-1:] == ["multiply"],
          "page year 2008": lambda r: pages[conv(r).page_id].year == "2008",
          "gold not top1": lambda r: r["gold_page_rank"] != 1}
for k, f in slices.items():
    g = [r for r in H if f(r)]
    print(f"   {k:24s} n={len(g):4d} acc={acc(g):.3f} wrong={sum(not r['correct'] for r in g)} ({sum(not r['correct'] for r in g)/sum(not r['correct'] for r in H):.0%} of all held-out wrong)")
# 7. oracle: if gold page were always top1 or only gold shown, how much could be gained (use gold_page_rank info only)
for lab, X in (("tune", T), ("held", H)):
    a1 = acc([r for r in X if r["gold_page_rank"] == 1])
    print(lab, "acc when gold is top-1: %.3f ; if every turn had that accuracy -> +%.1f pts" % (a1, (a1 - acc(X)) * 100))
# 8. cascade share, conversation fix
for lab, X in (("tune", T), ("held", H)):
    d = collections.defaultdict(list)
    for r in sorted(X, key=lambda r: (r["conv_id"], r["turn"])): d[r["conv_id"]].append(r)
    first_wrong_state = collections.Counter()
    for cid, rs in d.items():
        e = next((r for r in rs if not r["correct"]), None)
        if e: first_wrong_state[state(e)] += 1
    print(lab, "conversations with an error:", sum(first_wrong_state.values()), "of", len(d), "; state of the FIRST wrong turn:", dict(first_wrong_state))
