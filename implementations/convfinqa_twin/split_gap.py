import json, re, sys, collections, statistics as st
sys.path.insert(0, ".")
from twin.data import load
from twin import runinfo
pages, convs = load()
by = {c.conv_id: c for c in convs}
tune_ids = {c.conv_id for c in runinfo.split_conversations(convs, "tune")}
def rows(tag): return [r for r in json.load(open(f"outputs/{'run_'+tag}.json"))["turns"] if not r["is_null"]]
T, H = rows("abstain_retry6"), rows("heldout_final_report")
print("turns", len(T), len(H), "convs", len({r['conv_id'] for r in T}), len({r['conv_id'] for r in H}))
acc = lambda xs: round(sum(r["correct"] for r in xs)/len(xs), 3) if xs else None
def table(name, key, rs=(("tune",T),("held",H)), minn=8):
    print(f"\n== {name}")
    keys = sorted({key(r) for _,x in rs for r in x}, key=str)
    for k in keys:
        out = []
        for lab, x in rs:
            g = [r for r in x if key(r) == k]
            out.append(f"{lab} n={len(g):4d} acc={acc(g)}" if g else f"{lab} n=0")
        print(f"  {str(k):28s}", " | ".join(out))
conv = lambda r: by[r["conv_id"]]
turn = lambda r: conv(r).turns[r["turn"]]
# base
for lab, x in (("tune",T),("held",H)):
    print(lab, "acc", acc(x), "in_prompt", round(sum(r["in_prompt"] for r in x)/len(x),3),
          "abstain", round(sum(r["pred"]=="ABSTAIN" for r in x)/len(x),3),
          "mean turns/conv", round(len(x)/len({r['conv_id'] for r in x}),2))
table("conversation length (answerable turns)", lambda r: min(sum(1 for q in H+T if q['conv_id']==r['conv_id']),6) if False else None) if False else None
clen = collections.Counter(r["conv_id"] for r in T+H)
table("conv length", lambda r: min(clen[r["conv_id"]], 7))
table("turn index", lambda r: min(r["turn"], 6))
table("gold page in prompt", lambda r: r["in_prompt"])
table("gold page rank", lambda r: min(r["gold_page_rank"], 6))
# first-turn vs follow-up; first-error position
def cohort(x):
    d = collections.defaultdict(list)
    for r in sorted(x, key=lambda r: (r["conv_id"], r["turn"])): d[r["conv_id"]].append(r)
    return d
for lab, x in (("tune",T),("held",H)):
    c = cohort(x); fe = collections.Counter(); after = [0,0]; clean = [0,0]
    for cid, rs in c.items():
        err = next((i for i, r in enumerate(rs) if not r["correct"]), None)
        fe["none" if err is None else min(err, 5)] += 1
        for i, r in enumerate(rs):
            if err is not None and i > err: after[0] += r["correct"]; after[1] += 1
            elif err is None or i <= err: clean[0] += r["correct"]; clean[1] += 1
    print(lab, "first-error position (turn idx)", dict(sorted(fe.items(), key=str)),
          "| acc after an error", round(after[0]/after[1],3), "(n=%d)"%after[1], "| acc up to first error", round(clean[0]/clean[1],3))
# wrong on turn 0 per split
table("first turn only", lambda r: r["turn"]==0)
# company / filings in scope
yrs = collections.defaultdict(set)
for p in pages.values(): yrs[p.company].add(p.year)
table("n filing years of the company in corpus", lambda r: min(len(yrs[conv(r).company]),5))
npages = collections.Counter(p.company for p in pages.values())
table("pages in corpus for the company (bucket)", lambda r: min(npages[conv(r).company]//20*20, 100))
# page features
def pf(r):
    p = pages[conv(r).page_id]; return p
table("table rows (bucket)", lambda r: min(len(pf(r).table)//5*5, 25))
table("table cols", lambda r: min(max((len(x) for x in pf(r).table), default=0), 8))
table("page text chars (bucket)", lambda r: min(len(" ".join(pf(r).pre_text+pf(r).post_text))//1000, 6))
table("page year", lambda r: pf(r).year)
# gold program features
def nsteps(r): return min(len(re.findall(r"\w+\(", turn(r).program)), 5)
def lastop(r):
    m = re.findall(r"(\w+)\(", turn(r).program); return m[-1] if m else "lookup"
table("gold #steps", nsteps); table("gold last op", lastop)
def gold_kind(r):
    g = turn(r).gold
    return "yesno" if isinstance(g, str) else ("pct-ish |g|<1" if abs(g) < 1 else ("large>=1000" if abs(g) >= 1000 else "1..1000"))
table("gold magnitude", gold_kind)
# question wording
def qtype(r):
    q = turn(r).question.lower()
    if re.search(r"percent|%|growth rate|rate of", q): return "percent/rate"
    if re.search(r"\bchange|difference|increase|decrease|rise|fall|grew", q): return "change/diff"
    if re.search(r"\btotal|sum|combined", q): return "total"
    if re.search(r"\bwhat about|^and |\band in\b|\bin \d{4}\?$", q): return "bare follow-up"
    if re.search(r"how many|what was|what is", q): return "lookup"
    return "other"
table("question wording", qtype)
table("question mentions a year", lambda r: bool(re.search(r"\b(19|20)\d\d\b", turn(r).question)))
table("question length (words)", lambda r: min(len(turn(r).question.split())//5*5, 30))
# pronoun / reference
table("refers to earlier (that/this/it/those)", lambda r: bool(re.search(r"\b(that|this|it|those|these|the same|then)\b", turn(r).question.lower())) and r["turn"]>0)
# how many distinct pages shown per company vs gold; gold page not top1 but shown
table("gold page is top-1 shown", lambda r: bool(r["pages_shown"]) and r["pages_shown"][0]==conv(r).page_id)
# cause
for lab, x in (("tune",T),("held",H)):
    c = collections.Counter(r.get("cause") for r in x if not r["correct"]); n=len(x)
    print(lab, "causes (share of all turns):", {k: round(v/n,3) for k,v in c.most_common()})
# distinct companies
for lab, x in (("tune",T),("held",H)):
    cs = collections.defaultdict(list)
    for r in x: cs[conv(r).company].append(r)
    print(lab, "companies", len(cs))
# accuracy by company, worst held-out with n
cs = collections.defaultdict(list)
for r in H: cs[conv(r).company].append(r)
print("\nheld-out worst companies (n>=15):", sorted(((acc(v), len(v), k) for k, v in cs.items() if len(v) >= 15))[:8])
# overlap of companies between splits
tc = {conv(r).company for r in T}; hc = {conv(r).company for r in H}
print("companies in both:", len(tc & hc), "tune-only", len(tc-tc&hc if False else tc-hc), "held-only", len(hc-tc))
# page overlap: do held-out gold pages share a doc with tune
print("held-out turns on a company seen in tune:", round(sum(conv(r).company in tc for r in H)/len(H),3))
# per-year pages shown: how many distinct years shown vs gold year
def shown_years(r): return len({pages[p].year for p in r["pages_shown"] if p in pages})
table("distinct filing years in prompt", shown_years)
table("shown pages from other filing year than gold", lambda r: sum(1 for p in r["pages_shown"] if p in pages and pages[p].year != pf(r).year))
