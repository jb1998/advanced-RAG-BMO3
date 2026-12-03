import json, re, sys, collections
sys.path.insert(0, ".")
from twin.data import load
pages, convs = load(); by = {c.conv_id: c for c in convs}
H = [r for r in json.load(open("outputs/run_heldout_final_report.json"))["turns"] if not r["is_null"]]
T = [r for r in json.load(open("outputs/run_abstain_retry6.json"))["turns"] if not r["is_null"]]
conv = lambda r: by[r["conv_id"]]
# first-turn retrieval misses: what does the query lack?
ft = [r for r in H if r["turn"] == 0 and r["gold_page_rank"] != 1]
print("held-out first turns where gold is not top1:", len(ft), "of", sum(r["turn"] == 0 for r in H))
yr = re.compile(r"\b(?:19|20)\d\d\b")
def yq(r): return set(yr.findall(r["question"]))
c = collections.Counter()
for r in ft:
    g = pages[r["gold_page"]]; t1 = pages[r["pages_shown"][0]] if r["pages_shown"] else None
    qy = yq(r)
    c["q has year"] += bool(qy)
    c["q year == gold report year"] += g.year in qy
    c["q year in gold page text"] += any(y in g.full_text() for y in qy)
    c["top1 same company"] += bool(t1 and t1.company == g.company)
    c["top1 same year as gold"] += bool(t1 and t1.year == g.year)
    c["gold page has no table"] += not g.table
    c["gold page table<=2 cols"] += max((len(x) for x in g.table), default=0) <= 2
print({k: v for k, v in c.items()})
print("\nexamples (first turns, gold not top1):")
for r in ft[:12]:
    g = pages[r["gold_page"]]
    print(f" Q: {r['question'][:110]!r}\n    gold {r['gold_page']} rank {r['gold_page_rank']} | top1 {r['pages_shown'][0] if r['pages_shown'] else None}")
# do questions identify the gold page at all? gold row labels appear in question?
def lab_overlap(r):
    g = pages[r["gold_page"]]; q = set(re.findall(r"[a-z]{4,}", r["question"].lower()))
    labs = set(re.findall(r"[a-z]{4,}", " ".join(row[0] for row in g.table).lower()))
    return len(q & labs) / max(len(q), 1)
for lab, X in (("tune", T), ("held", H)):
    ft1 = [r for r in X if r["turn"] == 0]
    for state, f in (("top1", lambda r: r["gold_page_rank"] == 1), ("not top1", lambda r: r["gold_page_rank"] != 1)):
        g = [r for r in ft1 if f(r)]
        print(lab, state, "n=%d" % len(g), "question words that are gold row-label words: %.2f" % (sum(lab_overlap(r) for r in g) / max(len(g), 1)))
# conversation context: does 'history' query help later turns? rank by turn index
for lab, X in (("tune", T), ("held", H)):
    d = collections.defaultdict(list)
    for r in X: d[min(r["turn"], 4)].append(r["gold_page_rank"] == 1)
    print(lab, "top1 rate by turn idx", {k: round(sum(v)/len(v), 2) for k, v in sorted(d.items())})
# does the page picked change across turns inside one conversation (memory)? fraction of convs whose top1 flips
for lab, X in (("tune", T), ("held", H)):
    d = collections.defaultdict(list)
    for r in sorted(X, key=lambda r: (r["conv_id"], r["turn"])): d[r["conv_id"]].append(r["pages_shown"][0] if r["pages_shown"] else None)
    print(lab, "convs where top1 page changes between turns: %.2f" % (sum(len(set(v)) > 1 for v in d.values()) / len(d)))
# Gold pages per conversation: same page all turns (yes, one page_id per conv). Offline oracle: take the majority top1 across the conv
def vote_oracle(X):
    d = collections.defaultdict(list)
    for r in X: d[r["conv_id"]].append(r)
    hit = n = 0
    for cid, rs in d.items():
        cnt = collections.Counter(p for r in rs for p in r["pages_shown"][:1])
        best = cnt.most_common(1)[0][0] if cnt else None
        hit += len(rs) * (best == rs[0]["gold_page"]); n += len(rs)
    return hit / n
# page-level aggregation: pages shown across all turns of conv, ranked by total presence
def agg_oracle(X, k):
    d = collections.defaultdict(list)
    for r in X: d[r["conv_id"]].append(r)
    hit = n = 0
    for cid, rs in d.items():
        sc = collections.Counter()
        for r in rs:
            for i, p in enumerate(r["pages_shown"]): sc[p] += 3 - i
        top = [p for p, _ in sc.most_common(k)]
        hit += len(rs) * (rs[0]["gold_page"] in top); n += len(rs)
    return hit / n
for lab, X in (("tune", T), ("held", H)):
    print(lab, "gold = per-conversation majority top1: %.3f | gold in top-1/top-2 of conv-aggregated shown pages: %.3f / %.3f | per-turn top1 %.3f" % (vote_oracle(X), agg_oracle(X, 1), agg_oracle(X, 2), sum(r["gold_page_rank"] == 1 for r in X) / len(X)))
