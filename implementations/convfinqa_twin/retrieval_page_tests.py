"""Free (no LLM): three page-ranking ideas, retrieval only, TUNE split only (held-out is spent).

A. column-year match: pages whose table header covers the years named so far in the conversation move up.
B. filing lock: after turn 0, pages from the same report year as the first turn's top page move up.
C. learned ranker: logistic regression on a few features, leave-one-conversation-out (5 folds by conversation).

Paired, conversation-clustered bootstrap CI against the baseline ranking (hybrid + history + table_aware + company +
page memory 0.5, i.e. the best config).
"""
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from twin.context import PageMemory, build_query
from twin.data import load
from twin.retrieval import SearchConfig, Searcher, chunk_pages
from twin.runinfo import split_conversations

YEAR = re.compile(r"\b((?:19|20)\d\d)\b")
pages, convs = load()
convs = split_conversations(convs, "tune")
searcher = Searcher(chunk_pages(pages, "table_aware", "company"), need_dense=True)
cfg = SearchConfig(method="hybrid")


def col_years(page) -> set[int]:
    t = page.table
    if not t:
        return set()
    ys = {int(y) for c in t[0] for y in YEAR.findall(c)}
    if not ys:  # years down the first column instead
        ys = {int(y) for r in t for y in YEAR.findall(r[0])} if t else set()
    return ys


CY = {pid: col_years(p) for pid, p in pages.items()}

# base candidates per turn (top 10, after page memory), plus the causal state we need
rows = []  # one dict per scored turn
for c in convs:
    mem = PageMemory("pages", weight=0.5)
    earlier, seen, first_top = [], [], None
    for t, turn in enumerate(c.turns):
        base = searcher.page_ranking(build_query("history", earlier, turn.question), c.company, cfg, pages=10)
        found = mem.blend(base)
        earlier.append(turn.question)
        seen += [int(y) for y in YEAR.findall(turn.question)]
        if t == 0:
            first_top = found[0] if found else None
        if c.is_null:
            continue
        rows.append(dict(conv=c.conv_id, t=t, gold=c.page_id, cand=found, seen=list(seen), first_top=first_top))
print(f"{len(convs)} tune conversations, {len(rows)} scored turns")


def rank_of(order, gold):
    return order.index(gold) + 1 if gold in order else 0


def coverage(pid, seen):
    if not seen:
        return 0.0
    ys = CY[pid]
    return sum(1 for y in set(seen) if y in ys) / len(set(seen))


def order_A(r, bonus):
    keyed = [(i - bonus * coverage(p, r["seen"]), i, p) for i, p in enumerate(r["cand"])]
    return [p for _, _, p in sorted(keyed)]


def order_B(r, bonus):
    if not r["first_top"]:
        return r["cand"]
    fy = pages[r["first_top"]].year
    keyed = [(i - (bonus if pages[p].year == fy else 0), i, p) for i, p in enumerate(r["cand"])]
    return [p for _, _, p in sorted(keyed)]


def order_AB(r, ba, bb):
    fy = pages[r["first_top"]].year if r["first_top"] else None
    keyed = [(i - ba * coverage(p, r["seen"]) - (bb if pages[p].year == fy else 0), i, p)
             for i, p in enumerate(r["cand"])]
    return [p for _, _, p in sorted(keyed)]


def feats(r, p, i):
    cov = coverage(p, r["seen"])
    fy = pages[r["first_top"]].year if r["first_top"] else None
    mx = max(r["seen"]) if r["seen"] else None
    return [1 / (i + 1), float(i == 0), cov, float(cov == 1.0 and bool(r["seen"])), float(bool(r["seen"])) * cov,
            float(pages[p].year == fy), float(mx is not None and int(pages[p].year) in (mx, mx + 1)),
            float(p == r["first_top"]), len(CY[p]) / 5]


def fit_lr(X, y, l2=1.0, steps=400, lr=0.5):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(steps):
        z = X @ w + b
        pr = 1 / (1 + np.exp(-z))
        g = pr - y
        w -= lr * (X.T @ g / len(y) + l2 * w / len(y)); b -= lr * g.mean()
    return w, b


def order_C(all_rows, n_folds=5):
    ids = sorted({r["conv"] for r in all_rows})
    random.Random(0).shuffle(ids)
    fold = {cid: k % n_folds for k, cid in enumerate(ids)}
    out = {}
    for k in range(n_folds):
        tr = [r for r in all_rows if fold[r["conv"]] != k]
        X = np.array([feats(r, p, i) for r in tr for i, p in enumerate(r["cand"])])
        y = np.array([float(p == r["gold"]) for r in tr for p in r["cand"]])
        w, b = fit_lr(X, y)
        for r in all_rows:
            if fold[r["conv"]] != k:
                continue
            sc = [(-(np.array(feats(r, p, i)) @ w + b), i, p) for i, p in enumerate(r["cand"])]
            out[(r["conv"], r["t"])] = [p for _, _, p in sorted(sc)]
    return out


def metrics(orders):
    h1 = np.array([rank_of(o, r["gold"]) == 1 for r, o in zip(rows, orders)], float)
    h3 = np.array([0 < rank_of(o, r["gold"]) <= 3 for r, o in zip(rows, orders)], float)
    mrr = np.array([1 / rank_of(o, r["gold"]) if rank_of(o, r["gold"]) else 0 for r, o in zip(rows, orders)])
    return h1, h3, mrr


def boot(diff, B=2000):
    """Conversation-clustered bootstrap 95% CI of the mean of a per-turn difference."""
    by = {}
    for r, d in zip(rows, diff):
        by.setdefault(r["conv"], []).append(d)
    cl = list(by.values()); rng = random.Random(1); ms = []
    for _ in range(B):
        s = [x for _ in cl for x in cl[rng.randrange(len(cl))]]
        ms.append(sum(s) / len(s))
    ms.sort()
    return ms[int(0.025 * B)], ms[int(0.975 * B)]


base_orders = [r["cand"] for r in rows]
b1, b3, bm = metrics(base_orders)
print(f"{'baseline':28} hit@1={b1.mean():.3f} hit@3={b3.mean():.3f} mrr={bm.mean():.3f}")


def report(name, orders):
    h1, h3, mrr = metrics(orders)
    lo, hi = boot(h1 - b1)
    lo3, hi3 = boot(h3 - b3)
    better = int(((h1 - b1) > 0).sum()); worse = int(((h1 - b1) < 0).sum())
    print(f"{name:28} hit@1={h1.mean():.3f} ({h1.mean()-b1.mean():+.3f} CI [{lo:+.3f},{hi:+.3f}], +{better}/-{worse})  "
          f"hit@3={h3.mean():.3f} ({h3.mean()-b3.mean():+.3f} CI [{lo3:+.3f},{hi3:+.3f}])  mrr={mrr.mean():.3f}")


for bonus in (1, 2, 3, 5):
    report(f"A column-year bonus={bonus}", [order_A(r, bonus) for r in rows])
for bonus in (1, 2, 3, 5):
    report(f"B filing lock bonus={bonus}", [order_B(r, bonus) for r in rows])
for ba, bb in ((2, 1), (3, 2)):
    report(f"A+B bonus={ba},{bb}", [order_AB(r, ba, bb) for r in rows])
oc = order_C(rows)
report("C learned ranker (5-fold)", [oc[(r["conv"], r["t"])] for r in rows])

# how much room is there: turns where gold is in the top 10 but not at rank 1
gap = [(rank_of(r["cand"], r["gold"])) for r in rows]
print("\nbaseline gold rank counts:", {k: gap.count(k) for k in sorted(set(gap))})
withyear = [i for i, r in enumerate(rows) if r["seen"]]
print(f"turns with a year named so far: {len(withyear)} of {len(rows)}; baseline hit@1 on them "
      f"{b1[withyear].mean():.3f}, off them {np.delete(b1, withyear).mean():.3f}")

# why does the column-year match not separate them? look at the turns where gold is not at rank 1
miss = [r for r in rows if r["seen"] and rank_of(r["cand"], r["gold"]) > 1]
tie = sum(coverage(r["cand"][0], r["seen"]) == coverage(r["gold"], r["seen"]) for r in miss)
gold_better = sum(coverage(r["gold"], r["seen"]) > coverage(r["cand"][0], r["seen"]) for r in miss)
gold_worse = sum(coverage(r["gold"], r["seen"]) < coverage(r["cand"][0], r["seen"]) for r in miss)
same_year = sum(pages[r["cand"][0]].year == pages[r["gold"]].year for r in miss)
same_page_type = sum(pages[r["cand"][0]].company == pages[r["gold"]].company for r in miss)
print(f"\nturns with years named where gold is not rank 1: {len(miss)}")
print(f"  top page covers named years equally to gold: {tie}; gold covers more: {gold_better}; gold covers less: {gold_worse}")
print(f"  top page is from the same report year as gold: {same_year} (so the filing is right, the page inside it is wrong)")
nocol = sum(1 for r in rows if not CY[r["gold"]])
print(f"gold pages with no table header years at all: {nocol} of {len(rows)} turns")
