"""Free: does re-ranking pages by report year (vs years named so far in the conversation, causal) help? Retrieval only."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from twin.context import PageMemory, build_query
from twin.data import load
from twin.runinfo import split_conversations
from twin.retrieval import SearchConfig, Searcher, chunk_pages

YEAR = re.compile(r"\b((?:19|20)\d\d)\b")
pages, convs = load()
convs = split_conversations(convs, 'tune')  # tune only: held-out is spent
searcher = Searcher(chunk_pages(pages, "table_aware", "company"), need_dense=True)
cfg = SearchConfig(method="hybrid")
base = {}
for c in convs:
    earlier = []
    for t, turn in enumerate(c.turns):
        base[(c.conv_id, t)] = searcher.page_ranking(build_query("history", earlier, turn.question), c.company, cfg, pages=10)
        earlier.append(turn.question)

def run(mode, bonus):
    r1 = r3 = n = 0; mrr = 0.0
    for c in convs:
        if c.is_null: continue
        mem = PageMemory("pages", weight=0.5); seen = []
        for t, turn in enumerate(c.turns):
            seen += [int(y) for y in YEAR.findall(turn.question)]
            found = mem.blend(base[(c.conv_id, t)])
            if seen and mode != "off":
                targets = {max(seen)} if mode == "max" else {max(seen), max(seen) + 1}
                # stable re-rank: a matching page moves up by `bonus` places
                keyed = [(i - (bonus if int(pages[p].year) in targets else 0), i, p) for i, p in enumerate(found)]
                found = [p for _, _, p in sorted(keyed)]
            rk = found.index(c.page_id) + 1 if c.page_id in found else 0
            n += 1; r1 += rk == 1; r3 += 0 < rk <= 3; mrr += 1 / rk if rk else 0
    print(f"{mode:5} bonus={bonus}  hit@1={r1/n:.3f} hit@3={r3/n:.3f} fail@3={1-r3/n:.3f} mrr={mrr/n:.3f}")

run("off", 0)
for mode in ("max", "max+1"):
    for b in (1, 2, 3, 5, 10):
        run(mode, b)
