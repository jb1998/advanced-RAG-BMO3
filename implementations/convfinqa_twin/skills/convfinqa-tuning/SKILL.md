---
name: convfinqa-tuning
description: Tune and track the ConvFinQA twin (retrieval, query building, page memory, answer mode). Use when asked to run, compare or tune ConvFinQA experiments, check what helped retrieval, or log results to MLflow.
---

# ConvFinQA twin: tuning workflow

Code: `implementations/convfinqa_twin/`. Spec: `docs/convfinqa-experiment-spec.md`.
Run everything from that folder with `uv run --with 'mlflow>=3.18,<3.19' --with 'sentence-transformers>=3.0' python ...`.

## Rules
1. Tune on `--split tune` (100 conversations). Report the final number once, on `--split heldout`.
2. Free first: `run_retrieval.py --sweep` scores query modes x page memory x rerank with no LLM.
   Only the best retrieval setting goes on to a paid run (`run_twin.py`, about $0.15-0.20 each at n=100 with Haiku 5.5).
3. One new `--tag` per run (the script refuses to overwrite; `--overwrite` to force). Never edit `outputs/`.
4. Compare by `config_id`, same `sample_id` and `prompt_hash`. A different `prompt_hash` means the prompts changed.
5. Commit before every paid run. `run_twin.py` refuses to start with uncommitted changes in the twin or library
   (`--allow-dirty` overrides). The full commit hash goes to MLflow as the `git_commit` tag/param on the run and every trace.
6. Prompt changes: one statement per rule, static text first, no worked numeric examples in the prompt (a sample
   expression got copied onto unrelated questions), and judge every change on the tune split (see docs/PIR_v2.5.pdf).
7. Never print or commit `.env`. The model key comes from `ANTHROPIC_API_KEY` (direct Anthropic, `claude-haiku-5-5`).

## Tried and rejected (free offline tests, tune split)
- Year-aware retrieval boost (pages whose report year equals the latest year mentioned): worse at every strength,
  failure@3 0.054 -> 0.077+. The gold page matches the latest mentioned year only ~70% of the time.
- Year-column check on operands (swap a value read from the wrong year column): about 1 true catch in 100 tune
  turns; on heldout it broke 12 correct turns and fixed none (tables with a year header cell, not columns, misread).
- Held-out `heldout_final` (commit e6faa5e) scored 0.653 vs 0.795 on tune: tune numbers are optimistic by ~14 points.

- `--pages 5` (run pages5_ops_v2): failure@3 0.054 -> 0.020 but turn accuracy 0.775 vs 0.795 and cost +50%; extra
  pages add distractors. `--rerank` (run rerank_ops_v2): 0.786 vs 0.795, ~1 s per query; offline it only moves failure@3 0.060 -> 0.043.
- Laya (local decision model, `pip install laya`, free, CPU): rejected. Tried only the operation classifier (experiment C):
  it agreed with Haiku's operation on 50.8% of 319 tune turns (53.6% on correct turns, 37.0% on wrong ones; mostly
  "lookup" vs ratio/sum) and took about 1.4 s per call on CPU. Page-choice and answerable-vs-abstain tests were not run
  (stopped by the user). Our errors are wrong table values, not routing.
- Retry on wording mismatch (regex on the question wording vs the model's `operation`; offline, no tokens): flagged turns
  are wrong 24% of the time on tune vs a 20% base rate (35% vs 32% on held-out), so it barely separates errors. Rejected.
- Retry on expression mismatch (operation says difference but expression divides, or the reverse): flags 3 tune and 15
  held-out turns; nothing to retry. Rejected.
- Error cascade (offline): a turn after an earlier error in the same conversation is wrong 70-74% of the time vs 6-10%
  when all earlier turns were right (tune 54 and held-out 295 turns after an error). This is what `--carry expr` targets.
- `--carry expr` (run carry_expr, tune): showing each earlier turn's computed expression gave 0.8006 vs 0.8006 for
  `abstain_retry6`; paired CI [-1.2, +1.5] points, only 2 turns changed each way (McNemar p = 1.0), accuracy after an
  earlier error 0.28 vs 0.30, longer prompts. Tie, so the cheaper setup stays. The cascade is mostly an upstream
  wrong-value problem, not a carry-forward formatting problem. Not run on held-out.
- `--verify` (run verify_ops, tune): a second Haiku call re-checks each operand's row label and year column against the
  page and may correct the reply. 0.7835 vs 0.8006 for `abstain_retry6`; paired CI [-0.6, +4.7] points in favour of no
  verification, McNemar 8 vs 2 (p = 0.11), about 4x the cost per run uncached. Haiku re-checking itself changes correct
  answers as often as it fixes wrong ones. Rejected; not run on held-out.
- `--escalate claude-sonnet-5-5` (run escalate_sonnet, tune): a free router (abstain after the 6-page retry, or an
  operand that is not a number on the pages or in earlier answers) re-answers the turn with Sonnet 5.5 ($2 / $10 per 1M,
  20x Haiku), 6 pages, Haiku's draft shown as possibly wrong, Sonnet's reply replaces Haiku's. Flagged 4.3% of turns
  (15); Sonnet got 4 of those 15 right. 0.8034 vs 0.8006 (one turn, CI [-0.9, 0.0] points, McNemar 0 vs 1), $0.75 vs
  $0.05. Tie, so the cheaper setup stays. The free signals fire on the turns that are hardest for any model (the page
  is missing or the question is unanswerable); they do not see confident wrong answers, which are most errors
  (recall 0.19 offline). Not run on held-out. A router that reaches confident errors needs a model signal.
- Retrieval-only runs in MLflow (`search:...`) have no answer-side metrics by design; `run_retrieval.py` now also logs
  hit@1/3/5 and nDCG@5.

- `--page-rule first` (run page_rule_first, tune): prompt rule to pick the filing year by the question, else the first
  listed page, and keep one answer's numbers on one page. turn_accuracy 0.7949 vs 0.8006 (paired -0.6 points, CI
  [-1.8, +3.2] reading A-B, McNemar 7 vs 5, p=0.77), cost $0.244 vs $0.051. wrong_page fell to 3 turns but others
  rose. A tie, so rejected (costlier, no gain). The flag stays for reference.

- `--render facts` (run render_facts, tune): one "row | column: value" line per row, source artifacts repaired.
  turn_accuracy 0.7521 vs 0.8006 (A-B +4.8 points, CI [+1.2, +9.1], McNemar 19 vs 2, p=0.0002): significantly WORSE.
  Cost $0.25 vs $0.05 (uncached prompt). Rejected. Repeating headers per row did not help; the grid layout matters.
- `--render clean` (run render_clean, tune): same grid as shipped, dash/doubled-negative/range artifacts repaired.
  0.7749 vs 0.8006 (A-B +2.6, CI [0.0, +5.8], McNemar 10 vs 1, p=0.012). Not better, leans worse. Rejected.
- `--wording v3` (run wording_v3, tune): rule "a change 'over' a base value is percent_change". 0.7749 vs 0.8006
  (A-B +2.6, CI [-0.3, +6.2], McNemar 14 vs 5, p=0.064). Tie/worse; the rule fixed some turns and broke more. Rejected.
  Lesson: single-example rules and table re-rendering both lose to the shipped markdown. Not run on held-out.
- `--carry cells` (run carry_cells, tune): earlier operands shown as [row, column] cells plus the result expression.
  0.7949 vs 0.8006 (A-B +0.6, CI [-1.1, +2.8], McNemar 4 vs 2, p=0.69), cost $0.137 vs $0.051. A tie, so rejected.
  Richer memory of earlier turns does not help: cascades come from a wrong first value, not from losing the anchor.
- Sonnet 5.5 ceiling (run sonnet_ceiling, tune): best config with Sonnet as the only model. 0.8148 vs 0.8006 Haiku
  (+1.4 points, CI [-2.0, +4.4], McNemar 12 vs 7, p=0.36), cost $4.69 vs $0.05. Not distinguishable. A model 20x the
  price gains nothing detectable, so the remaining errors are not mostly a Haiku limit: gold-label noise, retrieval
  and the table's own ambiguity set the ceiling near 0.80-0.82 on tune. Stay on Haiku.

## Why turns fail (70 wrong tune turns of `abstain_retry6`, `twin/diagnose.py`)

Computed from the replies and the gold page, not from the model's own story (Haiku's self-diagnoses were noisy).
Every trace now carries `cause` and `reason`; summaries carry `cause_*` shares.

| Cause | Turns | First errors |
|---|---|---|
| cascade (an earlier turn already wrong) | 38 | 0 |
| wrong cell, row, year or operation on the right page | 12 | 12 |
| retrieval miss (gold page not in prompt) | 6 | 6 |
| sign flipped | 5 | 5 |
| read from another page in the prompt | 4 | 4 |
| abstained with the page shown | 2 | 2 |
| operand on no page (misread/carry) | 2 | 2 |
| ratio inverted | 1 | 1 |

- 54% of wrong turns are cascades, so fixing first errors (32 turns) fixes most of the rest.
- Sign and inversion are 6 of 32 first errors; "losses printed in brackets" returns the negative where gold keeps the magnitude.
- Several wrong-page cases are a company with 3 filing years in scope and no year in the question (the model picks the newest).

## Best config so far (commit after e6faa5e, `--abstain-retry`)
`--query history --memory pages --method hybrid --chunks table_aware --scope company --pages 3 --answer program --abstain-retry 6`
- If the model abstains, it is asked once more with the top 6 pages (about 12% of turns, so about +25% cost uncached).
- Tune: 0.801 (vs 0.795). Held-out `heldout_retry6`: 0.679 vs 0.653 for `heldout_final`; paired difference
  +2.6 points, 95% CI [+1.2, +4.2], McNemar exact on 1139 turns: 31 fixed vs 2 broken, p = 1e-7. Abstention on
  unanswerable stayed 1.0. The held-out set has now been used twice, so do not tune further on it.

## Knobs
`--query raw|history|recent|focus|rewrite`, `--memory none|pages`, `--method bm25|dense|hybrid`, `--rerank`,
`--chunks plain|table_aware`, `--pages N`, `--answer direct|program`, `--abstain-retry N`,
`--carry operands|expr` (show earlier turns' computed expression too), `--verify` (rejected second pass), `--escalate MODEL` (rejected: free router too narrow).

## Where results live
- `outputs/results.csv` and `outputs/run_<tag>.json`: the full local record (source of truth).
- MLflow experiment 14 at the server in `.env`: one **run** per experiment (params, metrics, tuning dataset),
  plus per-turn **traces**. Compare runs in the Runs table; filter by tag `convfinqa-twin`. The server's artifact
  upload can answer HTTP 500; that is logged and skipped, details stay in `outputs/`.
- `outputs/best_configs.md`: written by `python run_summary.py`, the long-term memory of what worked.

## After a batch
Run `python run_summary.py`, read the table, update the "Findings" in the spec, then commit.

## Final held-out (third and last use)
`heldout_final_report`, best config, Haiku only, 321 conversations / 1139 turns: turn accuracy 0.6778, conversation accuracy 0.5327, cost $0.02 (cached). Matches `heldout_retry6` (0.6787; McNemar 3 vs 2, p=1.0). Held-out is now spent.

## Gold-label audit ($0, `gold_audit.py`)
Executes every gold program and checks it against the page and the question. Only 37 of 1490 dev turns are suspect (15 gold operand not on the page, 11 program does not reproduce the answer, 11 wording contradicts the operation). Accuracy on unflagged turns: tune 0.796 (vs 0.801), held-out 0.680 (vs 0.678). **The ceiling is not label noise.**
First errors (wrong turns with no earlier wrong turn) by how the model's operands relate to the gold program:

| | Tune | Held-out |
|---|---|---|
| First errors / cascades | 32 / 38 | 150 / 217 |
| Same operands, other operation | 11 | 24 |
| Wrong cell, numbers on the gold page | 9 | 38 |
| Number not on the gold page | 9 | 71 |
| ...of which read from another shown page | 4 | 34 |
| ...gold page not shown | 4 | 15 |
| ...scale conversion (x/÷ 1000, 1e6) | 0 | 9 |
| ...on no shown page | 1 | 13 |

On held-out, wrong-page reads are the largest fixable group. Next idea tested from this: page-addressed operands (`--answer pointer`), rejected below.

## `--answer pointer` (rejected, run `pointer_v1`, tune)
Numbers are given addresses (`P{page}.R{row}C{col}`, `P{page}.T{k}`), the model writes steps such as `op(addr, addr)`, and Python resolves them. The conversation is one program and later turns can fix earlier steps.
- 0.7293 vs 0.8006 (`abstain_retry6`). A-B +7.1 points, CI [+3.3, +11.4], McNemar 28 vs 3, p = 5e-6. Conversation accuracy 0.57 vs 0.68. Significantly worse.
- Broken turns: wrong cell or operation 10, abstain or unresolvable step 7, cascade 6, sign flip from bracketed cells 5. Also: `add` is limited to 2 arguments, so an average of three values fails, and scale words are lost ("$1.1 billion" became 1.1).
- Lesson: Haiku chooses cells less accurately by address than by copying the printed value. Voting (step 3) was not run because it depended on a gain here.
- `pointer_v2` (tune): unsigned cells, n-ary add, scale rule, JSON-only. Worse than v1 and than `abstain_retry6`: A-B -8.8 points, CI [-14.3, -3.8], McNemar 7 vs 38, p = 3e-6. Pointer line closed.

## Why held-out is 0.678 vs tune 0.801 ($0, `split_gap*.py`, no model calls)
- Gap 12.3 points. Splits by where the gold page ranked: top-1 share 75% tune vs 66% held (+7.1 points of the gap); accuracy with gold at rank 1 0.859 vs 0.784 (+5.6); with gold at rank 2-3 0.783 vs 0.547 (+4.6, offset by -2.4 from a larger share and -1.4 from the not-in-prompt group).
- Page choice is the main driver. Gold not top-1: 0.473 acc on held-out vs 0.784 when top-1; those turns are 34% of held-out and 56% of its wrong turns. With gold in the prompt at rank 2-3, the model still picks the wrong filing (29 `wrong_page`, 74 cascades after one).
- Same-company filings repeat the same tables (nearest sibling page has 67% row-label overlap on held-out); the question's year equals the gold report year only 57% of the time (49 of 86 first turns with a year, held-out), so the year does not identify the page.
- Company mix: ETR is 9.5% of held-out turns (6.0% of tune) at 0.463 accuracy (retrieval top-1 only 30%, 11 filings, 103 pages); AMT 4.7% (0% in tune) at 0.528. The three worst companies are 28% of wrong turns; held-out without them is 0.708.
- Cascades: 217 of 367 wrong turns; accuracy after an error 0.27 (tune 0.30). 76 of 150 conversations with an error start with gold at top-1, 50 at rank 2-3, 24 not in prompt.
- Also weak on held-out: 2-column tables 0.545 (30% of wrong), "total" wording 0.642, multiply-last gold programs 0.404, page year 2008 0.494.
- Not label noise, not question wording, not turn position (accuracy is flat across turn index on both).
- Free idea to test next: pool the pages shown across a conversation's turns (gold is in the top 2 of pooled pages 84% of turns vs 66% per-turn top-1). Retrieval-only tests on tune first; held-out has been used three times.

### Page-memory weight sweep ($0, `run_retrieval.py`, dev set, hybrid + history + table_aware + company, k=3)
Weight 0.0 (memory off in effect): failure@3 0.099, MRR 0.778. Weight 0.5: 0.089 / 0.786. 0.7: 0.089 / 0.786. 0.85: 0.088 / 0.787. 0.95: 0.089 / 0.786.
Memory helps by about 1 point of failure@3 and the weight does not matter above 0.5. Stronger pooling is not a lever. The earlier "84% pooled" figure used future turns, so it was non-causal. The page-choice gap needs something else (a page-choice step, year-aware ranking), not more memory.

### Year-aware page re-rank ($0, `retrieval_year_sweep.py`, tune split only, causal)
Pages whose report year equals the largest year named so far in the conversation (mode `max`) move up N places in the top 10 (after page memory).
Baseline: hit@1 0.746, hit@3 0.946, failure@3 0.054, MRR 0.844. Bonus 3: 0.783 / 0.954 / 0.046 / 0.864. `max+1` (year or year+1) bonus 3: 0.786 / 0.949 / 0.051 / 0.871. Bonus 1 does nothing; 5 and 10 get worse.
It reorders pages inside the top 3 (hit@1 +3.7 points) and barely changes whether the gold page is in the prompt. Tuned on one 100-conversation sample with two knobs, so the gain may be noise. Only worth a paid run if answer accuracy is sensitive to page order (not yet shown).
(A first sweep accidentally covered all dev conversations, which include held-out; it was only a look at direction and was not used to pick the setting.)

### Page order fixes, paid tune runs (Haiku, vs `abstain_retry6` 0.8006) — both rejected
- `--year-rerank 3` (`year_rerank3`, $0.09): turn accuracy A−B +0.003, CI [0.000, +0.009], McNemar 1 vs 0. No difference.
- `--page-choice` (`page_choice`, $0.22, one extra Haiku call per turn): A−B 0.000, CI [−0.009, +0.009], McNemar 1 vs 1. No difference.
Both only reorder the same three pages. The answer model already uses the right page when it is in the prompt, so page order is not the bottleneck. The held-out gap is not fixed by reordering; a system that sees more or different evidence (search, other filings) is needed to test the page theory properly.

### Cell vs operation errors ($0, `split_cell_vs_op.py`, `abstain_retry6`, 52 wrong turns with the gold page in the prompt)
Compared the numbers in the model's expression with the numbers in the gold program.
- 37 cell errors: 20 used some right and some wrong numbers, 17 used none of the gold numbers (wrong column or year, wrong sibling row, wrong earlier value carried).
- 9 operation errors: same numbers, wrong result (mostly operand order, e.g. 12.8 - 29.6 against gold 29.6 - 12.8, or a flipped ratio).
- 5 abstained (no expression), 1 extra number added.
Cell choice is 71% of the in-prompt errors. Prompt fixes for it (`--verify`, `--render`, `--carry cells`, pointer addresses) were all tried and rejected, so the remaining lever is more samples or a stronger model. Sonnet is not allowed, which leaves self-consistency voting on Haiku.

## Cell-care skill and self-consistency voting (tune, Haiku)

- `--skill prompts/cell_care.md` (rules appended to the answer prompt): turn accuracy 1.1 points BELOW abstain_retry6
  (paired CI [-0.003, +0.029] for A-B, McNemar 5 vs 1, p=0.22). Not distinguishable, costs more prompt tokens. Rejected.
- `--votes 3` could not run: Haiku 5.5 returns HTTP 400 "`temperature` is deprecated for this model", so a
  temperature-0.7 sample is impossible. Anthropic's OpenAI-compat docs say the same for Claude 4.7+ (temperature below 1
  is rejected). Voting would need diversity from the prompt (e.g. page order) instead; not tried.
- The OpenAI-compat layer does not support prompt caching and is "not production-ready" per Anthropic's docs; native SDK
  is the route to caching and thinking controls.

## Targeted conventions (tune, Haiku; direction only: rules were written from tune errors)

- `--skill prompts/targeted_rules.md` (unsigned lookups, percent x100, "1 less quotient"): 5 turns fixed, 9 broke.
  Turn accuracy 1.1 points below abstain_retry6 (CI [-0.013, +0.043]), strict 3.1 points below (CI [+0.003, +0.067], A better).
  Breakages: ADBE and SLB answers came back x1000 (unit scaling), RSG negatives lost their sign. Rejected.
- Lesson: every appended rule shifts behaviour on turns it was not written for. Cost $0.25 per run.

## Few-shot examples (tune, Haiku)

- `--skill prompts/fewshot.md` (three invented examples on cell choice, no tune data): 9 turns broke, 2 fixed.
  Turn accuracy 2.0 points below abstain_retry6 (CI [-0.003, +0.047], McNemar p=0.065). Rejected. $0.25.
- Three appended-prompt attempts (rules, targeted conventions, few-shot) all came out equal or worse. The prompt text is
  not the limiting factor for Haiku on this task.

## Thinking on (tune, Haiku)

- The repo's request adapter sends `thinking: disabled` for Haiku 5.5 (so earlier runs had thinking off). `--thinking` leaves
  it on, max_tokens 4000, through the same OpenAI-compat client; no native SDK needed.
- `thinking_on`: output tokens 98.8k vs 39.4k, median latency 1.5 s vs 0.4 s, cost $0.28 vs about $0.25 (input tokens, 2.3M,
  dominate the bill). Turn accuracy 0.9 points below abstain_retry6 (CI [-0.019, +0.040], McNemar 9 vs 6, p=0.61).
  No gain; rejected.
- Prompt caching (native SDK only) could cut the 2.3M input tokens, but a run costs about $0.25, so the saving is small.

### Three free page-ranking tests ($0, `retrieval_page_tests.py`, tune only, 351 turns, no model calls)
Baseline (best config's retrieval): hit@1 0.746, hit@3 0.946, MRR 0.844. Gold is at rank 2-3 on 70 turns, not in the top 10 on 2.
- **A. Column-year match** (pages whose table header covers the years named so far move up): bonus 2 gives hit@1 +0.011 (CI [0.000, +0.025], 5 up / 1 down), bonus 3 +0.011 (CI [-0.032, +0.056], 13 / 9), bonus 5 0.000 and hit@3 -0.020. No real effect.
- **B. Filing lock** (prefer pages from the first turn's top filing): hit@1 -0.011 at bonus 2-5 (4 up / 8 down). Worse. A+B: no effect.
- **C. Learned ranker** (logistic regression, 9 features, 5-fold by conversation): hit@1 +0.006, hit@3 -0.037 (CI [-0.079, 0.000]). Worse at the depth that matters.
- Why A cannot do much: of 64 misses with a year named, the top page covers the named years as well as gold in 40, gold covers more in 18, less in 6; and in 19 the top page is already from gold's report year (right filing, wrong page inside it). 42 turns have gold pages with no year in the table header. Years do not separate near-identical sibling pages.
- All three only reorder the same top 10, and an earlier paid test (`year_rerank3`, `page_choice`) showed reordering does not change answers. The page-choice gap needs different evidence, not another ranking signal.

## Cell-choice tests (tune only)
- Row-label baseline (free, `rowlabel_baseline.py`): plain word matching puts the gold operand's row first for 53% of the model's cell-error turns vs 81% on turns the model gets right; year-to-column match holds 100% vs 60%. Weakest where the model is weakest, so no override.
- Real examples (`--examples 3`, $0.27): 3 solved tune turns from other conversations/pages, with gold program and row/column sources. Turn accuracy is lower than abstain_retry6 by 4.8 points (CI [+1.1, +8.8], McNemar p=0.005; 25 turns lost, 8 gained). Rejected: examples pull the model toward the example's rows and operations.
