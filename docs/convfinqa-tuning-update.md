# ConvFinQA twin: tuning update (1–2 Dec 2026)

Status update for the team. Code is in `implementations/convfinqa_twin/`; the running log of rejected ideas is
`implementations/convfinqa_twin/skills/convfinqa-tuning/SKILL.md`.

All runs use Haiku 5.5 unless stated, on the **tune split** (100 conversations, 351 scored turns). Held-out is used
sparingly. Decision rule (from the experiment spec): keep a change only if the 95% paired, conversation-clustered
confidence interval on turn accuracy excludes zero; a tie goes to the cheaper setup.

## Best config so far

```
--query history --memory pages --method hybrid --chunks table_aware --scope company \
--pages 3 --answer program --abstain-retry 6
```

| Split | Turn accuracy | Conversation accuracy |
|---|---|---|
| Tune (`abstain_retry6`) | 0.801 | 0.68 |
| Held-out (`heldout_retry6`) | 0.679 | 0.536 |
| Held-out final report (`heldout_final_report`, 321 conversations, 1139 turns) | 0.678 | 0.533 |

Tune scores run about 14 points higher than held-out, so quote held-out when reporting.

## What worked

| # | Change | Turn accuracy | Verdict |
|---|---|---|---|
| 1 | Baseline: raw question, BM25, direct answer | 0.527 | Starting point |
| 2 | History-aware query, hybrid retrieval, table-aware chunks | 0.690 | Kept (+16 points) |
| 3 | Model writes an arithmetic expression, Python computes it | 0.781 | Kept (+9 points) |
| 4 | Page memory, typed answer format, restructured prompt, commit-before-paid-run gate | 0.769 | Kept (cheaper per run, plumbing for later tests) |
| 5 | Wording rules (change vs percent change vs ratio) plus sum/lookup rules | 0.795 | Kept (+2.6 points over run 3's 0.769) |
| 6 | `--abstain-retry 6`: on abstain, ask once more with 6 pages | 0.801 tune; held-out 0.679 vs 0.653 | Kept as best config (held-out +2.6 points) |

## What did not work

| Experiment | Result | Why |
|---|---|---|
| 5 pages in the prompt | 0.775 vs 0.795, cost +50% | Page misses fell 5.4% to 2.0%, but extra pages add distractors |
| Reranker | 0.786 vs 0.795, about 1 s per query | Small offline gain on page misses, none on answers |
| Year boost in retrieval | Worse at every strength | Gold page matches the latest year in the question only about 70% of the time |
| Year-column check on operands | Fixed none, broke 12 correct turns on held-out | Misreads come from header cells, not columns |
| Graph RAG | Rejected | No gain on this data |
| Laya (small local decision model) | Agreed with Haiku on 50.8% of operations, about 1.4 s per call | Errors are wrong table values, not routing. Only one of three planned tests was run |
| Retry on wording mismatch | Flagged turns wrong 24% vs 20% base rate | Barely separates errors |
| Retry on expression mismatch | Flags 3 tune and 15 held-out turns | Too few to matter |
| `--carry expr` (show earlier expressions) | 0.801 vs 0.801 | Tie; the cascade is an upstream wrong-value problem |
| `--verify` (second Haiku call re-checks operands) | 0.784 vs 0.801, about 4x cost | Re-checking changes right answers as often as wrong ones |
| `--escalate` to Sonnet via a free router | 0.803 vs 0.801, $0.75 vs $0.05 | Sonnet fixed 4 of the 15 flagged turns; free signals miss confident errors |
| `--page-rule first` (pick the filing year) | 0.795 vs 0.801, $0.24 vs $0.05 | Fixed wrong-page cases but other errors rose |
| `--render facts` (one `row | column: value` line per row) | 0.752 vs 0.801, paired CI [-9.1, -1.2] | Significantly worse; the shipped grid reads better |
| `--render clean` (repair dash, doubled-negative and range artifacts) | 0.775 vs 0.801, CI [-5.8, 0.0] | Not better; leans worse |
| `--wording v3` (rule for "change over the 2017 value") | 0.775 vs 0.801, CI [-6.2, +0.3] | Fixed some turns, broke more; single-example rule overfits |
| `--carry cells` (earlier operands as row/column cells + result) | 0.795 vs 0.801, CI [-2.8, +1.1] | Tie; costlier. Memory format is not the cascade cause |

None of the rejected changes were adopted, and most were not run on held-out because they failed on tune.

## Why turns fail

70 wrong tune turns of `abstain_retry6`, classified by `twin/diagnose.py` from the reply and the gold page (not from
the model's own explanation, which was noisy).

| Cause | Turns | First errors |
|---|---|---|
| Cascade (an earlier turn was already wrong) | 38 | 0 |
| Right page, wrong cell, row, year or operation | 12 | 12 |
| Gold page not in the prompt | 6 | 6 |
| Sign flipped | 5 | 5 |
| Read from another page in the prompt | 4 | 4 |
| Abstained although the page was shown | 2 | 2 |
| Number on no page (misread or carried wrongly) | 2 | 2 |
| Ratio inverted | 1 | 1 |

54% of wrong turns follow an earlier wrong turn, so only 32 are first errors. After one error a turn is wrong 70–74%
of the time, against 6–10% otherwise. Fixing first errors fixes most of the rest.

## Infrastructure added

- Fixed tune/held-out split, offline scoring, and `compare_runs.py` (paired confidence interval and McNemar test).
- MLflow: every run logged with params and metrics; per-turn traces; 70 failure traces in experiment 14.
- Every trace carries `cause`, `reason`, the model reply and the pages shown. Every run records `note`,
  `changes_vs_best`, `changes_vs_prev` and `commit_subject`, so it is easy to see what changed between runs.
- Flags: `--abstain-retry`, `--carry`, `--verify`, `--escalate`, `--page-rule`, `--render`, `--wording`, `--note`.

## Caveats

- Held-out has been used three times (`heldout_final`, `heldout_retry6`, `heldout_final_report`). The third was the final report; do not use it for tuning again.
- The MLflow server's artifact store returns HTTP 500, so file uploads fail. Traces, params and metrics work.
- Costs are partly cached: `abstain_retry6` cost $0.05 because most replies were cached. Compare cost within the same
  cache state.

## Sonnet ceiling check (done)

Best config with Sonnet 5.5 as the only model, tune split: 0.815 vs 0.801 for Haiku (+1.4 points, CI [-2.0, +4.4],
McNemar p=0.36), cost $4.69 vs $0.05. No detectable gain from a model about 20x the price, so the remaining errors
are mostly not a Haiku limit. Likely causes: arguably wrong gold labels, retrieval misses and ambiguous tables.
Recommendation: stay on Haiku and use the third held-out run for the final report.

## Gold-label audit (done, $0)

`gold_audit.py` executes each gold program and checks it against the page and the question. Only 37 of 1490 turns
(2.5%) look mislabelled, and accuracy on the unflagged turns barely moves (tune 0.796, held-out 0.680). So the
ceiling is not label noise. Of 150 held-out first errors (the rest are cascades), 71 use a number that is not on the
gold page: 34 read from another page in the prompt, 15 had the gold page missing, 9 were unit-scale conversions and
13 match no page. 38 picked the wrong cell on the right page and 24 used the right numbers with the wrong operation.
Next: let the model point at numbers by page and cell address instead of copying them (`--answer pointer`).

## `--answer pointer` (tried, rejected)
Every number on the pages gets an address (`P1.R2C3` for a cell, `P1.T7` for a number in the text). The model writes
steps such as `subtract(P1.R2C1, P1.R2C2)` and Python looks up the values. The whole conversation is one growing
program, and a later turn may fix an earlier step. On tune (run `pointer_v1`, Haiku) it scored 0.729 against 0.801
for the best setup. The paired difference is 7.1 points in favour of the best setup, 95% CI [+3.3, +11.4]; 28 turns
broke and 3 were fixed (McNemar p = 5e-6). Conversation accuracy fell from 0.68 to 0.57.
Why it lost (the 28 broken turns): 10 picked the wrong cell or operation by address, 7 abstained or gave a step that
could not be resolved, 6 were cascades, and 5 flipped a sign because a bracketed cell was read as negative while gold
keeps the magnitude. Smaller causes: an average of three years was rejected because `add` takes two arguments, and
"$1.1 billion" came back as 1.1 instead of 1100. Fixes of earlier steps were used on 39 turns and were right on 30.
Haiku chooses cells less accurately by address than by copying the printed value. Voting over several samples
was planned only if this gained, so it was not run.
A v2 with the four fixes (unsigned cells, n-ary add, scale rule, JSON-only) scored worse again: 8.8 points below
the best setup (CI [-14.3, -3.8], McNemar 7 vs 38). The pointer idea is closed.

## Round 2 (2 Dec 2026): why held-out is lower, and what else was tried

Best config is unchanged. Everything below was measured on tune against `abstain_retry6` (0.8006) with Haiku 5.5.

### Free analyses ($0)
- **Held-out gap (0.801 tune vs 0.678 held-out)** (`split_gap*.py`): page choice is the main driver. The gold page is
  the top-ranked page for 75% of tune turns and 66% of held-out turns, and accuracy is 0.859 vs 0.784 at rank 1 and
  0.783 vs 0.547 at rank 2-3. Same-company filings repeat the same tables, and the question's year equals the gold
  report year only 57% of the time. Company mix matters too: ETR is 9.5% of held-out turns at 0.463 accuracy; held-out
  without the three worst companies is 0.708. Not label noise, question wording or turn position.
- **Page-memory weight sweep** (`run_retrieval.py`): memory helps by about 1 point of failure@3, and the weight does
  not matter above 0.5. Pooling pages harder is not a lever.
- **Page order fixes** (`year_rerank3`, `page_choice`): no difference (A-B +0.003 and 0.000), because they only
  reorder the same three pages and the model already uses the right page when it is shown.
- **Gold page contains the gold numbers** for all 52 wrong tune turns that had the gold page in the prompt. The model
  has what it needs and picks the wrong cell: of those, cell choice 71%, operation 9, abstain 5, extra number 1
  (`split_cell_vs_op.py`).
- **Label conventions are inconsistent.** "Change" is sometimes earlier minus later and sometimes the reverse; "in
  percentage" is sometimes x100 and sometimes not. That caps what any prompt rule can fix.

- **Three more page-ranking ideas** (`retrieval_page_tests.py`, tune only, no model calls). Baseline hit@1 0.746,
  hit@3 0.946. Matching years against table column headers: +0.011 at best, CI touches zero. Locking to the first
  turn's filing: -0.011. A small learned ranker (5-fold by conversation): hit@1 +0.006 but hit@3 -0.037. None helps.
  Of 64 misses with a year named, the years cannot tell the top page from the gold page in 40, and in 19 the top page
  is already from the right report year, so the filing is right and the page inside it is wrong.

### Paid experiments (all rejected)
| Run | Change | Cost | Result vs best |
|---|---|---|---|
| `pointer_v1`, `pointer_v2` | `--answer pointer` | see above | 0.729 / lower; rejected |
| `year_rerank3`, `page_choice` | page order fixes (`--year-rerank 3`, `--page-choice`) | $0.09 / $0.22 | no difference |
| `skill_cell_care` | `prompts/cell_care.md` (check row/column before reading a cell) | $0.26 | +1.1 pts, CI [-0.3, +2.9]; 1 fixed, 6 broke |
| `skill_targeted` | `prompts/targeted_rules.md` (three conventions from the wrong turns) | $0.25 | 5 fixed, 9 broke; ADBE and SLB came back x1000, RSG lost its sign |
| `skill_fewshot` | `prompts/fewshot.md` (synthetic worked examples) | $0.25 | +2.0 pts, CI [-0.3, +4.7]; McNemar 9 vs 2, p=0.065 |
| `thinking_on` | `--thinking` (model thinking on, max_tokens 4000) | $0.28 | +0.9 pts, CI [-1.9, +4.0]; 2.5x output tokens, 1.5 s vs 0.4 s median latency |

Direction of the signs: in the table "+" means the best config was better than the variant (A minus B), so every
variant is equal or worse. Prompt text is not the limiting factor for Haiku on this task.

Caveat: the targeted rules were written from tune errors, so a tune test of them is optimistic. They still failed.

### Voting is blocked
`--votes N` (self-consistency) crashed with HTTP 400: Anthropic's OpenAI-compatible endpoint rejects `temperature`
below 1 for Haiku 5.5 ("`temperature` is deprecated for this model"). Diversity would have to come from the prompt
(for example shuffled page order). Not tried.

### Thinking was always off
The adapter sends `thinking: {"type": "disabled"}` for Claude models, so earlier runs never used thinking. The new
`--thinking` flag omits that field. Result above: no accuracy change at 2.5x the output tokens.

### SDK question
The LLM calls use the OpenAI Python SDK (2.54.0; 3.62.2 is current) against Anthropic's OpenAI-compatible endpoint.
Anthropic documents that layer as for testing: no prompt caching, hidden thinking. Upgrading the OpenAI SDK would not
add Claude-Code-style hooks or skills. A native Anthropic client would add caching, worth pennies on a $0.25 run, so
it is not recommended on this evidence.

### Recommendation
Stop prompt-level tuning. Remaining errors are wrong-cell choice, cascades across turns and inconsistent gold
conventions. Report held-out 0.678 turn / 0.533 conversation accuracy. Held-out is spent (3 uses).

## Plain-language summary: what worked and what did not

**The task:** answer finance questions that come in a conversation, using tables and text from company reports. The
system must find the right report page, pick the right numbers, and do the maths. Starting score: about 53% right.
Final: about 80% on the tuning questions, about 68% on fresh unseen questions.

### What worked
| What we did | In plain words | Effect |
|---|---|---|
| Searching smarter | Build the search from earlier questions in the chat, mix keyword and meaning-based search, split tables sensibly | +16 points (biggest jump) |
| Python does the maths | The model writes the calculation, Python runs it | +9 points |
| Page memory | Remember which pages were used earlier in the conversation | Cheaper runs, solid base for later tests |
| Wording rules | "Change" vs "percent change" vs "ratio" | +2.6 points |
| Second try on a give-up | If the model says "can't answer", ask once more with more pages | +2.6 points on fresh questions (65% to 68%) |

### What did not work
| Area | What we tried | Result | Why |
|---|---|---|---|
| More or different information | More pages in the prompt | Worse, 50% more cost | Right page found more often, but extra pages distract |
| | Re-ranking, year boost, reordering pages, asking the model to pick the page | No gain | Model already uses the right page when it sees it |
| | Graph-based search | No gain | Not suited to this data |
| How the data looks | One line per table row, or cleaning table glitches | Equal or worse | The original table layout reads best |
| | Showing earlier calculations or cells from previous turns | No change | Memory format is not the cause of spreading mistakes |
| How the model answers | Pointing at numbers by address (tried twice) | Clearly worse, 73% vs 80% | Picks the wrong cell more often than when copying |
| | Extra rules written from its mistakes | Fixed 5, broke 9 | Some numbers came back 1000x too big |
| | "Be careful with cells" note | Fixed 1, broke 6 | Overcorrects |
| | Worked examples in the prompt | Slightly better, not trustworthy | Within noise |
| | Turning on the model's own thinking | No better, 2.5x output, slower | The limit is not reasoning time |
| Double-checking and bigger models | Model re-checks its own numbers | No better, 4x cost | Changes right answers as often as wrong ones |
| | Send hard cases to Sonnet | Tiny gain, 15x cost | Free signals miss confident errors |
| | Sonnet for everything | +1.4 points, within noise, about 90x cost | Errors are mostly not a model-size limit |
| | Small local model to decide the operation | Disagreed with Haiku half the time | Real errors are wrong table numbers |
| | Voting across several answers | Could not run | Model rejects the setting needed for varied answers |

### Why answers still go wrong
| Cause | What happens |
|---|---|
| One mistake spreads | More than half of wrong answers follow an earlier wrong answer in the same conversation |
| Wrong cell, right page | The right number is on the page and the model picks a neighbour |
| Wrong page | Fresh questions score lower: right page is the top result 66% vs 75% of the time, and a company has near-identical tables across years |
| Inconsistent answer key | "Change" sometimes means earlier minus later, sometimes the reverse. Plain label errors are only about 2.5% |

### Bottom line
The big gains came from better search and from letting Python do the arithmetic. Everything after was equal or worse,
so we stopped. Stay on Haiku and report the fresh-question score of about 68%. That set has been used three times and
should not be used for more tuning.

### Cell-choice tests (tune only)
| Idea | Result |
|---|---|
| Python row-label baseline (free) | Finds the gold operand's row at rank 1 for 53% of the model's cell-error turns vs 81% on turns it gets right. Weakest where the model is weakest, so it cannot override it. |
| Real-example retrieval (3 solved tune turns, $0.27) | Worse: -4.8 points turn accuracy vs abstain_retry6 (CI [+1.1, +8.8], McNemar p=0.005; 25 turns lost, 8 gained). Rejected. |

Best config unchanged: `abstain_retry6`.
