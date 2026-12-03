# MLflow → Langfuse: one record for every run

Reviewed against `main` at `419f4d1` and branch `feat/convfinqa-tuning-round2` (PR #2, run outputs in `c1cf480`).

## 1. What the code does today

`twin/tracing.py` already writes to both backends. Each one turns on by its own environment variables:
Langfuse with `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY`, MLflow with `MLFLOW_TRACKING_URI` + `MLFLOW_EXPERIMENT_ID`.
Day 2 runs went to MLflow only because the Langfuse keys were not set where they ran.

| What | MLflow | Langfuse before this change | After this change |
|---|---|---|---|
| Per-turn trace, search step, model calls | yes (autolog) | yes (prompts, tokens, cost per call) | same |
| `correct`, `page_found` | trace tags | numeric scores, plus `correct_strict` | same |
| `cause` of a wrong turn | trace tag | only inside the trace output | **categorical score** (live and backfill) |
| `conversation_correct` | none | session score | same |
| Run summary: about 60 metrics (accuracy and CI, hit@k, nDCG, MRR, abstention P/R/F1, selective accuracy, grounding, latency, cost per correct turn, error shares) | run metrics | scores on a `<tag> / summary` trace | same, now also for Day 2 runs |
| Settings, config_id, prompt_hash, git commit | run params | trace metadata and tags | same |
| Evaluation set and side-by-side runs table | `log_input` dataset, runs table | none | not yet: see the note below |
| Full run file | artifact | none | stays in `outputs/` (in git via PR #2) |

Langfuse Cloud removed dataset runs on 2026-11-16 and replaced them with Experiments, which need the Python SDK v5 (the workspace has v4.15.6). Until the SDK is upgraded, compare runs by their `<tag> / summary` traces, filtered by the `summary` tag, or with `compare_runs.py`.

## 2. Steps

All in the workspace, from the repo root. Nothing here calls a model, so it costs $0.

1. **Get the run files.** Merge PR #2, or `git checkout feat/convfinqa-tuning-round2`. The 45 `outputs/run_*.json` files are the source; the MLflow server is not needed.
2. **Add the bridge.** Apply the patch (`backfill_langfuse.py`, the `cause` score in `twin/tracing.py`, this doc), run the tests, commit.
3. **Check the keys.** `echo $LANGFUSE_HOST` should print the project's host. The script stops if the keys are wrong.
4. **Dry run.** Counts only, sends nothing:
   ```
   uv run python implementations/convfinqa_twin/backfill_langfuse.py --dry-run
   ```
   Expect 34 runs copied and 11 test runs skipped: 15,686 traces, 53,462 turn scores, 4,163 session scores.
5. **Copy three runs first** and check them in the Langfuse UI:
   ```
   uv run python implementations/convfinqa_twin/backfill_langfuse.py --only baseline abstain_retry6 heldout_final_report
   ```
   - **Traces, filtered by tag `summary`:** `baseline / summary` and `abstain_retry6 / summary`, with `turn_accuracy` 0.5271 and 0.8006, matching `results.csv`.
   - **Sessions:** one per conversation, named `<run_id>:<conversation>`.
   - **Scores:** `correct`, `page_found`, `cause`.
6. **Copy the rest.** Run the same command without `--only`. Runs already copied are listed in `outputs/langfuse_backfill.json` and skipped.
7. **From now on, one record.** Run in the workspace, where the Langfuse keys are exported. Unset `MLFLOW_TRACKING_URI` to stop writing to MLflow, or keep both; the live tracer now also writes `cause` to Langfuse.

## 3. Limits of the backfill

- **No per-call model detail.** The run files keep each reply, not the prompt or per-call token counts, so backfilled traces have no generations. Run-level tokens and cost are copied as scores. Per-call detail for Day 2 stays in MLflow.
- **Backfill time, not run time.** Traces carry the time they were copied. The original time is in `run_id` and in the trace metadata.
- **`cause` only where it was recorded:** 19 of the 45 files, those run after `twin/diagnose.py` was added.
- **Sessions are named by `run_id`, not tag,** so runs that reused a tag (`baseline`, `dry`) don't merge. The live tracer still uses the tag: give every run a new tag.
- **Partial runs.** A run is recorded as copied only after it finishes. If a copy stops partway, delete that run's traces in the UI (filter by its tag), then run the script again.
- **Not covered:** test runs (n < 100) and the retrieval sweep, whose file is not committed.

## 4. Limits of the data, and what would improve it

Numbers measured on the ConvFinQA files we use.

| Limit | Evidence | Improvement |
|---|---|---|
| **The tune set is too small to see small gains** | 100 conversations, 351 answerable turns: the 95% CI is ±3–4 points | Tune on the ConvFinQA **train** split: 3,037 conversations and 11,104 turns, on 1,588 pages already in our index, none shared with dev. A 400-conversation train sample roughly halves the CI. Keep all 421 dev conversations for the final test. |
| **The held-out set is spent** | Used three times on Day 2 | Future tuning decisions on train only. |
| **Ambiguity in the pooled corpus** | 68 of 421 conversations (16%) open without a year; the same table repeats across filing years (IPG 2012/2016/2017) | Add page metadata (company, filing year, years covered, units), and score "asked which year" as acceptable on these turns. |
| **Table encoding** | 3,023 cells write a bracketed negative twice (`-364 ( 364 )`); 650 cells show a lost dash as `2014` | Already tested: `render_clean` 0.775 vs 0.801. The encoding is not the bottleneck for this model. Report a sign-insensitive accuracy alongside, to show how many errors are sign only. |
| **Sign convention in gold** | Gold uses a bracketed figure as positive 46 times, negative 21 | Same as above. `skill_targeted` (unsigned lookups) did not help: 0.789. |
| **Gold label errors** | Programs match the stored answers on all 1,486 dev turns we could check, but some answer a different question (AOS: asks a percentage, gold is the dollar step) | Audit the first-error turns once; flag confirmed label errors and report accuracy with and without them. |
| **Unanswerable questions are easy** | Year-swap only; abstention is 1.0 | Add harder ones: another company's metric, a metric the report doesn't have, a year after the filing. |
| **Cascades hide first errors** | 54% of wrong turns follow an earlier wrong turn | Teacher-forced run: feed gold answers as history, so each turn is scored on its own. |
