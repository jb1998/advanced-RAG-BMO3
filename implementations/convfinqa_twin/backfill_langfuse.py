"""Copy saved runs (outputs/run_<tag>.json) into Langfuse. Offline: no model calls, $0.

Day 2 runs were traced to MLflow only. Every run also saved its full per-turn record and summary to
outputs/, so this script rebuilds the Langfuse view from those files instead of from the MLflow server:

* per turn, a trace in session "<run_id>:<conversation>", with search and answer steps; scores correct,
  correct_strict, page_found (numeric) and cause (categorical, where the run recorded it)
* per conversation, the session score conversation_correct
* per run, every numeric summary metric as a score on a "<tag> / summary" trace (as the live tracer does)

Langfuse Cloud removed dataset runs on 2026-11-16 (replaced by Experiments, Python SDK v5), so runs are not linked
to a dataset here. Re-running is safe: copied run ids are recorded in outputs/langfuse_backfill.json and skipped.

    uv run python implementations/convfinqa_twin/backfill_langfuse.py --dry-run          # count only, sends nothing
    uv run python implementations/convfinqa_twin/backfill_langfuse.py                    # every run with n >= 100
    uv run python implementations/convfinqa_twin/backfill_langfuse.py --only abstain_retry6 heldout_final_report

Needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST (the workspace exports them; .env works too).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))

from twin.envfile import load_env  # noqa: E402


OUT = Path(__file__).parent / "outputs"
DONE_FILE = OUT / "langfuse_backfill.json"  # run ids already copied
SETTING_KEYS = ("model", "query", "memory", "answer", "method", "rerank", "chunks", "scope", "pages", "split",
                "config_id", "prompt_hash", "git_sha", "run_id")


def numeric(summary: dict) -> dict[str, float]:
    return {k: float(v) for k, v in summary.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}


class DryRun:
    """Stands in for the Langfuse client: counts what would be sent."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)

    def send(self, kind: str, n: int = 1) -> None:
        self.counts[kind] += n


def backfill_run(lf, dry: DryRun | None, path: Path, done_runs: set[str], force: bool = False) -> str:
    data = json.loads(path.read_text())
    summary, turns = data["summary"], data["turns"]
    tag, run_id, split = summary.get("tag", path.stem[4:]), summary.get("run_id"), summary.get("split")
    if not run_id or split not in ("tune", "heldout") or (summary.get("n") or 0) < 100:
        return "skipped (test run)"
    settings = {k: str(summary[k])[:200] for k in SETTING_KEYS if summary.get(k) is not None}
    tag_keys = ("query", "answer", "method", "chunks", "model")
    tags = ["convfinqa-twin", "backfill", tag] + [f"{k}={settings[k]}" for k in tag_keys if k in settings]

    if run_id in done_runs and not force:
        return "skipped (already copied)"

    # 1. one trace per turn
    from_file = {"backfilled_from": path.name, "original_run_id": run_id}
    by_conv: dict[str, list[dict]] = defaultdict(list)
    for i, t in enumerate(turns, 1):
        by_conv[t["conv_id"]].append(t)
        if dry is None and i % 50 == 0:
            lf.flush()  # the SDK's span queue holds about 2,000 spans; a held-out run makes 3,600
        if dry is not None:
            dry.send("traces")
            dry.send("scores", 3 + bool(t.get("cause")))
            continue
        from langfuse import Langfuse, propagate_attributes

        name = f"{tag} / turn {t['turn']}"
        # Same run, conversation and turn always get the same trace id, so a repeated copy updates instead of duplicating.
        tid = Langfuse.create_trace_id(seed=f"{run_id}:{t['conv_id']}#{t['turn']}")
        with lf.start_as_current_observation(trace_context={"trace_id": tid}, name=name, as_type="agent",
                                             input={"question": t["question"]}) as root:
            with propagate_attributes(trace_name=name, session_id=f"{run_id}:{t['conv_id']}",
                                      tags=tags + (["unanswerable"] if t["is_null"] else []),
                                      metadata={**settings, "conversation": t["conv_id"], "turn": str(t["turn"]),
                                                **from_file}):
                with lf.start_as_current_observation(
                    name="search", as_type="retriever", input={"query": t.get("search_query") or t["question"]},
                    output={"pages": t["pages_shown"]},
                    metadata={"gold_page": t["gold_page"], "gold_page_rank": t["gold_page_rank"]},
                ):
                    pass
                with lf.start_as_current_observation(name="answer", as_type="span", output={"reply": t["raw_reply"]},
                                                     metadata={"latency_s": t.get("latency_s")}):
                    pass
                root.update(output={"answer": t["pred"], "gold": t["gold"], "cause": t.get("cause"),
                                    "reason": t.get("reason"), "pages_shown": t["pages_shown"],
                                    "escalated": t.get("escalated")},
                            metadata={"gold_page": t["gold_page"], "gold_page_rank": t["gold_page_rank"]})
                trace_id = root.trace_id
        for score, value in (("correct", t["correct"]), ("correct_strict", t["correct_strict"]),
                             ("page_found", t["in_prompt"])):
            lf.create_score(trace_id=trace_id, name=score, value=float(bool(value)), data_type="NUMERIC",
                            score_id=f"{trace_id}-{score}")
        if t.get("cause"):
            lf.create_score(trace_id=trace_id, name="cause", value=str(t["cause"]), data_type="CATEGORICAL",
                            comment=(t.get("reason") or "")[:500] or None, score_id=f"{trace_id}-cause")

    # 2. conversation_correct per session (answerable conversations only)
    if dry is None:
        from langfuse import Langfuse

    for conv_id, rows in by_conv.items():
        if rows[0]["is_null"]:
            continue
        if dry is not None:
            dry.send("session_scores")
            continue
        lf.create_score(session_id=f"{run_id}:{conv_id}", name="conversation_correct",
                        value=float(all(r["correct"] for r in rows)), data_type="NUMERIC",
                        score_id=Langfuse.create_trace_id(seed=f"{run_id}:{conv_id}:conversation_correct"))

    # 3. run-level metrics on a summary trace, as the live tracer does
    metrics = numeric(summary)
    if dry is not None:
        dry.send("run_scores", len(metrics))
        return f"would send {len(turns)} turns, {len(metrics)} run metrics"
    from langfuse import Langfuse, propagate_attributes

    with lf.start_as_current_observation(trace_context={"trace_id": Langfuse.create_trace_id(seed=f"{run_id}:summary")},
                                         name=f"{tag} / summary", as_type="evaluator", output=summary) as span:
        with propagate_attributes(trace_name=f"{tag} / summary", tags=tags + ["summary"],
                                  metadata={**settings, **from_file}):
            summary_trace = span.trace_id
    for name, value in metrics.items():
        lf.create_score(trace_id=summary_trace, name=name, value=value, data_type="NUMERIC",
                        score_id=f"{summary_trace}-{name}")
    lf.flush()
    done_runs.add(run_id)
    DONE_FILE.write_text(json.dumps(sorted(done_runs), indent=1))
    return f"sent {len(turns)} turns, {len(metrics)} run metrics"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", default=str(OUT), help="folder holding run_<tag>.json files")
    ap.add_argument("--only", nargs="*", help="tags to copy (default: every run with n >= 100)")
    ap.add_argument("--dry-run", action="store_true", help="count what would be sent; send nothing")
    ap.add_argument("--force", action="store_true", help="copy again runs already listed as copied (same ids: updates)")
    args = ap.parse_args()

    files = sorted(Path(args.outputs).glob("run_*.json"))
    if args.only:
        files = [f for f in files if f.stem[4:] in set(args.only)]
    dry = DryRun() if args.dry_run else None
    lf = None
    if dry is None:
        load_env()
        from langfuse import get_client

        lf = get_client()
        if not lf.auth_check():
            sys.exit("Langfuse keys missing or wrong: set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST")

    done_runs: set[str] = set(json.loads(DONE_FILE.read_text())) if DONE_FILE.exists() else set()
    for f in files:
        print(f"{f.name:<36} {backfill_run(lf, dry, f, done_runs, args.force)}", flush=True)
    if dry is not None:
        print("\nwould send:", dict(dry.counts))


if __name__ == "__main__":
    main()
