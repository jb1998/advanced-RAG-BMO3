"""Copy saved runs (outputs/run_<tag>.json) into Langfuse. Offline: no model calls, $0.

Day 2 runs were traced to MLflow only. Every run also saved its full per-turn record and summary to
outputs/, so this script rebuilds the Langfuse view from those files instead of from the MLflow server:

* a dataset per split ("convfinqa-tune", "convfinqa-heldout"): one item per question, gold answer and gold page
* per run, a dataset run named by its run_id, so runs compare side by side under Datasets (MLflow's runs table)
* per turn, a trace in session "<run_id>:<conversation>", with search and answer steps, linked to its dataset item;
  scores correct, correct_strict, page_found (numeric) and cause (categorical, where the run recorded it)
* per conversation, the session score conversation_correct
* per run, every numeric summary metric as a score on the dataset run and on a "<tag> / summary" trace

Re-running is safe: a run whose dataset run already exists is skipped.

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
SETTING_KEYS = ("model", "query", "memory", "answer", "method", "rerank", "chunks", "scope", "pages", "split",
                "config_id", "prompt_hash", "git_sha", "run_id")


def item_id(split: str, conv_id: str, turn: int) -> str:
    return f"convfinqa-{split}:{conv_id}#{turn}"


def numeric(summary: dict) -> dict[str, float]:
    return {k: float(v) for k, v in summary.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}


class DryRun:
    """Stands in for the Langfuse client: counts what would be sent."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)

    def send(self, kind: str, n: int = 1) -> None:
        self.counts[kind] += n


def backfill_run(lf, dry: DryRun | None, path: Path, done_items: set[str]) -> str:
    data = json.loads(path.read_text())
    summary, turns = data["summary"], data["turns"]
    tag, run_id, split = summary.get("tag", path.stem[4:]), summary.get("run_id"), summary.get("split")
    if not run_id or split not in ("tune", "heldout") or (summary.get("n") or 0) < 100:
        return "skipped (test run)"
    dataset = f"convfinqa-{split}"
    settings = {k: str(summary[k])[:200] for k in SETTING_KEYS if summary.get(k) is not None}
    tag_keys = ("query", "answer", "method", "chunks", "model")
    tags = ["convfinqa-twin", "backfill", tag] + [f"{k}={settings[k]}" for k in tag_keys if k in settings]

    if dry is None:
        try:
            lf.get_dataset_run(dataset_name=dataset, run_name=run_id)
            return "skipped (already in Langfuse)"
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", 404) != 404:  # only "not found" means go on; anything else stops
                raise

    # 1. dataset items: one per question, created once and shared by every run on this split
    for t in turns:
        key = item_id(split, t["conv_id"], t["turn"])
        if key in done_items:
            continue
        done_items.add(key)
        if dry is not None:
            dry.send("dataset_items")
            continue
        lf.create_dataset_item(
            dataset_name=dataset, id=key,
            input={"conversation": t["conv_id"], "turn": t["turn"], "question": t["question"]},
            expected_output={"answer": t["gold"], "gold_page": t["gold_page"]},
            metadata={"unanswerable": bool(t["is_null"])},
        )

    # 2. one trace per turn, linked to its dataset item
    from_file = {"backfilled_from": path.name, "original_run_id": run_id}
    by_conv: dict[str, list[dict]] = defaultdict(list)
    for t in turns:
        by_conv[t["conv_id"]].append(t)
        if dry is not None:
            dry.send("traces")
            dry.send("scores", 3 + bool(t.get("cause")))
            dry.send("dataset_run_items")
            continue
        from langfuse import propagate_attributes

        name = f"{tag} / turn {t['turn']}"
        with lf.start_as_current_observation(name=name, as_type="agent", input={"question": t["question"]}) as root:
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
            lf.create_score(trace_id=trace_id, name=score, value=float(bool(value)), data_type="NUMERIC")
        if t.get("cause"):
            lf.create_score(trace_id=trace_id, name="cause", value=str(t["cause"]), data_type="CATEGORICAL",
                            comment=(t.get("reason") or "")[:500] or None)
        lf.api.dataset_run_items.create(run_name=run_id, dataset_item_id=item_id(split, t["conv_id"], t["turn"]),
                                        trace_id=trace_id, run_description=summary.get("note") or tag,
                                        metadata=settings)

    # 3. conversation_correct per session (answerable conversations only)
    for conv_id, rows in by_conv.items():
        if rows[0]["is_null"]:
            continue
        if dry is not None:
            dry.send("session_scores")
            continue
        lf.create_score(session_id=f"{run_id}:{conv_id}", name="conversation_correct",
                        value=float(all(r["correct"] for r in rows)), data_type="NUMERIC")

    # 4. run-level metrics: on the dataset run (side-by-side view) and on a summary trace (as the live tracer does)
    metrics = numeric(summary)
    if dry is not None:
        dry.send("run_scores", 2 * len(metrics))
        return f"would send {len(turns)} turns, {len(metrics)} run metrics"
    lf.flush()
    run = lf.get_dataset_run(dataset_name=dataset, run_name=run_id)
    from langfuse import propagate_attributes

    with lf.start_as_current_observation(name=f"{tag} / summary", as_type="evaluator", output=summary) as span:
        with propagate_attributes(trace_name=f"{tag} / summary", tags=tags + ["summary"],
                                  metadata={**settings, **from_file}):
            summary_trace = span.trace_id
    for name, value in metrics.items():
        lf.create_score(dataset_run_id=run.id, name=name, value=value, data_type="NUMERIC")
        lf.create_score(trace_id=summary_trace, name=name, value=value, data_type="NUMERIC")
    lf.flush()
    return f"sent {len(turns)} turns, {len(metrics)} run metrics"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", default=str(OUT), help="folder holding run_<tag>.json files")
    ap.add_argument("--only", nargs="*", help="tags to copy (default: every run with n >= 100)")
    ap.add_argument("--dry-run", action="store_true", help="count what would be sent; send nothing")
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
        for split in ("tune", "heldout"):
            try:
                lf.create_dataset(name=f"convfinqa-{split}",
                                  description=f"ConvFinQA dev, {split} split: one item per question")
            except Exception:  # noqa: BLE001 - already exists
                pass

    done_items: set[str] = set()
    for f in files:
        print(f"{f.name:<36} {backfill_run(lf, dry, f, done_items)}")
    if dry is not None:
        print("\nwould send:", dict(dry.counts))


if __name__ == "__main__":
    main()
