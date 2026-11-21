"""Write every segment's own rubrics on the Message Batches API.

Three commands, in order. `build` writes the requests and prices the run without calling anything.
`submit` builds and starts the batches, saving their ids as each one starts. `collect` reads the replies,
checks each one against its segment, and stores the ones that pass in `data/segment_rubrics.json` and
`data/segment_rubrics_eval.json`, keyed by the segment's own `mrn|session|segment` address.

Only segments whose brief has been rewritten (`details_source == "llm"`, all six paragraphs) get a request:
a rubric written from the old template brief would be as generic as the brief. `--staged` writes rubrics from
the briefs `briefs.run collect` staged, before `apply` has joined them into the corpus. `--model` picks the
model, and `--tag` keeps a run's rubrics in a store of their own, so two models can be read side by side.

Nothing is rejected for a soft rule: a reply is rejected only when no usable criterion is left, and what a
reply missed is recorded in the run directory's `warnings.json`.

Run from `src/`:

    uv run python -m segment_rubrics.run build  [--limit N] [--staged] [--model M]
    uv run python -m segment_rubrics.run submit [--limit N] [--staged] [--model M]
    uv run python -m segment_rubrics.run collect <run_dir> [--wait] [--tag T]
    uv run python -m segment_rubrics.run spend <run_dir>

The batch calls are `briefs.batches`'s; nothing here needs a key until `submit` or `collect`.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from briefs.batch_messages import as_requests_are_batched
from briefs.spend import RATES
from briefs.run import AS_THE_STAGE_NAMES_A_COHORT, ERRORS_TO_PRINT, report_spend, the_segments_read
from data.corpus_files import read, write
from segment_rubrics import DATA_DIR
from segment_rubrics.batch_messages import (
    MODEL, address_of, every_request, parse_custom_id, request_json, what_a_run_would_cost)
from segment_rubrics.counts import COUNTS
from segment_rubrics.validate import check_reply

RUNS_DIR = DATA_DIR / "segment_rubric_runs"
# The file each cohort's accepted rubrics are stored in, keyed by the segment's address.
STORE_FILES = {"train": "segment_rubrics.json", "eval": "segment_rubrics_eval.json"}
# Where the briefs `briefs.run collect` staged wait, by cohort, before `briefs.run apply` joins them in.
STAGED_BRIEF_FILES = ("brief_rewrites.json", "brief_rewrites_eval.json")


def staged_briefs() -> Dict[str, str]:
    """Every brief `briefs.run collect` has staged, by segment address, for both cohorts."""
    held: Dict[str, str] = {}
    for name in STAGED_BRIEF_FILES:
        path = DATA_DIR / name
        held.update(read(path) if path.exists() else {})
    return held


def the_rubrics_returned(result: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    """The rubrics one reply holds, and why it holds none.

    Args:
        result: One batch result.

    Returns:
        The reply's JSON object and an empty reason, or `None` and the reason there is none.
    """
    if result.result.type != "succeeded":
        return None, f"the request {result.result.type}"
    written = next((block.text for block in result.result.message.content if block.type == "text"), "")
    try:
        answered = json.loads(written)
    except json.JSONDecodeError:
        return None, "the reply is not the JSON object it was constrained to"
    return answered, ""


def what_a_reply_holds(result: Any, segments: Dict[str, Dict[str, Any]]
                       ) -> Tuple[str, Optional[Dict[str, Any]], List[str], List[str]]:
    """One reply checked against the segment it answers for.

    Args:
        result: One batch result.
        segments: What `briefs.run.the_segments_read` returned.

    Returns:
        The address, the usable rubrics (`None` when the reply is rejected), the reasons it is rejected, and the
        warnings about what it missed.
    """
    reply, why = the_rubrics_returned(result)
    return what_a_reply_says(result.custom_id, reply, why, segments)


def what_a_reply_says(identifier: str, reply: Optional[Dict[str, Any]], why: str, segments: Dict[str, Dict[str, Any]],
                      counts: Mapping[str, Tuple[int, int]] = COUNTS, whole_segment: bool = True
                      ) -> Tuple[str, Optional[Dict[str, Any]], List[str], List[str]]:
    """A reply's JSON object checked against the segment its `custom_id` names, from whichever provider wrote it.

    Args:
        identifier: The reply's `custom_id`.
        reply: The JSON object the model returned, or `None` when there is none.
        why: The reason there is none.
        segments: What `briefs.run.the_segments_read` returned.
        counts: The (least, most) each side's list was asked for.
        whole_segment: Whether the reply is the segment's whole rubric, or one stage of it.

    Returns:
        The address, the usable rubrics (`None` when the reply is rejected), the reasons it is rejected, and the
        warnings about what it missed.
    """
    cohort, _mrn, session_id, segment_id = parse_custom_id(identifier)
    address = address_of(identifier)
    segment = segments.get(cohort, {}).get(address)
    if segment is None:
        return address, None, ["no such segment in this cohort"], []
    if reply is None:
        return address, None, [why], []
    checked = check_reply(reply, segment, session_id, counts, whole_segment)
    if isinstance(reply, dict) and reply.get("segment_id") != segment_id:
        # The custom_id names the segment, so a reply that names another is stored under the right one and noted.
        checked.warnings.append(f"the reply names the segment {reply.get('segment_id')!r}, not {segment_id!r}")
    return address, checked.rubrics, checked.rejections, checked.warnings


def build(limit: Optional[int], staged: Optional[Dict[str, str]] = None,
          model: str = MODEL) -> Tuple[Path, List[List[Dict[str, Any]]]]:
    """Write the requests out and price them, calling nothing.

    Args:
        limit: Only the first N requests, for a smoke test.
        staged: Staged briefs by address, to write rubrics before the briefs are applied; `None` reads the corpus.
        model: The model that writes the rubrics.

    Returns:
        The run directory and the batches the requests were split into.
    """
    skipped = [0]
    requests = list(islice(every_request(skipped, staged, model), limit))
    if not requests:
        sys.exit(f"Nothing to write -- {skipped[0]} segment(s) have no rewritten brief yet.")
    run_dir = RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "requests.jsonl").write_text("".join(request_json(one) + "\n" for one in requests), encoding="utf-8")
    estimate = what_a_run_would_cost(requests, model)
    (run_dir / "estimate.json").write_text(json.dumps(estimate, indent=1), encoding="utf-8")
    print(f"Wrote {len(requests)} requests for {model} to {run_dir}; {skipped[0]} segment(s) skipped for want of a brief")
    for name, figure in estimate.items():
        print(f"   {name:36} {figure}")
    return run_dir, as_requests_are_batched(requests)


def submit(limit: Optional[int], staged: Optional[Dict[str, str]] = None, model: str = MODEL) -> None:
    """Build the requests and start one batch per chunk.

    Args:
        limit: Only the first N requests, for a smoke test.
        staged: Staged briefs by address; `None` reads the corpus.
        model: The model that writes the rubrics.
    """
    from briefs import batches

    run_dir, chunks = build(limit, staged, model)
    client = batches.connect()
    started: List[Dict[str, str]] = []
    for position, chunk in enumerate(chunks):
        label = f"batch_{position:02d}"
        started.append({"label": label, "batch_id": batches.start_batch(client, chunk)})
        (run_dir / "batch_state.json").write_text(
            json.dumps({"model": model, "batches": started}, indent=1), encoding="utf-8")
        print(f"   {label} -> {started[-1]['batch_id']}")
    print(f"\nStarted {len(started)} batch(es). Collect with:")
    print(f"   uv run python -m segment_rubrics.run collect {run_dir} --wait")


def collect(run_dir: Path, wait: bool, tag: str = "") -> None:
    """Check every reply and store the rubrics that are usable.

    Args:
        run_dir: The run directory `submit` wrote.
        wait: Poll until the batches finish rather than skipping the ones still running.
        tag: Keeps this run's rubrics in a store of their own, such as `haiku`; empty uses the corpus's own.
    """
    from briefs import batches
    from briefs.run import an_ended_batch

    state = read(run_dir / "batch_state.json")
    client = batches.connect()
    segments = the_segments_read()
    accepted: Dict[str, Dict[str, Dict[str, Any]]] = {cohort: {} for cohort in STORE_FILES}
    rejected: List[Tuple[str, str]] = []
    warned: Dict[str, List[str]] = {}
    for entry in state["batches"]:
        if an_ended_batch(client, entry, wait) is None:
            continue
        for result in batches.every_result(client, entry["batch_id"]):
            address, rubrics, rejections, warnings = what_a_reply_holds(result, segments)
            if warnings:
                warned[address] = warnings
            if rubrics is None:
                rejected.append((result.custom_id, "; ".join(rejections)))
            else:
                accepted[parse_custom_id(result.custom_id)[0]][address] = rubrics
    (run_dir / "warnings.json").write_text(json.dumps(warned, indent=1), encoding="utf-8")
    store(accepted, rejected, run_dir, tag)


def store_path(cohort: str, tag: str) -> Path:
    """Where a cohort's rubrics are kept, in a store of their own when the run is tagged."""
    name = STORE_FILES[cohort]
    return DATA_DIR / (name.replace(".json", f"_{tag}.json") if tag else name)


def store(accepted: Dict[str, Dict[str, Dict[str, Any]]], rejected: List[Tuple[str, str]], run_dir: Path,
          tag: str = "") -> None:
    """Add the usable rubrics to each cohort's store, and report the rest."""
    for cohort, rubrics in accepted.items():
        path = store_path(cohort, tag)
        held = read(path) if path.exists() else {}
        held.update(rubrics)
        write(path, held)
        print(f"{AS_THE_STAGE_NAMES_A_COHORT[cohort]:5}: stored {len(rubrics)}, {len(held)} in {path.name}")
    (run_dir / "rejected.json").write_text(json.dumps(rejected, indent=1), encoding="utf-8")
    print(f"{len(rejected)} reply/replies rejected -- see {run_dir / 'rejected.json'}; warnings in {run_dir / 'warnings.json'}")
    for identifier, why in rejected[:ERRORS_TO_PRINT]:
        print(f"   {identifier}: {why}")


def main() -> None:
    """Write every segment's own rubrics on the Message Batches API."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "submit"):
        command = commands.add_parser(name)
        command.add_argument("--limit", type=int, help="only the first N requests (smoke test)")
        command.add_argument("--staged", action="store_true", help="write from the staged briefs, not the corpus's")
        command.add_argument("--model", default=MODEL, choices=sorted(RATES), help="the model that writes the rubrics")
    commands.add_parser("spend").add_argument("run_dir", type=Path)
    collecting = commands.add_parser("collect")
    collecting.add_argument("run_dir", type=Path)
    collecting.add_argument("--wait", action="store_true", help="poll until the batches finish")
    collecting.add_argument("--tag", default="", help="keep this run's rubrics in a store of their own")
    arguments = parser.parse_args()
    if arguments.command in ("build", "submit"):
        staged = staged_briefs() if arguments.staged else None
        (build if arguments.command == "build" else submit)(arguments.limit, staged, arguments.model)
    elif arguments.command == "spend":
        report_spend(arguments.run_dir)
    else:
        collect(arguments.run_dir, arguments.wait, arguments.tag)


if __name__ == "__main__":
    main()
