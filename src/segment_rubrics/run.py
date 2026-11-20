"""Write every segment's own rubrics on the Message Batches API.

Three commands, in order. `build` writes the requests and prices the run without calling anything.
`submit` builds and starts the batches, saving their ids as each one starts. `collect` reads the replies,
checks each one against its segment, and stores the ones that pass in `data/segment_rubrics.json` and
`data/segment_rubrics_eval.json`, keyed by the segment's own `mrn|session|segment` address.

Only segments whose brief has been rewritten (`details_source == "llm"`, all six paragraphs) get a request:
a rubric written from the old template brief would be as generic as the brief. Run the brief rewrite and
`briefs.run apply` first.

Run from `src/`:

    uv run python -m segment_rubrics.run build  [--limit N]
    uv run python -m segment_rubrics.run submit [--limit N]
    uv run python -m segment_rubrics.run collect <run_dir> [--wait]
    uv run python -m segment_rubrics.run spend <run_dir>

The batch calls are `briefs.batches`'s; nothing here needs a key until `submit` or `collect`.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from briefs.batch_messages import as_requests_are_batched
from briefs.run import AS_THE_STAGE_NAMES_A_COHORT, ERRORS_TO_PRINT, report_spend, the_segments_read
from data.corpus_files import read, write
from segment_rubrics import DATA_DIR
from segment_rubrics.batch_messages import (
    MODEL, address_of, every_request, parse_custom_id, request_json, what_a_run_would_cost)
from segment_rubrics.validate import rubric_problems, rubrics_of

RUNS_DIR = DATA_DIR / "segment_rubric_runs"
# The file each cohort's accepted rubrics are stored in, keyed by the segment's address.
STORE_FILES = {"train": "segment_rubrics.json", "eval": "segment_rubrics_eval.json"}


def the_rubrics_returned(result: Any, segment_id: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """The rubrics one reply holds, and why it holds none.

    Args:
        result: One batch result.
        segment_id: The segment the request asked about.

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
    if answered.get("segment_id") != segment_id:
        return None, f"the reply answers for {answered.get('segment_id')!r}, not {segment_id!r}"
    return answered, ""


def what_a_reply_is_rejected_for(result: Any, segments: Dict[str, Dict[str, Any]]
                                 ) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    """One reply checked against the segment it answers for.

    Args:
        result: One batch result.
        segments: What `briefs.run.the_segments_read` returned.

    Returns:
        The address, the validated rubrics (`None` when there is nothing to store) and the reasons to reject.
    """
    cohort, _mrn, session_id, segment_id = parse_custom_id(result.custom_id)
    address = address_of(result.custom_id)
    segment = segments.get(cohort, {}).get(address)
    if segment is None:
        return address, None, ["no such segment in this cohort"]
    reply, why = the_rubrics_returned(result, segment_id)
    if reply is None:
        return address, None, [why]
    problems = rubric_problems(reply, segment, session_id)
    return address, (None if problems else rubrics_of(reply)), problems


def build(limit: Optional[int]) -> Tuple[Path, List[List[Dict[str, Any]]]]:
    """Write the requests out and price them, calling nothing.

    Args:
        limit: Only the first N requests, for a smoke test.

    Returns:
        The run directory and the batches the requests were split into.
    """
    skipped = [0]
    requests = list(islice(every_request(skipped), limit))
    if not requests:
        sys.exit(f"Nothing to write -- {skipped[0]} segment(s) have no rewritten brief yet.")
    run_dir = RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "requests.jsonl").write_text("".join(request_json(one) + "\n" for one in requests), encoding="utf-8")
    estimate = what_a_run_would_cost(requests)
    (run_dir / "estimate.json").write_text(json.dumps(estimate, indent=1), encoding="utf-8")
    print(f"Wrote {len(requests)} requests to {run_dir}; {skipped[0]} segment(s) skipped for want of a rewritten brief")
    for name, figure in estimate.items():
        print(f"   {name:36} {figure}")
    return run_dir, as_requests_are_batched(requests)


def submit(limit: Optional[int]) -> None:
    """Build the requests and start one batch per chunk.

    Args:
        limit: Only the first N requests, for a smoke test.
    """
    from briefs import batches

    run_dir, chunks = build(limit)
    client = batches.connect()
    started: List[Dict[str, str]] = []
    for position, chunk in enumerate(chunks):
        label = f"batch_{position:02d}"
        started.append({"label": label, "batch_id": batches.start_batch(client, chunk)})
        (run_dir / "batch_state.json").write_text(
            json.dumps({"model": MODEL, "batches": started}, indent=1), encoding="utf-8")
        print(f"   {label} -> {started[-1]['batch_id']}")
    print(f"\nStarted {len(started)} batch(es). Collect with:")
    print(f"   uv run python -m segment_rubrics.run collect {run_dir} --wait")


def collect(run_dir: Path, wait: bool) -> None:
    """Check every reply and store the rubrics that pass.

    Args:
        run_dir: The run directory `submit` wrote.
        wait: Poll until the batches finish rather than skipping the ones still running.
    """
    from briefs import batches
    from briefs.run import an_ended_batch

    state = read(run_dir / "batch_state.json")
    client = batches.connect()
    segments = the_segments_read()
    accepted: Dict[str, Dict[str, Dict[str, Any]]] = {cohort: {} for cohort in STORE_FILES}
    rejected: List[Tuple[str, str]] = []
    for entry in state["batches"]:
        if an_ended_batch(client, entry, wait) is None:
            continue
        for result in batches.every_result(client, entry["batch_id"]):
            address, rubrics, problems = what_a_reply_is_rejected_for(result, segments)
            if rubrics is None:
                rejected.append((result.custom_id, "; ".join(problems)))
            else:
                accepted[parse_custom_id(result.custom_id)[0]][address] = rubrics
    store(accepted, rejected, run_dir)


def store(accepted: Dict[str, Dict[str, Dict[str, Any]]], rejected: List[Tuple[str, str]], run_dir: Path) -> None:
    """Add the accepted rubrics to each cohort's store, and report the rest."""
    for cohort, rubrics in accepted.items():
        path = DATA_DIR / STORE_FILES[cohort]
        held = read(path) if path.exists() else {}
        held.update(rubrics)
        write(path, held)
        print(f"{AS_THE_STAGE_NAMES_A_COHORT[cohort]:5}: stored {len(rubrics)}, {len(held)} in {path.name}")
    (run_dir / "rejected.json").write_text(json.dumps(rejected, indent=1), encoding="utf-8")
    print(f"{len(rejected)} reply/replies rejected -- see {run_dir / 'rejected.json'}")
    for identifier, why in rejected[:ERRORS_TO_PRINT]:
        print(f"   {identifier}: {why}")


def main() -> None:
    """Write every segment's own rubrics on the Message Batches API."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "submit"):
        commands.add_parser(name).add_argument("--limit", type=int, help="only the first N requests (smoke test)")
    commands.add_parser("spend").add_argument("run_dir", type=Path)
    collecting = commands.add_parser("collect")
    collecting.add_argument("run_dir", type=Path)
    collecting.add_argument("--wait", action="store_true", help="poll until the batches finish")
    arguments = parser.parse_args()
    if arguments.command == "build":
        build(arguments.limit)
    elif arguments.command == "submit":
        submit(arguments.limit)
    elif arguments.command == "spend":
        report_spend(arguments.run_dir)
    else:
        collect(arguments.run_dir, arguments.wait)


if __name__ == "__main__":
    main()
