"""Rewrite every chat segment's brief on the Message Batches API.

Four commands, in order. `build` writes the requests and prices the run without calling anything.
`submit` builds and starts the batches, saving their ids as each one starts. `collect` reads the
replies, checks each brief, and stages the ones that pass in a file of their own --
`data/brief_rewrites.json` and `data/brief_rewrites_eval.json`, keyed by the segment's own
address. `apply` is the only command that touches the conversations: it joins the stored briefs
into `session_seeds.json`, re-attaching each segment's hand-written addenda as it goes.

Collect and apply are separate because the briefs are 39.8M characters of new prose and the
conversations are what every other pass and the whole verifier suite read. Landing a rewrite in a
file of its own first means a half-finished batch, a rejected brief or a second run costs nothing,
and the corpus changes once, in one step, when the rewrite is complete and has been looked at.

Run from `src/`:

    uv run python -m briefs.run build  [--limit N] [--pilot | --only ID ...]  # write and price the requests only
    uv run python -m briefs.run submit [--limit N] [--pilot | --only ID ...]  # start the batches
    uv run python -m briefs.run collect <run_dir> [--wait]    # check the replies, store the briefs
    uv run python -m briefs.run spend <run_dir>              # what a finished run cost, from its replies' usage
    uv run python -m briefs.run apply                        # join the briefs into the corpus

The corpus keeps its own briefs in `data/segment_details.json`, which `data.corpus_files.read`
joins into every reader's conversations and `data.corpus_files.write` takes back out. A run's
replies are staged apart from that store, so a half-finished batch costs the corpus nothing.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from briefs import DATA_DIR
from briefs.batch_messages import (MODEL, as_requests_are_batched, every_request, pilot_ids,
                                   what_a_run_would_cost)
from briefs.quoted_recap import what_the_quote_is_missing
from data.corpus_files import read, write
from data.segment_details import as_a_details_id, the_segments_by_address
from jobs.segment_details.build_batch_input import parse_custom_id
from jobs.segment_details.parse_batch_output import (
    GENERATED_DETAILS, brief_from_fields, brief_problems, brief_warnings)
from sampling.segment_addenda import details_with_addenda

RUNS_DIR = DATA_DIR / "brief_runs"
ERRORS_TO_PRINT = 5
# The brief stage calls the main cohort `train`; the verifier passes and the briefs file call it
# `main`. One named mapping, so neither vocabulary leaks into the other.
AS_THE_STAGE_NAMES_A_COHORT = {"train": "main", "eval": "eval"}
# Each cohort's conversations, and the file its rewritten briefs are stored in.
# Each cohort's conversations, and the file a run's rewritten briefs are staged in. The staging
# file is not the corpus's own brief store: `segment_details.json` holds the briefs the
# conversations are read with, and `collect` must be able to write, re-run and discard a rewrite
# without touching them. `apply` is what moves a staged brief into the corpus.
COHORT_FILES = {"train": ("session_seeds.json", "brief_rewrites.json"),
                "eval": ("session_seeds_eval.json", "brief_rewrites_eval.json")}
# Where `build` records the span each reply has to hand back, so a collect days later holds the
# replies to what their own briefs quoted rather than to whatever the corpus quotes by then.
AS_THE_OWED_QUOTES_ARE_KEPT = "owed_quotes.json"


def _read(filename: str) -> Any:
    """One data file, with the briefs its own file holds joined back in."""
    return read(DATA_DIR / filename)


def the_segments_read() -> Dict[str, Dict[str, Any]]:
    """Every segment of both cohorts, by cohort and then by the address that names it.

    Returns:
        The segments themselves, so a reply can be checked against the one it answers for.
    """
    return {cohort: the_segments_by_address(_read(seeds_file))
            for cohort, (seeds_file, _briefs_file) in COHORT_FILES.items()}


def the_brief_returned(result: Any, segment_id: str) -> Tuple[Optional[str], str]:
    """The brief one reply holds, and why it holds none.

    Args:
        result: One batch result.
        segment_id: The segment the request asked about.

    Returns:
        The brief and an empty reason, or `None` and the reason there is none.
    """
    if result.result.type != "succeeded":
        return None, f"the request {result.result.type}"
    written = next((block.text for block in result.result.message.content
                    if block.type == "text"), "")
    try:
        answered = json.loads(written)
    except json.JSONDecodeError:
        return None, "the reply is not the JSON object it was constrained to"
    if answered.get("segment_id") != segment_id:
        return None, f"the reply answers for {answered.get('segment_id')!r}, not {segment_id!r}"
    brief, missing = brief_from_fields(answered)
    return (None, f"the reply holds no {', '.join(missing)}") if missing else (brief, "")


def what_a_reply_is_rejected_for(result: Any, segments: Dict[str, Dict[str, Any]],
                                 owed: Dict[str, str]) -> Tuple[str, Optional[str], List[str]]:
    """One reply checked against the segment it answers for.

    Args:
        result: One batch result.
        segments: What `the_segments_read` returned.
        owed: The span each request's reply has to hand back, by `custom_id`.

    Returns:
        The address, the brief and the reasons to reject it. The brief is `None` when there is
        nothing to store, and the reasons are empty only when the brief is usable.
    """
    cohort, mrn, session_id, segment_id = parse_custom_id(result.custom_id)
    details_id = as_a_details_id(mrn, session_id, segment_id)
    segment = segments.get(cohort, {}).get(details_id)
    if segment is None:
        return details_id, None, ["no such segment in this cohort"]
    brief, why = the_brief_returned(result, segment_id)
    if brief is None:
        return details_id, None, [why]
    problems = (brief_problems(brief, segment, session_id)
                + what_the_quote_is_missing(brief, owed.get(result.custom_id)))
    return details_id, (None if problems else brief), problems


def build(limit: Optional[int], only: Optional[Collection[str]] = None) -> Tuple[Path, List[List[Dict[str, Any]]]]:
    """Write the requests out and price them, calling nothing.

    Args:
        limit: Only the first N requests, for a smoke test.
        only: Custom ids to build requests for, such as a pilot's; every segment when `None`.

    Returns:
        The run directory and the batches the requests were split into.
    """
    asked = list(islice(every_request(only), limit))
    if not asked:
        sys.exit("Nothing to rewrite -- no segment produced a request.")
    requests = [one.request for one in asked]
    owed = {one.request["custom_id"]: one.owes for one in asked if one.owes}
    run_dir = RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "requests.jsonl").write_text(
        "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests),
        encoding="utf-8")
    (run_dir / AS_THE_OWED_QUOTES_ARE_KEPT).write_text(
        json.dumps(owed, indent=1, ensure_ascii=False), encoding="utf-8")
    estimate = what_a_run_would_cost(requests)
    (run_dir / "estimate.json").write_text(json.dumps(estimate, indent=1), encoding="utf-8")
    print(f"Wrote {len(requests)} requests to {run_dir}, "
          f"{len(owed)} of them owing a quote back")
    for name, figure in estimate.items():
        print(f"   {name:36} {figure}")
    return run_dir, as_requests_are_batched(requests)


def submit(limit: Optional[int], only: Optional[Collection[str]] = None) -> None:
    """Build the requests and start one batch per chunk.

    Args:
        limit: Only the first N requests, for a smoke test.
        only: Custom ids to build requests for; every segment when `None`.
    """
    # Imported here rather than at the top so `build` and `apply` run with no key and no SDK.
    from briefs import batches

    run_dir, chunks = build(limit, only)
    client = batches.connect()
    state_path = run_dir / "batch_state.json"
    started: List[Dict[str, str]] = []
    for position, chunk in enumerate(chunks):
        label = f"batch_{position:02d}"
        started.append({"label": label, "batch_id": batches.start_batch(client, chunk)})
        # Saved after every batch, so a later failure cannot lose track of a running one.
        state_path.write_text(json.dumps({"model": MODEL, "batches": started}, indent=1),
                              encoding="utf-8")
        print(f"   {label} -> {started[-1]['batch_id']}")
    print(f"\nStarted {len(started)} batch(es). Collect with:")
    print(f"   uv run python -m briefs.run collect {run_dir} --wait")


def report_spend(run_dir: Path) -> None:
    """Tally what a run cost from its replies' usage, print it and save it beside the run.

    Args:
        run_dir: The run directory `submit` wrote.
    """
    from briefs import batches
    from briefs.spend import Spend, spend_of

    client = batches.connect()
    state = read(run_dir / "batch_state.json")
    total = Spend(model=state["model"])
    for entry in state["batches"]:
        counted = spend_of(batches.every_result(client, entry["batch_id"]), state["model"])
        total.replies += counted.replies
        total.input_tokens += counted.input_tokens
        total.cache_read_tokens += counted.cache_read_tokens
        total.output_tokens += counted.output_tokens
        for lifetime, tokens in counted.cache_write_tokens.items():
            total.cache_write_tokens[lifetime] += tokens
    (run_dir / "spend.json").write_text(json.dumps(total.as_dict(), indent=1), encoding="utf-8")
    for name, figure in total.as_dict().items():
        print(f"   {name:32} {figure}")


def an_ended_batch(client: Any, entry: Dict[str, str], wait: bool) -> Optional[Any]:
    """One batch once it has stopped running, or nothing while it is still going.

    Args:
        client: The client.
        entry: The batch's label and id, as `submit` recorded them.
        wait: Poll until it finishes rather than passing over it.

    Returns:
        The ended batch, or `None` when it is still running and nothing is to be read from it.
    """
    from briefs import batches

    batch = (batches.wait_for_batch(client, entry["batch_id"], entry["label"]) if wait
             else batches.the_batch(client, entry["batch_id"]))
    if batch.processing_status == batches.A_BATCH_HAS_ENDED:
        return batch
    print(f"[{entry['label']}] {batch.processing_status} -- skipped; collect again, or --wait.")
    return None


def collect(run_dir: Path, wait: bool) -> None:
    """Check every reply and store the briefs that pass in the briefs file of their own.

    Args:
        run_dir: The run directory `submit` wrote.
        wait: Poll until the batches finish rather than skipping the ones still running.
    """
    # Imported here rather than at the top so `build` and `apply` run with no key and no SDK.
    from briefs import batches

    state = read(run_dir / "batch_state.json")
    owed = read(run_dir / AS_THE_OWED_QUOTES_ARE_KEPT)
    client = batches.connect()
    segments = the_segments_read()
    accepted: Dict[str, Dict[str, str]] = {cohort: {} for cohort in COHORT_FILES}
    rejected: List[Tuple[str, str]] = []
    warned: Dict[str, List[str]] = {}
    for entry in state["batches"]:
        batch = an_ended_batch(client, entry, wait)
        if batch is None:
            continue
        for result in batches.every_result(client, entry["batch_id"]):
            details_id, brief, problems = what_a_reply_is_rejected_for(result, segments, owed)
            if brief is None:
                rejected.append((result.custom_id, "; ".join(problems)))
                continue
            accepted[parse_custom_id(result.custom_id)[0]][details_id] = brief
            if brief_warnings(brief):
                warned[details_id] = brief_warnings(brief)
        print(f"[{entry['label']}] ended: {batch.request_counts.succeeded} succeeded")
    (run_dir / "warnings.json").write_text(json.dumps(warned, indent=1), encoding="utf-8")
    print(f"{len(warned)} stored brief(s) missed a word range -- see {run_dir / 'warnings.json'}")
    _store(accepted, rejected, run_dir)


def _store(accepted: Dict[str, Dict[str, str]], rejected: List[Tuple[str, str]],
           run_dir: Path) -> None:
    """Add the accepted briefs to each cohort's briefs file, and report the rest."""
    for cohort, briefs in accepted.items():
        path = DATA_DIR / COHORT_FILES[cohort][1]
        held = read(path) if path.exists() else {}
        held.update(briefs)
        write(path, held)
        print(f"{AS_THE_STAGE_NAMES_A_COHORT[cohort]:5}: stored {len(briefs)}, "
              f"{len(held)} brief(s) in {path.name}")
    (run_dir / "rejected.json").write_text(json.dumps(rejected, indent=1), encoding="utf-8")
    print(f"{len(rejected)} reply/replies rejected -- see {run_dir / 'rejected.json'}")
    for custom_id, why in rejected[:ERRORS_TO_PRINT]:
        print(f"   {custom_id}: {why}")


def apply_briefs() -> None:
    """Join the stored briefs into the conversations, re-attaching each segment's addenda.

    The addenda are re-attached here rather than stored with the brief, because a segment's photo
    addendum is written from its current `available_media` and must never describe a withdrawn one.
    """
    for cohort, (seeds_file, briefs_file) in COHORT_FILES.items():
        path = DATA_DIR / briefs_file
        if not path.exists():
            print(f"{AS_THE_STAGE_NAMES_A_COHORT[cohort]:5}: no briefs stored yet, nothing to join")
            continue
        briefs = read(path)
        seeds = _read(seeds_file)
        held = the_segments_by_address(seeds)
        unknown = sorted(set(briefs) - set(held))
        if unknown:
            msg = f"{len(unknown)} stored brief(s) name no segment, starting {unknown[:3]}"
            raise ValueError(msg)
        for details_id, brief in briefs.items():
            segment = held[details_id]
            segment["details"] = details_with_addenda(brief, segment.get("details", ""), segment)
            segment["details_source"] = GENERATED_DETAILS
        write(DATA_DIR / seeds_file, seeds)
        print(f"{AS_THE_STAGE_NAMES_A_COHORT[cohort]:5}: joined {len(briefs)} brief(s) "
              f"into {seeds_file}")


def _as_the_commands_are_given() -> argparse.ArgumentParser:
    """The four commands and what each one takes."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "submit"):
        command = commands.add_parser(name)
        command.add_argument("--limit", type=int, help="only the first N requests (smoke test)")
        chosen = command.add_mutually_exclusive_group()
        chosen.add_argument("--pilot", action="store_true",
                            help="only a pilot: one segment of each kind a full run will meet")
        chosen.add_argument("--only", nargs="+", metavar="CUSTOM_ID",
                            help="only these, as segmentdetails::train::PT000001::S-001::SEG-01")
    collecting = commands.add_parser("collect")
    collecting.add_argument("run_dir", type=Path)
    collecting.add_argument("--wait", action="store_true", help="poll until the batches finish")
    commands.add_parser("apply")
    commands.add_parser("spend").add_argument("run_dir", type=Path)
    return parser


def _the_ids_asked_for(arguments: argparse.Namespace) -> Optional[Collection[str]]:
    """The custom ids `build` or `submit` was narrowed to, or `None` for every segment."""
    return pilot_ids() if arguments.pilot else arguments.only


def main() -> None:
    """Rewrite every chat segment's brief on the Message Batches API."""
    arguments = _as_the_commands_are_given().parse_args()
    if arguments.command == "build":
        build(arguments.limit, _the_ids_asked_for(arguments))
    elif arguments.command == "submit":
        submit(arguments.limit, _the_ids_asked_for(arguments))
    elif arguments.command == "collect":
        collect(arguments.run_dir, arguments.wait)
    elif arguments.command == "spend":
        report_spend(arguments.run_dir)
    else:
        apply_briefs()


if __name__ == "__main__":
    main()
