"""Let a retrieval tool be required only where the visit a segment cites holds something to retrieve.

`conversation.derive_mandatory_tools` gives a clinical-detail retrieval both `retrieve_lab_result` and
`retrieve_medication`, whatever the visit it is about, and a keyword in the condition name ("lab result",
"refill", "adherence") adds either to any segment. The visit may hold neither: a segment about an ADHD review
requires a lab result and a prescription from a visit that ordered no test and wrote no order (PT000001 S-003),
and a vision screening requires both (PT000009 S-005). There is nothing for the assistant to retrieve and
nothing a correct answer could turn on.

Counting the segments that cite at least one visit and whose every cited visit lacks what the tool retrieves
(an empty `lab_results`, an empty `medications`): `retrieve_lab_result` 144 train and 20 eval,
`retrieve_medication` 113 and 13. A segment that cites no visit asks the assistant to look across the whole
chart, which may hold what it needs, so those 42 and 24 (train) are left.

The pass takes the tool off the segment's mandatory tools and rebuilds the session's tool list, which keeps
the tool offered where `supplementary_tools` already offers it (it does, in 6,700 sessions). The brief's tools
clause follows from `let_the_brief_say_what_the_segment_holds`, and the held-out cohort's difficulty from
`let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_retrieval_tool_need_something_to_retrieve.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

from data.corpus_files import read, write
from sampling.let_a_segment_describe_a_conversation_the_record_allows import the_tool_list_rebuilt
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "emr.json"), "eval": ("session_seeds_eval.json", "emr_eval.json")}
# What a visit has to hold for each tool to have something to retrieve.
WHAT_EACH_TOOL_RETRIEVES: Mapping[str, str] = {AbstractTask.RETRIEVE_LAB_RESULT.value: "lab_results",
                                               AbstractTask.RETRIEVE_MEDICATION.value: "medications"}


def visits_by_index(visits: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """A patient's visits by their own event index, which is not their position in the list.

    Args:
        visits: The patient's visits.

    Returns:
        The visits keyed by `metadata.event_index`.
    """
    return {int((visit.get("metadata") or {}).get("event_index")): visit for visit in visits
            if (visit.get("metadata") or {}).get("event_index") is not None}


def holds_nothing_to_retrieve(segment: Dict[str, Any], tool: str, held: Dict[int, Dict[str, Any]]) -> bool:
    """Whether every visit a segment cites lacks what a retrieval tool would fetch.

    Args:
        segment: The segment.
        tool: A key of `WHAT_EACH_TOOL_RETRIEVES`.
        held: The patient's visits by event index.

    Returns:
        `True` where the segment cites at least one visit that exists and none holds a lab result (or an
        order); a segment citing no visit is not decided by a visit.
    """
    cited = [held[index] for index in segment.get("linked_emr_event_indices") or [] if index in held]
    return bool(cited) and not any(visit.get(WHAT_EACH_TOOL_RETRIEVES[tool]) for visit in cited)


def record_settled(record: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Take the retrieval tools nothing cited holds off one patient's segments, in place.

    Args:
        record: The patient's conversations, corrected in place.
        visits: The patient's visits.

    Returns:
        The count of tools removed, by tool, and of session tool lists rebuilt.
    """
    held = visits_by_index(visits)
    done: Dict[str, int] = {}
    for sitting in record.get("sessions") or []:
        touched = False
        for segment in sitting.get("segments") or []:
            for tool in WHAT_EACH_TOOL_RETRIEVES:
                if tool in segment["mandatory_tools"] and holds_nothing_to_retrieve(segment, tool, held):
                    segment["mandatory_tools"] = [one for one in segment["mandatory_tools"] if one != tool]
                    done[tool] = done.get(tool, 0) + 1
                    touched = True
        if touched and the_tool_list_rebuilt(record, sitting):
            done["session tool lists rebuilt"] = done.get("session tool lists rebuilt", 0) + 1
    return done


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle the retrieval tools of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What changed, empty where nothing did.
    """
    seeds_file, charts_file = COHORT_FILES[cohort]
    seeds, charts = read(DATA_DIR / seeds_file), read(DATA_DIR / charts_file)
    totals: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for name, count in record_settled(record, charts.get(mrn) or []).items():
            totals[name] = totals.get(name, 0) + count
    if totals and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Let every retrieval tool a segment requires have something to retrieve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
