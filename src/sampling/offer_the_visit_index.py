"""
Puts the visit index in front of the whole record, wherever a segment already knows which visit.

Five thousand two hundred segments require the assistant to read the record, and 5,197 of them name
the visit they are about -- 5,008 name exactly one. Sending a whole longitudinal record to answer a
question about one visit is what the index exists to avoid: list the visits, read the line that
matches, fetch that encounter.

What those segments cannot be completed without is that visit's own record, so that is what they
ask for. Not the whole chart, and not the route: requiring the index as well would grade the
assistant on following a sequence rather than on reaching the encounter the segment turns on.

The offered namespace is where the route lives. A session that could reach for the record can reach
for the index, for one visit, and for what was recorded alongside that visit, so all of them are
offered wherever the record was, and choosing the cheap path is the behaviour worth measuring.

Usage:
    python src/sampling/offer_the_visit_index.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

WHOLE_RECORD = "fetch_patient_emr"
THE_VISIT_INDEX = "list_patient_visits"
ONE_VISIT = "fetch_emr_visit"
ITS_RECORDS = "fetch_encounter_records"
# The route a session may take instead of pulling the chart: find the visit, read it, and read what
# was recorded alongside it where the note alone does not settle the question.
THE_ROUTE = (THE_VISIT_INDEX, ONE_VISIT, ITS_RECORDS)


def asking_for_the_visit(tools: List[str]) -> List[str]:
    """What a segment about one visit cannot be completed without.

    That visit's own record, and nothing about the route to it. The index is the fast way to find
    which visit it is and is offered beside this, but requiring it would grade the assistant on
    following a sequence rather than on reaching the encounter the segment turns on.

    Args:
        tools: The list as it stands.

    Returns:
        A new list, in the order the caller had, with nothing listed twice.
    """
    settled: List[str] = []
    for tool in tools:
        wanted = ONE_VISIT if tool in (WHOLE_RECORD, THE_VISIT_INDEX) else tool
        if wanted not in settled:
            settled.append(wanted)
    return settled


def offering_the_index(tools: List[str]) -> List[str]:
    """What a session may reach for: the index, one visit and its records, beside the whole record.

    Args:
        tools: The namespace as it stands.

    Returns:
        A new list, in the order the caller had, with nothing listed twice.
    """
    settled: List[str] = []
    for tool in tools:
        if tool == WHOLE_RECORD:
            settled.extend(name for name in THE_ROUTE if name not in settled)
        if tool not in settled:
            settled.append(tool)
    return settled


def segments_that_know_their_visit(session: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """The segments of one session that must read the record and already name the visit."""
    for segment in session.get("segments") or []:
        required = segment.get("mandatory_tools") or []
        if not segment.get("linked_emr_event_indices"):
            continue
        if WHOLE_RECORD in required or THE_VISIT_INDEX in required:
            yield segment


def offered_the_index(session: Dict[str, Any]) -> int:
    """Put the pair in front of the whole record through one session.

    Args:
        session: The session, rewritten in place.

    Returns:
        How many tool lists changed.
    """
    changed = 0
    for segment in segments_that_know_their_visit(session):
        segment["mandatory_tools"] = asking_for_the_visit(segment["mandatory_tools"])
        changed += 1
    offered = session.get("tool_list") or []
    if WHOLE_RECORD in offered:
        session["tool_list"] = offering_the_index(offered)
        changed += 1
    return changed


def _cohort(path: Path, dry_run: bool) -> Tuple[int, int]:
    """Walk one cohort, returning (segments changed, sessions whose namespace changed)."""
    seeds = json.loads(path.read_text(encoding="utf-8"))
    segments = sessions = 0
    for entry in seeds.values():
        for session in entry.get("sessions") or []:
            named = len(list(segments_that_know_their_visit(session)))
            changed = offered_the_index(session)
            segments += named
            sessions += changed - named
    if not dry_run:
        write(path, seeds)
    return segments, sessions


def main() -> None:
    """Offer the index wherever the whole record was being fetched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for cohort, filename in COHORT_FILES.items():
        segments, sessions = _cohort(DATA_DIR / filename, arguments.dry_run)
        report[cohort] = {"segments now asking for the visit": segments,
                          "sessions now offered the index": sessions}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
