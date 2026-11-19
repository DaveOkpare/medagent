"""
Puts the visit index in front of the whole record, wherever a segment already knows which visit.

Five thousand two hundred segments require the assistant to read the record, and 5,197 of them name
the visit they are about -- 5,008 name exactly one. Sending a whole longitudinal record to answer a
question about one visit is what the index exists to avoid: list the visits, read the line that
matches, fetch that encounter.

What those segments cannot be completed without is that visit's own record, so that is what they
ask for. Not the whole chart, and not the route: requiring the index as well would grade the
assistant on following a sequence rather than on reaching the encounter the segment turns on.

The route is offered, not required, and the place a tool is offered is `supplementary_tools`. A session's
`tool_list` is derived: what its segments must call, in the order they first need it, plus recall of past
conversations, and a rebuild reproduces it for every session. An earlier version of this pass widened
`tool_list` itself, which the three sessions it reached still carried and which no rebuild would write.
So the index, one visit and its records are offered beside the whole record in `supplementary_tools`,
wherever the whole record is on offer or required, in the registry's own order (the registry says they
belong wherever the patient has clinical notes, and the stored lists were drawn before the pair existed),
and never in a session that must already call them: a tool belongs to what a session must call or to what
it may reach for, not both.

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

from data.corpus_files import read, write
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.supplementary_tools import OFFERED_IN_ORDER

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


def segments_that_know_their_visit(session: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """The segments of one session that must read the record and already name the visit."""
    for segment in session.get("segments") or []:
        required = segment.get("mandatory_tools") or []
        if not segment.get("linked_emr_event_indices"):
            continue
        if WHOLE_RECORD in required or THE_VISIT_INDEX in required:
            yield segment


def offered_the_index(session: Dict[str, Any]) -> int:
    """Require the visit rather than the whole record where a segment names its visit.

    Args:
        session: The session, its segments' `mandatory_tools` rewritten in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for segment in segments_that_know_their_visit(session):
        segment["mandatory_tools"] = asking_for_the_visit(segment["mandatory_tools"])
        changed += 1
    return changed


def the_tool_list_settled(session: Dict[str, Any], is_first_session: bool) -> int:
    """Rebuild a session's `tool_list` from what its segments now require.

    A segment that stops requiring the whole record leaves it in a list that was drawn when it did, and
    a route tool that no segment requires has no place in that list: it is offered, not required.

    Args:
        session: The session, its `tool_list` rewritten in place.
        is_first_session: Whether it is the patient's earliest, which has nothing to recall.

    Returns:
        How many tools were added or taken out.
    """
    offered = session.get("tool_list") or []
    rebuilt = rebuild_session_tool_list(session, is_first_session)
    session["tool_list"] = rebuilt
    return len(set(offered) ^ set(rebuilt))


def offered_beside_the_record(session: Dict[str, Any]) -> int:
    """Offer the route wherever the whole record is on offer or required, without listing a tool twice.

    Args:
        session: The session, its `supplementary_tools` rewritten in place.

    Returns:
        How many tools were added.
    """
    if WHOLE_RECORD not in (session.get("supplementary_tools") or []) \
            and WHOLE_RECORD not in (session.get("tool_list") or []):
        return 0
    maybe = session.setdefault("supplementary_tools", [])
    added = 0
    for tool in THE_ROUTE:
        if tool in maybe or tool in (session.get("tool_list") or []):
            continue
        maybe.insert(_where_it_stands(maybe, tool), tool)
        added += 1
    return added


def _where_it_stands(offered: List[str], tool: str) -> int:
    """The place the registry gives a tool among the tools already offered."""
    rank = OFFERED_IN_ORDER.index(tool)
    for position, other in enumerate(offered):
        if other in OFFERED_IN_ORDER and OFFERED_IN_ORDER.index(other) > rank:
            return position
    return len(offered)


def _cohort(path: Path, dry_run: bool) -> Tuple[int, int]:
    """Walk one cohort, returning (segments changed, sessions whose namespace changed)."""
    seeds = read(path)
    segments = sessions = 0
    for entry in seeds.values():
        for position, session in enumerate(entry.get("sessions") or []):
            segments += offered_the_index(session)
            moved = the_tool_list_settled(session, is_first_session=position == 0)
            sessions += (offered_beside_the_record(session) + moved) > 0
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
