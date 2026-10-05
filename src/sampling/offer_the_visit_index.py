"""
Puts the visit index in front of the whole record, wherever a segment already knows which visit.

Five thousand two hundred segments require the assistant to fetch the record, and 5,197 of them
name the visit they are about -- 5,008 name exactly one. Sending a whole longitudinal record to
answer a question about one visit is what the index exists to avoid: list the visits, read the line
that matches, fetch that encounter. So those segments ask for the pair instead, and the three that
name no visit keep the fetch they have.

The offered namespace follows the same rule, but more gently: a session that could reach for the
record can reach for the index too, so both are offered wherever the record was.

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
THE_PAIR = (THE_VISIT_INDEX, ONE_VISIT)


def _with_the_pair(tools: List[str], instead_of_the_record: bool) -> List[str]:
    """One tool list with the index pair put where the whole-record fetch stood.

    Args:
        tools: The list as it stands.
        instead_of_the_record: Whether the whole-record fetch should give way to the pair, rather
            than simply be joined by it.

    Returns:
        A new list, in the order the caller had, with nothing listed twice.
    """
    settled: List[str] = []
    for tool in tools:
        if tool != WHOLE_RECORD:
            if tool not in settled:
                settled.append(tool)
            continue
        settled.extend(name for name in THE_PAIR if name not in settled)
        if not instead_of_the_record and tool not in settled:
            settled.append(tool)
    return settled


def segments_that_know_their_visit(session: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """The segments of one session that must fetch the record and already name the visit."""
    for segment in session.get("segments") or []:
        if WHOLE_RECORD in (segment.get("mandatory_tools") or []) and segment.get("linked_emr_event_indices"):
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
        segment["mandatory_tools"] = _with_the_pair(segment["mandatory_tools"], instead_of_the_record=True)
        changed += 1
    offered = session.get("tool_list") or []
    if WHOLE_RECORD in offered:
        session["tool_list"] = _with_the_pair(offered, instead_of_the_record=False)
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
