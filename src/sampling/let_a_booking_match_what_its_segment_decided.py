"""Let the booking tools a segment must call match the booking the segment decided on.

A referral segment carries `booking_confirmed`: `True` when the patient takes a slot and the booking
is made, `False` when the referral lands and the patient commits to nothing -- hesitation, a call
back, a cost or a journey that cannot be settled today. The tools did not follow it. All 3,300 or so
`False` segments of the train cohort and the held-out cohort's 500 still required
`schedule_appointment`, so the brief said "leave the booking open-ended" and "the tools that must
fire" said book it; a faithful assistant lost a mandatory tool for honouring the patient, and one
that booked anyway was rewarded for acting against what the patient said.

Two things are settled, by the rule `conversation.tools_in_booking_order` now owns:

    a segment whose patient commits to nothing      keeps the availability check, drops the booking
    a segment that must book                        checks availability first, immediately before it

The second reaches the 774 care-plan and administrative segments that required the booking with no
check, which the sandbox cannot serve: the clinic books only a slot its own check offered. A dropped
booking stays reachable -- it is offered to the session as a supplementary tool, because the patient
may yet say yes -- but no segment is graded on calling it.

Everything that followed from the tool list is derived again: the session's tool list and its
supplementary tools, the brief's tool and destination clauses (by
`let_the_brief_say_what_the_segment_holds`), and the held-out cohort's difficulty scores (by
`let_every_graded_session_be_scored_on_todays_corpus`), which the tools feed. Run those two after this.

Usage:
    python src/sampling/let_a_booking_match_what_its_segment_decided.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.conversation import tools_in_booking_order
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.tools import AbstractTask

DATA_DIR = ROOT / "data"
SEED_FILES = ("session_seeds.json", "session_seeds_eval.json")
BOOKING = AbstractTask.SCHEDULE_APPOINTMENT.value


def settle_segment(segment: Dict[str, Any]) -> bool:
    """Put one segment's booking tools in the order and number its booking flag asks for.

    Args:
        segment: The segment, rewritten in place.

    Returns:
        Whether its mandatory tools changed.
    """
    before = segment["mandatory_tools"]
    after = [task.value for task in
             tools_in_booking_order([AbstractTask(name) for name in before], segment)]
    segment["mandatory_tools"] = after
    return after != before


def settle_session(session: Dict[str, Any], is_first: bool, dropped_booking: bool) -> None:
    """Derive a session's tool lists again after one of its segments changed its tools.

    Args:
        session: The session, rewritten in place.
        is_first: Whether it is the patient's earliest session.
        dropped_booking: Whether a segment of it stopped requiring the booking.
    """
    session["tool_list"] = rebuild_session_tool_list(session, is_first)
    supplementary: List[str] = [tool for tool in session.get("supplementary_tools") or []
                                if tool not in session["tool_list"]]
    if dropped_booking and BOOKING not in session["tool_list"] and BOOKING not in supplementary:
        supplementary.append(BOOKING)
    session["supplementary_tools"] = supplementary


def settle_cohort(seeds: Dict[str, Any]) -> Counter:
    """Settle every segment's booking tools in one cohort.

    Args:
        seeds: The cohort's session seeds, rewritten in place.

    Returns:
        How many segments moved, by what happened to them.
    """
    moved: Counter = Counter()
    for record in seeds.values():
        for position, session in enumerate(record["sessions"]):
            changed, dropped = False, False
            for segment in session["segments"]:
                had_booking = BOOKING in segment["mandatory_tools"]
                if not settle_segment(segment):
                    continue
                gave_up_booking = had_booking and BOOKING not in segment["mandatory_tools"]
                changed, dropped = True, dropped or gave_up_booking
                moved["booking no longer required" if gave_up_booking else "check placed before the booking"] += 1
            if changed:
                settle_session(session, position == 0, dropped)
    return moved


def main() -> None:
    """Settle the booking tools of both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report: Dict[str, Any] = {}
    for name in SEED_FILES:
        seeds = read(DATA_DIR / name)
        moved = settle_cohort(seeds)
        report[name] = dict(moved)
        if moved and not arguments.dry_run:
            write(DATA_DIR / name, seeds)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
