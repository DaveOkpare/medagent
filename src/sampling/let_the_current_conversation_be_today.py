"""
Dates every patient's live conversation today, where the record had it months in the past.

A session marked `is_current` is the conversation the model is being asked to hold. Four hundred
and ninety-five of the training cohort's patients had theirs dated today, as the design intends.
Two hundred and forty had theirs dated weeks, months or in fourteen cases nearly two years ago --
a conversation that is both happening now and happened last August.

In two hundred and thirty-nine of the two hundred and forty, the flag is on the right session: it
is the patient's most recent, and only its date is wrong. In one it is not, and the flag moves.
So this pass settles one invariant for every patient -- their most recent session is the current
one, and the current one is dated today -- and leaves the rest of the history exactly where it was.

What this does not touch, having looked. The calendar inside a conversation is not wrong and is
not fixable here. `src/data/calendar_snapshot.py` freezes a single year so a conversation can name
a weekday without naming a year, and places each session on it by taking its age modulo the
three-hundred-and-four-day window that year leaves. That is why a session at seventeen months and
one at seven land on the same date -- five years of history does not fit in three hundred and four
days, and the module's own docstring says so. The contract is that offsets carry age and the
calendar carries weekdays; a reviewer reading the dates as a chronology is reading them for
something they were never built to say. Segment times inside a session, which is the one place the
calendar does claim to run forward, are in order in every session in both cohorts.

A session moved from months ago to today can be left citing a three-year-old visit where a
four-month-old one records the same problem. Five conversations here are, and they are named below
and repointed by hand.

They are named rather than found by a rule, twice over. Repointing every citation in a re-dated
session to the most recent visit recording its condition was tried and measured: it fixed one
finding and created three the first time and fixed two and created nineteen the second, because a
citation is also what a segment's own severity and novelty are read against, and a look-back that
cites an older visit may be citing it on purpose. There is no rule here that is better than reading
the five cases.

Run this after any pass that builds new patients, since a patient built today
inherits whichever session the mover handed them, and `apply_segment_clock.py` after this, so the moved sessions are stamped with the day they now
fall on.

Usage:
    python src/sampling/let_the_current_conversation_be_today.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}
# The five conversations whose citation a re-dating left behind. Each is held today and each cites
# the first visit on its record where a much later one records the same problem: a back pain of
# eight years against one of thirty-two months, an antiretroviral visit of eight years against one
# of sixty-six months, a prostate of seventy-five months against one of nine, a back pain of four
# years against thirteen months, and an epilepsy of four years against two. Three of the five are
# displaced patients this corpus built, who arrived with one conversation each.
A_CITATION_READ_BY_HAND = {("EV000379", "S-001", "SEG-01"): 3,
                           ("EV000384", "S-001", "SEG-01"): 3,
                           ("PT000721", "S-001", "SEG-01"): 5,
                           ("PT000732", "S-001", "SEG-01"): 3,
                           ("PT000735", "S-001", "SEG-01"): 3}

# How the corpus writes "now", in the words four hundred and ninety-five patients already use.
TODAY = "-0 days"
# How old a conversation may be and still be the one happening now.
A_CURRENT_CONVERSATION_IS_WITHIN_DAYS = 1.0


def how_long_ago(session: Dict[str, Any]) -> Optional[float]:
    """How many days ago one session happened, as a positive number of days.

    Args:
        session: The session.

    Returns:
        The age in days, or `None` where the session carries no readable offset.
    """
    days = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
    return None if days is None else abs(float(days))


def the_most_recent_of(sessions: Any) -> Optional[Dict[str, Any]]:
    """The session that happened last, or `None` where none of them is dated.

    Sessions are held in chronological order and several may carry the same offset, so the last
    of a tie is the most recent one. Taking the first instead and then dating it today would put
    it ahead of a session stored after it, which is how the list stops being ordered.

    Args:
        sessions: One patient's sessions.

    Returns:
        The most recent session.
    """
    dated = [(how_long_ago(session), -position, session)
             for position, session in enumerate(sessions or [])
             if how_long_ago(session) is not None]
    return min(dated, key=lambda item: (item[0], item[1]))[2] if dated else None


def the_citations_brought_forward(mrn: str, session: Dict[str, Any]) -> int:
    """Points the two named conversations at the visit they should have cited.

    Args:
        mrn: The patient's record number.
        session: The session, changed in place.

    Returns:
        How many citations moved.
    """
    moved = 0
    for segment in session.get("segments") or []:
        wanted = A_CITATION_READ_BY_HAND.get(
            (mrn, str(session.get("session_id") or ""), str(segment.get("segment_id") or "")))
        if wanted and segment.get("linked_emr_event_indices") != [wanted]:
            segment["linked_emr_event_indices"] = [wanted]
            moved += 1
    return moved


def the_live_conversation_of(mrn: str, sessions: Any) -> Counter:
    """Makes one patient's most recent session the current one, and dates it today.

    Args:
        mrn: The patient's record number.
        sessions: One patient's sessions, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    latest = the_most_recent_of(sessions)
    if latest is None:
        return changed
    for session in sessions:
        if session.get("is_current") and session is not latest:
            session["is_current"] = False
            changed["a flag taken off a conversation that was not the last one"] += 1
    if not latest.get("is_current"):
        latest["is_current"] = True
        changed["the last conversation marked as the current one"] += 1
    if (how_long_ago(latest) or 0.0) > A_CURRENT_CONVERSATION_IS_WITHIN_DAYS:
        latest["date_offset"] = TODAY
        changed["a conversation happening now, dated now"] += 1
    brought = the_citations_brought_forward(mrn, latest)
    if brought:
        changed["a citation read by hand and pointed at the visit it is about"] += brought
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Dates one cohort's live conversations today.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = json.loads(path.read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for mrn, record in seeds.items():
        changed.update(the_live_conversation_of(mrn, record.get("sessions") or []))
    if changed and not dry_run:
        write(path, seeds)
    return dict(changed)


def main() -> None:
    """Let every patient's current conversation be the one happening today."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
