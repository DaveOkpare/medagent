"""
Moves a conversation that looks back at a visit which had not happened yet.

Six chats recap a visit in their own words -- "presenting again with something that echoes a past
visit. Back then: ..." -- and the visit they describe is dated the day after the chat. Faith's chat
about her peptic ulcer quotes the melaena found at an emergency visit that happens tomorrow.

The structural check never saw these because it reads the links, and these segments link to nothing;
the recap is prose. It is the same fault all the same, and it is always a day: the conversation was
written against a visit the generator had already placed and then dated a day early.

So the conversation moves to the day after the visit it recaps, which is where a conversation about
a visit belongs, and it cites that visit, because a chat that quotes a visit's findings is grounded
in it whether or not anybody wrote the link down. Moving the visit instead would mean moving its
results with it, and the results are what the recap quotes.

Usage:
    python src/sampling/let_the_chat_follow_the_visit.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORTS = (("session_seeds.json", "emr.json"), ("session_seeds_eval.json", "emr_eval.json"))

# How a brief recaps a visit rather than citing one.
RECAPS_A_VISIT = re.compile(r"presenting again|presents again|echoes a past visit|back then:", re.I)
# Words too common in a diagnosis to tell one illness from another.
TOO_COMMON = frozenset({"with", "and", "the", "of", "for", "acute", "chronic", "disease", "syndrome",
                        "unspecified", "other", "severe", "mild", "moderate", "without", "under",
                        "evaluation", "infection", "non", "due"})
A_WORD = re.compile(r"[a-z]{4,}")
# How many words an illness and a diagnosis must share to be the same illness.
THE_SAME_ILLNESS_SHARES = 2
# A conversation about a visit happens after it, by at least this much.
A_DAY = 1.0


def _illness(text: str) -> Set[str]:
    """The words that say which illness this is."""
    return {word for word in A_WORD.findall(text.lower()) if word not in TOO_COMMON}


def _visits_of(encounters: List[Dict[str, Any]]) -> List[Tuple[float, Set[str], int]]:
    """Each visit as (days ago, the illness it records, its index)."""
    found = []
    for encounter in encounters:
        days = parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))
        if days is None:
            continue
        named = " ".join(item.get("name") or ""
                         for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
        found.append((days, _illness(named), (encounter.get("metadata") or {})["event_index"]))
    return found


def the_visit_recapped(segment: Dict[str, Any], when: float,
                       visits: List[Tuple[float, Set[str], int]]) -> Optional[Tuple[float, int]]:
    """The visit a segment recaps, where every visit of that illness happens after the chat.

    Args:
        segment: The segment, read for its recap and the illness it is about.
        when: How many days ago the conversation happened.
        visits: The patient's visits.

    Returns:
        (the visit's day, its index), or `None` where nothing is wrong.
    """
    if not RECAPS_A_VISIT.search(str(segment.get("details") or "")):
        return None
    if segment.get("linked_emr_event_indices"):
        return None
    asked = _illness(str(segment.get("specific_condition_name") or ""))
    if not asked:
        return None
    matching = [(days, index) for days, named, index in visits
                if len(asked & named) >= min(THE_SAME_ILLNESS_SHARES, len(asked))]
    if not matching or any(days > when for days, _ in matching):
        return None
    return max(matching)


def settled(record: Dict[str, Any], encounters: List[Dict[str, Any]]) -> List[Tuple[str, float, float]]:
    """Move every conversation that recaps a visit it precedes, in place.

    Args:
        record: The patient's session seeds.
        encounters: The patient's visits.

    Returns:
        One (session, was, now) for each conversation moved.
    """
    visits = _visits_of(encounters)
    moved = []
    for session in record.get("sessions") or []:
        when = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        if when is None:
            continue
        recapped = [(segment, the_visit_recapped(segment, when, visits))
                    for segment in session.get("segments") or []]
        found = [(segment, where) for segment, where in recapped if where]
        if not found:
            continue
        wanted = max(0.0, min(where[0] for _, where in found) - A_DAY)
        session["date_offset"] = f"-{wanted:g} days"
        # A conversation that recaps a visit is about that visit. Having moved it to where it can
        # see the visit, say so: a recap citing nothing is the same silence read a different way.
        for segment, where in found:
            segment["linked_emr_event_indices"] = sorted(
                set(segment.get("linked_emr_event_indices") or []) | {where[1]})
        moved.append((session["session_id"], when, wanted))
    return moved


def _cohort(seeds_file: str, emr_file: str, dry_run: bool) -> List[str]:
    """Settle one cohort, returning what moved."""
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    moved = []
    for mrn, record in seeds.items():
        for session_id, was, now in settled(record, emr.get(mrn) or []):
            moved.append(f"{mrn} {session_id}: -{was:g} days -> -{now:g} days")
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return moved


def main() -> None:
    """Let every conversation follow the visit it looks back at."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({seeds: _cohort(seeds, emr, arguments.dry_run) for seeds, emr in COHORTS}, indent=1))


if __name__ == "__main__":
    main()
