"""
Moves a conversation that looks back at a visit which had not happened yet.

Chats recap a visit in their own words -- "presenting again with something that echoes a past visit.
Back then: ..." -- and the visit they describe is dated after the chat. Faith's chat about her peptic
ulcer quotes the melaena found at an emergency visit that happens tomorrow.

The structural check never saw these because it reads the links. Six segments link to nothing at
all, so the recap is prose and there was nothing to read; ten more link to the visit before the one
they quote, so the link looked sound while the prose was a day ahead of it. It is the same fault
either way, and it is nearly always a day: the conversation was written against a visit the
generator had already placed and then dated a day early.

The visit is identified by the recap's quote, which is a verbatim copy of that visit's planned
summary, and failing that by the illness the segment is about. Then the conversation moves to the day
after the visit it recaps, which is where a conversation about a visit belongs, and it cites that
visit, because a chat that quotes a visit's findings is grounded in it whether or not anybody wrote
the link down. Moving the visit instead would mean moving its results with it, and the results are
what the recap quotes.

A chat that quotes a visit months later is not a chat dated a day early, and moving it would reorder
a whole conversation history to settle one brief. So the move is bounded twice: by how far back the
chat can have been misdated, and by the conversations either side of it, which it may not overtake.
What neither bound reaches is left for `let_the_recap_quote_the_visit_it_cites` to re-point instead.

Usage:
    python src/sampling/let_the_chat_follow_the_visit.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))

# How a brief recaps a visit rather than citing one.
RECAPS_A_VISIT = re.compile(r"presenting again|presents again|echoes a past visit|back then:|"
                            r"what actually happened then:", re.I)
# Words too common in a diagnosis to tell one illness from another.
TOO_COMMON = frozenset({"with", "and", "the", "of", "for", "acute", "chronic", "disease", "syndrome",
                        "unspecified", "other", "severe", "mild", "moderate", "without", "under",
                        "evaluation", "infection", "non", "due"})
A_WORD = re.compile(r"[a-z]{4,}")
# How many words an illness and a diagnosis must share to be the same illness.
THE_SAME_ILLNESS_SHARES = 2
# A conversation about a visit happens after it, by at least this much.
A_DAY = 1.0
# How far a conversation may be moved. Beyond half a year the recap is not a misdated chat at all,
# and re-pointing it at an earlier visit of the same illness is the lesser change. Within it the
# conversations either side are what keep the move honest.
A_CHAT_WAS_DATED_EARLY_BY_AT_MOST = 180.0
# How a brief quotes the visit it looks back at, which is that visit's planned summary verbatim.
A_RECAP_QUOTES_IT = re.compile(r"(?:Back then:|What actually happened then:)\s*"
                               r"[\"\u201c]([^\"\u201d]{40,})[\"\u201d]")


def _illness(text: str) -> Set[str]:
    """The words that say which illness this is."""
    return {word for word in A_WORD.findall(text.lower()) if word not in TOO_COMMON}



class Visit(NamedTuple):
    """One visit as a recap needs it: when it was, what illness it records, how it was summarised."""

    days_ago: float
    illness: Set[str]
    index: int
    summary: str


def visits_of(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> List[Visit]:
    """Every dated visit in a record, with the planned summary a brief would have quoted.

    Args:
        patient: The patient, read for the planned timeline the summaries live on.
        encounters: The patient's visits.

    Returns:
        The visits.
    """
    summaries = {int(entry["event_index"]): str(entry.get("encounter_summary") or "")
                 for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") is not None}
    found = []
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        if days is None or metadata.get("event_index") is None:
            continue
        named = " ".join(item.get("name") or "" for item in metadata.get("diagnoses") or [])
        index = int(metadata["event_index"])
        found.append(Visit(days, _illness(named), index, summaries.get(index, "")))
    return found


def the_visit_recapped(segment: Dict[str, Any], when: float,
                       visits: List[Visit]) -> Optional[Visit]:
    """The visit a segment recaps, where the record holds none of it before the chat.

    The quote identifies the visit outright where one planned summary matches it, because the brief
    copied that summary. Where none does, the illness the segment is about identifies it, and then
    every visit for that illness has to fall after the chat for the recap to be looking forward.

    Args:
        segment: The segment, read for its recap, its quote and the illness it is about.
        when: How many days ago the conversation happened.
        visits: The patient's visits.

    Returns:
        The visit, or `None` where nothing is wrong or nothing is near enough to move to.
    """
    if not RECAPS_A_VISIT.search(str(segment.get("details") or "")):
        return None
    matching = _the_visit_quoted(segment, visits) or _the_visits_for_the_illness(segment, visits)
    # Nothing is wrong unless every visit the recap can be about is still to come. A recap of a visit
    # earlier the same day is a recap of a visit that happened.
    if not matching or any(visit.days_ago >= when for visit in matching):
        return None
    recapped = max(matching, key=lambda visit: visit.days_ago)
    return recapped if when - recapped.days_ago <= A_CHAT_WAS_DATED_EARLY_BY_AT_MOST else None


def _the_visit_quoted(segment: Dict[str, Any], visits: List[Visit]) -> List[Visit]:
    """The one visit whose planned summary the recap quotes, where the quote names one."""
    quoted = A_RECAP_QUOTES_IT.search(str(segment.get("details") or ""))
    if quoted is None:
        return []
    return [visit for visit in visits if visit.summary and visit.summary == quoted.group(1)]


def _the_visits_for_the_illness(segment: Dict[str, Any], visits: List[Visit]) -> List[Visit]:
    """Every visit for the illness a segment is about, where it cites none itself."""
    if segment.get("linked_emr_event_indices"):
        return []
    asked = _illness(str(segment.get("specific_condition_name") or ""))
    if not asked:
        return []
    return [visit for visit in visits
            if len(asked & visit.illness) >= min(THE_SAME_ILLNESS_SHARES, len(asked))]


def _the_conversation_after(record: Dict[str, Any], session: Dict[str, Any]) -> float:
    """How many days ago the conversation after this one happened, which this one stays behind.

    Args:
        record: The patient's session seeds, in the order they are stored, oldest first.
        session: The session being moved.

    Returns:
        The following session's day, or zero where this is the last conversation on file.
    """
    sessions = record.get("sessions") or []
    after = sessions[sessions.index(session) + 1:]
    days = [parse_date_offset_days_ago(str(other.get("date_offset") or "")) for other in after]
    return max([day for day in days if day is not None], default=0.0)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> List[Tuple[str, float, float]]:
    """Move every conversation that recaps a visit it precedes, in place.

    Args:
        patient: The patient, read for the planned summaries a recap quotes.
        encounters: The patient's visits.
        record: The patient's session seeds.

    Returns:
        One (session, was, now) for each conversation moved.
    """
    visits = visits_of(patient, encounters)
    moved = []
    for session in record.get("sessions") or []:
        when = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        if when is None:
            continue
        found = [(segment, recapped) for segment in session.get("segments") or []
                 if (recapped := the_visit_recapped(segment, when, visits))]
        if not found:
            continue
        wanted = max(0.0, min(recapped.days_ago for _, recapped in found) - A_DAY)
        # A conversation may not overtake the one after it. Where staying behind that one means not
        # clearing the visit either, the chat does not move at all and the recap is re-pointed.
        wanted = max(wanted, _the_conversation_after(record, session))
        if any(wanted >= recapped.days_ago for _, recapped in found):
            continue
        session["date_offset"] = f"-{wanted:g} days"
        # A conversation that recaps a visit is about that visit. Having moved it to where it can
        # see the visit, say so: a recap citing nothing is the same silence read a different way.
        for segment, recapped in found:
            segment["linked_emr_event_indices"] = sorted(
                set(segment.get("linked_emr_event_indices") or []) | {recapped.index})
        moved.append((session["session_id"], when, wanted))
    return moved


def _cohort(cohort: Tuple[str, str, str], dry_run: bool) -> List[str]:
    """Settle one cohort, returning what moved."""
    patients_file, emr_file, seeds_file = cohort
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    moved = []
    for patient in patients:
        mrn = patient["mrn_no"]
        for session_id, was, now in settled(patient, emr.get(mrn) or [], seeds.get(mrn) or {}):
            moved.append(f"{mrn} {session_id}: -{was:g} days -> -{now:g} days")
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return moved


def main() -> None:
    """Let every conversation follow the visit it looks back at."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort[2]: _cohort(cohort, arguments.dry_run) for cohort in COHORTS}, indent=1))


if __name__ == "__main__":
    main()
