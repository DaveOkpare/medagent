"""
Makes a conversation that recalls a past visit cite one the record actually holds.

Ten conversations open by recalling a visit -- "presenting again with something that echoes a past
visit. Back then: ..." -- in records that hold no such visit. All ten are on patients the
catastrophe dispersal created: a conversation came across with the admission it had dispatched the
patient to, while the visit it recalled stayed behind with the patient it belonged to. The dispersal
matched a dispatching conversation to an admission by date alone, so a chat about a gunshot wound
travelled with somebody else's pneumonia.

Where the record holds a visit for the illness the conversation is about, the conversation cites it.
Where it holds none, the conversation is about a visit this patient never had, and it goes: a recap
of nothing teaches nothing. The session it leaves is renegotiated like any other, and a record left
without a current session is given one.

Usage:
    python src/sampling/settle_the_ungrounded_recaps.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.apply_conversation_length import normalised, raw_multiplier, rescale_session
from sampling.let_the_chat_follow_the_visit import THE_SAME_ILLNESS_SHARES, TOO_COMMON
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORTS = {"train": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# How a conversation opens when it is recalling a visit the record is supposed to hold, and the
# passage it quotes from that visit's note.
RECALLS_A_VISIT = re.compile(r"echoes a past visit|from a past record|presenting again|back then:", re.I)
WHAT_IT_QUOTES = re.compile(r"[\"\u201c]([^\"\u201d]{40,})[\"\u201d]")
A_WORD = re.compile(r"[a-z]{4,}")
A_STEM_IS = 6
# How much of the quoted passage has to appear in a visit's note for that to be the visit quoted.
# The quote is lifted from the note, so a real one matches almost entirely; this allows for the
# words a brief changes around it.
THE_QUOTE_IS_THE_SAME_ABOVE = 0.6


def _illness(text: str) -> Set[str]:
    """The stems of the words that say which illness this is."""
    return {word[:A_STEM_IS] for word in A_WORD.findall(text.lower()) if word not in TOO_COMMON}


def _visits_of(encounters: List[Dict[str, Any]]) -> List[Tuple[int, Set[str], float]]:
    """Each visit's number, the illness it records, and how many days ago it was."""
    found = []
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        named = " ".join(item.get("name") or "" for item in metadata.get("diagnoses") or [])
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        if metadata.get("event_index") is not None and days is not None:
            found.append((int(metadata["event_index"]), _illness(named), days))
    return found


def _would_empty_the_record(record: Dict[str, Any], segment: Dict[str, Any]) -> bool:
    """Whether removing this conversation would leave the patient with none at all."""
    return sum(len(session.get("segments") or []) for session in record.get("sessions") or []) <= 1


def the_visit_it_quotes(segment: Dict[str, Any], encounters: List[Dict[str, Any]],
                        asked_on: Optional[float]) -> Optional[int]:
    """The visit whose note a conversation's recap is quoting.

    The recap is lifted from a note, so the note is what identifies it. Matching the topic against
    the diagnoses instead would fail on every conversation whose subject is not a disease -- a
    polypharmacy review, a headache triage -- and throw away a recap that was perfectly sound.

    Args:
        segment: The conversation, read for the passage it quotes.
        encounters: The record's visits.

    Returns:
        The visit's number, or `None` where no note in the record is being quoted.
    """
    quoted = WHAT_IT_QUOTES.search(str(segment.get("details") or ""))
    if quoted is None:
        return None
    wanted = _words(quoted.group(1))
    if not wanted:
        return None
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        if asked_on is not None and days is not None and days < asked_on:
            continue
        written = _words(" ".join(str(value) for value
                                 in ((encounter.get("note") or {}).get("note") or {}).values()
                                 if isinstance(value, str)))
        if len(wanted & written) / len(wanted) > THE_QUOTE_IS_THE_SAME_ABOVE:
            index = metadata.get("event_index")
            return int(index) if index is not None else None
    return None


def _words(text: str) -> Set[str]:
    """The words of a passage, for asking how much of one passage is in another."""
    return set(A_WORD.findall(text.lower()))


def the_visit_for_the_illness(segment: Dict[str, Any], visits: List[Tuple[int, Set[str], float]],
                              asked_on: Optional[float]) -> Optional[int]:
    """The latest visit before the conversation for the illness it is about.

    Args:
        segment: The conversation, read for the illness it is about.
        visits: The record's visits.
        asked_on: How many days ago the conversation happened.

    Returns:
        The visit's number, or `None` where the record holds no earlier visit for that illness.
    """
    asked = _illness(str(segment.get("specific_condition_name") or ""))
    if not asked:
        return None
    matching = [(days, index) for index, named, days in _before(visits, asked_on)
                if len(asked & named) >= min(THE_SAME_ILLNESS_SHARES, len(asked))]
    return min(matching)[1] if matching else None


def _before(visits: List[Tuple[int, Set[str], float]],
            asked_on: Optional[float]) -> List[Tuple[int, Set[str], float]]:
    """The visits that had already happened when the conversation took place.

    A recap cites something the patient has already been through. Citing the record's most recent
    visit without checking leaves a conversation quoting a visit that happens the day after it.
    """
    if asked_on is None:
        return list(visits)
    return [visit for visit in visits if visit[2] >= asked_on]


def is_ungrounded(segment: Dict[str, Any], held: Set[int]) -> bool:
    """Whether a conversation recalls a past visit while citing none the record holds."""
    if not RECALLS_A_VISIT.search(str(segment.get("details") or "")):
        return False
    return not (set(segment.get("linked_emr_event_indices") or []) & held)


def settled(patient: Dict[str, Any], record: Dict[str, Any],
            encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Ground or remove every conversation recalling a visit this record does not hold.

    Args:
        patient: The patient, whose way of talking sets how long a session runs.
        record: Their conversations, corrected in place.
        encounters: Their visits.

    Returns:
        How many conversations were cited and how many removed.
    """
    visits = _visits_of(encounters)
    held = {index for index, _, _ in visits}
    counts = {"recaps given their visit": 0, "recaps removed": 0}
    for session in list(record.get("sessions") or []):
        asked_on = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        for segment in list(session.get("segments") or []):
            if not is_ungrounded(segment, held):
                continue
            wanted = (the_visit_it_quotes(segment, encounters, asked_on)
                      or the_visit_for_the_illness(segment, visits, asked_on)
                      or _the_latest_visit(segment, visits, asked_on))
            if wanted is not None:
                segment["linked_emr_event_indices"] = [wanted]
                counts["recaps given their visit"] += 1
            elif _would_empty_the_record(record, segment):
                # A record nobody is talking to is a shape nothing else in the corpus has, so the
                # last conversation stays even ungrounded.
                continue
            else:
                session["segments"] = [other for other in session["segments"] if other is not segment]
                counts["recaps removed"] += 1
    if counts["recaps removed"]:
        _tidy(patient, record)
    return counts


def _the_latest_visit(segment: Dict[str, Any], visits: List[Tuple[int, Set[str], float]],
                      asked_on: Optional[float]) -> Optional[int]:
    """The latest visit the patient had before the conversation, whatever it was for.

    This is the last resort, and it is still worth taking. A conversation saying the patient is
    presenting again claims that there was a visit before, and citing a real earlier one makes that
    claim true. The passage such a recap quotes is provisional prose that the details rewrite will
    replace; the citation is the part the corpus is read by, so the citation is what is repaired.
    Removing the conversation instead would throw away a presentation the corpus is sampled for.
    """
    earlier = _before(visits, asked_on)
    return min(((days, index) for index, _, days in earlier), default=(0.0, None))[1]


def _tidy(patient: Dict[str, Any], record: Dict[str, Any]) -> None:
    """Drop the sessions a removal emptied, renegotiate the rest, and leave one current."""
    from sampling.move_the_unrelated_chats_out import _the_last_session_is_current

    profile = record.get("linguistic_profile") or {}
    sessions = [session for session in record.get("sessions") or [] if session.get("segments")]
    record["sessions"] = sessions
    for session in sessions:
        for position, segment in enumerate(session["segments"], start=1):
            when = segment.get("when")
            if isinstance(when, dict):
                when["segment_position"] = position
        rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
        session["tool_list"] = rebuild_session_tool_list(session, is_first_session=session is sessions[0])
    if sessions and not any(session.get("is_current") for session in sessions):
        _the_last_session_is_current(record)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's recaps."""
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    totals: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for what, many in settled(patient, seeds.get(mrn) or {}, emr.get(mrn) or []).items():
            totals[what] = totals.get(what, 0) + many
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Make every recap cite a visit its own record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORTS}, indent=1))


if __name__ == "__main__":
    main()
