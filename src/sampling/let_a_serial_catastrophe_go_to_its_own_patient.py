"""Let a patient's surplus severe presentations belong to patients of their own.

Thirty-nine patients in the main cohort bring eight or more severe or life-threatening new
presentations to the assistant, and PT000428 brings fifteen. He is twenty-nine. In seven months he
chats about a Marburg virus disease, an anaphylaxis, a gunshot wound, a viral hepatitis E and a
passive suicidal ideation, none of them against a visit, and none of them an illness his record
holds. The conversations are real things to ask and the corpus exists to cover them; the patient is
what is wrong, as it was for the hundred and four people `share_out_the_catastrophes` found with
more than one life-threatening illness inside a year and nothing to explain why them.

The eval cohort has no patient above five, and a patient with a handful of severe presentations is a
life with a bad year in it, so this takes the main cohort's patients above six and leaves six.

Which six is decided by the record. A presentation that cites a visit, or that a later conversation
cites as the past it follows from, belongs to its patient and stays. After those, the ones about
something the record holds, then the most recent, which the rest of the record was built towards.
The surplus is what is left, and only a conversation grounded in nothing can go.

It goes to a patient built beside the one it leaves, by the corpus's own `a_patient_beside`: the
same country, household and way of writing, the same age and sex because the illness was chosen for
a body like that one, a name and a number and a house of their own, and no clinical record, which the cohort's visits file records as an empty list. The
background the conversation's brief states travels with it, since a conversation that says "this is
acute-on-chronic" has to be on a patient who has the chronic illness. No new patient takes more than
three, so the move does not rebuild the pile it clears.

The conversation itself does not change: the illness, its severity, the outcome and the voice stay.
Only the person it is filed under is new, and the name in the brief with them.

Run `let_the_current_conversation_be_today` after this, and `apply_segment_clock` after that: a
patient who loses their live conversation is left with an older one marked current, and the moved
ones are stamped with the day they now fall on. `let_no_two_records_be_one_person`, `backfill_past_
session_summaries` and the brief, recap and booking passes follow it too.

Usage:
    python src/sampling/let_a_serial_catastrophe_go_to_its_own_patient.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.let_a_chat_only_patient_take_the_surplus import (
    _session_holding, _taken_from, _the_other_cohort, in_the_order_they_happened,
    settled_as_a_session, without_its_empty_sessions)
from sampling.let_no_two_records_be_one_person import a_name_nobody_holds
from sampling.let_a_brief_call_its_patient_by_the_first_name_the_header_has import (
    the_brief_naming_its_patient)
from sampling.let_the_link_point_at_the_right_visit import themes_following_its_segments
from sampling.move_the_unrelated_chats_out import (
    a_name_for, a_patient_beside, renamed_throughout, the_last_session_is_current)
from sampling.share_out_the_catastrophes import what_the_corpus_knows

DATA_DIR = ROOT / "data"
PATIENT_FILE, EMR_FILE, SEED_FILE = "patients.json", "emr.json", "session_seeds.json"

MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS = 6
MOST_A_NEW_PATIENT_TAKES = 3
A_PRESENTATION = ("New Case Presentation", "New Presentation Contextually Grounded")
SEVERE_ENOUGH = ("Severe", "Life Threatening")
THE_WORDS_OF_A_NAME = re.compile(r"[a-z]{4,}")

Held = Tuple[Dict[str, Any], Dict[str, Any]]


def the_severe_presentations(record: Dict[str, Any]) -> List[Held]:
    """Every severe new presentation of one record, as (the conversation, the segment)."""
    return [(session, segment) for session in record.get("sessions") or []
            for segment in session.get("segments") or []
            if str(segment.get("discussion_type", "")).startswith(A_PRESENTATION)
            and segment.get("severity") in SEVERE_ENOUGH]


def _cited_as_a_past_session(record: Dict[str, Any], session_id: str) -> bool:
    """Whether any conversation of the record says it follows from this one."""
    return any(session_id in (segment.get("linked_past_session_ids") or [])
               for session in record.get("sessions") or []
               for segment in session.get("segments") or [])


def can_move(record: Dict[str, Any], held: Held) -> bool:
    """Whether a conversation is grounded in nothing, so it can go without a citation.

    Args:
        record: The patient's conversations.
        held: The conversation and its segment.

    Returns:
        `True` where it cites no visit and no past session, and no later conversation cites it.
    """
    session, segment = held
    return not (segment.get("linked_emr_event_indices") or segment.get("linked_past_session_ids")
                or _cited_as_a_past_session(record, str(session.get("session_id"))))


def _the_record_holds_it(patient: Dict[str, Any], segment: Dict[str, Any]) -> bool:
    """Whether the segment's illness shares a distinctive word with the patient's problem list."""
    named = set(THE_WORDS_OF_A_NAME.findall(str(segment.get("specific_condition_name", "")).lower()))
    held = set(THE_WORDS_OF_A_NAME.findall(" ".join(patient.get("medical_conditions") or []).lower()))
    return bool(named & held)


def _days_ago(session: Dict[str, Any]) -> float:
    """How long ago a conversation was, from its offset, for ordering only."""
    found = re.match(r"-?([\d.]+)\s*(day|week|month|year)", str(session.get("date_offset") or ""))
    if not found:
        return 0.0
    return float(found.group(1)) * {"day": 1, "week": 7, "month": 30, "year": 365}[found.group(2)]


def the_surplus(patient: Dict[str, Any], record: Dict[str, Any]) -> List[Held]:
    """The severe presentations a patient has beyond what their record can account for.

    Args:
        patient: The patient.
        record: Their conversations.

    Returns:
        The movable surplus, oldest first; empty where the patient is at or under the limit.
    """
    held = the_severe_presentations(record)
    if len(held) <= MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS:
        return []
    ranked = sorted(held, key=lambda one: (can_move(record, one),
                                           not _the_record_holds_it(patient, one[1]),
                                           _days_ago(one[0])))
    surplus = [one for one in ranked[MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS:]
               if can_move(record, one)]
    return sorted(surplus, key=lambda one: -_days_ago(one[0]))


def given_their_own_patient(source: Dict[str, Any], surplus: List[Held],
                            corpus: Tuple[List, Dict], group: int, known: Any,
                            others: List[Dict[str, Any]]) -> Optional[str]:
    """Move one group of a patient's surplus onto a patient built beside them, in place.

    Args:
        source: The patient the conversations leave.
        surplus: The conversation and segment of each one that goes.
        corpus: The cohort's patients and conversations, both corrected in place.
        group: Which group of this patient's surplus this is, so two new patients do not share a
            name or a telephone.
        known: What the corpus shows about the names each people uses.
        others: The other cohort's patients, whose names a new one must not take: the uniqueness
            pass would redraw the eval patient's name rather than the new one's, and the eval
            patient's own summaries would still use the old name.

    Returns:
        The new patient's record number, or `None` where no name was free for them.
    """
    patients, seeds = corpus
    seed = f"{source['mrn_no']}|catastrophe|{group}"
    everyone = patients + others
    called = a_name_for(everyone, source["nationality"], source["sex"], seed)
    if not called:
        taken = {str(patient.get("name") or "") for patient in everyone}
        called = a_name_nobody_holds({**source, "mrn_no": seed}, known, taken)
    minted = a_patient_beside(source, patients, seed, called) if called else None
    if minted is None:
        return None
    minted["medical_conditions"] = list(source.get("medical_conditions") or [])
    profile = (seeds.get(source["mrn_no"]) or {}).get("linguistic_profile") or {}
    sessions = []
    for session, segment in surplus:
        _taken_from(session, segment)
        settled_as_a_session(session, source, profile)
        held = _session_holding(session, segment)
        themes_following_its_segments(held)
        sessions.append(held)
    record = {**{key: value for key, value in (seeds.get(source["mrn_no"]) or {}).items()
                 if key != "sessions"},
              "sessions": in_the_order_they_happened(sessions)}
    for held in record["sessions"]:
        settled_as_a_session(held, minted, profile)
        renamed_throughout(held, str(source.get("name") or ""), str(minted["name"]))
        for segment in held["segments"]:
            segment["details"] = the_brief_naming_its_patient(str(segment["details"]), minted)
    the_last_session_is_current(record)
    without_its_empty_sessions(seeds.get(source["mrn_no"]) or {})
    the_last_session_is_current(seeds.get(source["mrn_no"]) or {})
    patients.append(minted)
    seeds[minted["mrn_no"]] = record
    return str(minted["mrn_no"])


def _in_groups(surplus: List[Held]) -> List[List[Held]]:
    """The surplus split so that no new patient takes more than a few."""
    size = MOST_A_NEW_PATIENT_TAKES
    return [surplus[at:at + size] for at in range(0, len(surplus), size)]


def main() -> None:
    """Let a patient's surplus severe presentations belong to patients of their own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients = read(DATA_DIR / PATIENT_FILE)
    emr = read(DATA_DIR / EMR_FILE)
    seeds = read(DATA_DIR / SEED_FILE)
    others = _the_other_cohort("train")
    known = what_the_corpus_knows(patients + others, emr)
    counted: Counter = Counter()
    for source in list(patients):
        surplus = the_surplus(source, seeds.get(source["mrn_no"]) or {})
        for at, group in enumerate(_in_groups(surplus)):
            minted = given_their_own_patient(source, group, (patients, seeds), at, known, others)
            if minted is not None:
                emr[minted] = []
                counted["conversations moved"] += len(group)
                counted["patients minted"] += 1
            else:
                counted["conversations left, no free name"] += len(group)
    if counted and not arguments.dry_run:
        write(DATA_DIR / PATIENT_FILE, patients)
        write(DATA_DIR / EMR_FILE, emr)
        write(DATA_DIR / SEED_FILE, seeds)
    print(json.dumps(dict(counted), indent=1))


if __name__ == "__main__":
    main()
