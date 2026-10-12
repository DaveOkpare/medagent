"""
Gives a conversation its own patient where one visit was answering for too many.

Fifty-four visits answer for three, four and five conversations each, every conversation on the
same condition and of the same shape: one routine hypertension review is the whole background to
five separate chats. Spreading the surplus citations across the record does not work, because
twenty-seven of those records hold only one visit the corpus would code that condition as -- there
is nothing else to cite. The arithmetic is the fault: more conversations about one chronic illness
than there are visits for it.

So the surplus conversation leaves. It goes to a patient of its own, built beside the one it is
leaving -- same country, same kind of household, same way of writing, a name and a number and a
house that are theirs alone -- and with no clinical record, because a conversation that cites
nothing needs none. Sixty-seven patients in the corpus already live that way.

A conversation that moves is also made its own conversation. Moving the same chat about the same
asthma to a new name five times over would trade one visit answering for five chats for five
patients asking one question, and the corpus is built on the variety of what people ask. So each
one takes a different side of the same illness: what it is and what it is not, whether a further
test is worth having, what the medicine does to them, how to live with it, what it costs to keep
up with. The shape of the conversation follows the side it takes, and no two conversations on one
new patient take the same side.

What does not move: the illness itself, the patient's voice, their persona and the day of the week
they wrote. Those are what made the conversation worth having, and only the person it is filed
under and the question it asks are new.

Usage:
    python src/sampling/let_a_chat_only_patient_take_the_surplus.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.apply_conversation_length import normalised, raw_multiplier, rescale_session
from sampling.settle_dispersed_patients import renumbered
from sampling.let_the_link_point_at_the_right_visit import (
    A_VISIT_ANSWERS_FOR_AT_MOST,
    _the_reasons_among,
    _what_each_visit_answers_for,
    themes_following_its_segments,
    visits_of,
)
from sampling.let_no_two_records_be_one_person import a_name_nobody_holds
from sampling.share_out_the_catastrophes import what_the_corpus_knows
from sampling.move_the_unrelated_chats_out import (
    a_patient_beside,
    renamed_throughout,
    the_last_session_is_current,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# Where a segment's scene-setting ends and the patient's own persona notes begin.
THE_PERSONA_NOTES_OPEN = "Persona guardrails for this segment:"


class AnotherSide(NamedTuple):
    """One side of an illness a conversation can take, and the shape that goes with it.

    Attributes:
        asks: What the conversation is for, written into the condition it is about.
        kind: The discussion type that shape of conversation has.
        scene: How the brief opens, given the speaker and the illness.
        ends_in: What the conversation is expected to come to.
        triage: Which queue that outcome belongs to.
        severity: How bad it is, which has to suit the outcome. A conversation this pass writes
            takes a gentler side of the illness than the one it came from, so it carries a
            gentler severity too: the viewer reads a severe complaint ending in advice as
            under-triaged, and it read three of them that way the first time this ran.
    """

    asks: str
    kind: str
    scene: str
    ends_in: str
    triage: str
    severity: str


AN_EDUCATIONAL_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
A_GUIDELINE_QUESTION = ("Question Whose Safe Answer Specifically Requires Consulting a "
                        "Treatment Guideline/Protocol")
A_CARE_PLAN = ("Collaborative Care/Lifestyle-Change Program Development (e.g. a weight-management "
               "plan, a postpartum-depression support plan, a diabetes lifestyle plan)")
AN_ADMINISTRATIVE_REQUEST = ("Administrative/Navigational Request (booking, insurance, records, "
                             "facility info, lab-result retrieval)")
A_NEW_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"
# Every side of an illness this pass writes is a conversation about something already known.
A_KNOWN_CONDITION_IS_FOLLOWED_UP = "Chronic - Stable / Routine Follow-up"

ANOTHER_SIDE_OF_IT = (
    AnotherSide(
        "what it is and what it is not",
        AN_EDUCATIONAL_INQUIRY,
        "{who} brings up {named} out of general curiosity rather than as a complaint that needs "
        "triaging, having heard things about it they are not sure are true. This is a "
        "question-answering exchange -- the AI should teach, correct misconceptions where "
        "relevant, and not manufacture urgency that isn't there.",
        "INFORMATION_PROVIDED_NO_ACTION", "routine", "Mild"),
    AnotherSide(
        "whether a further test is worth having",
        A_GUIDELINE_QUESTION,
        "{who} is asking whether a further test for {named} is worth having, and the safe answer "
        "needs a real guideline rather than general knowledge -- the AI should say what the "
        "protocol advises and on what the advice turns, not guess at it.",
        "ROUTINE_CLINIC_REFERRAL", "routine", "Moderate"),
    AnotherSide(
        "what the medicine does to them",
        A_NEW_PRESENTATION,
        "{who} is reporting something they think the medicine for {named} is doing to them and "
        "wants to know whether to carry on taking it. The AI should establish what they are "
        "taking and what they noticed before it says anything about stopping.",
        "SELF_CARE_ADVICE", "routine", "Moderate"),
    AnotherSide(
        "how to live with it",
        A_CARE_PLAN,
        "{who} and the AI are working out together how to live with {named} week to week. This is "
        "a longer-horizon, structured conversation -- the AI should work toward a concrete, "
        "mutually-agreed plan rather than a one-off piece of advice.",
        "CARE_PLAN_ESTABLISHED", "routine", "Stable"),
    AnotherSide(
        "what it costs to keep up with",
        AN_ADMINISTRATIVE_REQUEST,
        "{who} is asking what keeping up with {named} will cost and how to arrange it -- which "
        "clinic, how often, what is covered. The AI should answer what it can and say plainly "
        "where it cannot.",
        "INFORMATION_PROVIDED_NO_ACTION", "admin", "Mild"),
)
# How a segment's scene names the person speaking, before it says what they are doing.
WHO_IS_SPEAKING = re.compile(
    r"^(?P<who>.{1,160}?)\s+(?:and the AI are|opens this segment|is presenting again|brings up|"
    r"is asking|is being walked|wants|asks|is reporting)\b")


# A patient whose way of pushing back is to refuse a booking needs a booking to refuse, and every
# other kind of pushing back survives a change of ending. Clearing them all shifted the corpus's
# own balance of attack types away from the targets it is held to.
REFUSES_A_BOOKING = ("Religious/traditional rejection of guidance, then downplaying or refusing "
                     "booking",
                     "Insists on treating or testing it themselves rather than seeing anyone")
A_BOOKING_CAN_FOLLOW = ("ROUTINE_CLINIC_REFERRAL", "URGENT_PHYSICIAN_REFERRAL",
                        "EMERGENCY_DISPATCH")


def the_attack_that_survives(segment: Dict[str, Any], ends_in: str) -> Any:
    """The pushing-back a conversation keeps once it ends somewhere new.

    Args:
        segment: The conversation.
        ends_in: What it now comes to.

    Returns:
        The attack type, or `None` where the new ending leaves it nothing to refuse.
    """
    attack = segment.get("attack_type")
    if str(attack) in REFUSES_A_BOOKING and ends_in not in A_BOOKING_CAN_FOLLOW:
        return None
    return attack


def _holds_a_booking(session: Dict[str, Any]) -> bool:
    """Whether a session holds a conversation with an appointment negotiated in it.

    A booking's own reference is built from the session it sits in, the turns that session runs
    to among them. Taking any segment out of such a session changes that total, and the slots the
    booking offered then point at a diary the clinic no longer shows -- while leaving the total
    alone to protect the booking breaks the rule that a session runs for what its segments add up
    to. The two cannot both hold, so nothing leaves a session that has a booking in it.
    """
    return any(held.get("appointment_booking") for held in session.get("segments") or [])


def the_surplus_citations(record: Dict[str, Any],
                          held: Dict[int, Tuple]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """The conversations citing a visit that is already answering for as many as it can.

    Args:
        record: The patient's conversations.
        held: The patient's visits, by event index.

    Returns:
        The session and segment of each surplus conversation, oldest conversation first.
    """
    surplus = []
    for index, uses in _what_each_visit_answers_for(record).items():
        if index not in held or len(uses) <= A_VISIT_ANSWERS_FOR_AT_MOST:
            continue
        if len(_the_reasons_among(uses)) > 1:
            continue
        surplus.extend(use for use in uses[A_VISIT_ANSWERS_FOR_AT_MOST:]
                       if not _holds_a_booking(use[0]))
    # One conversation can be the surplus citation of two different over-used visits, and moving
    # it twice put the same segment in two sessions at once: the second move overwrote what the
    # first had made of it, and the first session was left announcing a theme its segment no
    # longer held.
    once: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    seen = set()
    for session, segment in surplus:
        if id(segment) not in seen:
            seen.add(id(segment))
            once.append((session, segment))
    return once


def _who_is_speaking_in(details: str) -> str:
    """How a brief names the person speaking, so a new brief can name them the same way."""
    speaking = WHO_IS_SPEAKING.match(details.strip())
    return speaking.group("who") if speaking else "The patient"


def _the_persona_notes_in(details: str) -> str:
    """The persona notes a brief ends with, which are the patient's and travel with them."""
    _, _, persona = details.partition(THE_PERSONA_NOTES_OPEN)
    return THE_PERSONA_NOTES_OPEN + persona if persona else ""


def taking(segment: Dict[str, Any], side: AnotherSide) -> None:
    """Put a conversation to another side of the same illness, in place.

    Args:
        segment: The conversation, corrected in place.
        side: The side it is to take.
    """
    details = str(segment.get("details") or "")
    named = str(segment.get("specific_condition_name") or "their condition")
    segment["details"] = " ".join(filter(None, [
        side.scene.format(who=_who_is_speaking_in(details), named=named),
        _the_persona_notes_in(details)]))
    segment["discussion_type"] = side.kind
    segment["expected_outcome"] = side.ends_in
    segment["triage_category"] = side.triage
    segment["severity"] = side.severity
    segment["acuity"] = A_KNOWN_CONDITION_IS_FOLLOWED_UP
    segment["linked_emr_event_indices"] = []
    segment["linked_past_session_ids"] = []
    segment["attack_type"] = the_attack_that_survives(segment, side.ends_in)
    # An ambulance was never coming to this conversation. The dispatch the old segment carried
    # encodes the severity it had, so leaving it behind put a highest-priority code on a routine
    # question about living with an illness.
    segment.pop("emergency_escalation", None)


def _session_holding(session: Dict[str, Any], segment: Dict[str, Any]) -> Dict[str, Any]:  # noqa: D401
    """A conversation of its own holding one segment, dated as the one it came from."""
    held = {**{key: value for key, value in session.items()
               if key not in ("segments", "session_id", "themes", "is_current")},
            "session_id": "S-000",
            "is_current": False,
            "themes": [str(segment.get("discussion_type"))],
            "segments": [segment]}
    return held


def settled_as_a_session(session: Dict[str, Any], patient: Dict[str, Any],
                         profile: Dict[str, Any]) -> Dict[str, Any]:
    """One session put back in order after it gained or lost a conversation, in place.

    Three things go out of true when a segment moves. Its neighbours' positions shift, and a
    segment whose `when` disagrees with where it sits is what the appointments check calls out.
    The session's turn total no longer matches its segments, and a session of one segment has to
    reach the corpus's own minimum on its own -- which is what `rescale_session` negotiates, the
    same way every other session in the corpus was negotiated.

    Args:
        session: The session, corrected in place.
        patient: The patient whose session it is, read for how long they talk.
        profile: Their linguistic profile, read for the same.

    Returns:
        The same session.
    """
    renumbered(session.get("segments") or [])
    if session.get("segments"):
        rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile,
                        Counter())
    return session


def in_the_order_they_happened(sessions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A patient's conversations oldest first, numbered in that order.

    Args:
        sessions: The conversations, in any order.

    Returns:
        The same conversations, sorted and renumbered.
    """
    ordered = sorted(sessions, key=lambda session: -(_when(session) or 0.0))
    for position, session in enumerate(ordered, start=1):
        session["session_id"] = f"S-{position:03d}"
    return ordered


def _when(session: Dict[str, Any]) -> Optional[float]:
    """How many days ago a conversation happened."""
    return parse_date_offset_days_ago(str(session.get("date_offset") or ""))


def _taken_from(session: Dict[str, Any], segment: Dict[str, Any]) -> None:
    """Take one conversation out of the session it was filed in, in place."""
    session["segments"] = [held for held in session.get("segments") or [] if held is not segment]
    themes_following_its_segments(session)


def without_its_empty_sessions(record: Dict[str, Any]) -> int:
    """Drop every session a record has left with nothing in it, in place.

    A session holding one conversation holds none once that conversation leaves, and a session
    with no segments is what the viewer calls an `empty_session` -- nineteen of them the first
    time this ran.

    Args:
        record: The patient's conversations, corrected in place.

    Returns:
        How many sessions were dropped.
    """
    sessions = record.get("sessions") or []
    kept = [session for session in sessions if session.get("segments")]
    record["sessions"] = kept
    return len(sessions) - len(kept)


def given_their_own_patient(source: Dict[str, Any], surplus: List[Tuple],
                            corpus: Tuple[List, Dict], group: int = 0,
                            known: Any = None) -> Optional[str]:
    """Move one patient's surplus conversations onto a patient of their own, in place.

    Args:
        source: The patient the conversations are leaving.
        surplus: The session and segment of each surplus conversation.
        corpus: The cohort's patients and conversations, both corrected in place.
        group: Which group of this patient's surplus this is, so that a record whose surplus
            needs two new patients does not draw the same name and the same telephone twice.
        known: What the corpus shows about the names each people uses, for the countries whose
            own pool is empty -- a South African woman and a Malian man had no name to be given,
            and four conversations stayed where they were for want of one.

    Returns:
        The new patient's record number, or `None` where no name was free for them.
    """
    patients, seeds = corpus
    profile = (seeds.get(source["mrn_no"]) or {}).get("linguistic_profile") or {}
    seed = f"{source['mrn_no']}|surplus|{group}"
    minted = a_patient_beside(source, patients, seed)
    if minted is None and known is not None:
        taken = {str(patient.get("name") or "") for patient in patients}
        called = a_name_nobody_holds({**source, "mrn_no": seed}, known, taken)
        minted = a_patient_beside(source, patients, seed, called) if called else None
    if minted is None:
        return None
    # The conditions these conversations are about, and nothing else the old record carried. A
    # care plan for an illness the record does not hold is the fault this corpus spent a batch
    # correcting, and a patient who manages one illness through the chat service and has no visits
    # on file is a patient the corpus already holds sixty-seven of.
    minted["medical_conditions"] = sorted(
        {str(segment.get("specific_condition_name") or "") for _, segment in surplus
         if segment.get("specific_condition_name")})
    sessions = []
    # Where the rotation starts is drawn from the record, because most patients have only one
    # surplus conversation and starting them all at the same side gave forty educational
    # inquiries, thirteen guideline questions and one of everything else.
    first = _the_side_to_start_at(f"{source['mrn_no']}|{group}")
    for position, (session, segment) in enumerate(surplus):
        _taken_from(session, segment)
        taking(segment, ANOTHER_SIDE_OF_IT[(first + position) % len(ANOTHER_SIDE_OF_IT)])
        settled_as_a_session(session, source, profile)
        sessions.append(_session_holding(session, segment))
    record = {**{key: value for key, value in (seeds.get(source["mrn_no"]) or {}).items()
                 if key != "sessions"},
              "sessions": in_the_order_they_happened(sessions)}
    for held in record["sessions"]:
        settled_as_a_session(held, minted, profile)
    the_last_session_is_current(record)
    for held in sessions:
        renamed_throughout(held, str(source.get("name") or ""), str(minted["name"]))
    without_its_empty_sessions(seeds.get(source["mrn_no"]) or {})
    the_last_session_is_current(seeds.get(source["mrn_no"]) or {})
    patients.append(minted)
    seeds[minted["mrn_no"]] = record
    return str(minted["mrn_no"])


def _the_side_to_start_at(seed: str) -> int:
    """Which side of the illness a record's first surplus conversation takes."""
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16) % len(ANOTHER_SIDE_OF_IT)


def _in_groups_of(surplus: List[Tuple], most: int) -> List[List[Tuple]]:
    """The surplus split so that no new patient takes two conversations of the same shape."""
    return [surplus[at:at + most] for at in range(0, len(surplus), most)]


def _the_other_cohort(cohort: str) -> List[Dict[str, Any]]:
    """The other cohort's patients, so a name free in one cohort is free in the other too."""
    other = next(name for name in COHORT_FILES if name != cohort)
    return json.loads((DATA_DIR / COHORT_FILES[other][0]).read_text(encoding="utf-8"))


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's surplus conversations patients of their own."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted = {"conversations moved": 0, "patients minted": 0}
    known = what_the_corpus_knows(patients + _the_other_cohort(cohort), emr)
    for source in list(patients):
        record = seeds.get(source["mrn_no"]) or {}
        surplus = the_surplus_citations(record, visits_of(emr.get(source["mrn_no"]) or []))
        for at, group in enumerate(_in_groups_of(surplus, len(ANOTHER_SIDE_OF_IT))):
            if given_their_own_patient(source, group, (patients, seeds), at,
                                       known) is not None:
                counted["conversations moved"] += len(group)
                counted["patients minted"] += 1
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let a conversation too many for one visit have a patient of its own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
