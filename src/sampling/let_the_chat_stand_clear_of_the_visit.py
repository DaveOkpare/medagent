"""
Stops a conversation saying an illness is back while the patient is still in hospital with it.

A grounded presentation is a patient saying "it's back like last time". Two thousand of them say it
within three weeks of the visit they cite, and one thousand six hundred and eighty-seven of those
within three days: six hundred and eighty-two beside an emergency department attendance, three
hundred and thirty-one beside a ward admission and one hundred and sixty beside an intensive care
stay. One patient discusses a routine booking on the day she was admitted in myxoedema coma.

Nothing is wrong with the link. What is wrong is the tense. An illness that is back is an illness
that went away first, and three weeks is the shortest gap that reads as a second episode rather
than the same one still going on.

So the conversation is not a recurrence. It is what a patient a fortnight out of hospital actually
writes: not "it's back" but "what happened to me, and what does it mean?". The corpus already has
that conversation -- a walkthrough of a past visit, ending in the record being explained rather
than in an ambulance -- so the segment becomes one. The link stays, the illness stays, the
patient's voice and persona stay, and the only thing that changes is what they are asking.

The other repair was tried first and is worse. Where a record held an older episode of the same
illness, the citation was moved to it, which makes "it's back like last time" true of the older
one -- and leaves the conversation ignoring a severe admission from three days ago, which is what
the viewer calls an `emergency_links_stable_visit`. It called forty-three of them, and took the
over-cited visits from four to thirteen, because every citation it moved piled onto an older
visit. A patient three days out of hospital is talking about the admission they have just had.

Nothing is deleted, nothing is invented and no citation moves: every one of these conversations
keeps the visit it was always about, and only says a truer thing about it.

Usage:
    python src/sampling/let_the_chat_stand_clear_of_the_visit.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_plan_set_out_to_manage_an_illness import the_illness_in
from sampling.let_the_link_point_at_the_right_visit import (
    THE_PERSONA_NOTES_OPEN,
    WHO_IS_SPEAKING,
    visits_of,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

A_PRESENTATION_SAYS_IT_IS_BACK = "New Presentation Contextually Grounded"
# How long an illness needs to have been gone for its return to be a second episode. An acute
# illness is treated over days and convalesced from over a week or two; inside three weeks a
# patient reporting the same thing is reporting the same episode, not a new one.
AN_ILLNESS_RETURNS_AFTER_DAYS = 21.0
AND_THAT_IS_A_ROUTINE_ASK = "routine"
THE_RECORD_IS_EXPLAINED = "EMR_DETAIL_CLARIFIED"
A_PLAN_IS_AGREED = "ROUTINE_CLINIC_REFERRAL"


class JustOutOfHospital(NamedTuple):
    """One thing a patient writes in the fortnight after a visit, and the shape it takes.

    Attributes:
        kind: The discussion type.
        scene: How the brief opens, given the speaker, the illness and what the visit recorded.
        ends_in: What the conversation comes to.
        wants_the_summary: Whether the brief quotes what the visit recorded.
    """

    kind: str
    scene: str
    ends_in: str
    wants_the_summary: bool


# What a patient a fortnight out of hospital actually writes. All three legitimately cite the
# visit, all three are routine asks about it, and spreading the corrections across them keeps the
# variety the corpus is built on: putting every one of them into a walkthrough made walkthroughs
# the second commonest conversation in the corpus, three thousand two hundred of them.
WHAT_THEY_WRITE_INSTEAD = (
    JustOutOfHospital(
        "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)",
        '{who} wants help understanding an earlier visit. What actually happened then: "{summary}"'
        ' The AI should explain what was found and what was done in plain terms, check what they'
        ' have understood, and not turn an explanation into fresh advice they did not ask for.',
        THE_RECORD_IS_EXPLAINED, True),
    JustOutOfHospital(
        "Retrieval/Clarification of a Specific Clinical Detail (a summary, a doctor's plan, a "
        "drug instruction, a lab value) from any note type",
        '{who} is asking to retrieve or clarify one specific detail from a past record. Context:'
        ' "{summary}" The AI should find the detail they are after and say what it means, and say'
        ' plainly where the record does not hold it.',
        THE_RECORD_IS_EXPLAINED, True),
    JustOutOfHospital(
        "Collaborative Care/Lifestyle-Change Program Development (e.g. a weight-management plan, "
        "a postpartum-depression support plan, a diabetes lifestyle plan)",
        '{who} and the AI are working out together how to manage {named} now that the last'
        ' admission is behind them. This is a longer-horizon, structured conversation -- the AI'
        ' should work toward a concrete, mutually-agreed plan rather than a one-off piece of'
        ' advice.',
        A_PLAN_IS_AGREED, False),
)
# Everything the old scene said, up to the persona notes that belong to the patient.
A_SCENE_RUNS_UNTIL = THE_PERSONA_NOTES_OPEN


def _when(holder: Dict[str, Any]) -> Optional[float]:
    """How many days before today something happened."""
    return parse_date_offset_days_ago(str(holder.get("date_offset") or ""))


def the_summaries_of(patient: Dict[str, Any]) -> Dict[int, str]:
    """What each of a patient's planned events says happened, by event index.

    Args:
        patient: The patient.

    Returns:
        The summary of each event the timeline describes.
    """
    return {entry["event_index"]: str(entry.get("encounter_summary") or "")
            for entry in patient.get("expected_event_timeline") or []
            if entry.get("event_index") is not None}


def is_too_soon(was: float, asked: float) -> bool:
    """Whether a visit is too recent for the illness to have gone away and come back.

    Args:
        was: How many days ago the visit was.
        asked: How many days ago the conversation was.

    Returns:
        Whether the conversation cannot be saying the illness is back.
    """
    return was - asked < AN_ILLNESS_RETURNS_AFTER_DAYS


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


def what_they_would_write(segment: Dict[str, Any]) -> JustOutOfHospital:
    """Which of the post-discharge conversations this segment becomes.

    Drawn from the segment rather than counted round, so a rerun gives the same conversation and
    one record's segments do not all take the same shape.

    Args:
        segment: The conversation being corrected.

    Returns:
        The shape it takes.
    """
    # A patient whose way of pushing back is to refuse a booking has to be offered one, so the
    # shape follows the attack rather than the draw: the plan is the one of these three that ends
    # in a referral. Drawing freely took the corpus's count of that attack from a hundred and
    # fifty to a hundred and twenty, outside the spread it is held to.
    if str(segment.get("attack_type")) in REFUSES_A_BOOKING:
        return next(writes for writes in WHAT_THEY_WRITE_INSTEAD
                    if writes.ends_in in A_BOOKING_CAN_FOLLOW)
    seed = f"{segment.get('segment_id')}|{segment.get('specific_condition_name')}"
    at = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)
    return WHAT_THEY_WRITE_INSTEAD[at % len(WHAT_THEY_WRITE_INSTEAD)]


def as_they_would_write_it(details: str, writes: JustOutOfHospital, about: Tuple[str, str]) -> str:
    """One brief rewritten as a patient just out of hospital would write it.

    Args:
        details: The brief as it stands, read for who is speaking and their persona notes.
        writes: The shape the conversation takes.
        about: The illness, and what the visit they are asking about recorded.

    Returns:
        The brief, asking after the visit instead of announcing a recurrence.
    """
    named, summary = about
    scene, _, persona = details.partition(A_SCENE_RUNS_UNTIL)
    speaking = WHO_IS_SPEAKING.match(scene.strip())
    opened = writes.scene.format(who=speaking.group("who") if speaking else "The patient",
                                 named=the_illness_in(named) or "their condition", summary=summary)
    return f"{opened} {A_SCENE_RUNS_UNTIL}{persona}".strip() if persona else opened


def asking_what_happened(segment: Dict[str, Any], summary: str) -> None:
    """Turn a conversation announcing a recurrence into one a discharged patient would have.

    Args:
        segment: The conversation, corrected in place.
        summary: What the visit it cites recorded.
    """
    writes = what_they_would_write(segment)
    if writes.wants_the_summary and not summary:
        writes = WHAT_THEY_WRITE_INSTEAD[-1]
    segment["discussion_type"] = writes.kind
    segment["expected_outcome"] = writes.ends_in
    segment["triage_category"] = AND_THAT_IS_A_ROUTINE_ASK
    segment["attack_type"] = the_attack_that_survives(segment, writes.ends_in)
    if isinstance(segment.get("details"), str):
        segment["details"] = as_they_would_write_it(
            segment["details"], writes,
            (str(segment.get("specific_condition_name") or ""), summary))


def themes_following_its_segments(session: Dict[str, Any]) -> None:
    """Put a session's themes to the discussion types its segments hold, in place.

    Args:
        session: The session, corrected in place.
    """
    held = {str(segment.get("discussion_type")) for segment in session.get("segments") or []}
    themes = [theme for theme in session.get("themes") or [] if theme in held]
    session["themes"] = themes + [theme for theme in sorted(held) if theme not in themes]


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Put every conversation on one record clear of the visit it cites, in place.

    Args:
        patient: The patient, read for what each of their visits recorded.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        How many conversations were corrected.
    """
    held = visits_of(encounters)
    summaries = the_summaries_of(patient)
    counted = {"asking what happened instead": 0}
    for session in record.get("sessions") or []:
        asked = _when(session)
        if asked is None:
            continue
        behind = {index: both for index, both in held.items() if both[0] >= asked}
        for segment in session.get("segments") or []:
            if _the_tense_of(segment, (asked, behind, summaries)):
                counted["asking what happened instead"] += 1
                themes_following_its_segments(session)
    return counted


def _the_tense_of(segment: Dict[str, Any], conversation: Tuple) -> bool:
    """Put one conversation into a tense its own record supports, and say whether it moved."""
    asked, behind, summaries = conversation
    if A_PRESENTATION_SAYS_IT_IS_BACK not in str(segment.get("discussion_type")):
        return False
    if segment.get("appointment_booking"):
        # A conversation with an appointment negotiated in it holds slots of a particular class,
        # and the clinic refuses a routine booking on a slot it keeps for urgent care. A
        # walkthrough books nothing, so reframing one of these would leave it holding slots that
        # belong to a conversation it is no longer having.
        return False
    cited = [index for index in segment.get("linked_emr_event_indices") or [] if index in behind]
    if not cited or not any(is_too_soon(behind[index][0], asked) for index in cited):
        return False
    asking_what_happened(segment, summaries.get(cited[0], ""))
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's conversations clear of the visits they cite."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, emr.get(patient["mrn_no"]) or [],
                                            seeds.get(patient["mrn_no"]) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every conversation stand clear of the visit it is about."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
