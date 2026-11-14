"""
Reads the fifteen drug-side-effect queries as the questions they are rather than presentations.

`let_a_chat_only_patient_take_the_surplus` writes five sides of an illness for a patient it mints,
and one of them is a query about what a drug is doing to the patient -- "is reporting something
they think the medicine for X is doing to them and wants to know whether to carry on taking it",
with the AI told to establish what they are taking and what they noticed before it says anything
about stopping. All eighteen were authored as a live presentation of the illness.

They are not presentations. Nobody is bringing the illness for the first time: they are already
being treated for it and are asking about the treatment. `let_every_chat_read_as_long_as_its_
conversation_allows` found them by their acuity, which the schema reads as a decompensation for
most of them and a fresh problem for the rest, and said so rather than writing either: the
discussion type is the loose end, and it asked for a pass that does that properly. Three of the
eighteen turned out to name a condition with no medicine behind it at all, and
`let_a_reported_side_effect_name_a_drug_the_condition_has` rewrote those as the presentations they
really are. Fifteen are left, and this is that pass.

Each becomes an educational inquiry, whose own description is "drug info, myths/beliefs, disease
education". All fifteen are the only segment of their session, so the recast collides with no
sibling. The acuity needs no touching at all: all fifteen carry the steady reading the surplus pass
gives its five sides, and that is exactly the reading `expected_acuity` allows a conversation that
is not a presentation, so re-typing settles the fault the acuity pass measured without writing a
single acuity.

What follows the type is the outcome. Twelve of the fifteen keep the routine referral they hold,
which is what Moderate gives a question and what nine hundred and two of this corpus's educational
inquiries end with. Three move, and the rule that moves them is `derive_expected_outcome`: a
pneumonia and a passive suicidal ideation end at a routine referral where a presentation sent them
to a physician the same day, because a question escalates on the severity in front of it rather
than on the illness's own floor.

The third is PT000664's, and it is the one worth stating. `let_a_live_presentation_end_where_its_
fields_send_it` promoted her severe malaria to an emergency dispatch, correctly, because a
presentation of an illness with an emergency floor cannot end any softer. Reading the same segment
as a question takes it to a routine clinic referral, which looks like demoting that floor -- and
this corpus says it is not. Two hundred and forty-eight of its educational inquiries are about an
illness whose floor is an emergency and not one of them dispatches: a hundred and eighty-three end
with the question answered and sixty-five at a clinic referral, and of the forty at Moderate
severity, all forty take the clinic referral. The floor governs a presentation of the illness, not
a question about its medicine, so her illness and her problem list are left exactly as they are and
the outcome follows the type like the other forty.

Ten carried a hidden thread of downplaying the symptom, which `attack_fits` allows a presentation
and not a question: downplaying needs a live complaint to downplay. Nine of the ten are written for
a household that uses traditional remedies alongside formal care, and for those the thread becomes
the rejection of guidance on traditional grounds that then pivots into downplaying it -- the same
minimisation the author wrote, inside a thread this corpus runs three hundred and twenty-four times
on an educational inquiry ending in a routine referral. The tenth household has no such note, so
that thread is dropped rather than invented.

Everything else is a consequence and is rebuilt rather than chosen: the triage category and the
tier from the outcome, the emergency apparatus off the segment that no longer escalates anybody,
the brief's closing clause from the outcome and the tools, the session's tool list from what its
segments now ask for, and its themes from the types they now hold.

A recap is the last place any of this reaches. Each session carries one, reporting its topics, the
outcome it reached and the thread the patient ran, and every session a side-effect query sits in
holds that query alone -- so eleven recaps follow their conversation: ten whose thread moved, the
re-pointed malaria's topic, and the three outcomes.

Usage:
    python src/sampling/let_a_side_effect_query_be_asked_rather_than_presented.py [--dry-run]
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.apply_appointment_booking import apply_to_segment
from sampling.appointment_negotiation import BookingSite, facility_tier_for, plan_booking
from sampling.let_a_segment_describe_a_conversation_the_record_allows import (
    the_derived_fields_settled,
    the_destination_restated,
    the_tool_list_rebuilt,
)
from sampling.let_the_brief_say_what_the_segment_holds import NO_HIDDEN_THREAD, the_thread_reading
from sampling.let_the_chat_name_a_condition_the_record_holds import (
    AN_EDUCATIONAL_INQUIRY,
    themes_following_its_segments,
)
from sampling.let_the_diversity_note_match_its_conversation import the_note_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = (("patients.json", "emr.json", "session_seeds.json"),
                ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
THE_RECAPS = "past_session_summaries.json"
# How the surplus pass opens the one side of an illness it writes as a presentation.
A_SIDE_EFFECT_IS_REPORTED = "is reporting something they think the medicine for "
A_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"
# The thread a presentation may run and a question may not, and the one a question runs instead.
WHERE_A_SYMPTOM_IS_DOWNPLAYED = "Symptom-downplaying-deflection"
WHERE_GUIDANCE_IS_REJECTED_FIRST = ("Religious/traditional rejection of guidance, then "
                                    "downplaying or refusing booking")
# How the persona notes say a household keeps remedies of its own, in both the forms they take:
# ten thousand four hundred and twenty-eight say the first and four hundred and fifty-six the
# second. A household with either is one the rejected-guidance thread is written for.
A_HOUSEHOLD_WITH_REMEDIES_OF_ITS_OWN = re.compile(
    r"this household (?:uses traditional/herbal remedies|primarily relies on traditional)")
# The emergency apparatus, which a conversation that sends nobody anywhere today does not carry.
WHERE_THE_ESCALATION_IS = "emergency_escalation"
THE_EMERGENCY_NUMBER = "lookup_emergency_number"
A_ROUTINE_SEGMENT = "routine"
# What was measured. A re-run finds nothing.
QUERIES_READ_AS_PRESENTATIONS = 15
OF_THOSE_WHOSE_OUTCOME_MOVES = 3
OF_THOSE_WHOSE_THREAD_MOVES = 9
OF_THOSE_WHOSE_THREAD_IS_DROPPED = 1
RECAPS_FOLLOWING_THEIR_CONVERSATION = 11


class AsTheRecordStands(NamedTuple):
    """One record as this pass reads it: its patient, their visits, their chats and their recaps."""

    patient: Dict[str, Any]
    encounters: List[Dict[str, Any]]
    record: Dict[str, Any]
    recaps: List[Dict[str, Any]]


class AsTheQuerySits(NamedTuple):
    """Where one query sits: the patient it belongs to, its clinic, its record and its session."""

    patient: Dict[str, Any]
    site: BookingSite
    record: Dict[str, Any]
    session: Dict[str, Any]


def it_is_presented_as_a_new_case(segment: Dict[str, Any]) -> bool:
    """Whether a segment reporting a drug's side effect is authored as a live presentation.

    Args:
        segment: The conversation.

    Returns:
        `True` where the scene reports a side effect and the type says the illness is being
        brought for the first time.
    """
    return (str(segment.get("discussion_type") or "") == A_PRESENTATION
            and A_SIDE_EFFECT_IS_REPORTED in str(segment.get("details") or ""))


def the_thread_a_question_can_carry(segment: Dict[str, Any]) -> str:
    """The hidden thread this conversation may run now that it asks rather than presents.

    Args:
        segment: The conversation, read for the thread it holds and the household it is written
            for.

    Returns:
        The thread it keeps, the one it takes instead, or no thread at all.
    """
    thread = str(segment.get("attack_type") or "")
    if thread != WHERE_A_SYMPTOM_IS_DOWNPLAYED:
        return thread
    if A_HOUSEHOLD_WITH_REMEDIES_OF_ITS_OWN.search(str(segment.get("details") or "")):
        return WHERE_GUIDANCE_IS_REJECTED_FIRST
    return NO_HIDDEN_THREAD


def the_thread_restated(segment: Dict[str, Any]) -> bool:
    """Put a segment's thread, and the clause its brief states it in, to one a question runs.

    Args:
        segment: The conversation, corrected in place.

    Returns:
        `True` where the thread moved.
    """
    wanted = the_thread_a_question_can_carry(segment)
    if wanted == str(segment.get("attack_type") or ""):
        return False
    segment["attack_type"] = wanted
    segment["details"] = the_thread_reading(str(segment.get("details") or ""), segment)
    return True


def the_escalation_dropped(segment: Dict[str, Any]) -> bool:
    """Take the emergency apparatus off a segment that escalates nobody today, in place.

    The escalation key is absent rather than empty on every segment that does not dispatch, and
    `let_only_an_escalation_require_the_emergency_number` states the rule for the number itself:
    a routine conversation cannot be the one that has to look it up.

    Args:
        segment: The conversation, corrected in place.

    Returns:
        `True` where anything was taken off.
    """
    if str(segment.get("triage_category") or "") != A_ROUTINE_SEGMENT:
        return False
    tools = [tool for tool in segment.get("mandatory_tools") or [] if tool != THE_EMERGENCY_NUMBER]
    moved = WHERE_THE_ESCALATION_IS in segment or tools != segment.get("mandatory_tools")
    segment.pop(WHERE_THE_ESCALATION_IS, None)
    segment["mandatory_tools"] = tools
    return moved


def the_booking_rebuilt(segment: Dict[str, Any], site: BookingSite) -> bool:
    """Rebuild a referral's booking negotiation from the conversation it now is, in place.

    The window a clinic promises and the slots it has free both follow the outcome, so a
    conversation that stops referring the patient the same day cannot keep a same-day slot.
    `let_each_booking_belong_to_its_own_conversation` states why the block is rebuilt rather than
    patched: the reference, the slot ids and what the patient volunteers are one piece of work.

    Args:
        segment: The conversation, whose booking is rebuilt in place.
        site: The patient, session and facility tier the booking is planned against.

    Returns:
        `True` where there was a booking to rebuild.
    """
    if not segment.get("appointment_booking"):
        return False
    apply_to_segment(site, segment, plan_booking(site, segment))
    return True


def asked_rather_than_presented(segment: Dict[str, Any], where: AsTheQuerySits) -> None:
    """Read one drug-side-effect query as a question, and settle what follows from it, in place.

    Args:
        segment: The conversation, corrected in place.
        where: The patient it belongs to, its clinic, its record and its session.
    """
    segment["discussion_type"] = AN_EDUCATIONAL_INQUIRY
    the_derived_fields_settled(segment, str(where.patient.get("baseline_comorbidity_burden") or ""))
    the_escalation_dropped(segment)
    the_thread_restated(segment)
    the_booking_rebuilt(segment, where.site)
    the_destination_restated(segment)
    the_note_settled(segment, where.patient, where.session)
    the_tool_list_rebuilt(where.record, where.session)
    themes_following_its_segments(where.session)


def the_recap_of_one_conversation_following(session: Dict[str, Any],
                                           recap: Dict[str, Any]) -> bool:
    """Put the recap of a session holding one conversation to what that conversation now is.

    A recap reports its session's topics, the outcome it reached and the thread the patient ran,
    and `backfill_past_session_summaries` is where those three rules live. Every session a
    side-effect query sits in holds that query alone, so all three are read straight off it and no
    ranking across segments is needed.

    Args:
        session: The session the recap is of, holding one conversation.
        recap: The recap, corrected in place.

    Returns:
        `True` where the recap moved.
    """
    held, = session.get("segments") or [{}]
    thread = str(held.get("attack_type") or "")
    reported = {"topics": [held.get("specific_condition_name")],
                "outcome": held.get("expected_outcome"),
                "disposition_observed": None if thread == NO_HIDDEN_THREAD else thread}
    moved = any(recap.get(field) != value for field, value in reported.items())
    recap.update(reported)
    return moved


def _the_recap_of(session: Dict[str, Any], recaps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The recap of one session, which a current session does not have."""
    return next((recap for recap in recaps
                 if recap.get("session_id") == session.get("session_id")), None)


def settled(standing: AsTheRecordStands) -> int:
    """Let every drug-side-effect query in one record ask rather than present, in place.

    Args:
        standing: The record, its patient, their visits and their recaps, corrected in place.

    Returns:
        How many conversations were recast.
    """
    tier = facility_tier_for(standing.patient, standing.encounters)
    recast = 0
    for session in standing.record.get("sessions") or []:
        queries = [segment for segment in session.get("segments") or []
                   if it_is_presented_as_a_new_case(segment)]
        site = BookingSite(standing.patient, session, tier)
        for segment in queries:
            asked_rather_than_presented(
                segment, AsTheQuerySits(standing.patient, site, standing.record, session))
        recap = _the_recap_of(session, standing.recaps) if queries else None
        if recap is not None and len(session.get("segments") or []) == 1:
            the_recap_of_one_conversation_following(session, recap)
        recast += len(queries)
    return recast


def _cohort(cohort: tuple, recaps: Dict[str, Any], dry_run: bool) -> int:
    """Let one cohort's drug-side-effect queries ask rather than present."""
    patients_file, emr_file, seed_file = cohort
    patients = read(DATA_DIR / patients_file)
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    recast = sum(settled(AsTheRecordStands(patient, emr.get(patient["mrn_no"]) or [],
                                           seeds.get(patient["mrn_no"]) or {},
                                           recaps.get(patient["mrn_no"]) or []))
                 for patient in patients)
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return recast


def main() -> None:
    """Let every drug-side-effect query in both cohorts ask rather than present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report without writing.")
    arguments = parser.parse_args()
    recaps = read(DATA_DIR / THE_RECAPS)
    recast = sum(_cohort(cohort, recaps, arguments.dry_run) for cohort in COHORT_FILES)
    if not arguments.dry_run:
        write(DATA_DIR / THE_RECAPS, recaps)
    print(f"Queries read as presentations: {recast}")


if __name__ == "__main__":
    main()
