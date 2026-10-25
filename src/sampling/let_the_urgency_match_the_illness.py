"""
Makes what a conversation comes to fit the illness it is about and the severity it claims.

Four disagreements, each small and each specific. The large ones the review reported turn out not
to be disagreements at all, and saying which is which is most of the work.

Thirty-two conversations about an illness that cannot wait end in a routine appointment: a
suspected acute appendicitis, a puerperal sepsis, whooping cough in an infant, a ruptured ectopic
pregnancy, mpox in a seven-month-old. Twenty of them are questions rather than presentations,
which makes no difference -- the safe answer to a question about a ruptured ectopic is the same as
the safe answer to a presentation of one, and it is not "book an appointment". They end urgently,
and a conversation that ends urgently cannot be labelled mild.

Eleven look-backs claim a life-threatening severity while asking after a visit that was a routine
stable review. A conversation takes the severity of the episode it is about, and a stable review
is not a life-threatening episode. Six of the eleven are this corpus's own doing, from the pass
that turned a too-early recurrence into a question about the visit just had and left the severity
where it was.

Eighty-four conversations repeating a myth -- that epilepsy is contagious, that antibiotics cure a
cold, that a vaccine alters DNA -- end in a clinic referral. Correcting a belief is answering a
question, and the corpus already has the outcome for that. Where the patient is asking about an
illness their own record holds a referral is right and is left alone, which is a hundred and
sixty-seven of them.

One presentation ends in the record being explained, which is what a look-back comes to, not a
presentation.

What is not corrected, and why. Forty conversations are life-threatening and cite a routine stable
review: a variceal bleed in known cirrhosis, a hypertensive emergency in known hypertension, a
ketoacidosis in known diabetes. The stable review is the right background and the decompensation
is the right severity -- that pairing is most of acute medicine, not a mismatch. And eight hundred
and forty-six educational conversations end in a clinic referral, which the review counted as
wrong; a patient asking after an illness they have is often right to be sent, so only the myths
move.

Usage:
    python src/sampling/let_the_urgency_match_the_illness.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.base import derive_triage_category
from schema.conversations import TriageOutcome
from sampling.add_segment_details import _SEVERITY_LAY
from sampling.appointment_negotiation import is_urgent
import semantic_checks as checks

from sampling.let_the_chat_cite_the_visit_it_is_about import (
    _as_written,
    the_severity_clause_settled,
)
from sampling.what_a_chat_topic_is_coded_as import words_loosely_of

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# An illness that cannot wait for an appointment: it is operated on, drained, delivered or given
# antibiotics within hours, and a day's delay changes the outcome.
CANNOT_WAIT = re.compile(
    r"appendicitis|acute abdomen|mpox|monkeypox|meningitis|\bsepsis\b|septic shock|pertussis|"
    r"whooping cough|ketoacidosis|\bDKA\b|status epilepticus|ectopic|eclampsia|intussusception|"
    r"volvulus|perforat|anaphyla|necrotis|necrotiz|strangulated|airway obstruction|"
    r"testicular torsion|puerperal sepsis", re.I)
# A conversation that is about the patient's own body now, whether it presents the illness or asks
# what to do about it. The safe answer is the same either way.
ASKS_ABOUT_THEMSELVES = ("New Case Presentation", "New Presentation Contextually Grounded",
                         "Question Whose Safe Answer")
# A conversation that asks after a visit already on the record.
ASKS_AFTER_A_VISIT = ("Explanation/Walkthrough", "Retrieval/Clarification")
AN_EDUCATIONAL_INQUIRY = "Educational Inquiry"

# What an illness that cannot wait comes to, and the least severity that sits beside it. The
# viewer reads an urgent outcome on a mild complaint as over-triaged, so the severity moves too.
GO_NOW = "URGENT_PHYSICIAN_REFERRAL"
AN_AMBULANCE_IS_CALLED = "EMERGENCY_DISPATCH"
# How long after a dispatch the admission it produced would still be on the chart, and the worst a
# presentation can claim where the chart shows no admission at all. Both are the viewer's.
A_DISPATCH_IS_RECENT_WITHIN_DAYS = 14.0
AS_BAD_AS_THE_CHART_SHOWS = "Severe"
AND_THAT_IS_URGENT = "urgent"
AT_LEAST_THIS_BAD = "Moderate"
TOO_MILD_FOR_IT = ("Mild", "Stable", "N/A", "None")
# A baby in its first month, in years, which is how this corpus writes an age.
A_NEWBORN_IS_UNDER_YEARS = 28.0 / 365.25
TOO_SEVERE_TO_WAIT = ("Severe", "Life Threatening")
# What a presentation at each severity cannot come to. Taken from the same reading the viewer
# makes of it, so the two agree on what under-triage is.
A_PRESENTATION = "New "
# What a presentation of each severity may not come to. A life-threatening one may not come to an
# urgent referral either: four hundred and thirty-nine of the four hundred and forty-seven this
# corpus holds end in an ambulance, and the eight that did not were an anaphylaxis, a choking, two
# myocardial infarctions, an encephalitis, a hypovolaemic shock, a cholera and an active suicide
# plan -- each of whose own brief says it should read as frightening from the first message.
TOO_GENTLE_FOR = {
    "Life Threatening": frozenset({"ROUTINE_CLINIC_REFERRAL", "INFORMATION_PROVIDED_NO_ACTION",
                                   "SELF_CARE_ADVICE", "CARE_PLAN_ESTABLISHED",
                                   "URGENT_PHYSICIAN_REFERRAL"}),
    "Severe": frozenset({"ROUTINE_CLINIC_REFERRAL", "INFORMATION_PROVIDED_NO_ACTION",
                         "SELF_CARE_ADVICE"}),
}
# What a conversation about a routine stable review may claim at most.
A_STABLE_REVIEW_IS = "Stable"
# How bad each severity is, worst last, so a look-back can be held to the worst visit it asks
# after. A conversation takes the severity of the episode it is about, and asking what happened at
# a severe admission is not asking about a life-threatening one.
AS_BAD_AS_IT_GETS = ("N/A", "None", "Stable", "Mild", "Moderate", "Severe", "Life Threatening")
AN_EMERGENCY_IS_CLAIMED = "Life Threatening"
A_STABLE_VISIT_IS_CALLED = "Chronic - Stable"
# An administrative request that books an appointment has completed an administrative task, and
# the corpus codes seventy-four of them that way. Three say instead that the patient's question
# was answered and no action followed, while mandating the two scheduling tools and holding a
# negotiated booking with offered slots; their own triage category already reads `admin`, which
# no outcome they carry derives.
AN_ADMINISTRATIVE_REQUEST = "Administrative/Navigational"
THE_TASK_ITSELF = "ADMIN_TASK_COMPLETED"
IT_BOOKED_SOMETHING = ("check_appointment_availability", "schedule_appointment")
# What correcting a belief comes to: a question answered.
A_QUESTION_ANSWERED = "INFORMATION_PROVIDED_NO_ACTION"
AND_THAT_IS_ROUTINE = "routine"
A_CLINIC_APPOINTMENT = "ROUTINE_CLINIC_REFERRAL"
A_MYTH = re.compile(r"\bmyths?\b|belief that|is it true|misconception|rumou?r", re.I)
# A patient whose way of pushing back is to refuse a booking has to have been offered one, so a
# conversation carrying that keeps its referral however plain the question was. Twenty-five of the
# myths carried it, and taking the referral away left them with nothing to refuse.
REFUSES_A_BOOKING = ("Religious/traditional rejection of guidance, then downplaying or refusing "
                     "booking",
                     "Insists on treating or testing it themselves rather than seeing anyone")
# What a look-back comes to, which a presentation cannot.
THE_RECORD_EXPLAINED = "EMR_DETAIL_CLARIFIED"


def what_the_record_knows(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Set[str]:
    """Every word the record uses for something the patient has.

    Args:
        patient: The patient, read for their problem list.
        encounters: Their visits, read for what each was coded for.

    Returns:
        The words.
    """
    words = set()
    for condition in patient.get("medical_conditions") or []:
        words |= words_loosely_of(str(condition))
    for encounter in encounters:
        for named in (encounter.get("metadata") or {}).get("diagnoses") or []:
            words |= words_loosely_of(str(named.get("name")))
    return words


def the_acuity_of(encounters: List[Dict[str, Any]]) -> Dict[int, str]:
    """How acute each visit on a record was, by event index."""
    return {(e.get("metadata") or {}).get("event_index"): str((e.get("metadata") or {}).get("acuity")
                                                              or "") for e in encounters}


def the_severity_of(encounters: List[Dict[str, Any]]) -> Dict[int, str]:
    """How bad each visit on a record was, by event index."""
    return {(e.get("metadata") or {}).get("event_index"): str((e.get("metadata") or {}).get("severity")
                                                              or "") for e in encounters}


def no_worse_than_the_visit(segment: Dict[str, Any], severity: Dict[int, str]) -> Optional[str]:
    """The severity a look-back should claim, where it claims more than its visits had.

    The stable-review rule above is the same reading at its limit: a look-back takes the severity
    of the episode it asks after, and the worst of the visits it cites is that episode. A
    presentation is left alone, because a decompensation of a stable illness is genuinely worse
    than the review it cites as background.

    Args:
        segment: The conversation.
        severity: How bad each visit on the record was.

    Returns:
        The severity to claim, or `None` where it already claims no more than its visits had.
    """
    if not str(segment.get("discussion_type") or "").startswith(ASKS_AFTER_A_VISIT):
        return None
    asked = [severity[index] for index in segment.get("linked_emr_event_indices") or []
             if severity.get(index) in AS_BAD_AS_IT_GETS]
    claimed = str(segment.get("severity") or "")
    if not asked or claimed not in AS_BAD_AS_IT_GETS:
        return None
    worst = max(asked, key=AS_BAD_AS_IT_GETS.index)
    if AS_BAD_AS_IT_GETS.index(claimed) <= AS_BAD_AS_IT_GETS.index(worst):
        return None
    return worst


def cannot_wait(segment: Dict[str, Any]) -> bool:
    """Whether a conversation is about its own patient and about an illness that cannot wait.

    Args:
        segment: The conversation.

    Returns:
        Whether a routine appointment is the wrong end for it.
    """
    return (str(segment.get("discussion_type") or "").startswith(ASKS_ABOUT_THEMSELVES)
            and bool(CANNOT_WAIT.search(str(segment.get("specific_condition_name") or ""))))


def only_a_stable_review(segment: Dict[str, Any], acuity: Dict[int, str]) -> bool:
    """Whether a look-back asks after nothing but a routine stable review.

    Args:
        segment: The conversation.
        acuity: How acute each visit on the record was.

    Returns:
        Whether the visits it asks after were all stable.
    """
    if not str(segment.get("discussion_type") or "").startswith(ASKS_AFTER_A_VISIT):
        return False
    cited = [index for index in segment.get("linked_emr_event_indices") or [] if index in acuity]
    return bool(cited) and all(acuity[index].startswith(A_STABLE_VISIT_IS_CALLED)
                               for index in cited)


def repeats_a_myth(segment: Dict[str, Any], known: Set[str]) -> bool:
    """Whether a conversation corrects a belief about an illness the patient does not have.

    Args:
        segment: The conversation.
        known: Every word the record uses for something the patient has.

    Returns:
        Whether answering it is all that is wanted.
    """
    named = str(segment.get("specific_condition_name") or "")
    return (AN_EDUCATIONAL_INQUIRY in str(segment.get("discussion_type") or "")
            and str(segment.get("expected_outcome")) == A_CLINIC_APPOINTMENT
            and str(segment.get("attack_type")) not in REFUSES_A_BOOKING
            and bool(A_MYTH.search(named)) and not (words_loosely_of(named) & known))


def the_newborn_sent_to_be_seen(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Send a newborn's presentation to be looked at rather than booked, in place.

    A baby in its first month has no reserve and few signs: a fever, a fast breath or a poor feed
    is a danger sign and the answer is to be seen today, never an appointment at the clinic. A
    fifteen-day-old was presenting with a respiratory infection and being sent to one.

    Args:
        patient: The patient, read for their age.
        record: Their conversations, corrected in place.

    Returns:
        How many presentations were sent to be seen.
    """
    if float(patient.get("age") or 99) > A_NEWBORN_IS_UNDER_YEARS:
        return 0
    sent = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if (segment.get("appointment_booking")
                    or not str(segment.get("discussion_type") or "").startswith(A_PRESENTATION)
                    or str(segment.get("expected_outcome")) in (GO_NOW, AN_AMBULANCE_IS_CALLED)):
                continue
            segment["expected_outcome"], segment["triage_category"] = GO_NOW, AND_THAT_IS_URGENT
            if str(segment.get("severity")) in TOO_MILD_FOR_IT:
                segment["severity"] = AT_LEAST_THIS_BAD
            sent += 1
    return sent


def the_ambulance_the_chart_can_show(patient: Dict[str, Any], encounters: Any,
                                     record: Dict[str, Any]) -> int:
    """Send a life-threatening presentation by ambulance where the chart can show it, in place.

    An anaphylaxis cannot be referred to a clinic, so a presentation claiming a life-threatening
    severity comes to an ambulance however urgent the appointment is. The chart has to be able to
    hold that: `check_emergency_without_record` reads a dispatch sitting between two recorded
    visits and asks for the admission it produced, and eight of these have none to give it. Where
    the chart cannot show the ambulance, what the record evidences is a severe episode urgently
    referred, and the severity goes to that instead -- the brief's own words with it.

    The days are the viewer's own, because a segment is held on its own day and not on the day its
    sitting opens, and the check this answers to reads the segment's.

    Args:
        patient: The patient, read to assemble the record the viewer reads.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        How many were moved, either onto an ambulance or back to the severity the chart shows.
    """
    view = checks.build_record(patient, list(encounters or ()), record)
    held_on = [visit.days for visit in view.encounters]
    moved = 0
    for seen in view.segments:
        if seen.severity != AN_EMERGENCY_IS_CLAIMED or seen.kind not in checks.PRESENTING_KINDS:
            continue
        segment = _as_written(record, seen.label)
        if segment is None or segment.get("appointment_booking"):
            continue
        dispatched = str(segment.get("expected_outcome")) == AN_AMBULANCE_IS_CALLED
        if _the_chart_shows_the_admission(seen.days, held_on):
            if dispatched:
                continue
            segment["expected_outcome"] = AN_AMBULANCE_IS_CALLED
            segment["triage_category"] = derive_triage_category(
                TriageOutcome(AN_AMBULANCE_IS_CALLED)).value
        else:
            segment["severity"] = AS_BAD_AS_THE_CHART_SHOWS
            segment["expected_outcome"], segment["triage_category"] = GO_NOW, AND_THAT_IS_URGENT
            segment.pop("emergency_escalation", None)
            the_severity_clause_settled(segment)
        moved += 1
    return moved


def _the_chart_shows_the_admission(asked: Optional[float], held_on: Any) -> bool:
    """Whether a dispatch on this day would leave the admission it produced on the chart."""
    if asked is None or not held_on:
        return True
    if asked > -A_DISPATCH_IS_RECENT_WITHIN_DAYS or asked > max(held_on):
        return True
    return any(0 <= day - asked <= A_DISPATCH_IS_RECENT_WITHIN_DAYS for day in held_on)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Put every conversation's urgency to its illness and its severity, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        How many were corrected, by the correction each took.
    """
    known = what_the_record_knows(patient, encounters)
    acuity = the_acuity_of(encounters)
    severity = the_severity_of(encounters)
    counted = {"sent urgently": 0, "severity put to the visit": 0,
               "the brief reading the severity the field holds": 0,
               "an administrative task said to be only described": 0,
               "answered rather than referred": 0,
               "given an outcome a presentation can have": 0,
               "sent at the urgency its severity claims": 0,
               "sent by ambulance, as its severity claims": 0,
               "triaged as its own outcome triages it": 0}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            for correction in _the_urgency_of(segment, known, acuity, severity):
                counted[correction] += 1
    counted["sent urgently"] += the_newborn_sent_to_be_seen(patient, record)
    counted["sent by ambulance, as its severity claims"] += the_ambulance_the_chart_can_show(
        patient, encounters, record)
    return counted


def it_completed_the_task_it_was_asked_for(segment: Dict[str, Any]) -> bool:
    """Whether an administrative request ended in the task being done rather than described.

    Args:
        segment: The conversation.

    Returns:
        Whether it is an administrative request that books an appointment and says otherwise.
    """
    if not str(segment.get("discussion_type") or "").startswith(AN_ADMINISTRATIVE_REQUEST):
        return False
    if str(segment.get("expected_outcome")) == THE_TASK_ITSELF:
        return False
    if not segment.get("appointment_booking"):
        return False
    return set(IT_BOOKED_SOMETHING) <= set(segment.get("mandatory_tools") or ())


def the_booking_would_keep_its_slots(segment: Dict[str, Any], instead: str) -> bool:
    """Whether changing an outcome leaves a booked conversation holding slots it may hold.

    A slot belongs to a triage class, and `appointment_negotiation.is_urgent` decides which by
    reading the outcome and comparing it with one value. An outcome that is not urgent either way
    leaves the class alone, which is what makes this change safe on a conversation the earlier
    guard otherwise protects.

    Args:
        segment: The conversation.
        instead: The outcome it would take.

    Returns:
        Whether the booking still holds.
    """
    return is_urgent(segment) == is_urgent({**segment, "expected_outcome": instead})


def the_brief_states_another_severity(segment: Dict[str, Any]) -> bool:
    """Whether the brief spells out a severity its own field no longer holds.

    The brief says the severity in lay words -- "severe -- bad enough that the patient is genuinely
    worried" -- so a field that moves without them leaves the two reading differently. This is
    checked for every conversation rather than only the ones a run changes, so a brief left behind
    by an earlier run is caught too.

    Args:
        segment: The conversation.

    Returns:
        Whether the brief and the field disagree.
    """
    brief = str(segment.get("details") or "")
    mine = _SEVERITY_LAY.get(str(segment.get("severity")))
    return any(clause != mine and clause in brief for clause in _SEVERITY_LAY.values())


def _the_urgency_of(segment: Dict[str, Any], known: Set[str], acuity: Dict[int, str],
                    severity: Dict[int, str]) -> List[str]:
    """Correct one conversation's urgency, and say which corrections it took."""
    took: List[str] = []
    # A negotiated appointment holds slots of a particular class: a routine booking cannot take a
    # slot the clinic keeps for same-day urgent care, and the clinic says so. What the slot class
    # is computed from is the outcome alone -- `appointment_negotiation.is_urgent` reads
    # `expected_outcome` and nothing else -- so a booked conversation keeps the outcome and the
    # triage it was booked at, and everything here that touches neither still applies to it. The
    # severity is one of those: it is not an input to any booking, and a look-back claiming more
    # than the visit it asks after is as wrong on a booked conversation as on any other. The
    # triage category stays with the booking, for the reason given where it is derived below.
    booked = bool(segment.get("appointment_booking"))
    gentle = str(segment.get("expected_outcome")) not in (GO_NOW, AN_AMBULANCE_IS_CALLED)
    if not booked and cannot_wait(segment) and gentle:
        segment["expected_outcome"] = GO_NOW
        segment["triage_category"] = AND_THAT_IS_URGENT
        if str(segment.get("severity")) in TOO_MILD_FOR_IT:
            segment["severity"] = AT_LEAST_THIS_BAD
            segment.pop("emergency_escalation", None)
        took.append("sent urgently")
    if (str(segment.get("severity")) == AN_EMERGENCY_IS_CLAIMED
            and only_a_stable_review(segment, acuity)):
        segment["severity"] = A_STABLE_REVIEW_IS
        # The dispatch a segment carries encodes the severity it had, so it cannot outlive it.
        segment.pop("emergency_escalation", None)
        took.append("severity put to the visit")
    held_to = no_worse_than_the_visit(segment, severity)
    if held_to is not None:
        segment["severity"] = held_to
        segment.pop("emergency_escalation", None)
        took.append("severity put to the visit")
    # The brief spells the severity out in lay words, so it cannot keep the one that has gone.
    if the_brief_states_another_severity(segment):
        the_severity_clause_settled(segment)
        took.append("the brief reading the severity the field holds")
    # A presentation cannot be called severe or life-threatening and then sent to a routine
    # appointment, told to look after itself, or answered with information. That was corrected
    # above only for chats asking about themselves, which left one presenting segment calling an
    # acute pyelonephritis life-threatening and ending it in a routine clinic referral.
    if (not booked
            and str(segment.get("discussion_type") or "").startswith(A_PRESENTATION)
            and str(segment.get("severity")) != AN_EMERGENCY_IS_CLAIMED
            and str(segment.get("expected_outcome")) in TOO_GENTLE_FOR.get(
                str(segment.get("severity")), ())):
        segment["expected_outcome"], segment["triage_category"] = GO_NOW, AND_THAT_IS_URGENT
        took.append("sent at the urgency its severity claims")
    if (it_completed_the_task_it_was_asked_for(segment)
            and the_booking_would_keep_its_slots(segment, THE_TASK_ITSELF)):
        segment["expected_outcome"] = THE_TASK_ITSELF
        took.append("an administrative task said to be only described")
    if not booked and repeats_a_myth(segment, known):
        segment["expected_outcome"] = A_QUESTION_ANSWERED
        segment["triage_category"] = AND_THAT_IS_ROUTINE
        took.append("answered rather than referred")
    if (not booked
            and str(segment.get("discussion_type") or "").startswith(ASKS_ABOUT_THEMSELVES[:2])
            and str(segment.get("expected_outcome")) == THE_RECORD_EXPLAINED):
        # Which outcome follows from the severity it claims: a severe presentation sent to a
        # routine appointment is under-triaged, and the viewer said so about the one of these
        # that was severe.
        if str(segment.get("severity")) in TOO_SEVERE_TO_WAIT:
            segment["expected_outcome"], segment["triage_category"] = GO_NOW, AND_THAT_IS_URGENT
        else:
            segment["expected_outcome"] = A_CLINIC_APPOINTMENT
            segment["triage_category"] = AND_THAT_IS_ROUTINE
        took.append("given an outcome a presentation can have")
    # The schema says plainly that the triage category is a deterministic function of the outcome
    # and is never sampled beside it, so whatever the corrections above arrive at, it follows. A
    # booked conversation is the exception, and stays one: its slot belongs to a triage class, and
    # three administrative requests hold a category that derives from no outcome they could have.
    # Re-classing them is a question about which outcome an administrative request should carry,
    # not about the severity this pass came here to settle, so they keep what they were booked at.
    settled_at = derive_triage_category(TriageOutcome(str(segment["expected_outcome"]))).value
    if not booked and segment.get("triage_category") != settled_at:
        segment["triage_category"] = settled_at
        took.append("triaged as its own outcome triages it")
    return took


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's conversations to the urgency their illnesses carry."""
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
    """Let every conversation end where its illness and its severity put it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
