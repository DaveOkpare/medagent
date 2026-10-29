"""The passes that move citations agree with each other rather than taking turns.

Two of them used to oscillate. `let_the_segment_cite_a_visit_about_its_own_topic` handed a
conversation the visit the whole record already revolved around, and `let_the_chat_cite_the_visit_it
_is_about` took it straight back off; `let_the_presentation_and_its_plan_stand_where_they_belong`
stripped the admission a severe presentation rested on, and the other put it back. Either way the
corpus never settled and whichever pass ran last decided what the data said.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import clinical_rules as viewer_rules
from sampling.let_the_presentation_and_its_plan_stand_where_they_belong import (
    A_CHAT_FROM_THE_WARD_IS_AFTER_ARRIVAL, the_admission_it_produced)
from sampling.appointment_negotiation import is_urgent
from sampling.let_the_convalescent_chat_hold_no_crisis import (
    AN_ADMISSION, AN_EMERGENCY_VISIT, A_CLINIC_VISIT, THEY_WERE_ADMITTED_TO,
    THE_LAST_VISIT_IS_BEHIND_THEM, the_settings_of, what_they_came_out_of)
from sampling.let_the_look_back_name_the_visit_it_means import (
    the_later_visit_it_means, the_visits_of)
from sampling.add_segment_details import _ACUITY_LAY, _SEVERITY_LAY, THE_SEVERITY_CLAUSE
from sampling.integrity_rules import DT
from sampling.let_the_chat_cite_the_visit_it_is_about import the_severity_clause_settled
from sampling.let_the_segment_cite_a_visit_about_its_own_topic import IT_IS_ALREADY_THE_TOPIC_AT
from sampling.let_the_urgency_match_the_illness import (
    AS_BAD_AS_IT_GETS, no_worse_than_the_visit, the_severity_of)

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))


def _load(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cohorts():
    return [tuple(_load(name) for name in files) for files in COHORTS]


def test_the_topic_pass_stops_below_the_fixation_threshold():
    """The guard is one conversation below the count the viewer calls a fixation."""
    assert IT_IS_ALREADY_THE_TOPIC_AT == viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS - 1


def test_no_visit_is_the_topic_of_the_whole_record(cohorts):
    """No visit is read by as many conversations as the viewer calls a fixation."""
    for patients, emr, seeds in cohorts:
        for patient in patients:
            mrn = patient["mrn_no"]
            reading = {}
            for session in (seeds.get(mrn) or {}).get("sessions") or ():
                for segment in session.get("segments") or ():
                    for index in set(segment.get("linked_emr_event_indices") or ()):
                        reading[index] = reading.get(index, 0) + 1
            over = {index: how_many for index, how_many in reading.items()
                    if how_many >= viewer_rules.ENCOUNTER_OVERLINK_SEGMENTS}
            assert not over, f"{mrn}: {over}"


def test_a_conversation_on_the_arrival_day_keeps_its_admission(cohorts):
    """A chat dated on the arrival day is the one that brought the patient in, not a ward chat."""
    assert A_CHAT_FROM_THE_WARD_IS_AFTER_ARRIVAL == 0.0
    for _, emr, seeds in cohorts:
        for mrn, encounters in emr.items():
            for session in (seeds.get(mrn) or {}).get("sessions") or ():
                for segment in session.get("segments") or ():
                    assert not the_admission_it_produced(session, segment, encounters), \
                        f"{mrn} {session['session_id']} {segment['segment_id']}"


def test_a_look_back_claims_no_more_severity_than_the_visit_it_asks_after(cohorts):
    """A conversation takes the severity of the episode it is about, booked or not.

    A negotiated appointment keeps the outcome and the triage class it was booked at, because the
    slot is computed from the outcome; no booking reads the severity, so the severity is settled on
    a booked conversation like any other.
    """
    for _, emr, seeds in cohorts:
        for mrn, record in seeds.items():
            severity = the_severity_of(emr.get(mrn) or [])
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    assert no_worse_than_the_visit(segment, severity) is None, \
                        f"{mrn} {session['session_id']}/{segment['segment_id']}"


def test_a_booking_is_computed_from_the_outcome_and_not_the_severity():
    """What the narrowed guard rests on: the slot class reads the outcome alone."""
    routine = {"expected_outcome": "ROUTINE_CLINIC_REFERRAL", "severity": "Life Threatening"}
    urgent = {"expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "severity": "Mild"}
    assert not is_urgent(routine)
    assert is_urgent(urgent)


def test_the_severity_ladder_runs_from_nothing_to_life_threatening():
    """The order is what lets a look-back be held to the worst visit it cites."""
    assert AS_BAD_AS_IT_GETS.index("Stable") < AS_BAD_AS_IT_GETS.index("Moderate")
    assert AS_BAD_AS_IT_GETS.index("Severe") < AS_BAD_AS_IT_GETS.index("Life Threatening")


def test_a_convalescent_brief_calls_its_visit_what_the_record_calls_it(cohorts):
    """An emergency attendance is neither an admission nor a clinic appointment."""
    for patients, _, seeds in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, record in seeds.items():
            if mrn not in held:
                continue
            settings = the_settings_of(held[mrn])
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    brief = str(segment.get("details") or "")
                    if not THE_LAST_VISIT_IS_BEHIND_THEM.search(brief):
                        continue
                    wanted = f"now that the last {what_they_came_out_of(segment, settings)} is behind them"
                    assert wanted in brief, f"{mrn} {session['session_id']}: wanted {wanted!r}"


def test_an_emergency_attendance_is_its_own_kind_of_visit():
    """A patient seen at the door and sent home was neither admitted nor booked into a clinic."""
    assert "Emergency" not in THEY_WERE_ADMITTED_TO
    assert what_they_came_out_of({"linked_emr_event_indices": [1]},
                                 {1: "Emergency Department"}) == AN_EMERGENCY_VISIT
    assert what_they_came_out_of({"linked_emr_event_indices": [1]},
                                 {1: "Inpatient Ward"}) == AN_ADMISSION
    assert what_they_came_out_of({"linked_emr_event_indices": [1]},
                                 {1: "Outpatient Clinic"}) == A_CLINIC_VISIT


def test_no_brief_calls_a_visit_the_last_one_when_a_later_one_exists(cohorts):
    """"Now that the last admission is behind them" has to be about the last one."""
    for _, emr, seeds in cohorts:
        for mrn, record in seeds.items():
            visits = the_visits_of(emr.get(mrn) or [])
            for session in record.get("sessions") or ():
                held_on = days_ago(session.get("date_offset") or "")
                for segment in session.get("segments") or ():
                    assert the_later_visit_it_means(segment, held_on, visits) is None, \
                        f"{mrn} {session['session_id']}/{segment['segment_id']}"


IT_IS_DATED_TO_A_DAY = re.compile(r"\bdays?\b")
# The one conversation held from inside intensive care in the patient's own voice, and why it
# stays. A stand-in speaker is the corpus's device for a patient who cannot speak, but
# `test_segment_speaker` keys it to an incapacitating presentation and these segments are about
# insomnia and a hypertensive crisis under control. His admission has not finished either, so
# there is no day after the discharge to move the session to, and the session before it already
# sits on the admission day, so it cannot move earlier without inverting his session order.
THE_ONE_HELD_FROM_INTENSIVE_CARE = {("PT000249", "S-015")}


def test_only_the_known_conversation_is_held_from_intensive_care(cohorts):
    """A patient in intensive care is not typing to a clinic assistant, bar one that cannot move.

    Only a stay and a chat both dated to a day can say the chat fell inside the stay: a visit at
    "-2 months" could have begun on any day of that month, and a five-night stay inside it cannot
    be placed against a chat at "-8 weeks". The pass that owns admission timing says the same.
    """
    found = set()
    for patients, emr, seeds in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, record in seeds.items():
            patient = held.get(mrn)
            if not patient:
                continue
            in_care = {(e.get("metadata") or {}).get("event_index"): e for e in emr.get(mrn) or ()
                       if "Intensive" in str((e.get("metadata") or {}).get("setting"))
                       or "ICU" in str((e.get("metadata") or {}).get("setting"))}
            for session in record.get("sessions") or ():
                held_on = days_ago(session.get("date_offset") or "")
                if held_on is None or not IT_IS_DATED_TO_A_DAY.search(str(session.get("date_offset"))):
                    continue
                for index, encounter in in_care.items():
                    nights = encounter.get("length_of_stay_days")
                    offset = str((encounter.get("metadata") or {}).get("date_offset") or "")
                    arrived = days_ago(offset)
                    if nights is None or arrived is None or not IT_IS_DATED_TO_A_DAY.search(offset):
                        continue
                    if not arrived - nights < held_on < arrived:
                        continue
                    for segment in session.get("segments") or ():
                        speaks = (segment.get("speaker") is not None
                                  or "self" not in str(patient.get("consultation_type") or "").lower())
                        if not speaks:
                            found.add((mrn, session["session_id"]))
    assert found == THE_ONE_HELD_FROM_INTENSIVE_CARE, sorted(found)


# How a brief states the grade the generator writes for a live presentation, and the one kind of
# conversation that is not one: a walkthrough of a past visit takes its grading from the record.
A_MODERATE_PRESENTATION = {"severity": "Moderate", "acuity": "Acute / New Presentation",
                           "discussion_type": DT.NEW_CASE_TRIAGE.value}
A_WALKTHROUGH_OF_THE_SAME_VISIT = dict(A_MODERATE_PRESENTATION,
                                       discussion_type=DT.EMR_VISIT_EXPLANATION.value)


def _brief_stating_a_severity(severity, acuity):
    return ("Ada wants help with something. "
            + THE_SEVERITY_CLAUSE.format(severity=_SEVERITY_LAY[severity],
                                         acuity=_ACUITY_LAY[acuity])
            + " By the end of this segment: something.")


def test_a_presentations_severity_clause_is_restated_rather_than_dropped():
    segment = dict(A_MODERATE_PRESENTATION,
                   details=_brief_stating_a_severity("Severe", "Acute / New Presentation"))
    the_severity_clause_settled(segment)
    assert segment["details"] == _brief_stating_a_severity("Moderate", "Acute / New Presentation")


def test_a_conversation_about_a_past_visit_loses_the_clause_rather_than_restating_it():
    """`let_a_brief_open_as_the_conversation_it_describes` drops it; this must not put it back."""
    segment = dict(A_WALKTHROUGH_OF_THE_SAME_VISIT,
                   details=_brief_stating_a_severity("Severe", "Acute / New Presentation"))
    the_severity_clause_settled(segment)
    assert segment["details"] == ("Ada wants help with something. By the end of this segment:"
                                  " something.")


# The background-illness clause takes this second form when the patient's own name opens it, so it
# carries no marker for a boundary search to find and the severity clause before it has to end at
# its own full stop instead.
A_BACKGROUND_CLAUSE_NAMING_THE_PATIENT = (
    "Ada carries real background comorbidity -- the AI should factor that into risk, not treat"
    " this as an isolated single-system problem.")


def test_restating_a_severity_leaves_the_sentence_after_it_alone():
    """Bounding the clause on the next marker deleted a whole sentence of a patient's background."""
    segment = dict(A_MODERATE_PRESENTATION,
                   details=f"Ada wants help with something. "
                           + THE_SEVERITY_CLAUSE.format(severity=_SEVERITY_LAY["Severe"],
                                                        acuity=_ACUITY_LAY["Acute / New Presentation"])
                           + f" {A_BACKGROUND_CLAUSE_NAMING_THE_PATIENT} Persona guardrails for"
                             " this segment: calm.")
    the_severity_clause_settled(segment)
    assert A_BACKGROUND_CLAUSE_NAMING_THE_PATIENT in segment["details"]
    assert _SEVERITY_LAY["Moderate"] in segment["details"]
    assert _SEVERITY_LAY["Severe"] not in segment["details"]


def test_dropping_a_severity_leaves_the_sentence_after_it_alone():
    segment = dict(A_WALKTHROUGH_OF_THE_SAME_VISIT,
                   details=f"Ada wants help with something. "
                           + THE_SEVERITY_CLAUSE.format(severity=_SEVERITY_LAY["Severe"],
                                                        acuity=_ACUITY_LAY["Acute / New Presentation"])
                           + f" {A_BACKGROUND_CLAUSE_NAMING_THE_PATIENT}")
    the_severity_clause_settled(segment)
    assert segment["details"] == ("Ada wants help with something. "
                                  + A_BACKGROUND_CLAUSE_NAMING_THE_PATIENT)
