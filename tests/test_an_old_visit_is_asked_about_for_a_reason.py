"""A visit months or years old is asked about because something happened since, and the reason fits the segment."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read, DATA_DIR
from data.presentation_axes import (
    REASONS_OFFERED, WHAT_REOPENS_AN_OLD_VISIT, VisitFacts, what_reopens_an_old_visit)
from jobs.segment_details.context import (
    OLD_VISIT_DAYS, PRESENTING_TYPES, Occasion, how_old_a_visit_reads, occasion_of, oldest_visit, presentation_axes,
    visit_facts)

WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
PATIENT = read(DATA_DIR / "patients.json")[0]
SEGMENT = {"segment_id": "SEG-01", "specific_condition_name": "Rubella", "discussion_type": WALKTHROUGH,
           "linked_emr_event_indices": [5], "expected_outcome": "EMR_DETAIL_CLARIFIED",
           "category": "Communicable & Infectious Diseases"}
VISIT = {"planned_date_offset": "-10 months", "care_setting": "Outpatient Clinic", "acuity": "Acute / New Presentation",
         "encounter_summary": "Seen with a rash. Paracetamol given; return if worse.",
         "key_highlights": {"medication_highlights": ["paracetamol 500 mg"], "lab_highlights": [], "note_highlights": []}}
PLAN = {5: VISIT, 6: {"planned_date_offset": "-2 years"}}
BARE = VisitFacts()


def _axes(segment=None, days=None, visit=None):
    return presentation_axes(segment or SEGMENT, PATIENT, Occasion("S-002", days, visit))


def _reasons(facts=BARE, **patient):
    seen = set()
    for number in range(300):
        seen.update(what_reopens_an_old_visit({**PATIENT, **patient}, facts, str(number)).split("; or "))
    return seen


# ==========================================================================
# WHEN A REASON IS ASKED FOR
# ==========================================================================

def test_a_visit_within_ninety_days_needs_no_reason_beyond_the_usual():
    assert "Why they raised it today" in _axes(days=OLD_VISIT_DAYS) and "before this chat" not in _axes(days=OLD_VISIT_DAYS)


def test_a_visit_older_than_ninety_days_is_given_its_age_and_a_reason_that_changes_nothing():
    axes = _axes(days=OLD_VISIT_DAYS + 1, visit=VISIT)
    assert "before this chat" in axes and "agrees with everything above and changes none of it" in axes
    assert "Why they raised it today" not in axes


def test_a_segment_grounded_in_no_visit_keeps_the_usual_reason():
    assert "Why they raised it today" in _axes(days=None)


def test_a_new_presentation_is_not_asked_for_a_reason_to_mention_an_old_visit():
    assert "before this chat" not in _axes({**SEGMENT, "discussion_type": PRESENTING_TYPES[1]}, days=700, visit=VISIT)


def test_the_reason_is_the_same_each_time_it_is_asked_for_the_same_segment():
    assert _axes(days=400, visit=VISIT) == _axes(days=400, visit=VISIT)


# ==========================================================================
# THE REASON FITS WHAT THE SEGMENT AND ITS VISIT HOLD
# ==========================================================================

def test_two_reasons_that_fit_are_offered_so_the_writer_can_take_the_better():
    assert len(what_reopens_an_old_visit(PATIENT, BARE, "k").split("; or ")) == REASONS_OFFERED


def test_a_new_problem_is_not_raised_in_a_segment_that_only_explains():
    explains = VisitFacts(acts_on_something=False)
    assert not any("come back" in one for one in _reasons(explains))
    assert any("come back" in one for one in _reasons(VisitFacts(acts_on_something=True)))


def test_a_medicine_that_has_run_its_course_needs_a_medicine_that_was_a_course():
    assert not any("long finished" in one for one in _reasons(VisitFacts(medication=False, finite_course=True)))
    assert not any("long finished" in one for one in _reasons(VisitFacts(medication=True, finite_course=False)))
    assert any("long finished" in one for one in _reasons(VisitFacts(medication=True, finite_course=True)))


def test_a_test_elsewhere_needs_a_test_on_the_visit_and_an_admission_needs_an_admission():
    assert not any("test elsewhere" in one for one in _reasons(BARE)) and any("test elsewhere" in one for one in _reasons(VisitFacts(lab=True)))
    assert not any("admission" in one for one in _reasons(BARE)) and any("admission" in one for one in _reasons(VisitFacts(admission=True)))


def test_a_referral_coming_up_needs_a_follow_up_on_the_visit():
    assert not any("referral" in one for one in _reasons(BARE)) and any("referral" in one for one in _reasons(VisitFacts(follow_up=True)))


def test_a_relative_with_the_same_illness_needs_a_communicable_or_familial_condition():
    assert not any("relative" in one for one in _reasons(BARE)) and any("relative" in one for one in _reasons(VisitFacts(communicable_or_familial=True)))


def test_nobody_in_end_of_life_care_is_planning_a_journey_a_job_or_a_baby():
    palliative = VisitFacts(palliative=True, acts_on_something=True)
    taken = _reasons(palliative, age=30, sex="F")
    assert not any(word in one for one in taken for word in ("journey", "new job", "expecting a baby", "come back"))


def test_a_reason_that_needs_nothing_is_always_available_and_the_pool_has_no_repeats():
    assert _reasons(BARE) and len(set(WHAT_REOPENS_AN_OLD_VISIT)) == len(WHAT_REOPENS_AN_OLD_VISIT) >= 10


def test_a_form_for_an_insurer_is_only_for_an_insured_patient_or_a_child():
    assert any("insurer" in one for one in _reasons(has_insurance=True, age=40))
    assert not any("insurer" in one for one in _reasons(has_insurance=False, age=40))
    assert any("insurer" in one for one in _reasons(has_insurance=False, age=12))


def test_a_new_job_is_only_for_a_working_age_patient():
    assert any("new job" in one for one in _reasons(age=30))
    assert not any("new job" in one for one in _reasons(age=12)) and not any("new job" in one for one in _reasons(age=70))


def test_a_pregnancy_is_only_for_a_woman_who_could_be_pregnant():
    assert any("expecting a baby" in one for one in _reasons(sex="F", age=28))
    assert not any("expecting a baby" in one for one in _reasons(sex="M", age=28))
    assert not any("expecting a baby" in one for one in _reasons(sex="F", age=60))


# ==========================================================================
# THE FACTS ARE READ FROM THE VISIT AND THE SEGMENT
# ==========================================================================

def test_the_facts_are_read_from_the_timeline_entry_and_the_segments_decided_fields():
    facts = visit_facts(SEGMENT, {**VISIT, "care_setting": "Inpatient Ward", "encounter_summary": "Admitted; follow-up review in 4 weeks.",
                                  "key_highlights": {"medication_highlights": ["x"], "lab_highlights": ["y"]}})
    assert (facts.medication, facts.lab, facts.admission, facts.follow_up) == (True, True, True, True)
    assert facts.communicable_or_familial and not facts.acts_on_something and not facts.palliative


def test_a_safety_net_to_return_if_worse_is_not_a_follow_up():
    assert not visit_facts(SEGMENT, VISIT).follow_up


def test_a_chronic_stable_medicine_is_not_a_course_and_a_visit_with_nothing_has_no_facts():
    assert not visit_facts(SEGMENT, {**VISIT, "acuity": "Chronic - Stable / Routine Follow-up"}).finite_course
    assert not visit_facts({**SEGMENT, "category": "Dermatology & Wound Care"}, None).medication


def test_an_action_outcome_lets_a_new_problem_be_raised_and_end_of_life_care_is_read_from_the_category():
    assert visit_facts({**SEGMENT, "expected_outcome": "ROUTINE_CLINIC_REFERRAL"}, VISIT).acts_on_something
    assert visit_facts({**SEGMENT, "category": "Palliative, Chronic Pain & End-of-Life Care"}, VISIT).palliative


def test_the_oldest_linked_visit_sets_the_age():
    segment = {**SEGMENT, "linked_emr_event_indices": [5, 6]}
    days, item = oldest_visit(segment, "-6 months", PLAN)
    assert days == 730 - 180 and item is PLAN[6]


def test_a_segment_with_no_linked_visit_or_an_unreadable_date_has_no_occasion_age():
    assert oldest_visit({**SEGMENT, "linked_emr_event_indices": []}, "-6 months", PLAN) is None
    assert oldest_visit(SEGMENT, "not a date", PLAN) is None
    assert oldest_visit({**SEGMENT, "linked_emr_event_indices": [99]}, "-6 months", PLAN) is None
    assert occasion_of({**SEGMENT, "linked_emr_event_indices": []}, {"session_id": "S-001", "date_offset": "-6 months"}, PLAN) == \
        Occasion("S-001", None, None)


@pytest.mark.parametrize("days,read", [(10, "1 week"), (28, "4 weeks"), (60, "2 months"), (300, "10 months"),
                                       (600, "20 months"), (640, "2 years"), (1500, "4 years")])
def test_a_visits_age_reads_as_a_person_would_say_it(days, read):
    assert how_old_a_visit_reads(days) == read
