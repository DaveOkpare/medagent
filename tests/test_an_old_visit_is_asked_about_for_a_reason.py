"""A visit months or years old is asked about because something happened since, and the brief says what."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read, DATA_DIR
from data.presentation_axes import (
    WHAT_REOPENS_AN_OLD_VISIT, _NEEDS_CHILDBEARING_AGE, _NEEDS_INSURANCE, _NEEDS_WORKING_AGE, what_reopens_an_old_visit)
from jobs.segment_details.context import (
    OLD_VISIT_DAYS, PRESENTING_TYPES, Occasion, how_old_a_visit_reads, presentation_axes, visit_age_days)

WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
PATIENT = read(DATA_DIR / "patients.json")[0]
SEGMENT = {"segment_id": "SEG-01", "specific_condition_name": "Rubella", "discussion_type": WALKTHROUGH,
           "linked_emr_event_indices": [5]}
PLAN = {5: {"planned_date_offset": "-10 months"}, 6: {"planned_date_offset": "-2 years"}}


def _axes(segment=None, days=None):
    return presentation_axes(segment or SEGMENT, PATIENT, Occasion("S-002", days))


def test_a_visit_within_ninety_days_needs_no_reason_beyond_the_usual():
    assert "Why they raised it today" in _axes(days=OLD_VISIT_DAYS) and "before this chat" not in _axes(days=OLD_VISIT_DAYS)


def test_a_visit_older_than_ninety_days_is_given_its_age_and_a_reason():
    axes = _axes(days=OLD_VISIT_DAYS + 1)
    assert "before this chat, which needs a reason" in axes and "Why they raised it today" not in axes
    assert "What has brought it back up now:" in axes


def test_a_segment_grounded_in_no_visit_keeps_the_usual_reason():
    assert "Why they raised it today" in _axes(days=None)


def test_a_new_presentation_is_not_asked_for_a_reason_to_mention_an_old_visit():
    segment = {**SEGMENT, "discussion_type": PRESENTING_TYPES[1]}
    assert "before this chat" not in _axes(segment, days=700)


def test_the_reason_is_the_same_each_time_it_is_asked_for_the_same_segment():
    assert _axes(days=400) == _axes(days=400)


def test_the_reason_is_one_the_pool_holds():
    every = set(WHAT_REOPENS_AN_OLD_VISIT) | set(_NEEDS_INSURANCE) | set(_NEEDS_WORKING_AGE) | set(_NEEDS_CHILDBEARING_AGE)
    assert what_reopens_an_old_visit(PATIENT, "PT1", "S-002", "SEG-01", "Rubella") in every


def test_the_pool_is_wider_than_a_neighbours_comment_and_a_new_symptom():
    assert len(WHAT_REOPENS_AN_OLD_VISIT) >= 10 and len(set(WHAT_REOPENS_AN_OLD_VISIT)) == len(WHAT_REOPENS_AN_OLD_VISIT)


def _reasons(**patient):
    seen = set()
    for number in range(400):
        seen.add(what_reopens_an_old_visit({**PATIENT, **patient}, str(number)))
    return seen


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


def test_the_oldest_linked_visit_sets_the_age():
    segment = {**SEGMENT, "linked_emr_event_indices": [5, 6]}
    assert visit_age_days(segment, "-6 months", PLAN) == 730 - 180


def test_a_segment_with_no_linked_visit_or_an_unreadable_date_has_no_age():
    assert visit_age_days({**SEGMENT, "linked_emr_event_indices": []}, "-6 months", PLAN) is None
    assert visit_age_days(SEGMENT, "not a date", PLAN) is None
    assert visit_age_days({**SEGMENT, "linked_emr_event_indices": [99]}, "-6 months", PLAN) is None


@pytest.mark.parametrize("days,read", [(10, "1 week"), (28, "4 weeks"), (60, "2 months"), (300, "10 months"),
                                       (600, "20 months"), (640, "2 years"), (1500, "4 years")])
def test_a_visits_age_reads_as_a_person_would_say_it(days, read):
    assert how_old_a_visit_reads(days) == read
