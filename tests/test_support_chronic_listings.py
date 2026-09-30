"""Giving a long-term condition on a problem list a visit behind it."""

import pytest

from schema.EMR import MetadataEvent
from sampling.support_chronic_listings import (
    MAX_EVENT_INDEX,
    _canonical,
    _mentions,
    _review_date,
    unsupported_listings,
)


def encounter(index, condition, offset="-12 months", diagnoses=None):
    return {"metadata": {"mrn_no": "EV000001", "event_index": index, "date_offset": offset,
                         "linked_condition": condition,
                         "diagnoses": diagnoses or [{"name": condition}]}}


def patient(conditions):
    return {"mrn_no": "EV000001", "medical_conditions": conditions}


# ---- which name the template library knows -------------------------------------------------------


@pytest.mark.parametrize(("listed", "canonical"), [
    ("Hypertension", "Hypertension"),
    ("Ischemic Heart Disease", "Ischemic Heart Disease (stable angina)"),
    ("Urinary Incontinence, Elderly", "Urinary incontinence in the elderly"),
    ("Cardiomyopathy", "Chronic Heart Failure"),
])
def test_a_loosely_named_condition_resolves_to_the_template_that_covers_it(listed, canonical):
    assert _canonical(listed) == canonical


def test_a_condition_the_library_does_not_know_resolves_to_nothing():
    assert _canonical("Something No Template Covers") is None


# ---- whether the record already mentions it ------------------------------------------------------


def test_an_encounter_for_the_condition_counts_as_support():
    assert _mentions([encounter(1, "Hypertension")], "Hypertension")


def test_a_differently_worded_encounter_still_counts():
    """"Urinary Incontinence, Elderly" and "Urinary incontinence in the elderly" are one problem."""
    assert _mentions([encounter(1, "Urinary incontinence in the elderly")], "Urinary Incontinence, Elderly")


def test_a_diagnosis_counts_even_when_the_visit_was_filed_under_something_else():
    events = [encounter(1, "Chest pain triage", diagnoses=[{"name": "Type 2 Diabetes Mellitus"}])]
    assert _mentions(events, "Type 2 Diabetes Mellitus")


def test_an_unrelated_record_does_not_count():
    assert not _mentions([encounter(1, "Malaria")], "Epilepsy")


# ---- what needs a visit --------------------------------------------------------------------------


def test_a_listing_with_no_encounter_needs_one():
    assert unsupported_listings(patient(["Epilepsy"]), []) == [("Epilepsy", "Epilepsy")]


def test_a_listing_already_on_record_needs_nothing():
    assert unsupported_listings(patient(["Epilepsy"]), [encounter(1, "Epilepsy")]) == []


def test_two_names_for_one_problem_ask_for_one_visit():
    """Cardiomyopathy and chronic heart failure build from the same template, so one visit answers both."""
    assert len(unsupported_listings(patient(["Cardiomyopathy", "Chronic Heart Failure"]), [])) == 1


def test_a_condition_the_library_cannot_build_is_left_alone():
    assert unsupported_listings(patient(["Something No Template Covers"]), []) == []


def test_a_healthy_patient_with_no_conditions_needs_no_record():
    assert unsupported_listings(patient([]), []) == []


# ---- when the visit is dated ---------------------------------------------------------------------


def test_the_review_is_dated_after_everything_already_on_file():
    """It takes the highest index, so it must also be the most recent entry or the timeline unsorts."""
    assert _review_date([encounter(1, "Hypertension", "-12 months")]) == "-45 days"


def test_the_review_stays_in_the_past_when_the_record_is_very_recent():
    dated = _review_date([encounter(1, "Hypertension", "-20 days")])
    assert dated == "-6 days"


def test_the_review_follows_a_visit_made_this_week():
    """Being the latest entry comes first: a review dated before the visit it follows unsorts the timeline."""
    assert _review_date([encounter(1, "Hypertension", "-3 days")]) == "-2 days"


def test_an_empty_record_still_gets_a_date():
    assert _review_date([]) == "-45 days"


def test_the_event_index_ceiling_matches_the_schema():
    """The ceiling lives in the schema; this script must not carry a second copy of it."""
    assert MAX_EVENT_INDEX == MetadataEvent.model_fields["event_index"].metadata[1].le
