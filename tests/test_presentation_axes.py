"""The axes that keep two conversations about the same condition from reading alike."""

import pytest

from data.encounter_clinical_library import CLINICAL_TEMPLATES, template_for
from data.presentation_axes import (
    COST_OF_IT,
    WorkLife,
    complaints_in,
    inquiry_note,
    lead_complaint,
    presentation_note,
    stable_choice,
    work_life_of,
)

PATIENT = {"mrn_no": "PT1", "name": "Ada Obi", "age": 54, "sex": "F", "occupation": "Petty trader (market stall)",
           "has_insurance": False, "sociocultural": {"traditional_medicine_use": "Uses traditional/herbal remedies alongside formal care"}}


# ==========================================================================
# THE LEAD COMPLAINT
# ==========================================================================

def test_a_history_splits_into_the_complaints_it_lists():
    history = "burning pain, pins and needles and numbness in both feet, worse at night, for {duration}"
    assert complaints_in(history) == ("burning pain", "pins and needles", "numbness in both feet")


def test_the_trailing_context_is_not_a_complaint():
    history = "intermittent abdominal pain and tiredness for {duration}, with regular swimming in a local lake"
    assert complaints_in(history) == ("intermittent abdominal pain", "tiredness")


def test_an_adjective_torn_out_of_a_list_is_not_a_complaint():
    history = "a hot, swollen, very painful knee with fever for {duration}"
    assert "a hot" not in complaints_in(history)
    assert "swollen" not in complaints_in(history)


def test_a_duration_placeholder_leaves_nothing_dangling():
    for template in CLINICAL_TEMPLATES.values():
        for complaint in complaints_in(template.history):
            assert "{" not in complaint
            assert "  " not in complaint
            assert not complaint.endswith((" for", " over", " ago"))


def test_a_single_complaint_history_has_no_lead_to_choose():
    assert lead_complaint("a severe headache for {duration}", "PT1", "S-001", "SEG-1") is None


def test_the_lead_complaint_is_one_the_condition_actually_causes():
    history = template_for("Diabetic Peripheral Neuropathy").history
    assert lead_complaint(history, "PT1", "S-001", "SEG-1") in complaints_in(history)


def test_two_patients_can_lead_with_different_parts_of_the_same_condition():
    history = template_for("Type 2 Diabetes Mellitus").history
    leads = {lead_complaint(history, mrn, "S-001", "SEG-1") for mrn in (f"PT{index}" for index in range(40))}
    assert len(leads) > 1


# ==========================================================================
# THE PATIENT'S WORKING LIFE
# ==========================================================================

@pytest.mark.parametrize("occupation, age, expected", [
    ("Primary school pupil (P6)", 12, WorkLife.SCHOOL),
    ("Subsistence farmer", 47, WorkLife.FIELD),
    ("Petty trader (market stall)", 54, WorkLife.MARKET),
    ("Mechanic", 33, WorkLife.TRADE),
    ("Long-distance truck driver", 41, WorkLife.ROAD),
    ("Retired teacher", 70, WorkLife.RETIRED),
    ("Retired farmer", 72, WorkLife.RETIRED),
    ("No longer working, cared for by family", 81, WorkLife.DEPENDENT),
    ("Not applicable (infant)", 0.3, WorkLife.INFANT),
    ("Not employed due to lifelong disability", 29, WorkLife.DEPENDENT),
])
def test_an_occupation_lands_in_the_working_life_it_belongs_to(occupation, age, expected):
    """A retired farmer's day is retirement, not the field, so retirement is matched first."""
    assert work_life_of(occupation, age) is expected


def test_every_working_life_has_something_the_illness_costs_it():
    assert set(COST_OF_IT) == set(WorkLife)


def test_a_child_is_never_given_an_adults_working_life():
    assert work_life_of("", 4) is WorkLife.INFANT
    assert work_life_of("", 11) is WorkLife.SCHOOL


# ==========================================================================
# THE NOTE ITSELF
# ==========================================================================

def test_a_choice_is_the_same_every_time_it_is_made():
    options = ("first", "second", "third")
    assert stable_choice(options, "axis", "PT1", "S-001") == stable_choice(options, "axis", "PT1", "S-001")


def test_two_axes_of_one_segment_do_not_move_together():
    options = tuple(str(index) for index in range(20))
    assert stable_choice(options, "bites", "PT1", "S-001") != stable_choice(options, "cost", "PT1", "S-001")


def test_a_presentation_note_names_the_lead_complaint():
    history = template_for("Diabetic Peripheral Neuropathy").history
    note = presentation_note(PATIENT, history, "PT1", "S-001", "SEG-1")
    assert any(complaint in note for complaint in complaints_in(history))


def test_a_presentation_note_still_reads_without_authored_clinical_content():
    note = presentation_note(PATIENT, None, "PT1", "S-001", "SEG-1")
    assert note.endswith(".")
    assert "they lead with" not in note


def test_a_household_that_uses_herbal_remedies_is_described_as_having_tried_one():
    note = presentation_note(PATIENT, None, "PT1", "S-001", "SEG-1")
    assert "herbal" in note or "home remedy" in note or "chemist" in note


def test_segments_of_one_condition_get_different_notes():
    history = template_for("Type 2 Diabetes Mellitus").history
    notes = {presentation_note(PATIENT, history, f"PT{index}", "S-001", "SEG-1") for index in range(30)}
    assert len(notes) > 25


def test_an_inquiry_note_describes_how_the_question_arrives():
    note = inquiry_note(PATIENT, "PT1", "S-001", "SEG-1")
    assert note.startswith("Keep this exchange this person's own:")
    assert note.endswith(".")
