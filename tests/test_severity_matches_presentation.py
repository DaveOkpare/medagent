"""Letting a visit's severity match the presentation its own note describes."""

from typing import Any, Dict

import pytest

from sampling.let_the_severity_match_the_presentation import (
    AN_ARRIVAL_NOT_A_REVIEW,
    A_REVIEW_HAPPENS_AT,
    A_REVIEW_IS_AT_MOST,
    LIFE_THREATENING,
    THE_EMERGENCY_DEPARTMENT,
    read_as_an_arrival,
    is_a_scheduled_review,
    settled_for,
    the_severity_its_coding_allows,
    the_severity_of,
)


def visit(event: int, severity: str, *conditions: str, setting: str = "Emergency Department",
          subjective: str = "", assessment: str = "") -> Dict[str, Any]:
    return {"metadata": {"event_index": event, "severity": severity, "setting": setting,
                         "diagnoses": [{"name": name} for name in conditions]},
            "note": {"note": {"subjective": subjective, "assessment": assessment}}}


@pytest.mark.parametrize("name", [
    "Uncomplicated falciparum malaria", "Uncomplicated Plasmodium falciparum malaria",
    "Malaria, uncomplicated",
])
def test_uncomplicated_malaria_cannot_be_life_threatening(name: str) -> None:
    assert the_severity_its_coding_allows([name]) == "Moderate"


@pytest.mark.parametrize("name", [
    "Hypertensive urgency", "Hypertensive urgency in known hypertension",
    "Hypertensive urgency (severe hypertension)",
])
def test_hypertensive_urgency_is_not_an_emergency(name: str) -> None:
    assert the_severity_its_coding_allows([name]) == "Severe"


@pytest.mark.parametrize("name", [
    "Severe falciparum malaria", "Hypertensive emergency", "Status epilepticus",
    "Diabetic ketoacidosis",
])
def test_a_name_that_rules_nothing_out_settles_nothing(name: str) -> None:
    assert the_severity_its_coding_allows([name]) is None


def test_one_severe_diagnosis_beside_a_mild_one_keeps_the_visit_severe() -> None:
    assert the_severity_its_coding_allows(
        ["Uncomplicated falciparum malaria", "Severe anaemia with heart failure"]) is None


def test_a_visit_with_no_coded_diagnosis_settles_nothing() -> None:
    assert the_severity_its_coding_allows([]) is None
    assert the_severity_its_coding_allows([""]) is None


@pytest.mark.parametrize("opening", [
    "Patient returns for review of investigations.",
    "Eric presents for follow‑up after his first seizure.",
    "Betty returns for a review of the injury.",
    "She presents for routine follow-up of her pre-eclampsia.",
])
def test_a_note_that_says_it_is_a_review_is_read_as_one(opening: str) -> None:
    assert is_a_scheduled_review(visit(1, "Severe", "Something", subjective=opening))


@pytest.mark.parametrize("opening", [
    "Eric was brought in after a witnessed seizure.",
    "She presents with a two-day history of fever.",
    "The patient arrived by ambulance, unresponsive.",
])
def test_an_arrival_is_not_read_as_a_review(opening: str) -> None:
    assert not is_a_scheduled_review(visit(1, "Severe", "Something", subjective=opening))


def test_a_review_labelled_life_threatening_comes_down_to_severe() -> None:
    given = visit(8, LIFE_THREATENING, "Bleeding peptic ulcer",
                  subjective="Patient returns for review of investigations.")
    assert the_severity_of("PT000053", given) == A_REVIEW_IS_AT_MOST


def test_a_visit_not_labelled_life_threatening_is_left_alone() -> None:
    given = visit(8, "Severe", "Uncomplicated falciparum malaria")
    assert the_severity_of("PT000001", given) is None


def test_the_visit_read_by_hand_takes_what_its_note_says() -> None:
    given = visit(8, LIFE_THREATENING, "Epilepsy with seizure cluster")
    assert the_severity_of("PT000421", given) == "Stable"


def test_the_prose_loses_the_qualifier_with_the_label() -> None:
    encounters = [visit(3, LIFE_THREATENING, "Uncomplicated falciparum malaria",
                        assessment="Uncomplicated falciparum malaria presenting as a "
                                   "life‑threatening febrile illness but without WHO danger "
                                   "signs.")]
    changed = settled_for("PT000198", encounters)
    assert changed[f"{LIFE_THREATENING} -> Moderate"] == 1
    written = encounters[0]["note"]["note"]["assessment"]
    assert "acute febrile illness" in written
    assert "threatening" not in written


def test_the_qualifier_goes_however_it_is_hyphenated() -> None:
    for hyphen in ("-", "‑", "–"):
        encounters = [visit(3, LIFE_THREATENING, "Hypertensive urgency",
                            assessment=f"Hypertensive urgency, life{hyphen}threatening "
                                       f"presentation due to high blood pressure.")]
        settled_for("PT000001", encounters)
        assert "acute presentation" in encounters[0]["note"]["note"]["assessment"]


def test_a_review_at_the_emergency_door_moves_to_the_clinic() -> None:
    encounters = [visit(13, "Severe", "Brucellosis",
                        subjective="Ms Houngbedji returns for a review after the results.")]
    changed = settled_for("PT000377", encounters)
    assert changed["a booked review moved out of the emergency department"] == 1
    assert encounters[0]["metadata"]["setting"] == A_REVIEW_HAPPENS_AT


def test_an_arrival_written_as_a_review_keeps_the_emergency_department() -> None:
    mrn, event = ("PT000053", 17)
    review, arrival = AN_ARRIVAL_NOT_A_REVIEW[(mrn, event)][0]
    encounters = [visit(event, "Severe", "Bleeding peptic ulcer",
                        setting=A_REVIEW_HAPPENS_AT, subjective=review)]
    assert read_as_an_arrival(mrn, encounters[0]) == 2
    assert encounters[0]["metadata"]["setting"] == THE_EMERGENCY_DEPARTMENT
    assert encounters[0]["note"]["note"]["subjective"] == arrival


def test_an_arrival_already_put_right_is_not_changed_again() -> None:
    mrn, event = ("PT000053", 17)
    _, arrival = AN_ARRIVAL_NOT_A_REVIEW[(mrn, event)][0]
    encounters = [visit(event, "Severe", "Bleeding peptic ulcer",
                        setting=THE_EMERGENCY_DEPARTMENT, subjective=arrival)]
    assert read_as_an_arrival(mrn, encounters[0]) == 0


def test_an_arrivals_new_opening_no_longer_reads_as_a_review() -> None:
    for corrections in AN_ARRIVAL_NOT_A_REVIEW.values():
        for _, arrival in corrections:
            assert not is_a_scheduled_review(visit(1, "Severe", "X", subjective=arrival))


def test_a_visit_in_no_table_is_left_to_the_general_rule() -> None:
    encounters = [visit(1, "Severe", "X", subjective="Returns for review.")]
    assert read_as_an_arrival("PT000999", encounters[0]) == 0


def test_a_review_already_in_the_clinic_is_not_moved_again() -> None:
    encounters = [visit(13, "Severe", "Brucellosis", setting=A_REVIEW_HAPPENS_AT,
                        subjective="Returns for a review after the results.")]
    assert settled_for("PT000377", encounters) == {}


def test_an_empty_record_is_no_trouble() -> None:
    assert settled_for("PT000001", None) == {}
    assert settled_for("PT000001", []) == {}
    assert settled_for("PT000001", [{"metadata": {}}]) == {}
