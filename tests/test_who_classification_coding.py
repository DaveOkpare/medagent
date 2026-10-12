"""Coding each diagnosis in the classification the country coding it actually uses."""

from typing import Any, Dict

import pytest

from sampling.let_the_code_belong_to_the_classification_in_use import (
    ELSEWHERE_IN_THE_WHO_CLASSIFICATION,
    IN_THE_WHO_CLASSIFICATION,
    NOT_SUBDIVIDED,
    as_who_coding,
    recoded_for,
)


def visit(code: str, assessment: str = "") -> Dict[str, Any]:
    return {"metadata": {"diagnoses": [{"name": "Something", "icd10_code": code}]},
            "note": {"note": {"assessment": assessment}}}


@pytest.mark.parametrize("code", ["I10", "E11.9", "J46", "T16", "R53", "U07.1", "W19", "B73"])
def test_a_who_code_is_left_as_it_is(code: str) -> None:
    assert as_who_coding(code, "F", 40.0) == code


@pytest.mark.parametrize("code,who", [
    ("G40.909", "G40.9"), ("E11.42", "E11.4"), ("S72.309A", "S72.3"), ("T78.2XXA", "T78.2"),
    ("H40.1130", "H40.1"), ("S06.2X9A", "S06.2"), ("V89.2XXA", "V89.2"), ("Z89.511", "Z89.5"),
])
def test_the_american_code_drops_to_the_rubric_it_subdivides(code: str, who: str) -> None:
    assert as_who_coding(code, "F", 40.0) == who


@pytest.mark.parametrize("code,category", [
    ("F03.90", "F03"), ("R53.81", "R53"), ("W19.XXXA", "W19"), ("T16.9XXA", "T16"),
    ("H71.90", "H71"), ("B73.01", "B73"),
])
def test_a_category_the_who_leaves_whole_keeps_no_fourth_character(code: str, category: str) -> None:
    assert as_who_coding(code, "M", 50.0) == category
    assert category in NOT_SUBDIVIDED


@pytest.mark.parametrize("code,who", [
    ("I50.23", "I50.0"), ("G89.29", "R52.2"), ("R65.21", "R57.2"), ("T79.A21A", "T79.6"),
    ("J45.902", "J46"), ("F80.81", "F98.5"), ("F10.231", "F10.4"),
])
def test_a_rubric_the_who_lacks_goes_to_the_code_for_what_it_says(code: str, who: str) -> None:
    assert as_who_coding(code, "F", 40.0) == who


@pytest.mark.parametrize("code,who", [
    ("S51.90", "S61.9"), ("H40.22", "H40.1"), ("T63.0X1A", "T60.4"), ("T63.4X5A", "T62.0"),
    ("S81.001A", "S81.8"), ("S71.311A", "S81.0"),
])
def test_a_code_is_not_kept_when_it_asserts_what_the_diagnosis_denies(code: str, who: str) -> None:
    assert as_who_coding(code, "F", 40.0) == who


def test_a_sequela_becomes_the_who_sequela_code() -> None:
    assert as_who_coding("S06.9X9S", "M", 30.0) == "T90.5"
    assert as_who_coding("S34.109S", "M", 30.0) == "T91.3"


def test_osteoporosis_is_the_menopauses_only_in_a_woman_past_it() -> None:
    assert as_who_coding("M80.08XA", "F", 63.0) == "M80.0"
    assert as_who_coding("M80.08XA", "M", 84.0) == "M80.8"
    assert as_who_coding("M80.00X", "F", 31.0) == "M80.8"
    assert as_who_coding("M80.08XA", "F", None) == "M80.8"


def test_every_code_this_pass_can_produce_is_a_who_code() -> None:
    for code in ELSEWHERE_IN_THE_WHO_CLASSIFICATION.values():
        assert IN_THE_WHO_CLASSIFICATION.match(code), code


def test_no_entry_maps_a_code_that_is_already_a_who_code() -> None:
    for code in ELSEWHERE_IN_THE_WHO_CLASSIFICATION:
        assert not IN_THE_WHO_CLASSIFICATION.match(code), code


def test_the_note_is_recoded_with_the_diagnosis_it_quotes() -> None:
    encounters = [visit("G40.909", "Epilepsy (ICD-10 G40.909) on carbamazepine.")]
    codes, fields, _ = recoded_for(encounters, "F", 30.0)
    assert (codes, fields) == (1, 1)
    assert "G40.9)" in encounters[0]["note"]["note"]["assessment"]
    assert "G40.909" not in encounters[0]["note"]["note"]["assessment"]


def test_a_longer_code_is_recoded_before_the_shorter_one_inside_it() -> None:
    encounters = [{"metadata": {"diagnoses": [{"icd10_code": "H40.1130"}, {"icd10_code": "H40.11"}]},
                   "note": {"note": {"assessment": "Glaucoma H40.1130 and H40.11 both."}}}]
    recoded_for(encounters, "F", 70.0)
    assert encounters[0]["note"]["note"]["assessment"] == "Glaucoma H40.1 and H40.1 both."


def test_a_record_already_in_the_who_classification_is_left_alone() -> None:
    encounters = [visit("I10", "Hypertension (ICD-10 I10).")]
    assert recoded_for(encounters, "F", 55.0)[:2] == (0, 0)


def test_an_empty_record_is_no_trouble() -> None:
    assert recoded_for(None, "F", 40.0)[:2] == (0, 0)
    assert recoded_for([], "F", 40.0)[:2] == (0, 0)
    assert recoded_for([{"metadata": {}}], "F", 40.0)[:2] == (0, 0)
