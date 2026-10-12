"""Letting a patient's cover follow the health-insurance scheme their country runs."""

from typing import Any, Dict

import pytest

from sampling.let_the_cover_match_the_countrys_scheme import (
    THE_SCHEME_OF,
    exempted_from_the_premium,
    holds_care_somebody_paid_for,
    is_pregnant,
    the_scheme_covers,
)

RWANDA = THE_SCHEME_OF["Rwandan"]
GHANA = THE_SCHEME_OF["Ghanaian"]


def patient(nationality: str, age: float, pregnancy_status: str = "Not applicable") -> Dict[str, Any]:
    return {"mrn_no": "PT000001", "nationality": nationality, "age": age,
            "pregnancy_status": pregnancy_status, "has_insurance": False}


def visit(plan: str = "", setting: str = "Outpatient Clinic", *drugs: str) -> Dict[str, Any]:
    return {"metadata": {"setting": setting}, "note": {"note": {"plan": plan}},
            "medications": [{"drug_name": drug} for drug in drugs]}


@pytest.mark.parametrize("status", ["Pregnant, second trimester", "Antenatal care", "Gravid 2"])
def test_a_pregnancy_under_way_is_read_as_one(status: str) -> None:
    assert is_pregnant(status)


@pytest.mark.parametrize("status", ["Not applicable", "Not pregnant", "None", ""])
def test_no_pregnancy_is_not_read_as_one(status: str) -> None:
    assert not is_pregnant(status)


@pytest.mark.parametrize("age", [0.5, 4.0, 17.9])
def test_ghanas_scheme_exempts_a_child(age: float) -> None:
    assert exempted_from_the_premium(GHANA, age, "Not applicable")


@pytest.mark.parametrize("age", [70.1, 84.0, 99.0])
def test_ghanas_scheme_exempts_the_old(age: float) -> None:
    assert exempted_from_the_premium(GHANA, age, "Not applicable")


@pytest.mark.parametrize("age", [18.0, 40.0, 70.0])
def test_ghanas_scheme_exempts_nobody_in_between(age: float) -> None:
    assert not exempted_from_the_premium(GHANA, age, "Not applicable")


def test_ghanas_scheme_exempts_a_pregnant_woman_of_any_age() -> None:
    assert exempted_from_the_premium(GHANA, 30.0, "Pregnant, third trimester")


def test_a_scheme_with_no_exemptions_exempts_nobody() -> None:
    assert not exempted_from_the_premium(RWANDA, 2.0, "Pregnant")
    assert not exempted_from_the_premium(RWANDA, 90.0, "Not applicable")


def test_an_age_the_record_lacks_exempts_nobody() -> None:
    assert not exempted_from_the_premium(GHANA, None, "Not applicable")


@pytest.mark.parametrize("plan", [
    "Admit to intensive care.", "Arrange haemodialysis three times weekly.",
    "Request a CT of the head.", "Urgent MRI of the lumbar spine.",
    "Transfuse two units of packed red blood cells.", "Refer for chemotherapy.",
    "Proceed to laparotomy.", "Cardiac catheterisation on arrival.",
])
def test_care_somebody_paid_for_is_found_in_the_note(plan: str) -> None:
    assert holds_care_somebody_paid_for([visit(plan)])


def test_ordinary_care_is_not_care_somebody_paid_for() -> None:
    assert not holds_care_somebody_paid_for(
        [visit("Paracetamol 1 g four times daily, review in a week.")])


def test_care_somebody_paid_for_is_found_in_an_order() -> None:
    assert holds_care_somebody_paid_for([visit("", "Inpatient Ward", "Packed red blood cells")])


def test_an_empty_record_holds_no_costly_care() -> None:
    assert not holds_care_somebody_paid_for(None)
    assert not holds_care_somebody_paid_for([])
    assert not holds_care_somebody_paid_for([{}])


def test_a_near_universal_scheme_covers_a_patient_whose_care_was_paid_for() -> None:
    covered, reason = the_scheme_covers(patient("Rwandan", 40.0), [visit("Admit to ICU.")])
    assert covered and "Mutuelle" in reason


def test_a_near_universal_scheme_settles_nothing_without_costly_care() -> None:
    assert the_scheme_covers(patient("Rwandan", 40.0), [visit("Oral rehydration.")]) == (False, "")


def test_a_country_with_no_listed_scheme_settles_nothing() -> None:
    assert the_scheme_covers(patient("Nigerian", 40.0), [visit("Admit to ICU.")]) == (False, "")
    assert the_scheme_covers(patient("Ugandan", 80.0), [visit("Request a CT.")]) == (False, "")


def test_an_exemption_covers_a_patient_whose_record_holds_nothing() -> None:
    assert the_scheme_covers(patient("Ghanaian", 82.0), [])[0]
    assert the_scheme_covers(patient("Ghanaian", 82.0), None)[0]
