"""Vital signs that agree with the examination written in a built encounter."""

import pytest

from data.encounter_clinical_library import VitalsPattern
from sampling.encounter_vitals import (
    Finding,
    VitalsRequest,
    documented_findings,
    normal_vitals,
    vital_signs,
    vitals_highlights,
)

ADULT_AGE = 40.0


def _vitals(exam, pattern=VitalsPattern.NORMAL, severity="Moderate", age=ADULT_AGE):
    return vital_signs(VitalsRequest(pattern=pattern, severity=severity, exam=exam, key="encounter-1"), age)


@pytest.mark.parametrize("exam, finding", [
    ("Febrile, tender right upper quadrant", Finding.FEVER),
    ("Tachycardic regular rhythm", Finding.TACHYCARDIA),
    ("Pale and clammy, hypotensive", Finding.HYPOTENSION),
    ("Severely hypertensive, drowsy", Finding.SEVERE_HYPERTENSION),
    ("Speaking in single words, accessory muscle use", Finding.TACHYPNOEA),
    ("Central cyanosis", Finding.HYPOXIA),
    ("Hypothermic and drowsy", Finding.HYPOTHERMIA),
    ("Pulse bradycardic", Finding.BRADYCARDIA),
])
def test_documented_findings_recognises_each_finding(exam, finding):
    assert finding in documented_findings(exam)


def test_negated_findings_are_ignored():
    assert documented_findings("No fever, no fast breathing, not hypotensive") == frozenset()


def test_afebrile_is_not_fever():
    assert Finding.FEVER not in documented_findings("Afebrile, chest clear")


def test_low_grade_fever_replaces_fever():
    assert documented_findings("Low-grade fever, no rash") == frozenset({Finding.LOW_GRADE_FEVER})


def test_severe_hypertension_replaces_hypertension():
    assert documented_findings("Severely hypertensive") == frozenset({Finding.SEVERE_HYPERTENSION})


def test_hypertensive_retinopathy_is_not_raised_blood_pressure():
    assert documented_findings("Grade III hypertensive retinopathy") == frozenset()


def test_documented_fever_gives_a_fever():
    assert _vitals("Febrile, neck stiffness")["Temp_celsius"] >= 38.0


def test_silent_examination_keeps_temperature_normal_despite_febrile_pattern():
    assert _vitals("Chest clear", pattern=VitalsPattern.FEBRILE, severity="Severe")["Temp_celsius"] <= 37.2


def test_low_grade_fever_stays_below_fever_threshold():
    assert 37.5 <= _vitals("Low-grade fever")["Temp_celsius"] < 38.0


def test_documented_hypotension_lowers_systolic_pressure():
    assert _vitals("Hypotensive and tachycardic", severity="Life Threatening")["SBP"] < 90


def test_documented_severe_hypertension_in_adult():
    values = _vitals("Severely hypertensive")
    assert values["SBP"] >= 180 and values["DBP"] >= 110


def test_documented_tachycardia_in_infant_is_relative_to_infant_normal():
    infant_normal = normal_vitals(0.5)["PR"]
    assert _vitals("Tachycardic", age=0.5)["PR"] > infant_normal * 1.2


def test_documented_hypoxia_lowers_saturation():
    assert _vitals("Hypoxic on air", pattern=VitalsPattern.RESPIRATORY, severity="Severe")["oxygen_saturation_pct"] <= 90


def test_borderline_oxygen_stays_between_93_and_94():
    assert 93 <= _vitals("Borderline oxygen saturation")["oxygen_saturation_pct"] <= 94


def test_silent_examination_keeps_saturation_normal():
    assert _vitals("Abdomen soft", pattern=VitalsPattern.RESPIRATORY, severity="Life Threatening")["oxygen_saturation_pct"] >= 96


def test_same_key_gives_identical_vitals():
    assert _vitals("Febrile") == _vitals("Febrile")


def test_normal_vitals_adult_after_eighteen():
    assert normal_vitals(18.5)["PR"] == 76


def test_normal_vitals_newborn():
    assert normal_vitals(0.05)["RR"] == 45


def test_vitals_highlights_list_findings():
    assert vitals_highlights("Febrile, tachycardic") == ["Fever", "Tachycardia"]


def test_vitals_highlights_without_findings():
    assert vitals_highlights("Chest clear") == ["Vital signs within normal limits for age"]
