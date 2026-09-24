"""Re-deriving the physiology of acute severe encounters that were recorded as unremarkable."""

import pytest

from data.encounter_clinical_library import VitalsPattern
from sampling.condition_vitals_patterns import pattern_for
from sampling.repair_acute_vitals import is_unremarkable, needs_rederiving, rewritten_figures

UNREMARKABLE = {"BP": "118/76", "PR": 76, "Temp_celsius": 36.8, "RR": 16, "oxygen_saturation_pct": 98}
FEBRILE_VITALS = {**UNREMARKABLE, "Temp_celsius": 39.1}


def _metadata(severity="Life Threatening", acuity="Acute / New Presentation", diagnosis="Acute anterior ST-elevation myocardial infarction"):
    return {"severity": severity, "acuity": acuity, "diagnoses": [{"name": diagnosis}]}


# ==========================================================================
# WHICH ENCOUNTERS QUALIFY
# ==========================================================================

def test_an_acute_severe_encounter_with_flat_vitals_is_rederived():
    assert needs_rederiving(_metadata(), UNREMARKABLE) is True


def test_a_decompensation_counts_as_acute():
    assert needs_rederiving(_metadata(acuity="Chronic - Acute Decompensation / Exacerbation"), UNREMARKABLE) is True


@pytest.mark.parametrize("metadata", [
    _metadata(severity="Moderate"),
    _metadata(acuity="Chronic - Stable / Routine Follow-up"),
    _metadata(acuity="Subacute (Days-to-Weeks Evolving)"),
    _metadata(diagnosis="Hepatosplenic schistosomiasis"),
])
def test_everything_else_is_left_alone(metadata):
    assert needs_rederiving(metadata, UNREMARKABLE) is False


def test_an_encounter_that_already_shows_an_abnormality_is_left_alone():
    assert needs_rederiving(_metadata(), FEBRILE_VITALS) is False


@pytest.mark.parametrize("vitals, expected", [
    (UNREMARKABLE, True),
    (FEBRILE_VITALS, False),
    ({**UNREMARKABLE, "BP": "84/50"}, False),
    ({**UNREMARKABLE, "PR": 130}, False),
    ({**UNREMARKABLE, "oxygen_saturation_pct": 88}, False),
    ({**UNREMARKABLE, "BP": None}, False),
])
def test_an_unremarkable_set_is_one_where_nothing_is_abnormal(vitals, expected):
    assert is_unremarkable(vitals) is expected


# ==========================================================================
# WHICH PHYSIOLOGY A CONDITION IMPLIES
# ==========================================================================

@pytest.mark.parametrize("condition, expected", [
    ("Acute anterior ST-elevation myocardial infarction", VitalsPattern.CARDIAC),
    ("Severe sepsis / septic shock", VitalsPattern.SEPTIC),
    ("Cholera with severe dehydration", VitalsPattern.DEHYDRATED_SHOCK),
    ("Severe malaria with complications", VitalsPattern.FEBRILE),
    ("Pneumonia in a child", VitalsPattern.RESPIRATORY),
    ("Hypertensive emergency", VitalsPattern.HYPERTENSIVE),
    ("Large-territory ischaemic stroke with cerebral oedema", VitalsPattern.NEUROLOGICAL),
    ("Ruptured ectopic pregnancy", VitalsPattern.BLEEDING),
    ("Fall with hip fracture and head injury", VitalsPattern.NEUROLOGICAL),
])
def test_a_condition_carries_the_physiology_it_is_known_for(condition, expected):
    assert pattern_for(condition) is expected


@pytest.mark.parametrize("condition", [
    "Hepatosplenic schistosomiasis",
    "Chronic hepatitis B with advanced fibrosis",
    "Nephrotic syndrome",
    "",
])
def test_a_condition_with_no_characteristic_physiology_is_not_guessed_at(condition):
    assert pattern_for(condition) is None


# ==========================================================================
# THE FIGURES THE NOTE QUOTES
# ==========================================================================

RECORDED = {"BP": "101/64", "PR": 118, "Temp_celsius": 39.2, "RR": 28, "oxygen_saturation_pct": 91}


def test_every_figure_in_the_examination_follows_the_record():
    objective = ("BP 118/76 mmHg, PR 76 bpm, Temp 36.8°C, RR 16/min, SpO2 98% on room air, weight 70.0 kg. "
                 "Febrile, tachycardic.")
    assert rewritten_figures(objective, RECORDED) == (
        "BP 101/64 mmHg, PR 118 bpm, Temp 39.2°C, RR 28/min, SpO2 91% on room air, weight 70.0 kg. "
        "Febrile, tachycardic.")


def test_the_other_spellings_a_note_uses_are_rewritten_too():
    objective = "Vitals: BP 118/76 mmHg, HR 76 bpm, Temp 36.8°C, RR 16 breaths/min, O2 saturation 98% on room air."
    assert rewritten_figures(objective, RECORDED) == (
        "Vitals: BP 101/64 mmHg, HR 118 bpm, Temp 39.2°C, RR 28 breaths/min, O2 saturation 91% on room air.")


def test_figures_that_are_not_vital_signs_are_left_alone():
    plan = "amoxicillin 500 mg oral three times daily for 7 days; weight 70.0 kg; BMI 24.2."
    assert rewritten_figures(plan, RECORDED) == plan
