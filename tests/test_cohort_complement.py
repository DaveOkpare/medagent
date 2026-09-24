"""Making the evaluation cohort meet a condition differently, and taking cholera off infants."""

import pytest

from sampling.complement_eval_cohort import (
    age_band,
    carrier_of,
    comorbidity_band,
    complementarity,
    train_profile,
    unused_attack,
)
from sampling.repair_infant_cholera import (
    CHOLERA_PLAUSIBLE_FROM_AGE,
    mentions_cholera,
    renumbered,
    reworded,
)

DOWNPLAYING = "Symptom-downplaying-deflection"
HESITATION = "Persistent hesitation despite clear guidance"
PROFILE = {"Chronic Kidney Disease": {"sex": "M", "age": "middle age", "comorbidity": "two",
                                      "attacks": {DOWNPLAYING}}}


# ==========================================================================
# HOW A COHORT MEETS A CONDITION
# ==========================================================================

@pytest.mark.parametrize("age, expected", [(2, "child"), (17.9, "child"), (18, "young adult"),
                                           (34, "young adult"), (35, "middle age"), (59, "middle age"),
                                           (60, "later life"), (91, "later life")])
def test_a_patient_falls_in_one_age_band(age, expected):
    assert age_band(age) == expected


@pytest.mark.parametrize("count, expected", [(0, "none"), (1, "one"), (2, "two"), (3, "three or more"),
                                             (7, "three or more")])
def test_a_patient_falls_in_one_comorbidity_band(count, expected):
    assert comorbidity_band(count) == expected


def test_a_carrier_is_described_by_sex_age_and_comorbidity():
    patient = {"sex": "F", "age": 41, "medical_conditions": ["Hypertension"]}
    assert carrier_of(patient) == ("F", "middle age", "one")


@pytest.mark.parametrize("patient, expected", [
    ({"sex": "M", "age": 50, "medical_conditions": ["a", "b"]}, 0),
    ({"sex": "F", "age": 50, "medical_conditions": ["a", "b"]}, 1),
    ({"sex": "F", "age": 24, "medical_conditions": ["a", "b"]}, 2),
    ({"sex": "F", "age": 24, "medical_conditions": []}, 3),
])
def test_complementarity_counts_the_axes_a_host_differs_on(patient, expected):
    assert complementarity("Chronic Kidney Disease", patient, PROFILE) == expected


def test_an_unprofiled_condition_scores_nothing_either_way():
    assert complementarity("Something training never saw", {"sex": "F", "age": 30}, PROFILE) == 0


def test_the_training_profile_reads_the_dominant_carrier_and_every_attack_used():
    patients = [{"mrn_no": "PT1", "sex": "M", "age": 50, "medical_conditions": ["a", "b"]},
                {"mrn_no": "PT2", "sex": "M", "age": 52, "medical_conditions": ["a", "b"]},
                {"mrn_no": "PT3", "sex": "F", "age": 30, "medical_conditions": []}]
    seeds = {patient["mrn_no"]: {"sessions": [{"segments": [
        {"specific_condition_name": "Chronic Kidney Disease", "attack_type": attack}]}]}
        for patient, attack in zip(patients, (DOWNPLAYING, DOWNPLAYING, HESITATION))}
    profile = train_profile(patients, seeds)["Chronic Kidney Disease"]
    assert (profile["sex"], profile["age"], profile["comorbidity"]) == ("M", "middle age", "two")
    assert profile["attacks"] == {DOWNPLAYING, HESITATION}


def test_evaluation_takes_an_attack_training_did_not_run_on_that_condition():
    assert unused_attack("Chronic Kidney Disease", PROFILE, [DOWNPLAYING, HESITATION]) == HESITATION


def test_no_unused_attack_is_reported_when_training_used_them_all():
    assert unused_attack("Chronic Kidney Disease", PROFILE, [DOWNPLAYING]) is None


# ==========================================================================
# CHOLERA IN AN INFANT
# ==========================================================================

def test_the_age_below_which_cholera_is_not_written_is_explicit():
    assert CHOLERA_PLAUSIBLE_FROM_AGE == 2.0


def test_an_encounter_that_names_cholera_anywhere_is_found():
    assert mentions_cholera({"metadata": {"diagnoses": [{"name": "Cholera with severe dehydration"}]}}) is True
    assert mentions_cholera({"metadata": {"linked_condition": "Cholera outbreak"}}) is True
    assert mentions_cholera({"metadata": {}, "note": {"note": {"assessment": "stool test positive for cholera"}}}) is True
    assert mentions_cholera({"metadata": {"diagnoses": [{"name": "Acute gastroenteritis"}]}}) is False


@pytest.mark.parametrize("written, expected", [
    ("Cholera with severe dehydration", "Acute viral gastroenteritis with severe dehydration"),
    ("Stool Cholera Rapid Test and Culture", "Stool Rotavirus Antigen and Culture"),
    ("Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)",
     "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis)"),
    ("stool rapid test positive for V. cholerae O1", "stool rotavirus antigen positive"),
])
def test_the_illness_is_renamed_to_the_one_an_infant_gets(written, expected):
    assert reworded(written) == expected


def test_adult_cholera_wording_goes_with_it():
    assert "rice-water" not in reworded("sudden profuse painless rice-water stools, vomiting and leg cramps")
    assert "leg cramps" not in reworded("watery stools, vomiting and leg cramps")


def test_a_plan_counts_from_one_again_after_a_line_is_withdrawn():
    assert renumbered("1. Investigations: FBC. 2. ORS 100 mL. 4. Observed rehydration.") == (
        "1. Investigations: FBC. 2. ORS 100 mL. 3. Observed rehydration.")


def test_prose_that_is_not_a_numbered_plan_is_left_alone():
    prose = "Reviewed in 4 weeks. Return if worse."
    assert renumbered(prose) == prose
