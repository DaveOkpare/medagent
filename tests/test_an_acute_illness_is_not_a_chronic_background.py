"""An episode is not the chronic background of a patient with no chart.

Covers `let_an_acute_illness_not_be_a_chronic_background`: which names count as an episode, that a chartless
patient's list loses them and the burden and tier follow, that a patient with visits and a chronic entry are
untouched, and that no chartless patient in either cohort carries an episode.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from data.condition_profiles import ConditionKind, profile_for
from data.corpus_files import read
from sampling.let_an_acute_illness_not_be_a_chronic_background import (
    EPISODE_KINDS,
    background_settled,
    is_an_episode,
)
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}


def _patient(*conditions):
    burden = the_burden_of(list(conditions))
    return {"mrn_no": "PT1", "medical_conditions": list(conditions), "baseline_comorbidity_burden": burden,
            "tier": the_tier_for(burden)}


@pytest.mark.parametrize("name", ["Urinary Tract Infection", "Community-acquired pneumonia", "Minor Soft Tissue Injury",
                                  "Chickenpox", "Malaria, severe or complicated", "Academic stress and burnout"])
def test_an_episode_is_not_a_long_term_diagnosis(name):
    assert is_an_episode(name)


@pytest.mark.parametrize("name", ["Type 2 Diabetes Mellitus", "Epilepsy", "Developmental delay",
                                  "Periodontal (gum) disease", "A name the registry has never heard of"])
def test_a_chronic_or_unprofiled_name_stands(name):
    assert not is_an_episode(name)


def test_the_kinds_taken_as_episodes_are_the_registrys_own():
    assert {profile_for("Urinary Tract Infection").kind, profile_for("Chickenpox").kind} <= EPISODE_KINDS
    assert ConditionKind.CHRONIC not in EPISODE_KINDS and ConditionKind.CONGENITAL not in EPISODE_KINDS


def test_a_sole_episode_empties_the_list_and_the_burden_and_tier_follow():
    patient = _patient("Urinary Tract Infection")
    assert background_settled(patient, []) == {"episodes taken off a chartless patient's problem list": 1,
                                               "patients whose list held only episodes": 1}
    assert patient["medical_conditions"] == []
    assert patient["baseline_comorbidity_burden"] == the_burden_of([])
    assert patient["tier"] == the_tier_for(the_burden_of([]))


def test_an_episode_beside_a_chronic_illness_goes_and_the_chronic_one_stays():
    patient = _patient("Diabetic Ketoacidosis (DKA)", "Type 2 Diabetes Mellitus")
    background_settled(patient, [])
    assert patient["medical_conditions"] == ["Type 2 Diabetes Mellitus"]
    assert patient["baseline_comorbidity_burden"] == the_burden_of(["Type 2 Diabetes Mellitus"])


def test_a_patient_with_visits_keeps_a_list_a_chart_may_support():
    patient = _patient("Urinary Tract Infection")
    assert background_settled(patient, [{"metadata": {}}]) == {}
    assert patient["medical_conditions"] == ["Urinary Tract Infection"]


def test_a_settled_patient_is_settled_again_by_nothing():
    patient = _patient("Community-acquired pneumonia")
    background_settled(patient, [])
    assert background_settled(patient, []) == {}


def test_a_patient_with_no_list_at_all_has_nothing_to_settle():
    assert background_settled(_patient(), []) == {}


@lru_cache(maxsize=None)
def _cohort(name):
    patients_file, charts_file = COHORTS[name]
    return read(DATA_DIR / patients_file), read(DATA_DIR / charts_file)


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_chartless_patient_carries_an_episode_as_background(cohort):
    patients, charts = _cohort(cohort)
    assert [(one["mrn_no"], condition) for one in patients if not charts.get(one["mrn_no"])
            for condition in one["medical_conditions"] if is_an_episode(condition)] == []


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_every_burden_and_tier_still_follows_its_list(cohort):
    patients, _ = _cohort(cohort)
    assert [one["mrn_no"] for one in patients
            if one["baseline_comorbidity_burden"] != the_burden_of(one["medical_conditions"])
            or one["tier"] != the_tier_for(one["baseline_comorbidity_burden"])] == []
