"""A persona carries no small slip its own record contradicts.

Covers `let_a_persona_carry_no_small_slip`: who counts as retired with no reason and how the occupation is
extended without moving the working life, the household a marital status allows, the decision maker a small
child can have, the cultural block taken out of a brief that quotes a visit its patient lacks, and that none of
the four faults is left in either cohort.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from data.presentation_axes import work_life_of
from sampling.let_a_persona_carry_no_small_slip import (
    BRIEFS_QUOTING_A_VISIT_THEY_LACK,
    THE_CULTURAL_BLOCK,
    THE_DECISION_MAKER_A_CHILD_HAS,
    THE_HOUSEHOLD_A_RECORD_ALLOWS,
    TOOK_EARLY_RETIREMENT,
    is_retired_with_no_reason,
    patient_settled,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _patient(**fields):
    return {"mrn_no": "PT1", "age": 34.0, "occupation": "Retired bank manager", "has_disability": False,
            "medical_conditions": [], "sociocultural": {"household_structure": "Lives with family",
                                                        "health_decision_maker": "Self"}, **fields}


def test_a_young_retiree_with_no_condition_and_no_disability_has_no_reason():
    assert is_retired_with_no_reason(_patient())


@pytest.mark.parametrize("fields", [{"has_disability": True}, {"medical_conditions": ["Asthma"]}, {"age": 61.0},
                                    {"occupation": "Bank manager"},
                                    {"occupation": "Retired fisherman, now unable to work due to a stroke"}])
def test_a_reason_in_the_record_or_an_age_that_needs_none_is_not_the_fault(fields):
    assert not is_retired_with_no_reason(_patient(**fields))


def test_the_retirement_reason_is_added_and_the_working_life_is_the_same():
    patient = _patient()
    assert patient_settled(patient, []) == {"retired early with a reason": 1}
    assert patient["occupation"] == f"Retired bank manager{TOOK_EARLY_RETIREMENT}"
    assert work_life_of(patient["occupation"], 34.0) == work_life_of("Retired bank manager", 34.0)
    assert patient_settled(patient, []) == {}


def test_the_corpus_forms_of_a_retired_occupation_keep_their_working_life():
    for occupation in ("Retired, previously ran a small food stall", "Retired tailor", "Retired farmer"):
        assert work_life_of(f"{occupation}{TOOK_EARLY_RETIREMENT}", 32.0) == work_life_of(occupation, 32.0)


def test_a_household_a_marital_status_denies_is_replaced_once():
    patient = _patient(mrn_no="PT001463", age=49.0, occupation="Homemaker")
    patient["sociocultural"]["household_structure"] = "Nuclear family, lives with spouse and children"
    assert patient_settled(patient, []) == {"household beside a marital status": 1}
    assert patient["sociocultural"]["household_structure"] == THE_HOUSEHOLD_A_RECORD_ALLOWS["PT001463"]
    assert patient_settled(patient, []) == {}


@pytest.mark.parametrize("maker", ["Self", "Spouse / Partner"])
def test_a_small_child_is_decided_for_by_a_parent_or_elder(maker):
    patient = _patient(age=4.0, occupation="None (pre-school age)")
    patient["sociocultural"]["health_decision_maker"] = maker
    assert patient_settled(patient, []) == {"child's decision maker": 1}
    assert patient["sociocultural"]["health_decision_maker"] == THE_DECISION_MAKER_A_CHILD_HAS


def test_a_teenager_who_consults_for_themselves_keeps_deciding_for_themselves():
    patient = _patient(age=13.0, occupation="Student")
    assert patient_settled(patient, []) == {}


def test_the_cultural_block_comes_out_and_the_length_sentence_stays_a_space_away():
    brief = ("Along the way, expect the assistant to need to: record it.Cultural grounding for this segment: at that "
             "visit, X was prescribed Y. Since then, Z. a diet heavy in swallow This conversation's angle on that visit "
             "is the cost. Length and register: they over-explain.")
    assert THE_CULTURAL_BLOCK.sub("", brief) == (
        "Along the way, expect the assistant to need to: record it. Length and register: they over-explain.")


def test_a_brief_with_no_block_is_unchanged():
    assert THE_CULTURAL_BLOCK.sub("", "Along the way. Length and register: they dictate.") == \
        "Along the way. Length and register: they dictate."


@lru_cache(maxsize=None)
def _cohort(name):
    patients_file = {"train": "patients.json", "eval": "patient_eval.json"}[name]
    return read(DATA_DIR / patients_file)


@pytest.mark.parametrize("cohort", ["train", "eval"])
def test_no_cohort_holds_a_retiree_with_no_reason_or_a_small_child_who_decides(cohort):
    patients = _cohort(cohort)
    assert [one["mrn_no"] for one in patients if is_retired_with_no_reason(one)] == []
    assert [one["mrn_no"] for one in patients if float(one["age"]) < 6.0 and
            one["sociocultural"]["health_decision_maker"] in ("Self", "Spouse / Partner")] == []


def test_no_patient_lives_with_a_spouse_beside_a_marital_status_that_has_none():
    held = {one["mrn_no"]: one for one in _cohort("train")}
    for mrn in THE_HOUSEHOLD_A_RECORD_ALLOWS:
        assert held[mrn]["sociocultural"]["household_structure"] == THE_HOUSEHOLD_A_RECORD_ALLOWS[mrn]


def test_no_brief_of_a_chartless_patient_quotes_a_visit_it_lacks():
    seeds = read(DATA_DIR / "session_seeds.json")
    for mrn in BRIEFS_QUOTING_A_VISIT_THEY_LACK:
        for sitting in seeds[mrn]["sessions"]:
            for segment in sitting["segments"]:
                assert "Cultural grounding" not in segment["details"] and "that visit" not in segment["details"]
