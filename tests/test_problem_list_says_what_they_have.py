"""Putting each problem list right, and deriving the fields that summarise it."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from schema.base import ComorbidityBurden, ComplexityTier
from sampling.let_the_problem_list_say_what_they_have import (
    A_QUESTION_AS_A_LINK,
    THE_CANCER_WAS_FOUND,
    THE_OVERLAP,
    WHAT_THE_ENCOUNTERS_FOUND,
    settled_for,
    the_burden_of,
    the_links_settled,
    the_overlap_named,
    the_questions_settled,
    the_tier_for,
)


def patient(mrn: str = "PT000001", *conditions: str, **fields: Any) -> Dict[str, Any]:
    return {"mrn_no": mrn, "medical_conditions": list(conditions), **fields}


def visit(event: int, linked: Any = None) -> Dict[str, Any]:
    return {"metadata": {"event_index": event, "linked_condition": linked,
                         "is_condition_related": True}}


# --- two airway diseases

def test_asthma_beside_copd_becomes_the_overlap() -> None:
    listed = the_overlap_named(["Hypertension", "Asthma, chronic management and follow-up",
                                "Chronic Obstructive Pulmonary Disease (COPD)"])
    assert listed == ["Hypertension", THE_OVERLAP]


def test_asthma_without_copd_is_left_alone() -> None:
    assert the_overlap_named(["Asthma"]) == ["Asthma"]


def test_copd_without_asthma_is_left_alone() -> None:
    assert the_overlap_named(["Chronic Obstructive Pulmonary Disease (COPD)"]) == [
        "Chronic Obstructive Pulmonary Disease (COPD)"]


def test_the_overlap_still_answers_to_both_families() -> None:
    """The verifier knows an asthma family and a COPD family; one entry must satisfy both."""
    import re
    assert re.search(r"\basthma", THE_OVERLAP, re.I)
    assert re.search(r"\bCOPD\b|chronic obstructive", THE_OVERLAP, re.I)


# --- a question listed as a condition

def test_a_question_the_encounters_answered_is_named_for_the_answer() -> None:
    assert the_questions_settled("PT000112", ["Osteoarthritis",
                                              "Breast cancer / breast lump evaluation"]) == [
        "Osteoarthritis", "Breast cancer"]


def test_a_question_the_encounters_found_nothing_for_comes_off() -> None:
    assert the_questions_settled("PT000035", ["Obesity",
                                              "Breast cancer / breast lump evaluation"]) == [
        "Obesity"]


def test_a_patient_not_read_one_at_a_time_keeps_their_list() -> None:
    listed = ["Breast cancer / breast lump evaluation"]
    assert the_questions_settled("PT000999", listed) == listed


# --- the links in the plan and the record

def test_a_visit_linked_to_a_question_is_unlinked_from_it() -> None:
    who = patient("PT000035", expected_event_timeline=[
        {"event_index": 12, "linked_condition": "Breast cancer / breast lump evaluation",
         "is_condition_related": True}])
    encounters = [visit(12, "Breast cancer / breast lump evaluation")]
    assert the_links_settled(who, encounters) == 2
    assert who["expected_event_timeline"][0]["linked_condition"] is None
    assert who["expected_event_timeline"][0]["is_condition_related"] is False
    assert encounters[0]["metadata"]["linked_condition"] is None


def test_a_visit_whose_evaluation_found_the_cancer_is_linked_to_the_cancer() -> None:
    who = patient("PT000112", expected_event_timeline=[
        {"event_index": 7, "linked_condition": "Breast cancer / breast lump evaluation",
         "is_condition_related": True}])
    encounters = [visit(7, "Breast cancer / breast lump evaluation")]
    the_links_settled(who, encounters)
    assert who["expected_event_timeline"][0]["linked_condition"] == "Breast cancer"
    assert encounters[0]["metadata"]["linked_condition"] == "Breast cancer"
    assert encounters[0]["metadata"]["is_condition_related"] is True


def test_a_visit_linked_to_a_real_condition_is_left_alone() -> None:
    who = patient("PT000035", expected_event_timeline=[
        {"event_index": 1, "linked_condition": "Cerebral Palsy", "is_condition_related": True}])
    assert the_links_settled(who, [visit(1, "Cerebral Palsy")]) == 0


def test_every_cancer_that_was_found_is_named_in_the_table() -> None:
    for mrn in THE_CANCER_WAS_FOUND:
        assert WHAT_THE_ENCOUNTERS_FOUND.get(mrn), mrn


# --- the burden and the tier

@pytest.mark.parametrize("conditions,burden", [
    ([], ComorbidityBurden.NONE),
    (["Hypertension"], ComorbidityBurden.SINGLE),
    (["Hypertension", "Type 2 Diabetes Mellitus", "Dyslipidemia", "Obesity"],
     ComorbidityBurden.SINGLE),
    (["Hypertension", "Asthma"], ComorbidityBurden.MULTIPLE),
    (["Hypertension", "Asthma", "Epilepsy"], ComorbidityBurden.COMPLEX_MULTI_SYSTEM),
])
def test_the_burden_counts_systems_not_entries(conditions: List[str],
                                               burden: ComorbidityBurden) -> None:
    """Four components of the metabolic syndrome are one illness, not a complex cluster."""
    assert the_burden_of(conditions) == burden.value


@pytest.mark.parametrize("burden,tier", [
    (ComorbidityBurden.NONE, ComplexityTier.TIER_1),
    (ComorbidityBurden.SINGLE, ComplexityTier.TIER_2),
    (ComorbidityBurden.MULTIPLE, ComplexityTier.TIER_4),
    (ComorbidityBurden.COMPLEX_MULTI_SYSTEM, ComplexityTier.TIER_4),
])
def test_the_tier_comes_from_the_schemas_own_function(burden: ComorbidityBurden,
                                                      tier: ComplexityTier) -> None:
    assert the_tier_for(burden.value) == tier.value


def test_settling_twice_changes_nothing_the_second_time() -> None:
    who = patient("PT000118", "Asthma", "Chronic Obstructive Pulmonary Disease (COPD)",
                  "Epilepsy", baseline_comorbidity_burden="x", tier="y")
    assert settled_for(who, [])
    assert settled_for(who, []) == {}


def test_an_empty_patient_is_no_trouble() -> None:
    who = patient("PT000001")
    changed = settled_for(who, None)
    assert who["baseline_comorbidity_burden"] == ComorbidityBurden.NONE.value
    assert who["tier"] == ComplexityTier.TIER_1.value
    assert changed


# --- the corpus itself

def test_every_burden_matches_the_list_it_summarises() -> None:
    for cohort in ("patients.json", "patient_eval.json"):
        for who in json.loads(Path(f"src/data/{cohort}").read_text()):
            listed = who.get("medical_conditions") or []
            assert who["baseline_comorbidity_burden"] == the_burden_of(listed), who["mrn_no"]
            assert who["tier"] == the_tier_for(who["baseline_comorbidity_burden"]), who["mrn_no"]


def test_no_problem_list_holds_a_question_any_more() -> None:
    for cohort in ("patients.json", "patient_eval.json"):
        for who in json.loads(Path(f"src/data/{cohort}").read_text()):
            for condition in who.get("medical_conditions") or []:
                assert str(condition) not in A_QUESTION_AS_A_LINK, who["mrn_no"]


def test_no_patient_carries_asthma_and_copd_as_two_diseases() -> None:
    import re
    for cohort in ("patients.json", "patient_eval.json"):
        for who in json.loads(Path(f"src/data/{cohort}").read_text()):
            listed = [str(c) for c in who.get("medical_conditions") or []]
            asthma = [c for c in listed if re.search(r"\basthma", c, re.I) and THE_OVERLAP != c]
            copd = [c for c in listed if re.search(r"chronic obstructive|\bCOPD\b", c, re.I)
                    and THE_OVERLAP != c]
            assert not (asthma and copd), who["mrn_no"]
