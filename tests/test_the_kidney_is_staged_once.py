"""Staging a kidney once: the code from the name, and no stage getting better."""

from typing import Any, Dict, List

from sampling.let_the_kidney_be_staged_once import (
    THE_CODE_FOR_EACH_STAGE,
    the_codes_written_from_their_names,
    the_stage_named_in,
    the_stage_never_improving,
)


def visit(index: int, name: str = "", code: str = "", **note: str) -> Dict[str, Any]:
    diagnoses = [{"name": name, "icd10_code": code}] if name else []
    return {"metadata": {"event_index": index, "diagnoses": diagnoses},
            "note": {"note": dict(note)}}


def test_a_name_states_the_stage_only_for_a_kidney() -> None:
    assert the_stage_named_in("Chronic kidney disease, stage 4") == 4
    assert the_stage_named_in("Stage 2 essential hypertension") is None
    assert the_stage_named_in("Chronic kidney disease, unspecified stage") is None


def test_the_code_follows_the_name() -> None:
    encounters = [visit(1, "Chronic kidney disease, stage 5", "N18.3")]
    assert the_codes_written_from_their_names(encounters) == 1
    assert encounters[0]["metadata"]["diagnoses"][0]["icd10_code"] == THE_CODE_FOR_EACH_STAGE[5]


def test_a_code_already_right_is_left_alone() -> None:
    encounters = [visit(1, "Chronic kidney disease, stage 3", "N18.3")]
    assert the_codes_written_from_their_names(encounters) == 0


def test_a_code_that_is_not_a_staged_kidney_is_left_alone() -> None:
    encounters = [visit(1, "Chronic kidney disease, stage 5", "D57.9")]
    assert the_codes_written_from_their_names(encounters) == 0


def staged_run(**later: str) -> List[Dict[str, Any]]:
    return [visit(1, "Chronic kidney disease, stage 5", "N18.5"), visit(2, **later)]


def test_a_stage_below_the_worst_is_raised() -> None:
    encounters = staged_run(assessment="Background of chronic kidney disease stage 4, stable.")
    assert the_stage_never_improving(encounters) == 1
    assert "chronic kidney disease stage 5" in encounters[1]["note"]["note"]["assessment"]


def test_the_stage_is_raised_where_it_comes_first() -> None:
    encounters = staged_run(subjective="a man with stage 4 chronic kidney disease and gout.")
    assert the_stage_never_improving(encounters) == 1
    assert "stage 5 chronic kidney disease" in encounters[1]["note"]["note"]["subjective"]


def test_a_stage_argued_from_a_rate_is_left_alone() -> None:
    encounters = staged_run(objective="CKD stage 4 with eGFR ~55 mL/min/1.73m2 stable.")
    assert the_stage_never_improving(encounters) == 0
    assert "stage 4" in encounters[1]["note"]["note"]["objective"]


def test_a_whole_note_is_passed_over_for_one_such_clause() -> None:
    encounters = staged_run(objective="CKD stage 4 with eGFR ~55 mL/min/1.73m2.",
                            assessment="Background of chronic kidney disease stage 4.")
    assert the_stage_never_improving(encounters) == 0
    assert "stage 4" in encounters[1]["note"]["note"]["assessment"]


def test_a_worsening_stage_is_left_alone() -> None:
    encounters = [visit(1, "Chronic kidney disease, stage 3", "N18.3"),
                  visit(2, assessment="chronic kidney disease stage 4 now.")]
    assert the_stage_never_improving(encounters) == 0


def test_a_stage_before_any_staging_is_left_alone() -> None:
    encounters = [visit(1, assessment="chronic kidney disease stage 3 on screening."),
                  visit(2, "Chronic kidney disease, stage 5", "N18.5")]
    assert the_stage_never_improving(encounters) == 0


def test_a_named_stage_below_the_worst_is_raised_with_its_code() -> None:
    encounters = [visit(1, "Chronic kidney disease, stage 5", "N18.5"),
                  visit(2, "Chronic Kidney Disease, stage 4 (severe)", "N18.4")]
    assert the_stage_never_improving(encounters) == 1
    diagnosis = encounters[1]["metadata"]["diagnoses"][0]
    assert "stage 5" in diagnosis["name"] and diagnosis["icd10_code"] == "N18.5"


def test_an_acute_injury_stage_is_not_a_kidney_disease_stage() -> None:
    encounters = staged_run(assessment="Acute kidney injury (AKI) stage 3 on top of it.")
    assert the_stage_never_improving(encounters) == 0


def test_it_settles() -> None:
    encounters = staged_run(assessment="Background of chronic kidney disease stage 4, stable.")
    the_stage_never_improving(encounters)
    assert the_stage_never_improving(encounters) == 0
