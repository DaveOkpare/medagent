"""Naming the chronic kidney disease a record measures and never diagnoses."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from sampling.let_the_record_name_the_kidney_it_measures import (
    IT_IS_CHRONIC_AFTER_DAYS,
    RECOVERED,
    REDUCED,
    THE_STAGES,
    named_for,
    names_a_kidney,
    the_rate_each_visit_ends_on,
    the_stage_for,
    the_visits_it_never_came_back_from,
)


def visit(event: int, days: float, *rates_by_day: float) -> Dict[str, Any]:
    panels = [{"panel_name": "Renal", "day": position + 1,
               "metrics": [{"name": "Estimated Glomerular Filtration Rate",
                            "observed_value": f"{rate:g} mL/min/1.73m2"}]}
              for position, rate in enumerate(rates_by_day)]
    return {"metadata": {"event_index": event, "date_offset": f"-{days:g} days", "diagnoses": []},
            "lab_results": panels}


def patient(*conditions: str) -> Dict[str, Any]:
    return {"mrn_no": "PT000999", "medical_conditions": list(conditions)}


@pytest.mark.parametrize("rate,code", [(5.0, "N18.5"), (14.9, "N18.5"), (15.0, "N18.4"),
                                       (29.9, "N18.4")])
def test_a_rate_is_staged_by_what_it_is(rate: float, code: str) -> None:
    assert the_stage_for(rate).code == code


@pytest.mark.parametrize("rate", [30.0, 45.0, 90.0])
def test_a_rate_this_pass_does_not_stage(rate: float) -> None:
    assert the_stage_for(rate) is None


def test_the_rate_a_visit_ends_on_is_the_last_day_of_it() -> None:
    """An admission's last panel is the rate the patient went home with."""
    found = the_rate_each_visit_ends_on([visit(1, 100, 20.0, 40.0, 70.0)])
    assert found[0][1] == 70.0


def test_visits_come_back_oldest_first() -> None:
    found = the_rate_each_visit_ends_on([visit(2, 50, 20.0), visit(1, 500, 90.0)])
    assert [days for days, _, _ in found] == [500.0, 50.0]


def test_a_fall_that_never_came_back_is_chronic() -> None:
    encounters = [visit(1, 500, 90.0), visit(2, 300, 20.0), visit(3, 100, 18.0)]
    since = the_visits_it_never_came_back_from(encounters)
    assert [rate for _, rate, _ in since] == [20.0, 18.0]


def test_two_separate_injuries_each_recovering_are_not_chronic() -> None:
    """PT000056: readings of five and of ninety-five are two acute injuries, not one disease."""
    encounters = [visit(1, 500, 95.0), visit(2, 400, 5.0), visit(3, 300, 95.0),
                  visit(4, 100, 5.0)]
    assert the_visits_it_never_came_back_from(encounters) == []


def test_one_low_reading_on_one_bad_day_is_not_chronic() -> None:
    encounters = [visit(1, 500, 90.0), visit(2, 300, 20.0)]
    assert the_visits_it_never_came_back_from(encounters) == []


def test_a_fall_inside_three_months_is_not_yet_chronic() -> None:
    encounters = [visit(1, 500, 90.0), visit(2, 100, 20.0), visit(3, 50, 18.0)]
    assert 100.0 - 50.0 < IT_IS_CHRONIC_AFTER_DAYS
    assert the_visits_it_never_came_back_from(encounters) == []


def test_a_record_with_one_measurement_says_nothing() -> None:
    assert the_visits_it_never_came_back_from([visit(1, 100, 10.0)]) == []
    assert the_visits_it_never_came_back_from(None) == []
    assert the_visits_it_never_came_back_from([]) == []


@pytest.mark.parametrize("condition", [
    "Chronic Kidney Disease", "Chronic Kidney Disease on Dialysis", "Renal transplant",
    "Diabetic nephropathy", "CKD stage 4",
])
def test_a_problem_list_that_already_names_a_kidney(condition: str) -> None:
    assert names_a_kidney(patient(condition))


def test_a_problem_list_that_names_no_kidney() -> None:
    assert not names_a_kidney(patient("Hypertension", "Type 2 Diabetes Mellitus"))
    assert not names_a_kidney(patient())


def test_the_stage_goes_on_the_problem_list_and_at_each_visit_that_measured_it() -> None:
    who = patient("Hypertension")
    encounters = [visit(1, 500, 90.0), visit(2, 300, 12.0), visit(3, 100, 10.0)]
    changed = named_for(who, encounters)
    assert changed["coded at a visit that measured it"] == 2
    assert who["medical_conditions"][-1] == THE_STAGES[0].name
    assert encounters[0]["metadata"]["diagnoses"] == []
    assert encounters[2]["metadata"]["diagnoses"][0]["icd10_code"] == "N18.5"


def test_the_stage_is_the_one_the_most_recent_reading_puts_them_in() -> None:
    who = patient("Hypertension")
    named_for(who, [visit(1, 500, 90.0), visit(2, 300, 10.0), visit(3, 100, 25.0)])
    assert who["medical_conditions"][-1] == THE_STAGES[1].name


def test_a_patient_who_already_has_it_listed_is_left_alone() -> None:
    who = patient("Chronic Kidney Disease")
    encounters = [visit(1, 500, 90.0), visit(2, 300, 12.0), visit(3, 100, 10.0)]
    assert named_for(who, encounters) == {}
    assert encounters[2]["metadata"]["diagnoses"] == []


def test_naming_it_twice_changes_nothing_the_second_time() -> None:
    who = patient("Hypertension")
    encounters = [visit(1, 500, 90.0), visit(2, 300, 12.0), visit(3, 100, 10.0)]
    assert named_for(who, encounters)
    assert named_for(who, encounters) == {}


def test_a_visit_already_coding_a_kidney_is_not_coded_twice() -> None:
    who = patient("Hypertension")
    encounters = [visit(1, 500, 90.0), visit(2, 300, 12.0), visit(3, 100, 10.0)]
    encounters[1]["metadata"]["diagnoses"] = [{"name": "Acute kidney injury"}]
    named_for(who, encounters)
    assert len(encounters[1]["metadata"]["diagnoses"]) == 1


def test_the_thresholds_leave_room_between_reduced_and_recovered() -> None:
    assert REDUCED < RECOVERED


def test_no_record_in_the_corpus_still_measures_it_without_naming_it() -> None:
    for patient_file, emr_file in (("patients.json", "emr.json"),
                                   ("patient_eval.json", "emr_eval.json")):
        emr = json.loads(Path(f"src/data/{emr_file}").read_text())
        unnamed: List[str] = []
        for who in json.loads(Path(f"src/data/{patient_file}").read_text()):
            if names_a_kidney(who):
                continue
            since = the_visits_it_never_came_back_from(emr.get(who["mrn_no"]))
            if since and the_stage_for(since[-1][1]):
                unnamed.append(who["mrn_no"])
        assert not unnamed, unnamed
