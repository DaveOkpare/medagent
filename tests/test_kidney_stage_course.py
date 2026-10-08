"""Holding a stated chronic kidney stage to the course the kidney has taken."""

from sampling.hold_the_kidney_stage_to_its_course import stages_held, the_rungs_named


def visit(offset: str, *diagnoses: str, rate: float | None = None, note: str = "") -> dict:
    encounter = {"metadata": {"date_offset": offset,
                              "diagnoses": [{"name": name} for name in diagnoses]},
                 "note": {"note": {"assessment": note}} if note else {"note": {}}}
    if rate is not None:
        encounter["lab_results"] = [{"metrics": [{"name": "eGFR (CKD-EPI)",
                                                  "observed_value": f"{rate} mL/min/1.73 m2"}]}]
    return encounter


def test_a_stage_is_read_wherever_a_visit_names_one() -> None:
    assert the_rungs_named(visit("-1 year", "Chronic kidney disease, stage 5")) == [4]
    assert the_rungs_named(visit("-1 year", note="background chronic kidney disease stage 3")) == [2]


def test_the_halves_of_stage_three_share_a_rung() -> None:
    assert the_rungs_named(visit("-1 year", "Chronic kidney disease, stage 3b")) == [2]


def test_a_visit_naming_no_stage_names_nothing() -> None:
    assert the_rungs_named(visit("-1 year", "Malaria")) == []


def test_a_stage_that_improves_is_brought_back_to_the_one_reached() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 5"),
                  visit("-1 year", note="known hypertension, chronic kidney disease stage 3")]
    assert stages_held(encounters) == 1
    assert the_rungs_named(encounters[1]) == [4]


def test_a_stage_that_worsens_is_progression_and_stays() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 3"),
                  visit("-1 year", "Chronic kidney disease, stage 5")]
    assert stages_held(encounters) == 0
    assert the_rungs_named(encounters[1]) == [4]


def test_an_acute_injury_may_name_one_stage_worse_without_becoming_the_floor() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 3"),
                  visit("-2 years", "Acute kidney injury", "Chronic kidney disease, stage 4"),
                  visit("-1 year", "Chronic kidney disease, stage 3")]
    assert stages_held(encounters) == 0


def test_an_injury_naming_two_stages_worse_is_brought_back() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 2"),
                  visit("-1 year", "Acute kidney injury", "Chronic kidney disease, stage 5")]
    assert stages_held(encounters) == 1
    assert the_rungs_named(encounters[1]) == [2]


def test_a_measured_visit_sets_the_floor_and_is_left_for_the_rate_to_settle() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 1", rate=9.0),
                  visit("-1 year", note="chronic kidney disease stage 3 on the problem list")]
    assert stages_held(encounters) == 1
    assert the_rungs_named(encounters[0]) == [0]
    assert the_rungs_named(encounters[1]) == [4]


def test_the_first_visit_has_no_course_behind_it_and_is_left_as_it_stands() -> None:
    encounters = [visit("-3 years", "Acute kidney injury", "Chronic kidney disease, stage 4"),
                  visit("-1 year", "Chronic kidney disease, stage 4")]
    assert stages_held(encounters) == 0
    assert the_rungs_named(encounters[0]) == [3]


def test_a_rate_measured_during_an_injury_does_not_become_the_course() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 3", rate=40.0),
                  visit("-2 years", "Acute kidney injury", rate=9.0),
                  visit("-1 year", note="background chronic kidney disease stage 3")]
    assert stages_held(encounters) == 0
    assert the_rungs_named(encounters[2]) == [2]


def test_a_record_with_no_stages_anywhere_reports_nothing() -> None:
    assert stages_held([visit("-1 year", "Malaria"), visit("-2 months", "Pneumonia")]) == 0


def test_every_mention_in_a_passage_is_settled_not_just_the_first() -> None:
    encounters = [visit("-3 years", "Chronic kidney disease, stage 5"),
                  visit("-1 year", note="chronic kidney disease stage 3; later, CKD stage 3 again")]
    stages_held(encounters)
    assert the_rungs_named(encounters[1]) == [4, 4]
