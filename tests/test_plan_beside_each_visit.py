"""Keeping the plan a patient was written from in step with the record."""

from typing import Any, Dict

from sampling.the_plan_beside_each_visit import THE_SAME_FACT, kept_in_step, the_planned_event

TIMELINE = [{"event_index": 1, "planned_date_offset": "-2 years", "care_setting": "Outpatient Clinic",
             "severity": "Mild"},
            {"event_index": 3, "planned_date_offset": "-10 months",
             "care_setting": "Emergency Department", "severity": "Life Threatening"}]


def plan() -> list:
    return [dict(entry) for entry in TIMELINE]


def test_the_entry_for_a_visit_is_found_by_its_index() -> None:
    assert the_planned_event(plan(), 3)["care_setting"] == "Emergency Department"


def test_a_visit_the_plan_does_not_hold_returns_nothing() -> None:
    assert the_planned_event(plan(), 99) is None
    assert the_planned_event(None, 1) is None
    assert the_planned_event([], 1) is None


def test_the_plan_takes_the_date_setting_and_severity_the_record_holds() -> None:
    timeline = plan()
    changed = kept_in_step(the_planned_event(timeline, 3),
                           {"date_offset": "-242 days", "setting": "Outpatient Clinic",
                            "severity": "Moderate"})
    assert changed == 3
    assert timeline[1] == {"event_index": 3, "planned_date_offset": "-242 days",
                           "care_setting": "Outpatient Clinic", "severity": "Moderate"}


def test_a_plan_already_in_step_does_not_change() -> None:
    timeline = plan()
    assert kept_in_step(the_planned_event(timeline, 1),
                        {"date_offset": "-2 years", "setting": "Outpatient Clinic",
                         "severity": "Mild"}) == 0


def test_a_fact_the_record_does_not_hold_is_not_copied() -> None:
    timeline = plan()
    assert kept_in_step(the_planned_event(timeline, 3), {"severity": "Moderate"}) == 1
    assert timeline[1]["care_setting"] == "Emergency Department"


def test_no_entry_is_no_trouble() -> None:
    assert kept_in_step(None, {"severity": "Mild"}) == 0


def test_every_pair_names_a_field_in_each() -> None:
    for in_the_plan, in_the_record in THE_SAME_FACT:
        assert in_the_plan and in_the_record
    assert len({pair[0] for pair in THE_SAME_FACT}) == len(THE_SAME_FACT)
