"""Giving the second of two same-day visits a day of its own."""

from typing import Any, Dict, List

import pytest

from sampling.let_two_visits_have_two_days import (
    A_REVIEW_FOLLOWS_AFTER_DAYS,
    A_REVIEW_HAPPENS_AT,
    is_one_admission,
    same_day_groups,
    separated_for,
    the_days_of,
    the_room_after,
)


def visit(event: int, offset: str, condition: str = "Malaria",
          setting: str = "Outpatient Clinic", subjective: str = "") -> Dict[str, Any]:
    return {"metadata": {"event_index": event, "date_offset": offset, "setting": setting,
                         "diagnoses": [{"name": condition}]},
            "note": {"note": {"subjective": subjective}}}


def offsets(encounters: List[Dict[str, Any]]) -> List[str]:
    return [e["metadata"]["date_offset"] for e in encounters]


def test_two_notes_on_one_admission_are_left_as_they_are() -> None:
    encounters = [visit(1, "-10 months", setting="Inpatient Ward"),
                  visit(2, "-10 months", setting="Inpatient Ward")]
    assert is_one_admission(encounters)
    assert separated_for(encounters) == {}
    assert offsets(encounters) == ["-10 months", "-10 months"]


@pytest.mark.parametrize("setting", ["ICU / Intensive Care", "Inpatient Ward",
                                     "Surgical Inpatient Ward / Operating Room"])
def test_every_inpatient_setting_is_one_admission(setting: str) -> None:
    assert is_one_admission([visit(1, "-1 months", setting=setting)])


@pytest.mark.parametrize("setting", ["Outpatient Clinic", "Emergency Department"])
def test_a_clinic_or_emergency_visit_is_not_an_admission(setting: str) -> None:
    assert not is_one_admission([visit(1, "-1 months", setting=setting)])


def test_two_clinic_visits_on_one_day_are_separated() -> None:
    encounters = [visit(1, "-9 months"), visit(2, "-9 months"), visit(3, "-2 months")]
    assert separated_for(encounters)["given a day of its own"] == 1
    assert offsets(encounters)[0] == "-9 months"
    assert offsets(encounters)[1] == "-242 days"


def test_the_first_visit_keeps_the_day_they_shared() -> None:
    encounters = [visit(1, "-100 days"), visit(2, "-100 days")]
    separated_for(encounters)
    assert offsets(encounters)[0] == "-100 days"


def test_visits_with_different_conditions_are_not_a_pair() -> None:
    encounters = [visit(1, "-9 months", "Malaria"), visit(2, "-9 months", "Asthma")]
    assert same_day_groups(encounters) == []


def test_visits_in_different_settings_are_not_a_pair() -> None:
    encounters = [visit(1, "-9 months", setting="Outpatient Clinic"),
                  visit(2, "-9 months", setting="Emergency Department")]
    assert same_day_groups(encounters) == []


def test_a_visit_with_no_coded_diagnosis_is_not_a_pair() -> None:
    bare = {"metadata": {"event_index": 1, "date_offset": "-9 months",
                         "setting": "Outpatient Clinic", "diagnoses": []}}
    assert same_day_groups([bare, dict(bare)]) == []


def test_the_room_runs_to_the_next_visit_not_the_last_one() -> None:
    encounters = [visit(1, "-100 days"), visit(2, "-90 days"), visit(3, "-10 days")]
    assert the_room_after(1, encounters) == 10.0


def test_the_room_runs_to_today_when_nothing_follows() -> None:
    assert the_room_after(1, [visit(1, "-21 days")]) == 18.0


def test_the_room_is_bounded_by_the_next_visit_in_the_records_own_order() -> None:
    """PT000454: a third visit sharing the first visit's date leaves the second none."""
    encounters = [visit(1, "-3 weeks"), visit(2, "-3 weeks"),
                  visit(3, "-3 weeks", "Upper respiratory tract infection")]
    assert the_room_after(2, encounters) == 0.0
    assert the_days_of(encounters[:2], encounters) == [None, None]
    assert separated_for(encounters)["left, because there was no room for another day"] == 1


def test_a_later_visit_by_index_bounds_the_room_even_when_it_is_earlier_in_time() -> None:
    encounters = [visit(1, "-100 days"), visit(2, "-100 days"), visit(3, "-99 days"),
                  visit(4, "-10 days")]
    assert the_room_after(2, encounters) == 1.0


def test_a_visit_the_record_does_not_hold_has_no_room() -> None:
    assert the_room_after(99, [visit(1, "-10 days")]) == 0.0


def test_a_gap_is_capped_at_the_interval_a_review_takes() -> None:
    encounters = [visit(1, "-1000 days"), visit(2, "-1000 days"), visit(3, "-10 days")]
    days = the_days_of(encounters[:2], encounters)
    assert days == [1000.0, 1000.0 - A_REVIEW_FOLLOWS_AFTER_DAYS]


def test_three_visits_on_one_day_are_spread_across_the_room() -> None:
    encounters = [visit(1, "-30 days"), visit(2, "-30 days"), visit(3, "-30 days"),
                  visit(4, "-18 days")]
    assert the_days_of(encounters[:3], encounters) == [30.0, 26.0, 22.0]


def test_no_room_means_the_visits_stay_where_they_are() -> None:
    encounters = [visit(1, "-30 days"), visit(2, "-30 days"), visit(3, "-29 days")]
    assert the_days_of(encounters[:2], encounters) == [None, None]
    assert separated_for(encounters)["left, because there was no room for another day"] == 1


def test_a_review_written_at_the_emergency_door_moves_to_the_clinic() -> None:
    encounters = [visit(1, "-90 days", setting="Emergency Department"),
                  visit(2, "-90 days", setting="Emergency Department",
                        subjective="Eric presents for follow‑up after his first seizure."),
                  visit(3, "-10 days")]
    changed = separated_for(encounters)
    assert changed["a review moved out of the emergency department"] == 1
    assert encounters[1]["metadata"]["setting"] == A_REVIEW_HAPPENS_AT
    assert encounters[0]["metadata"]["setting"] == "Emergency Department"


def test_an_arrival_at_the_emergency_door_stays_there() -> None:
    encounters = [visit(1, "-90 days", setting="Emergency Department"),
                  visit(2, "-90 days", setting="Emergency Department",
                        subjective="Eric was brought in after a witnessed seizure."),
                  visit(3, "-10 days")]
    separated_for(encounters)
    assert encounters[1]["metadata"]["setting"] == "Emergency Department"


def test_an_unreadable_date_leaves_the_visits_alone() -> None:
    encounters = [visit(1, "sometime"), visit(2, "sometime")]
    assert the_days_of(encounters, encounters) == [None, None]


def test_an_empty_record_is_no_trouble() -> None:
    assert separated_for(None) == {}
    assert separated_for([]) == {}
    assert separated_for([{"metadata": {}}]) == {}
