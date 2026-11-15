"""Stopping two records describing the same person."""

import collections
from pathlib import Path
from typing import Any, Dict, List

import pytest

from data.corpus_files import read
from sampling.let_no_two_records_be_one_person import (
    _the_body_of,
    _the_household_of,
    a_body_nobody_holds,
    a_household_nobody_holds,
    a_name_nobody_holds,
    an_address_nobody_holds,
    settled,
    the_households_of_people_like,
    weighings_moved,
)
from sampling.share_out_the_catastrophes import Somebody, WhoTheCorpusKnows

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("patients.json", "patient_eval.json")


def patient(mrn: str, name: str, **fields: Any) -> Dict[str, Any]:
    record = {"mrn_no": mrn, "name": name, "sex": "F", "age": 30, "nationality": "Ugandan",
              "weight_kg": 60.0, "height_cm": 160.0,
              "address": "Plot 1, Hospital Road, Entebbe",
              "sociocultural": {"ethnicity": "Musoga", "residence_type": "Urban"}}
    record.update(fields)
    return record


def knowing(*people: Somebody) -> WhoTheCorpusKnows:
    return WhoTheCorpusKnows({}, (), people, ())


KNOWN = knowing(Somebody("Ugandan", "F", 30, "Namusisi", "Nabirye", "Trader", "Musoga"),
                Somebody("Ugandan", "F", 30, "Aisha", "Kyobe", "Nurse", "Musoga"))


def nobody_held() -> Dict[str, Any]:
    return {"names": set(), "addresses": set(), "bodies": set(), "households": set(),
            "phrasings": (("F", 30, "Lives with her sister"), ("F", 30, "Lives alone"),
                          ("M", 30, "Lives with his brother"), ("M", 30, "Lives alone"))}


# ---- redrawing one field --------------------------------------------------------------------

def test_a_free_name_comes_from_the_patients_own_people() -> None:
    drawn = a_name_nobody_holds(patient("PT1", "Sarah Nabirye"), KNOWN, {"Sarah Nabirye"})
    assert drawn is not None and drawn != "Sarah Nabirye"


def test_a_name_already_held_is_not_handed_out() -> None:
    held = {"Sarah Nabirye", "Namusisi Nabirye", "Aisha Nabirye"}
    drawn = a_name_nobody_holds(patient("PT1", "Sarah Nabirye"), KNOWN, held)
    assert drawn not in held


def test_a_free_house_stays_in_the_patients_own_town() -> None:
    drawn = an_address_nobody_holds(patient("PT1", "A B"), {"Plot 1, Hospital Road, Entebbe"})
    assert drawn is not None and drawn.endswith("Entebbe")


def test_a_free_house_is_not_the_one_already_held() -> None:
    taken = {"Plot 1, Hospital Road, Entebbe"}
    assert an_address_nobody_holds(patient("PT1", "A B"), taken) not in taken


def test_a_free_body_differs_from_the_one_already_held() -> None:
    first = patient("PT1", "A B")
    moved = a_body_nobody_holds(first, {_the_body_of(first)})
    assert moved["weight_kg"] != first["weight_kg"]
    assert moved["height_cm"] != first["height_cm"]


def test_a_body_moves_only_as_far_as_it_has_to() -> None:
    first = patient("PT1", "A B")
    moved = a_body_nobody_holds(first, {_the_body_of(first)})
    assert abs(moved["weight_kg"] - first["weight_kg"]) < 1.0


def test_a_body_with_no_figures_on_file_is_left_alone() -> None:
    bare = patient("PT1", "A B", weight_kg=None, height_cm=None)
    assert a_body_nobody_holds(bare, {_the_body_of(bare)}) == {}


# ---- settling a record ----------------------------------------------------------------------

def test_the_first_record_of_a_name_keeps_it() -> None:
    held, first = nobody_held(), patient("PT1", "Sarah Nabirye")
    assert settled(first, held, KNOWN) == {}
    assert first["name"] == "Sarah Nabirye"


def test_a_second_record_of_one_name_is_renamed_and_says_so() -> None:
    held = nobody_held()
    settled(patient("PT1", "Sarah Nabirye"), held, KNOWN)
    second = patient("PT2", "Sarah Nabirye", address="Plot 9, Market Road, Jinja")
    changes = settled(second, held, KNOWN)
    assert second["name"] != "Sarah Nabirye"
    assert changes["Sarah"] == second["name"].split()[0]


def test_a_second_record_at_one_address_is_rehoused_and_says_so() -> None:
    held = nobody_held()
    settled(patient("PT1", "Sarah Nabirye"), held, KNOWN)
    second = patient("PT2", "Aisha Kyobe")
    changes = settled(second, held, KNOWN)
    assert second["address"] != "Plot 1, Hospital Road, Entebbe"
    assert second["address"].endswith("Entebbe")
    assert changes["Plot 1"] == second["address"].split(",")[0]


def test_rehousing_moves_the_coordinates_with_the_house() -> None:
    held = nobody_held()
    first = patient("PT1", "Sarah Nabirye")
    settled(first, held, KNOWN)
    second = patient("PT2", "Aisha Kyobe")
    settled(second, held, KNOWN)
    assert "lat" in second["coordinates"] and "lng" in second["coordinates"]


def test_a_second_record_with_one_body_is_moved_off_it() -> None:
    held = nobody_held()
    settled(patient("PT1", "Sarah Nabirye"), held, KNOWN)
    second = patient("PT2", "Aisha Kyobe", address="Plot 9, Market Road, Jinja")
    settled(second, held, KNOWN)
    assert second["weight_kg"] != 60.0


def test_a_record_sharing_nothing_is_left_as_it_stands() -> None:
    held = nobody_held()
    settled(patient("PT1", "Sarah Nabirye"), held, KNOWN)
    other = patient("PT2", "Aisha Kyobe", address="Plot 9, Market Road, Jinja",
                    weight_kg=71.0, height_cm=158.0)
    assert settled(other, held, KNOWN) == {}
    assert other["weight_kg"] == 71.0


def test_a_household_is_drawn_from_people_of_the_same_sex() -> None:
    """The phrasings are gendered, so drawing from the whole corpus hands a woman a wife."""
    described = (("F", 30, "Lives with her sister"), ("M", 30, "Lives with his wife"))
    hers = the_households_of_people_like(patient("PT1", "A B", sex="F"), described)
    assert hers == ("Lives with her sister",)


def test_a_household_is_drawn_from_people_of_about_the_same_age() -> None:
    described = (("F", 20, "Shares a room with other students"),
                 ("F", 70, "Lives with adult children who help provide care"))
    young = the_households_of_people_like(patient("PT1", "A B", age=21), described)
    assert young == ("Shares a room with other students",)


def test_a_second_record_of_one_household_in_one_town_is_moved_off_it() -> None:
    held = nobody_held()
    first = patient("PT1", "Sarah Nabirye")
    first["sociocultural"]["household_structure"] = "Lives alone"
    settled(first, held, KNOWN)
    second = patient("PT2", "Aisha Kyobe", address="Plot 9, Hospital Road, Entebbe")
    second["sociocultural"]["household_structure"] = "Lives alone"
    settled(second, held, KNOWN)
    assert _the_household_of(second) != _the_household_of(first)


def test_a_household_in_another_town_is_free_to_be_the_same() -> None:
    held = nobody_held()
    first = patient("PT1", "Sarah Nabirye")
    first["sociocultural"]["household_structure"] = "Lives alone"
    settled(first, held, KNOWN)
    elsewhere = patient("PT2", "Aisha Kyobe", address="Plot 9, Market Road, Jinja")
    elsewhere["sociocultural"]["household_structure"] = "Lives alone"
    settled(elsewhere, held, KNOWN)
    assert elsewhere["sociocultural"]["household_structure"] == "Lives alone"


def test_a_household_falls_back_to_moving_the_height() -> None:
    held = nobody_held()
    held["phrasings"] = (("F", 30, "Lives alone"),)
    first = patient("PT1", "Sarah Nabirye")
    first["sociocultural"]["household_structure"] = "Lives alone"
    settled(first, held, KNOWN)
    second = patient("PT2", "Aisha Kyobe", address="Plot 9, Hospital Road, Entebbe")
    second["sociocultural"]["household_structure"] = "Lives alone"
    settled(second, held, KNOWN)
    assert second["height_cm"] != first["height_cm"]


# ---- keeping the visits in step --------------------------------------------------------------

def visit(weight: float, height: float) -> Dict[str, Any]:
    return {"metadata": {"date_offset": "-1 month"}, "vitals": {"weight_kg": weight,
                                                                "height_cm": height}}


def test_the_visit_that_charted_the_old_body_moves_with_it() -> None:
    encounters: List[Dict[str, Any]] = [visit(60.0, 160.0)]
    assert weighings_moved(encounters, (30, "F", 60.0, 160.0),
                           {"weight_kg": 60.4, "height_cm": 160.6}) == 1
    assert encounters[0]["vitals"]["weight_kg"] == 60.4


def test_a_visit_that_charted_a_different_body_is_left_alone() -> None:
    encounters = [visit(55.0, 158.0)]
    assert weighings_moved(encounters, (30, "F", 60.0, 160.0),
                           {"weight_kg": 60.4, "height_cm": 160.6}) == 0
    assert encounters[0]["vitals"]["weight_kg"] == 55.0


# ---- the corpus itself -----------------------------------------------------------------------

def stored() -> List[Dict[str, Any]]:
    return [person for name in COHORTS
            for person in read(DATA_DIR / name)]


def shared(field: str) -> Dict[Any, List[str]]:
    held = collections.defaultdict(list)
    for person in stored():
        held[field(person) if callable(field) else person.get(field)].append(person["mrn_no"])
    return {value: mrns for value, mrns in held.items() if value and len(mrns) > 1}


def test_no_two_patients_in_the_corpus_share_a_name() -> None:
    assert shared("name") == {}


def test_no_two_patients_in_the_corpus_share_a_house() -> None:
    assert shared("address") == {}


def test_no_two_patients_in_the_corpus_share_a_phone_number() -> None:
    assert shared("phone_number") == {}


def test_no_two_patients_in_the_corpus_share_a_body() -> None:
    assert shared(_the_body_of) == {}


@pytest.mark.parametrize("field", ("name", "address", "phone_number"))
def test_every_patient_has_one_of_their_own(field: str) -> None:
    missing = [person["mrn_no"] for person in stored() if not person.get(field)]
    assert missing == []


def test_a_redrawn_household_never_gives_a_single_man_a_wife_or_a_child_a_husband():
    described = (("M", 62, "Lives with wife; children abroad"), ("M", 62, "Lives alone"),
                 ("F", 8, "Lives with her husband"), ("F", 8, "Lives with parents and one sibling"))
    single_man = {**patient("PT1", "A B"), "sex": "M", "age": 62, "marital_status": "Single, never married"}
    girl = {**patient("PT2", "C D"), "sex": "F", "age": 8, "marital_status": "Single"}
    assert the_households_of_people_like(single_man, described) == ("Lives alone",)
    assert the_households_of_people_like(girl, described) == ("Lives with parents and one sibling",)
