"""A minted patient leads a working life that is not the one they were copied from.

Covers `let_each_minted_patient_lead_a_working_life_of_their_own`: every row, the condition that
makes a move safe, the state of the twin class on both sides of it, and the thirty-eight the
corpus's own vocabulary cannot move.
"""

import functools
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from data.presentation_axes import (
    COST_OF_IT,
    _PROMPTED_BY_WORK_LIFE,
    stable_choice,
    work_life_of,
)
from sampling.let_each_minted_patient_lead_a_working_life_of_their_own import (
    AS_THE_WORKING_LIFE_SHOULD_READ,
    GROUPS_LEFT,
    LEFT_WHERE_THEY_ARE,
    OF_THOSE_ALREADY_OUT_OF_THE_CLASS,
    OF_THOSE_A_CHILD_OR_A_LIFE_THE_ILLNESS_DESCRIBES,
    OF_THOSE_EVERY_ALTERNATIVE_MOVES_ANOTHER_LABEL,
    OF_THOSE_NOTHING_ELSE_IN_THE_CELL,
    OF_THOSE_WHAT_IS_LEFT_READS_WORSE_THAN_THE_TWIN,
    PATIENTS_LEFT,
    WORKING_LIVES_MOVED,
    the_record_allows,
    the_working_life_is_the_same,
    the_working_life_settled,
)

A_ROW = pytest.mark.parametrize("row", AS_THE_WORKING_LIFE_SHOULD_READ,
                                ids=[row.mrn for row in AS_THE_WORKING_LIFE_SHOULD_READ])


@functools.lru_cache(maxsize=1)
def the_train_cohort():
    """The train cohort, keyed by record number."""
    return {str(patient.get("mrn_no")): patient
            for patient in read(ROOT / "src" / "data" / "patients.json")}


@functools.lru_cache(maxsize=1)
def every_occupation():
    """Every (nationality, sex, occupation) either cohort writes."""
    return {(patient["nationality"], patient["sex"], str(patient.get("occupation")))
            for name in ("patients.json", "patient_eval.json")
            for patient in read(ROOT / "src" / "data" / name)}


def a_persona(patient):
    """The eight fields a reader sees as one life twice over."""
    culture = patient.get("sociocultural") or {}
    return (patient["age"], patient["sex"], patient.get("occupation"), patient["nationality"],
            patient.get("marital_status"), tuple(patient.get("medical_conditions") or []),
            culture.get("education_level"), culture.get("religion"))


# ==========================================================================
# EVERY ROW
# ==========================================================================

@A_ROW
def test_each_record_reads_as_the_row_settles_it(row):
    assert the_train_cohort()[row.mrn]["occupation"] == row.instead


@A_ROW
def test_each_move_keeps_the_kind_of_day_the_prose_was_written_for(row):
    """The one safety condition: `COST_OF_IT` is drawn from the `WorkLife`, not the occupation."""
    age = float(the_train_cohort()[row.mrn]["age"])
    assert the_working_life_is_the_same(row.was, row.instead, age)


@A_ROW
def test_each_move_leaves_both_prose_pools_drawing_the_same_sentence(row):
    """Not only the same `WorkLife`: the sentence each pool yields for a segment is recomputed."""
    age = float(the_train_cohort()[row.mrn]["age"])
    before, after = work_life_of(row.was, age), work_life_of(row.instead, age)
    for keys in (("a-session", "SEG-01"), ("another", "SEG-03")):
        assert (stable_choice(COST_OF_IT[before], "cost", *keys)
                == stable_choice(COST_OF_IT[after], "cost", *keys))
        was_prompted = _PROMPTED_BY_WORK_LIFE.get(before, ())
        now_prompted = _PROMPTED_BY_WORK_LIFE.get(after, ())
        assert was_prompted == now_prompted


@A_ROW
def test_each_new_working_life_is_one_the_corpus_writes_for_that_nationality_and_sex(row):
    patient = the_train_cohort()[row.mrn]
    assert (patient["nationality"], patient["sex"], row.instead) in every_occupation()


@A_ROW
def test_each_new_working_life_is_one_the_records_age_and_schooling_admit(row):
    assert the_record_allows(the_train_cohort()[row.mrn], row.instead)


@A_ROW
def test_no_row_takes_a_working_life_somebody_in_its_own_group_already_holds(row):
    patient = the_train_cohort()[row.mrn]
    beside = [other for other in the_train_cohort().values()
              if other is not patient
              and other["age"] == patient["age"] and other["sex"] == patient["sex"]
              and other["nationality"] == patient["nationality"]
              and (other.get("medical_conditions") or []) ==
              (patient.get("medical_conditions") or [])]
    assert row.instead not in {str(other.get("occupation")) for other in beside}


@A_ROW
def test_a_settled_working_life_is_not_written_twice(row):
    assert the_working_life_settled(the_train_cohort()[row.mrn], row) is False


def test_a_move_that_would_change_the_kind_of_day_is_refused():
    """A trader who becomes a driver loses the market sentences written for the segment."""
    row = type(AS_THE_WORKING_LIFE_SHOULD_READ[0])("PT000650", "Textile trader", "Taxi driver")
    patient = {"age": 44.0, "occupation": "Textile trader",
               "sociocultural": {"education_level": "Secondary Education"}}
    with pytest.raises(ValueError, match="different working life"):
        the_working_life_settled(patient, row)


def test_a_move_the_schooling_cannot_reach_is_refused():
    row = type(AS_THE_WORKING_LIFE_SHOULD_READ[0])("PT000001", "Market trader", "Pharmacist")
    patient = {"age": 44.0, "occupation": "Market trader",
               "sociocultural": {"education_level": "No Formal Education"}}
    with pytest.raises(ValueError):
        the_working_life_settled(patient, row)


def test_a_record_holding_neither_working_life_is_refused():
    patient = {"age": 44.0, "occupation": "Fisherman", "sociocultural": {}}
    with pytest.raises(ValueError, match="not the one measured"):
        the_working_life_settled(patient, AS_THE_WORKING_LIFE_SHOULD_READ[0])


# ==========================================================================
# THE CLASS, ON BOTH SIDES OF THE MOVE
# ==========================================================================

def the_twin_groups(occupations):
    """Every group of records sharing a persona, under a given reading of the occupations."""
    grouped = defaultdict(list)
    for mrn, patient in the_train_cohort().items():
        grouped[a_persona({**patient, "occupation": occupations.get(mrn,
                                                                   patient.get("occupation"))})
                ].append(mrn)
    return [sorted(members) for members in grouped.values() if len(members) > 1]


def test_the_class_is_where_the_pass_says_it_leaves_it():
    groups = the_twin_groups({})
    assert len(groups) == GROUPS_LEFT
    assert sum(len(members) for members in groups) == PATIENTS_LEFT


def test_putting_every_working_life_back_reopens_the_class():
    """The counter-check: without these forty-two the class is half again as large."""
    was = {row.mrn: row.was for row in AS_THE_WORKING_LIFE_SHOULD_READ}
    groups = the_twin_groups(was)
    assert len(groups) > GROUPS_LEFT
    assert sum(len(members) for members in groups) > PATIENTS_LEFT


def test_no_move_made_two_records_one_person_that_were_not_before():
    """A redraw can collide as easily as it can separate, so no group may have grown."""
    moved = {row.mrn for row in AS_THE_WORKING_LIFE_SHOULD_READ}
    assert not [members for members in the_twin_groups({}) if set(members) & moved]


def test_the_roster_is_the_size_it_was_measured_as():
    assert len(AS_THE_WORKING_LIFE_SHOULD_READ) == WORKING_LIVES_MOVED
    assert len({row.mrn for row in AS_THE_WORKING_LIFE_SHOULD_READ}) == WORKING_LIVES_MOVED


def test_the_residue_adds_up_to_what_was_left():
    assert (OF_THOSE_A_CHILD_OR_A_LIFE_THE_ILLNESS_DESCRIBES
            + OF_THOSE_NOTHING_ELSE_IN_THE_CELL
            + OF_THOSE_EVERY_ALTERNATIVE_MOVES_ANOTHER_LABEL
            + OF_THOSE_WHAT_IS_LEFT_READS_WORSE_THAN_THE_TWIN == LEFT_WHERE_THEY_ARE)


def test_one_of_the_forty_had_already_left_the_class():
    """His marriage followed his household first, and he still held his neighbour's trade."""
    moved = {row.mrn for row in AS_THE_WORKING_LIFE_SHOULD_READ}
    assert "PT000650" in moved
    assert OF_THOSE_ALREADY_OUT_OF_THE_CLASS == 1


# ==========================================================================
# WHAT THE SAFETY CONDITION RESTS ON
# ==========================================================================

def test_the_kind_of_day_is_what_the_prose_is_drawn_from():
    """If `COST_OF_IT` were keyed on the occupation this pass would strand every sentence."""
    assert work_life_of("Retired trader", 77.0) in COST_OF_IT
    assert work_life_of("Retired civil servant", 77.0) is work_life_of("Retired trader", 77.0)
    assert work_life_of("Fishmonger", 46.0) is not work_life_of("Fisherman", 46.0)


def test_a_move_a_label_rule_would_follow_is_refused():
    """A nurse reads as clinically fluent, and the health literacy is spoken in the prose."""
    row = type(AS_THE_WORKING_LIFE_SHOULD_READ[0])("PT001462", "Bank branch manager",
                                                   "Nurse at a regional hospital")
    patient = the_train_cohort()["PT001462"]
    assert not the_record_allows({**patient, "occupation": row.was}, row.instead)
