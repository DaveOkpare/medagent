"""The disability flag follows the body the record describes."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_disability_flag_follow_the_body import (
    is_disabling,
    settled,
    the_sight_is_affected,
)

AN_EYE_EXAMINATION = [{"note": {"objective": "Horizontal nystagmus, marked photophobia."}}]


@pytest.mark.parametrize("condition", [
    "Below-knee amputation after a landmine blast",
    "Transtibial amputation, left",
    "Cerebral Palsy",
    "Spinal cord injury management",
    "Down syndrome, adult health review",
])
def test_a_condition_that_disables_by_itself_is_read_as_one(condition):
    assert is_disabling([condition])


@pytest.mark.parametrize("condition", ["Hypertension", "Albinism", "Type 2 Diabetes Mellitus"])
def test_a_condition_that_does_not_disable_by_itself_is_not(condition):
    assert not is_disabling([condition])


def test_an_empty_problem_list_disables_nobody():
    assert not is_disabling([])
    assert not is_disabling(None)


def test_a_disabling_condition_sets_the_flag():
    patient = {"medical_conditions": ["Cerebral Palsy"], "has_disability": False}
    assert settled(patient, [])
    assert patient["has_disability"] is True


def test_a_flag_already_set_is_left_alone():
    assert settled({"medical_conditions": ["Cerebral Palsy"], "has_disability": True}, []) == {}


def test_albinism_with_an_eye_finding_sets_the_flag():
    patient = {"medical_conditions": ["Albinism"], "has_disability": False}
    correction = settled(patient, AN_EYE_EXAMINATION)
    assert "eye examination" in "".join(correction)
    assert patient["has_disability"] is True


def test_albinism_with_no_eye_finding_is_left_as_the_cohort_has_it():
    patient = {"medical_conditions": ["Albinism"], "has_disability": False}
    assert settled(patient, [{"note": {"objective": "Chest clear."}}]) == {}
    assert patient["has_disability"] is False


def test_an_eye_examination_is_read_from_the_notes():
    assert the_sight_is_affected(AN_EYE_EXAMINATION)
    assert not the_sight_is_affected([])


def test_settling_a_patient_twice_changes_nothing_the_second_time():
    patient = {"medical_conditions": ["Albinism"], "has_disability": False}
    assert settled(patient, AN_EYE_EXAMINATION)
    assert settled(patient, AN_EYE_EXAMINATION) == {}


def test_an_occupation_naming_a_lifelong_disability_is_read_as_one():
    """The words name the thing itself, which a list of impairments had no word for."""
    from sampling.let_the_disability_flag_follow_the_body import A_TRADE_A_BODY_LIMITS

    assert A_TRADE_A_BODY_LIMITS.search("Not employed due to lifelong disability")
    assert A_TRADE_A_BODY_LIMITS.search("Unable to work due to lifelong disability")


def test_no_longer_able_to_work_is_not_read_as_a_disability_on_its_own():
    """Five of the six records that say it hold no impairment anywhere; one has a giardiasis."""
    from sampling.let_the_disability_flag_follow_the_body import A_TRADE_A_BODY_LIMITS

    assert not A_TRADE_A_BODY_LIMITS.search("Was a taxi driver, now unable to work")
    assert not A_TRADE_A_BODY_LIMITS.search(
        "Was a long-distance lorry driver; no longer able to work")


def test_no_occupation_names_a_lifelong_disability_beside_a_flag_denying_it():
    import json

    from sampling.let_the_disability_flag_follow_the_body import A_TRADE_A_BODY_LIMITS

    adrift = [patient["mrn_no"]
              for name in ("patients.json", "patient_eval.json")
              for patient in json.loads((ROOT / "src" / "data" / name).read_text())
              if A_TRADE_A_BODY_LIMITS.search(str(patient.get("occupation") or ""))
              and patient.get("has_disability") is not True]
    assert adrift == []


def test_the_trades_the_record_does_not_stop_now_read_as_trades():
    """The flag still refuses the phrase; the four occupations that claimed it gave it up."""
    import json

    from sampling.let_the_disability_flag_follow_the_body import (
        AS_THE_TRADE_SHOULD_READ,
        TRADES_THE_RECORD_DOES_NOT_STOP,
    )

    assert len(AS_THE_TRADE_SHOULD_READ) == TRADES_THE_RECORD_DOES_NOT_STOP
    patients = {patient["mrn_no"]: patient for name in ("patients.json", "patient_eval.json")
                for patient in json.loads((ROOT / "src" / "data" / name).read_text())}
    for row in AS_THE_TRADE_SHOULD_READ:
        assert patients[row.mrn]["occupation"] == row.instead
        assert patients[row.mrn].get("has_disability") is not True


def test_every_occupation_that_still_says_the_work_stopped_is_one_the_record_supports():
    """Six are left: five flagged and supported, and one unflagged whose chart supports it."""
    import json
    import re

    from sampling.let_the_disability_flag_follow_the_body import (
        OCCUPATIONS_SAYING_THE_WORK_HAS_STOPPED,
        OF_THOSE_FLAGGED_AND_SUPPORTED,
        OF_THOSE_UNFLAGGED_AND_SUPPORTED,
        TRADES_THE_RECORD_DOES_NOT_STOP,
    )

    stopped = re.compile(r"no longer able to work|now unable to work|unable to work"
                         r"|stopped working|cannot work|retired early", re.I)
    saying = [patient for name in ("patients.json", "patient_eval.json")
              for patient in json.loads((ROOT / "src" / "data" / name).read_text())
              if stopped.search(str(patient.get("occupation") or ""))]
    assert (OF_THOSE_FLAGGED_AND_SUPPORTED + OF_THOSE_UNFLAGGED_AND_SUPPORTED
            + TRADES_THE_RECORD_DOES_NOT_STOP == OCCUPATIONS_SAYING_THE_WORK_HAS_STOPPED)
    assert len(saying) == OCCUPATIONS_SAYING_THE_WORK_HAS_STOPPED - TRADES_THE_RECORD_DOES_NOT_STOP
    flagged = [patient for patient in saying if patient.get("has_disability") is True]
    assert len(flagged) == OF_THOSE_FLAGGED_AND_SUPPORTED
    unflagged = [patient["mrn_no"] for patient in saying if patient not in flagged]
    assert len(unflagged) == OF_THOSE_UNFLAGGED_AND_SUPPORTED
    held = {condition for patient in saying if patient["mrn_no"] in unflagged
            for condition in patient.get("medical_conditions") or []}
    assert "Chronic Heart Failure" in held, "his chart is what supports the claim"
