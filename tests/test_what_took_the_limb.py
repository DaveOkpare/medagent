"""Saying what took the limb, in records that show an amputation and never explain it."""

import json
import re
from pathlib import Path
from typing import Any, Dict

import pytest

from sampling.let_the_record_say_what_took_the_limb import (
    A_LISTING_OF_THE_LIMB,
    WHAT_TOOK_IT,
    WhatTookTheLimb,
    said_for,
    the_listing_for,
)


def patient(mrn: str, *conditions: str) -> Dict[str, Any]:
    return {"mrn_no": mrn, "medical_conditions": list(conditions)}


def test_a_cause_is_written_as_a_problem_list_entry() -> None:
    took_it = WhatTookTheLimb("Below-knee", "a road traffic collision")
    assert took_it.as_a_listing() == "Below-knee amputation after a road traffic collision"


def test_a_limb_loss_nobody_listed_is_added() -> None:
    given = patient("PT000105", "Type 1 Diabetes Mellitus")
    assert said_for(given) == {"a limb loss nobody had listed": 1}
    assert given["medical_conditions"][-1].startswith("Below-knee amputation after")
    assert given["medical_conditions"][0] == "Type 1 Diabetes Mellitus"


def test_a_vague_listing_gives_way_rather_than_sitting_beside_the_new_one() -> None:
    given = patient("PT000328", "Type 2 Diabetes Mellitus", "Transtibial amputation, left")
    assert said_for(given) == {"a vague listing replaced with the cause": 1}
    listed = given["medical_conditions"]
    assert len([c for c in listed if A_LISTING_OF_THE_LIMB.search(c)]) == 1
    assert "boda-boda" in listed[-1]


@pytest.mark.parametrize("vague", [
    "Limb amputation", "Traumatic amputation", "Transtibial amputation, left",
    "Transtibial amputation, right", "Presence of prosthetic limb",
])
def test_every_vague_listing_the_corpus_used_is_recognised(vague: str) -> None:
    assert A_LISTING_OF_THE_LIMB.search(vague)


@pytest.mark.parametrize("other", [
    "Type 2 Diabetes Mellitus", "Chronic Kidney Disease", "Epilepsy", "Prosthetic aortic valve",
    "Total hip replacement",
])
def test_an_unrelated_condition_is_not_mistaken_for_a_lost_limb(other: str) -> None:
    assert not A_LISTING_OF_THE_LIMB.search(other)


def test_a_patient_who_lost_no_limb_is_left_alone() -> None:
    given = patient("PT000001", "Asthma")
    assert said_for(given) == {}
    assert given["medical_conditions"] == ["Asthma"]


def test_saying_it_twice_changes_nothing_the_second_time() -> None:
    given = patient("PT000105", "Type 1 Diabetes Mellitus")
    assert said_for(given)
    assert said_for(given) == {}


def test_an_empty_problem_list_is_no_trouble() -> None:
    given = {"mrn_no": "PT000105"}
    assert said_for(given)
    assert len(given["medical_conditions"]) == 1
    assert the_listing_for(None, WhatTookTheLimb("Below-knee", "x")) == [
        "Below-knee amputation after x"]


def test_every_cause_reads_as_a_cause_not_a_diagnosis() -> None:
    for mrn, took_it in WHAT_TOOK_IT.items():
        assert took_it.level in {"Below-knee", "Above-knee", "Lower-limb"}, mrn
        assert took_it.because and took_it.because[0].islower(), mrn
        assert not took_it.because.endswith("."), mrn


def test_the_epilepsy_causes_belong_to_patients_with_epilepsy() -> None:
    listed = {p["mrn_no"]: " | ".join(p.get("medical_conditions") or [])
              for p in json.loads(Path("src/data/patients.json").read_text())}
    for mrn, took_it in WHAT_TOOK_IT.items():
        if "during a seizure" in took_it.because:
            assert re.search(r"epilep|seizure", listed.get(mrn, ""), re.I), mrn


def test_the_sickle_cell_cause_belongs_to_a_patient_with_sickle_cell_disease() -> None:
    listed = {p["mrn_no"]: " | ".join(p.get("medical_conditions") or [])
              for p in json.loads(Path("src/data/patients.json").read_text())}
    for mrn, took_it in WHAT_TOOK_IT.items():
        if "sickle" in took_it.because:
            assert "Sickle" in listed.get(mrn, ""), mrn


def test_a_diabetic_foot_is_only_given_to_a_patient_old_enough_for_one() -> None:
    ages = {p["mrn_no"]: float(p.get("age") or 0) for p in
            json.loads(Path("src/data/patients.json").read_text())}
    for mrn, took_it in WHAT_TOOK_IT.items():
        if "diabetic foot" in took_it.because:
            assert ages.get(mrn, 0) >= 45.0, f"{mrn} is {ages.get(mrn)}"


def test_every_patient_named_here_really_lost_a_limb() -> None:
    for cohort in ("patients.json", "patient_eval.json"):
        for p in json.loads(Path(f"src/data/{cohort}").read_text()):
            if p["mrn_no"] in WHAT_TOOK_IT:
                assert any(A_LISTING_OF_THE_LIMB.search(c)
                           for c in p.get("medical_conditions") or []), p["mrn_no"]
