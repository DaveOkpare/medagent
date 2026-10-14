"""A glaucoma record for a man with asthma carries no beta-blocker."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_eye_drop_be_one_the_eye_can_take import (
    A_BETA_BLOCKER,
    AS_IT_SHOULD_BE_ORDERED,
    WHOSE_RECORD,
    the_orders_settled,
    the_prose_settled,
)


def test_an_oral_beta_blocker_order_becomes_the_drop_that_was_meant():
    encounters = [{"medications": [{"drug_name": "bisoprolol", "dosage": 5.0,
                                    "dosage_unit": "mg", "route": "oral"}]}]
    assert the_orders_settled(encounters) == 1
    assert encounters[0]["medications"][0] == AS_IT_SHOULD_BE_ORDERED


def test_another_patients_drugs_are_untouched():
    encounters = [{"medications": [{"drug_name": "Latanoprost", "route": "ophthalmic"}]}]
    assert the_orders_settled(encounters) == 0


def test_a_preparation_that_does_not_exist_is_replaced():
    held = {"plan": "1. Initiate bisoprolol ophthalmic solution 5 mg % (1 drop each eye BID)."}
    assert the_prose_settled(held) == 1
    assert "dorzolamide 2 % ophthalmic solution" in held["plan"]
    assert A_BETA_BLOCKER not in held["plan"]


def test_the_triple_drop_regimen_avoids_timolol_too():
    held = {"assessment": "escalation to a triple-drop regimen (latanoprost, timolol, brimonidine)"}
    the_prose_settled(held)
    assert "dorzolamide" in held["assessment"]
    assert "timolol" not in held["assessment"]


def test_the_corpus_record_names_no_beta_blocker_anywhere():
    emr = json.loads((ROOT / "src" / "data" / "emr.json").read_text())
    seeds = json.loads((ROOT / "src" / "data" / "session_seeds.json").read_text())
    for held in (emr.get(WHOSE_RECORD) or [], seeds.get(WHOSE_RECORD) or {}):
        said = json.dumps(held).lower()
        assert A_BETA_BLOCKER not in said
        assert "timolol" not in said


def test_settling_the_prose_twice_changes_nothing_the_second_time():
    held = {"plan": "Continue bisoprolol 5 mg PO once daily (long-term)."}
    assert the_prose_settled(held)
    assert the_prose_settled(held) == 0
