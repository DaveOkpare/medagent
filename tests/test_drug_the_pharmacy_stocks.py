"""Letting every order name a drug a pharmacy in these countries sells."""

import re
from pathlib import Path
from typing import Any, Dict

import pytest

from data.corpus_files import read
from sampling.let_the_drug_be_one_the_pharmacy_stocks import (
    ALSO_SAYS,
    A_DOSE_READ_ON_ITS_OWN,
    NOT_SOLD_HERE,
    THE_REASON_GOES_WITH_THE_ORDER,
    stocked_for,
    the_dose_the_plan_states,
    what_the_pharmacy_stocks,
)

THIN = " "


def order(drug: str, dosage: float = 5.0, unit: str = "mg",
          frequency: str = "as needed") -> Dict[str, Any]:
    return {"drug_name": drug, "dosage": dosage, "dosage_unit": unit, "route": "oral",
            "frequency": frequency, "duration": "2 weeks"}


def visit(event: int, *orders: Dict[str, Any], plan: str = "") -> Dict[str, Any]:
    return {"metadata": {"event_index": event, "diagnoses": []}, "medications": list(orders),
            "note": {"note": {"plan": plan}}}


@pytest.mark.parametrize("drug,instead", [
    ("cyclobenzaprine", "amitriptyline"), ("mirabegron", "oxybutynin"),
])
def test_a_drug_no_pharmacy_sells_is_replaced(drug: str, instead: str) -> None:
    assert what_the_pharmacy_stocks(drug).drug == instead


@pytest.mark.parametrize("drug", [
    "donepezil", "succimer", "apixaban", "rivaroxaban", "remdesivir", "paracetamol",
    "intravenous immunoglobulin",
])
def test_a_drug_the_pharmacy_does_sell_is_left_alone(drug: str) -> None:
    assert what_the_pharmacy_stocks(drug) is None


def test_the_order_and_its_note_change_together() -> None:
    plan = f"Muscle relaxant: cyclobenzaprine 5{THIN}mg PO as needed for muscle spasm."
    encounters = [visit(1, order("cyclobenzaprine"), plan=plan)]
    changed = stocked_for({"mrn_no": "PT000068"}, encounters)
    assert changed["cyclobenzaprine -> amitriptyline, cyclobenzaprine being registered in no "
                   "African country"] == 1
    written = encounters[0]["note"]["note"]["plan"]
    assert encounters[0]["medications"][0]["drug_name"] == "amitriptyline"
    assert encounters[0]["medications"][0]["dosage"] == 25.0
    assert encounters[0]["medications"][0]["frequency"] == "once daily"
    assert "Adjuvant analgesia:" in written
    assert "cyclobenzaprine" not in written
    assert "spasm" not in written
    assert "once daily" in written


def test_a_schedule_run_is_absorbed_rather_than_left_beside_the_new_one() -> None:
    plan = f"cyclobenzaprine 5{THIN}mg PO at bedtime PRN for muscle spasm."
    encounters = [visit(1, order("cyclobenzaprine"), plan=plan)]
    stocked_for({"mrn_no": "PT000068"}, encounters)
    written = encounters[0]["note"]["note"]["plan"]
    assert written.count("PRN") == 0
    assert "bedtime" not in written
    assert written.startswith(f"amitriptyline 25{THIN}mg once daily")


def test_an_examination_finding_of_spasm_is_not_rewritten() -> None:
    """"No paraspinal muscle spasm" is a sign the clinician looked for and did not find."""
    plan = ("cyclobenzaprine 5 mg PO as needed. Examination reveals paraspinal muscle spasm "
            "and tenderness from L2 to L5.")
    encounters = [visit(1, order("cyclobenzaprine"), plan=plan)]
    stocked_for({"mrn_no": "PT000068"}, encounters)
    assert "paraspinal muscle spasm" in encounters[0]["note"]["note"]["plan"]


def test_the_dose_follows_the_plan_written_beside_it() -> None:
    mrn, event = ("PT000316", 16)
    drug, dosage = A_DOSE_READ_ON_ITS_OWN[(mrn, event)]
    given = visit(event, order("intravenous immunoglobulin", 140.0, "g", "once daily"))
    assert the_dose_the_plan_states(mrn, given) == 1
    assert given["medications"][0]["dosage"] == dosage


def test_a_dose_already_right_is_not_changed_again() -> None:
    mrn, event = ("PT000316", 16)
    _, dosage = A_DOSE_READ_ON_ITS_OWN[(mrn, event)]
    given = visit(event, order("intravenous immunoglobulin", dosage, "g", "once daily"))
    assert the_dose_the_plan_states(mrn, given) == 0


def test_a_visit_in_no_table_keeps_its_dose() -> None:
    given = visit(16, order("intravenous immunoglobulin", 140.0, "g"))
    assert the_dose_the_plan_states("PT000999", given) == 0


def test_replacing_twice_changes_nothing_the_second_time() -> None:
    encounters = [visit(1, order("cyclobenzaprine"), plan="cyclobenzaprine 5 mg as needed.")]
    assert stocked_for({"mrn_no": "PT000068"}, encounters)
    assert stocked_for({"mrn_no": "PT000068"}, encounters) == {}


def test_every_class_label_rewrite_says_something_different() -> None:
    for rewrites in (ALSO_SAYS, THE_REASON_GOES_WITH_THE_ORDER):
        for finds_it, instead in rewrites:
            assert finds_it.pattern and instead != finds_it.pattern


def test_every_replacement_names_a_real_drug_and_says_why() -> None:
    for not_sold, instead in NOT_SOLD_HERE:
        assert instead.drug.islower() and instead.dosage > 0 and instead.unit
        assert not_sold.search(instead.because), instead.drug
        assert instead.drug not in instead.because, instead.drug


def test_an_empty_record_is_no_trouble() -> None:
    who = {"mrn_no": "PT000001"}
    assert stocked_for(who, None) == {}
    assert stocked_for(who, []) == {}
    assert stocked_for(who, [{"metadata": {}}]) == {}


def test_no_order_in_the_corpus_names_a_drug_no_pharmacy_sells() -> None:
    for cohort in ("emr.json", "emr_eval.json"):
        for encounters in read(Path(f"src/data/{cohort}")).values():
            for encounter in encounters:
                for given in encounter.get("medications") or []:
                    assert what_the_pharmacy_stocks(str(given.get("drug_name") or "")) is None, \
                        given.get("drug_name")
