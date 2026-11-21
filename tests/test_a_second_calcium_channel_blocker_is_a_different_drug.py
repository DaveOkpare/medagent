"""A rescue dose for a hypertensive crisis is a drug the patient is not already taking.

Covers `let_a_second_calcium_channel_blocker_be_a_different_drug`.
"""

import re
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_second_calcium_channel_blocker_be_a_different_drug import (
    THE_VISITS, _written_as_hydralazine, correct, the_order_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_DIHYDROPYRIDINE = re.compile(r"amlodipine|nifedipine|felodipine", re.I)


def _visit(mrn="PT000330", event_index=22):
    return {"metadata": {"mrn_no": mrn, "event_index": event_index},
            "medications": [{"drug_name": "nifedipine", "dosage": 10.0, "dosage_unit": "mg", "route": "oral",
                             "frequency": "once only", "duration": "1 dose"},
                            {"drug_name": "amlodipine", "dosage": 10.0, "dosage_unit": "mg", "route": "oral",
                             "frequency": "once daily", "duration": "indefinite"}],
            "note": {"note": {"plan": "Administer oral immediate‑release nifedipine 10 mg now (single dose)"}}}


def test_the_rescue_order_becomes_hydralazine_by_vein_and_keeps_its_dose_and_schedule():
    visit = _visit()
    assert the_order_settled(visit) == 1
    order = visit["medications"][0]
    assert (order["drug_name"], order["route"], order["dosage"], order["frequency"], order["duration"]) == (
        "hydralazine", "intravenous", 10.0, "once only", "1 dose")
    assert visit["medications"][1]["drug_name"] == "amlodipine"


def test_the_sentence_and_the_summary_name_the_new_drug():
    assert _written_as_hydralazine("oral immediate‑release nifedipine 10 mg now") == "IV hydralazine 10 mg now"
    assert _written_as_hydralazine("given an oral nifedipine rescue dose") == "given an IV hydralazine rescue dose"
    assert _written_as_hydralazine("nifedipine 10 mg once only") == "hydralazine 10 mg intravenous once only"
    assert _written_as_hydralazine("administered oral fast‑acting nifedipine") == "administered intravenous hydralazine"


def test_the_timeline_follows_and_a_second_run_changes_nothing():
    patient = {"expected_event_timeline": [{"event_index": 22, "encounter_summary": "given oral nifedipine",
                                            "key_highlights": {"medication_highlights": ["nifedipine 10 mg once only"]}}]}
    visits = [_visit()]
    assert correct(patient, visits)["rescue orders changed to hydralazine"] == 1
    assert patient["expected_event_timeline"][0]["key_highlights"]["medication_highlights"] == [
        "hydralazine 10 mg intravenous once only"]
    assert correct(patient, visits) == {}


def test_another_visit_is_not_touched():
    visits = [_visit("PT000001", 1)]
    assert correct({"expected_event_timeline": []}, visits) == {}
    assert visits[0]["medications"][0]["drug_name"] == "nifedipine"


def test_no_stored_visit_in_the_class_orders_two_dihydropyridines_by_mouth():
    for charts_file in ("emr.json", "emr_eval.json"):
        for mrn, chart in read(DATA_DIR / charts_file).items():
            for visit in chart:
                if (mrn, visit["metadata"]["event_index"]) in THE_VISITS:
                    taken = {m["drug_name"].lower() for m in visit["medications"] if A_DIHYDROPYRIDINE.search(m["drug_name"])}
                    assert len(taken) <= 1, (mrn, taken)
