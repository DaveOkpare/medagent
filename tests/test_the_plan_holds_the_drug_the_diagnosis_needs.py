"""Every malaria in this corpus is treated as one, and its doses are the ones on its own chart.

Two hundred and nineteen visits code a malaria. Two hundred and eighteen ordered an antimalarial,
and the two hundred and nineteenth -- a five-month-old with a positive falciparum test, a glucose
of 45 mg/dL and a coded severe malaria -- ordered paracetamol, ceftriaxone and dextrose.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_plan_hold_the_drug_the_diagnosis_needs import (
    AN_ANTIMALARIAL, A_MALARIA, BESIDE_A_FIGURE, MILLIGRAMS_OF_ARTESUNATE_PER_KILOGRAM,
    WHAT_WAS_NEVER_TREATED, the_malaria_visits_with_no_antimalarial)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("patients", "patient_eval")}
# How closely a dose read out of prose has to match the order beside it.
TO_THE_TENTH_OF_A_MILLIGRAM = 0.05


def _the_visit(mrn, event_index):
    """The one visit a medical record number and index name, from whichever chart holds it."""
    for chart in THE_CHARTS.values():
        for visit in chart.get(mrn) or []:
            if visit["metadata"]["event_index"] == event_index:
                return visit
    raise AssertionError(f"{mrn} has no visit {event_index}")


def _the_timeline_entry(mrn, event_index):
    """The planned event one medical record number and index name."""
    for roster in THE_ROSTERS.values():
        for patient in roster:
            if patient["mrn_no"] != mrn:
                continue
            for entry in patient.get("expected_event_timeline") or []:
                if entry.get("event_index") == event_index:
                    return entry
    raise AssertionError(f"{mrn} has no planned event {event_index}")


def test_every_malaria_on_file_is_treated_as_one():
    """The census this pass was written from, run again: no visit codes a malaria it never treats."""
    coded = sum(1 for chart in THE_CHARTS.values() for visits in chart.values()
                for visit in visits
                if A_MALARIA.search(" ".join(str(found.get("name") or "") for found
                                             in visit["metadata"].get("diagnoses") or [])))
    assert coded > 200, f"only {coded} malaria visits examined"
    for chart in THE_CHARTS.values():
        assert the_malaria_visits_with_no_antimalarial(chart) == []


def test_the_artesunate_is_dosed_by_the_weight_on_its_own_chart():
    """Three milligrams a kilogram is what the corpus's other under-twenty-kilogram courses give."""
    for treated in WHAT_WAS_NEVER_TREATED:
        visit = _the_visit(treated.mrn, treated.event_index)
        ordered = [order for order in visit["medications"]
                   if order["drug_name"] == "artesunate"]
        assert len(ordered) == 1
        weighed = visit["vitals"]["weight_kg"]
        assert ordered[0]["dosage"] == round(weighed * MILLIGRAMS_OF_ARTESUNATE_PER_KILOGRAM, 1)
        assert ordered[0]["dosage_unit"] == "mg"
        assert ordered[0]["route"] == "intravenous"


def test_the_plan_names_the_drug_it_now_gives():
    for treated in WHAT_WAS_NEVER_TREATED:
        plan = _the_visit(treated.mrn, treated.event_index)["note"]["note"]["plan"]
        assert AN_ANTIMALARIAL.search(plan)


def test_a_dose_in_prose_is_the_dose_on_the_order():
    """The plan read "paracetamol 5192 mg (12 mg/kg)" beside an order for 120 mg at 7.9 kg."""
    for treated in WHAT_WAS_NEVER_TREATED:
        visit = _the_visit(treated.mrn, treated.event_index)
        weighed = visit["vitals"]["weight_kg"]
        plan = visit["note"]["note"]["plan"]
        for order in visit["medications"]:
            said = re.search(rf"{order['drug_name']} (\d+(?:\.\d+)?){BESIDE_A_FIGURE}?"
                             rf"{order['dosage_unit']}\b", plan, re.I)
            if said is None:
                continue
            assert float(said.group(1)) == order["dosage"], f"{treated.mrn} {order['drug_name']}"
            per_kg = re.search(rf"{order['drug_name']} [\d.]+{BESIDE_A_FIGURE}?"
                               rf"{order['dosage_unit']}\s*\((\d+(?:\.\d+)?)"
                               rf"{BESIDE_A_FIGURE}?mg/kg\)", plan, re.I)
            if per_kg is not None:
                assert abs(order["dosage"] / weighed - float(per_kg.group(1))) < 1.0


def test_the_summary_names_the_treatment_the_visit_gave():
    """A mother asking about that visit is told what was done for the parasite."""
    for treated in WHAT_WAS_NEVER_TREATED:
        entry = _the_timeline_entry(treated.mrn, treated.event_index)
        assert AN_ANTIMALARIAL.search(entry["encounter_summary"])
        stated = " ".join(entry["key_highlights"]["medication_highlights"])
        assert AN_ANTIMALARIAL.search(stated)
        assert "malaria" in " ".join(entry["key_highlights"]["diagnosis_highlights"]).lower()
