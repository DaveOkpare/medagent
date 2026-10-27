"""Every order states the dose and the unit its drug is actually given in.

Covers `let_a_dose_be_the_one_its_drug_is_given_in`: tranexamic acid in trauma, which is a fixed
gram whatever the adult weighs, and potassium, which is replaced in millimoles. Four adults were
ordered six to eleven milligrams a kilogram of a drug with no milligram-a-kilogram dose, and eight
orders read twenty or forty milligrams of potassium chloride, which is a third of a millimole.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_dose_be_the_one_its_drug_is_given_in import (
    AS_THE_HIGHLIGHT_READS, AS_THE_NOTE_READS, AS_THE_ORDER_READS, A_GRAM, BESIDE_A_FIGURE,
    IN_MILLIMOLES)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("patients", "patient_eval")}
# Twenty millimoles of potassium chloride is a gram and a half, so no adult replacement dose of it
# is measured in a number of milligrams this small. A child's is: 150 mg three times daily at
# 4.8 kg is 1.25 millimoles a kilogram a day, which is the dose.
A_DOSE_IN_MILLIGRAMS_IS_AT_LEAST = 500.0
A_CHILD_IS_REPLACED_PER_KILOGRAM_UNDER = 20.0
# What a child is given tranexamic acid at, and the weight above which the dose stops scaling.
MILLIGRAMS_PER_KILOGRAM_FOR_A_CHILD = (10.0, 20.0)
AN_ADULT_WEIGHS_AT_LEAST = 40.0


def _the_orders(drug):
    """Every order for one drug in either cohort, with the visit that holds it."""
    for chart in THE_CHARTS.values():
        for mrn, visits in chart.items():
            for visit in visits:
                for order in visit.get("medications") or []:
                    if drug in str(order.get("drug_name") or "").lower():
                        yield mrn, visit, order


def test_no_potassium_is_replaced_in_milligrams_too_small_to_be_a_dose():
    examined = 0
    for mrn, visit, order in _the_orders("potassium chloride"):
        examined += 1
        weighed = (visit.get("vitals") or {}).get("weight_kg") or 0.0
        if str(order.get("dosage_unit")) != "mg" \
                or weighed < A_CHILD_IS_REPLACED_PER_KILOGRAM_UNDER:
            continue
        assert float(order["dosage"]) >= A_DOSE_IN_MILLIGRAMS_IS_AT_LEAST, \
            f"{mrn} e{visit['metadata']['event_index']}: {order['dosage']} mg at {weighed} kg"
    assert examined > 50, f"only {examined} potassium orders examined"


def test_the_corrected_potassium_orders_read_in_millimoles():
    for mrn, rows in AS_THE_ORDER_READS.items():
        for event_index, drug, instead in rows:
            if instead.get("dosage_unit") != IN_MILLIMOLES:
                continue
            for held_mrn, visit, order in _the_orders("potassium"):
                if held_mrn == mrn and visit["metadata"]["event_index"] == event_index \
                        and order["drug_name"] == drug:
                    assert order["dosage_unit"] == IN_MILLIMOLES
                    break
            else:
                raise AssertionError(f"{mrn} e{event_index} no longer orders {drug}")


def test_an_adult_is_given_the_fixed_gram_of_tranexamic_acid():
    """The dose the trials were run at, and the one 52 of this corpus's records give."""
    examined = 0
    for mrn, visit, order in _the_orders("tranexamic acid"):
        weighed = (visit.get("vitals") or {}).get("weight_kg") or 0.0
        if weighed < AN_ADULT_WEIGHS_AT_LEAST or order["route"] != "intravenous":
            continue
        examined += 1
        assert order["dosage_unit"] == "g"
        assert float(order["dosage"]) == A_GRAM, \
            f"{mrn} e{visit['metadata']['event_index']}: {order['dosage']} g at {weighed} kg"
    assert examined > 40, f"only {examined} adult tranexamic orders examined"


def test_a_child_keeps_a_weight_based_dose_and_a_matching_maintenance():
    """A child is given it per kilogram, and the infusion after it is the same again."""
    examined = 0
    for mrn, visit, order in _the_orders("tranexamic acid"):
        weighed = (visit.get("vitals") or {}).get("weight_kg") or 0.0
        if weighed >= AN_ADULT_WEIGHS_AT_LEAST or order["route"] != "intravenous":
            continue
        examined += 1
        per_kilogram = float(order["dosage"]) * 1000 / weighed
        least, most = MILLIGRAMS_PER_KILOGRAM_FOR_A_CHILD
        assert least <= per_kilogram <= most, f"{mrn}: {per_kilogram:.0f} mg/kg"
        maintenance = re.search(r"then ([\d.]+) g over 8 hours", str(order.get("duration") or ""))
        if maintenance:
            assert float(maintenance.group(1)) == float(order["dosage"]), mrn
    assert examined >= 4, f"only {examined} children's tranexamic orders examined"


def test_the_prose_states_the_dose_the_order_holds():
    """Each listed passage reads the corrected figure and none reads the old one."""
    for mrn, rows in AS_THE_NOTE_READS.items():
        for event_index, field, was, instead in rows:
            written = None
            for chart in THE_CHARTS.values():
                for visit in chart.get(mrn) or []:
                    if visit["metadata"]["event_index"] == event_index:
                        written = ((visit.get("note") or {}).get("note") or {}).get(field)
            assert isinstance(written, str), f"{mrn} e{event_index} has no {field}"
            assert instead in written, f"{mrn} e{event_index} {field}"
            assert was not in written, f"{mrn} e{event_index} {field} still reads the old dose"


def test_the_timeline_states_the_dose_the_order_holds():
    for mrn, rows in AS_THE_HIGHLIGHT_READS.items():
        for event_index, was, instead in rows:
            stated = None
            for roster in THE_ROSTERS.values():
                for patient in roster:
                    if patient["mrn_no"] != mrn:
                        continue
                    for entry in patient.get("expected_event_timeline") or []:
                        if entry.get("event_index") == event_index:
                            stated = (entry.get("key_highlights") or {}).get(
                                "medication_highlights") or []
            assert stated is not None, f"{mrn} e{event_index} is not on the timeline"
            assert instead in stated, f"{mrn} e{event_index}: {stated}"
            assert was not in stated, f"{mrn} e{event_index} still states the old dose"


def test_a_figure_beside_its_unit_carries_the_corpus_space():
    """The anchors are built with the narrow space this corpus writes, not an ordinary one."""
    assert BESIDE_A_FIGURE == " "
    for rows in AS_THE_NOTE_READS.values():
        for _, _, was, instead in rows:
            assert BESIDE_A_FIGURE in was and BESIDE_A_FIGURE in instead
