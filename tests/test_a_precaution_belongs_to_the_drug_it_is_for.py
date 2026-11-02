"""A precaution, a figure and an order belong to the drug the visit actually gives.

Seven paracetamol courses carried an anti-inflammatory's gastric precaution, one misquoted its own
order's dose, a metformin was prescribed subcutaneously as a basal insulin, an abacavir regimen was
described as tenofovir, and a normal creatinine sat beside four panels reporting kidney disease.
"""

import json
import pathlib
import re

from data.lab_values import outside_range
from sampling.let_a_precaution_belong_to_the_drug_it_is_for import (
    AS_THE_FIGURE_READS,
    AS_THE_INDICATION_READS,
    AS_THE_PASSAGE_READS,
    A_BASAL_INSULIN,
    A_STARTING_DOSE_OF_IT,
    GASTRIC_PRECAUTIONS_AT_A_PARACETAMOL_VISIT,
    OF_THOSE_A_CLAIM_ABOUT_THE_DRUG,
    OF_THOSE_WITH_NO_ANTI_INFLAMMATORY,
    THE_DUPLICATED_ORDERS,
    THE_ORDERS_THE_RECORD_OWES,
    the_duplicate_settled,
    the_figure_settled,
    the_indication_settled,
    the_owed_order_written,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
AN_ANTI_INFLAMMATORY = re.compile(
    r"ibuprofen|diclofenac|naproxen|aspirin|indometh|celecoxib|ketorolac|meloxicam", re.IGNORECASE)
A_GASTRIC_CLAIM = re.compile(
    r"(?:with(?:\s+or\s+after)?\s+food|after food|with meals)"
    r"[^.;\n]{0,40}(?:gastric irritation|gastric upset|gastritis)", re.IGNORECASE)
# The one left standing: it is advice about taking penicillin with food, not about paracetamol.
THE_PENICILLIN_ADVICE_LEFT = ("PT000004", 15)


def _emr(cohort):
    return json.loads((DATA_DIR / COHORTS[cohort][1]).read_text(encoding="utf-8"))


def test_no_paracetamol_course_claims_to_irritate_the_stomach():
    left = set()
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                drugs = " ".join(str(one.get("drug_name") or "")
                                 for one in encounter.get("medications") or ())
                if not re.search(r"paracetamol|acetaminophen", drugs, re.IGNORECASE):
                    continue
                said = " ".join(str(one) for one in
                                (((encounter.get("note") or {}).get("note")) or {}).values()
                                if isinstance(one, str))
                if AN_ANTI_INFLAMMATORY.search(drugs) or AN_ANTI_INFLAMMATORY.search(said):
                    continue
                if A_GASTRIC_CLAIM.search(said):
                    left.add((mrn, encounter["metadata"]["event_index"]))
    assert left == {THE_PENICILLIN_ADVICE_LEFT}


def test_the_class_the_docstring_counted_splits_the_way_it_says():
    assert GASTRIC_PRECAUTIONS_AT_A_PARACETAMOL_VISIT == 10
    assert OF_THOSE_WITH_NO_ANTI_INFLAMMATORY == 9
    assert OF_THOSE_A_CLAIM_ABOUT_THE_DRUG == 7


def test_each_paracetamol_clause_now_caps_the_daily_total():
    capped = [row for row in AS_THE_PASSAGE_READS if "twenty‑four hours" in row.instead]
    assert len(capped) == OF_THOSE_A_CLAIM_ABOUT_THE_DRUG
    for row in capped:
        assert re.search(r"[34] g", row.instead), row.instead


def test_every_passage_the_roster_names_has_followed():
    for row in AS_THE_PASSAGE_READS:
        encounters = _emr(row.cohort)[row.mrn]
        encounter = next(one for one in encounters
                         if one["metadata"]["event_index"] == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_the_renal_patients_cap_is_the_one_its_own_order_adds_up_to():
    row = next(one for one in AS_THE_PASSAGE_READS
               if one.mrn == "EV000212" and "3 g" in one.instead)
    encounter = next(one for one in _emr(row.cohort)[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
    paracetamol = next(one for one in encounter["medications"]
                       if str(one.get("drug_name") or "").lower() == "paracetamol")
    assert paracetamol["dosage"] == 1000.0
    assert paracetamol["frequency"] == "three times daily"


def test_no_plan_prescribes_a_biguanide_subcutaneously():
    for cohort in COHORTS:
        for mrn, encounters in _emr(cohort).items():
            for encounter in encounters:
                for field, written in (((encounter.get("note") or {}).get("note")) or {}).items():
                    if isinstance(written, str):
                        assert not re.search(r"metformin[^.;\n]{0,30}subcutaneous", written,
                                             re.IGNORECASE), f"{mrn} [{field}]"


def test_the_basal_insulin_the_plan_promises_is_ordered():
    for row in THE_ORDERS_THE_RECORD_OWES:
        encounter = next(one for one in _emr(row.cohort)[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
        found = [one for one in encounter["medications"]
                 if str(one.get("drug_name") or "") == A_BASAL_INSULIN]
        assert len(found) == 1
        assert found[0]["dosage"] == A_STARTING_DOSE_OF_IT
        assert found[0]["route"] == "subcutaneous"


def test_no_duplicated_order_is_left_at_those_visits():
    for row in THE_DUPLICATED_ORDERS:
        encounter = next(one for one in _emr(row.cohort)[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
        named = [str(one.get("drug_name") or "").lower()
                 for one in encounter.get("medications") or ()]
        assert named.count(row.drug) == 1


def test_no_panel_is_indicated_for_a_regimen_the_visit_does_not_start():
    for row in AS_THE_INDICATION_READS:
        encounter = next(one for one in _emr(row.cohort)[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
        found = [str(one.get("indication") or "") for one in encounter["lab_results"]
                 if str(one.get("panel_name") or "") == row.panel]
        assert row.instead in found
        assert row.was not in found


def test_the_abacavir_visit_no_longer_calls_its_filtration_normal():
    encounter = next(one for one in _emr("main")["PT000376"]
                     if one["metadata"]["event_index"] == 20)
    written = ((encounter.get("note") or {}).get("note") or {})["assessment"]
    assert "tenofovir‑based therapy" not in written
    assert "33" in written


def test_the_contradicted_figure_now_matches_its_own_visit():
    for row in AS_THE_FIGURE_READS:
        encounter = next(one for one in _emr(row.cohort)[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
        found = [one for one in encounter["lab_results"]
                 if str(one.get("panel_name") or "") == row.panel]
        metric = next(two for one in found for two in one["metrics"]
                      if str(two.get("name") or "") == row.metric)
        assert str(metric["observed_value"]) == row.instead
        assert metric["is_abnormal"] == outside_range(row.instead, metric.get("reference_range"))


def test_a_record_without_the_visit_is_left_alone():
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
    assert the_indication_settled([], AS_THE_INDICATION_READS[0]) == 0
    assert the_figure_settled([], AS_THE_FIGURE_READS[0]) == 0
    assert the_owed_order_written([], THE_ORDERS_THE_RECORD_OWES[0]) == 0
    assert the_duplicate_settled([], THE_DUPLICATED_ORDERS[0]) == 0


def test_an_owed_order_is_written_once():
    row = THE_ORDERS_THE_RECORD_OWES[0]
    encounters = [{"metadata": {"event_index": row.at}}]
    assert the_owed_order_written(encounters, row) == 1
    assert the_owed_order_written(encounters, row) == 0
    assert len(encounters[0]["medications"]) == 1


def test_a_duplicate_goes_once_and_the_first_stays():
    row = THE_DUPLICATED_ORDERS[0]
    encounters = [{"metadata": {"event_index": row.at}, "medications": [
        {"drug_name": "metformin", "dosage": 500.0, "frequency": "twice daily"},
        {"drug_name": "metformin", "dosage": 500.0, "frequency": "twice daily"}]}]
    assert the_duplicate_settled(encounters, row) == 1
    assert the_duplicate_settled(encounters, row) == 0
    assert len(encounters[0]["medications"]) == 1


def test_a_different_dose_of_the_same_drug_is_not_a_duplicate():
    row = THE_DUPLICATED_ORDERS[0]
    encounters = [{"metadata": {"event_index": row.at}, "medications": [
        {"drug_name": "metformin", "dosage": 500.0, "frequency": "twice daily"},
        {"drug_name": "metformin", "dosage": 1000.0, "frequency": "once daily"}]}]
    assert the_duplicate_settled(encounters, row) == 0
