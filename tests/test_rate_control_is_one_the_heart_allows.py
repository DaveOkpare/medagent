"""Rate control in atrial fibrillation is a drug the ejection fraction allows.

Two visits gave intravenous diltiazem, a negative inotrope, to patients with ejection fractions of 30
and 32 per cent. Both now give the digoxin the rest of the corpus already gives at twenty-six
atrial-fibrillation visits, and the clauses that came with the diltiazem follow.
"""

import json
import pathlib
import re

from sampling.let_rate_control_be_one_the_heart_allows import (
    AS_THE_HIGHLIGHT_READS,
    AS_THE_PASSAGE_READS,
    A_DOSE_OF_IT,
    A_DRUG_A_FAILING_VENTRICLE_FORBIDS,
    ITS_ROUTE,
    ITS_SCHEDULE,
    ITS_UNIT,
    ORDERS_A_FAILING_VENTRICLE_FORBIDS,
    THE_AGENT_A_FAILING_VENTRICLE_ALLOWS,
    THE_ORDERS_THAT_MOVE,
    VISITS_ALREADY_GIVING_IT,
    the_highlight_settled,
    the_order_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
IT_IS_HEART_FAILURE = re.compile(r"heart failure|cardiomyopathy|reduced ejection", re.IGNORECASE)
# The two records that keep their diltiazem: a thyrotoxicosis where a beta-blocker is the
# alternative, and a stable angina, which is what the drug is first-line for.
THE_RECORDS_THAT_KEEP_IT = {"PT000294", "EV000071"}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_failing_ventricle_is_given_a_rate_slowing_calcium_blocker():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            registry = " ".join(str(one) for one in patient.get("medical_conditions") or ())
            if not IT_IS_HEART_FAILURE.search(registry):
                continue
            for encounter in emr.get(str(patient["mrn_no"])) or []:
                for order in encounter.get("medications") or ():
                    assert not re.match(r"diltiazem|verapamil",
                                        str(order.get("drug_name") or ""), re.IGNORECASE), (
                        patient["mrn_no"])


def test_the_records_that_keep_it_have_a_reason_to():
    kept = set()
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if re.match(r"diltiazem|verapamil", str(order.get("drug_name") or ""),
                                re.IGNORECASE):
                        kept.add(mrn)
    assert kept == THE_RECORDS_THAT_KEEP_IT


def test_every_moved_visit_now_gives_the_agent_the_corpus_already_gives():
    for row in THE_ORDERS_THAT_MOVE:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
        found = [one for one in encounter.get("medications") or ()
                 if str(one.get("drug_name") or "") == THE_AGENT_A_FAILING_VENTRICLE_ALLOWS]
        assert len(found) == 1, f"{row.mrn} visit {row.at}"
        assert found[0]["dosage"] == A_DOSE_OF_IT
        assert found[0]["dosage_unit"] == ITS_UNIT
        assert found[0]["route"] == ITS_ROUTE
        assert found[0]["frequency"] == ITS_SCHEDULE


def test_the_form_it_takes_is_the_one_the_corpus_uses_most():
    _, main = _cohort("main")
    _, evaluation = _cohort("eval")
    forms = {}
    for emr in (main, evaluation):
        for encounters in emr.values():
            for encounter in encounters:
                dx = " ".join(one.get("name", "") for one in
                              (encounter.get("metadata") or {}).get("diagnoses") or ())
                if not re.search(r"atrial fibrillation", dx, re.IGNORECASE):
                    continue
                for order in encounter.get("medications") or ():
                    if str(order.get("drug_name") or "") != THE_AGENT_A_FAILING_VENTRICLE_ALLOWS:
                        continue
                    key = (order.get("dosage"), order.get("dosage_unit"), order.get("route"),
                           order.get("frequency"))
                    forms[key] = forms.get(key, 0) + 1
    chosen = (A_DOSE_OF_IT, ITS_UNIT, ITS_ROUTE, ITS_SCHEDULE)
    assert forms[chosen] >= VISITS_ALREADY_GIVING_IT + ORDERS_A_FAILING_VENTRICLE_FORBIDS


def test_every_clause_that_came_with_it_has_followed():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if one["metadata"]["event_index"] == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_no_plan_puts_an_inr_target_on_the_direct_anticoagulant():
    _, emr = _cohort("main")
    encounter = next(one for one in emr["PT000124"]
                     if one["metadata"]["event_index"] == 21)
    written = ((encounter.get("note") or {}).get("note") or {})["plan"]
    assert "apixaban" in written
    assert "INR" in written  # it now says apixaban has none
    assert "therapeutic range of 2 to 3" not in written
    assert "bridge with unfractionated heparin" not in written


def test_no_plan_stacks_a_second_rate_slowing_drug():
    _, emr = _cohort("main")
    encounter = next(one for one in emr["PT000301"]
                     if one["metadata"]["event_index"] == 18)
    written = ((encounter.get("note") or {}).get("note") or {})["plan"]
    assert "consider adding IV metoprolol" not in written
    assert "amiodarone" in written


def test_every_highlight_names_the_agent_the_visit_gives():
    for row in AS_THE_HIGHLIGHT_READS:
        patients, _ = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        planned = next(one for one in patient["expected_event_timeline"]
                       if one.get("event_index") == row.at)
        highlights = planned["key_highlights"]["medication_highlights"]
        assert row.instead in highlights
        assert row.was not in highlights


def test_a_visit_with_no_such_order_is_left_alone():
    assert the_order_settled([], THE_ORDERS_THAT_MOVE[0]) == 0
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
    assert the_highlight_settled({}, AS_THE_HIGHLIGHT_READS[0]) == 0


def test_an_order_already_moved_is_left_alone():
    row = THE_ORDERS_THAT_MOVE[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "medications": [{"drug_name": THE_AGENT_A_FAILING_VENTRICLE_ALLOWS,
                                    "dosage": A_DOSE_OF_IT}]}]
    assert the_order_settled(encounters, row) == 0


def test_an_order_moves_once():
    row = THE_ORDERS_THAT_MOVE[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "medications": [{"drug_name": A_DRUG_A_FAILING_VENTRICLE_FORBIDS,
                                    "dosage": 20.0, "dosage_unit": "mg",
                                    "route": "intravenous", "frequency": "once only"}]}]
    assert the_order_settled(encounters, row) == 1
    assert the_order_settled(encounters, row) == 0
