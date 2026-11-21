"""A titration does not contradict the dose it continues.

Covers `let_a_titration_not_contradict_the_dose_it_continues`.
"""

from pathlib import Path

from data.corpus_files import read
from sampling.let_a_titration_not_contradict_the_dose_it_continues import (
    correct, the_increase_unmarked, the_plan_continued, the_visit_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
METFORMIN = {"drug_name": "metformin", "dosage": 1000.0, "dosage_unit": "mg", "frequency": "twice daily"}


def _continued(plan, *orders):
    return the_plan_continued(plan, list(orders or [METFORMIN]))


def test_a_titration_to_the_dose_just_continued_is_removed():
    assert _continued("Continue metformin 1000 mg orally twice daily; titrate to 1000 mg twice daily as tolerated.") \
        == "Continue metformin 1000 mg orally twice daily."


def test_a_remark_that_the_dose_is_the_target_survives_the_clause():
    plan = "Continue metformin 1000 mg orally twice daily; increase to 1000 mg twice daily if tolerated (already at target dose)"
    assert _continued(plan) == "Continue metformin 1000 mg orally twice daily (already at target dose)"


def test_a_clause_inside_a_bracket_loses_only_the_titration():
    assert _continued("Metformin 1000 mg oral twice daily (continue; advise titration to 1000 mg BID if tolerated).") \
        == "Metformin 1000 mg oral twice daily (continue)."


def test_a_titration_to_another_dose_or_frequency_is_left():
    plan = "Continue metformin 1000 mg orally twice daily; titrate to 1000 mg three times daily if tolerated."
    assert _continued(plan) == plan
    plan = "Continue metformin 500 mg orally twice daily; titrate to 1000 mg twice daily if tolerated."
    assert _continued(plan) == plan


def test_a_real_increase_that_continues_nothing_is_left():
    plan = "Lisinopril will be increased to 10 mg orally once daily to improve blood pressure."
    lisinopril = {"drug_name": "lisinopril", "dosage": 10.0, "dosage_unit": "mg", "frequency": "once daily"}
    assert _continued(plan, lisinopril) == plan


def test_an_increase_marked_as_already_prescribed_loses_the_mark():
    assert the_increase_unmarked("increase lisinopril to 20 mg daily (already ordered), continue insulin") \
        == "increase lisinopril to 20 mg daily, continue insulin"
    assert the_increase_unmarked("increase amlodipine to 10 mg once daily (as already prescribed), continue") \
        == "increase amlodipine to 10 mg once daily, continue"


def test_a_continued_dose_written_as_an_increase_is_written_as_continuing():
    visit = {"metadata": {"mrn_no": "PT000283", "event_index": 25}, "medications": [],
             "note": {"note": {"plan": "1. Increase lisinopril to 20 mg PO once daily (already at target dose; reinforce adherence)."}}}
    assert the_visit_settled({}, visit) == 1
    assert visit["note"]["note"]["plan"] == "1. Continue lisinopril 20 mg PO once daily (at target dose); reinforce adherence."


def test_a_second_run_changes_nothing():
    visit = {"metadata": {}, "medications": [METFORMIN],
             "note": {"note": {"plan": "Continue metformin 1000 mg orally twice daily; titrate to 1000 mg twice daily."}}}
    assert correct({}, [visit]) == {"plans no longer titrating to the dose they continue": 1}
    assert correct({}, [visit]) == {}


def test_no_stored_plan_continues_a_dose_and_titrates_to_it():
    stale = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for mrn, chart in read(DATA_DIR / charts_file).items():
            for visit in chart:
                plan = ((visit.get("note") or {}).get("note") or {}).get("plan") if isinstance(
                    (visit.get("note") or {}).get("note"), dict) else None
                if isinstance(plan, str) and the_plan_continued(plan, visit["medications"]) != plan:
                    stale.append((mrn, visit["metadata"]["event_index"]))
    assert stale == []
