"""A hypertensive emergency carries its own ICD-10 code.

Covers `let_a_hypertensive_emergency_carry_its_own_code`: no diagnosis named a hypertensive emergency
is coded as essential hypertension, and the one note that quoted the code says the new one.
"""

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_hypertensive_emergency_carry_its_own_code import (
    A_HYPERTENSIVE_EMERGENCY, AS_THE_NOTE_NOW_READS, AS_THE_NOTE_QUOTES_IT, CHART_FILES,
    ESSENTIAL_HYPERTENSION, HYPERTENSIVE_EMERGENCY, the_code_settled)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}


def _event(code, assessment="Plan."):
    return {"metadata": {"diagnoses": [{"name": A_HYPERTENSIVE_EMERGENCY, "icd10_code": code}]},
            "note": {"note": {"assessment": assessment}}}


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_hypertensive_emergency_is_coded_as_essential_hypertension(cohort):
    wrong = [(mrn, event["metadata"]["event_index"]) for mrn, events in THE_CHARTS[cohort].items()
             for event in events for diagnosis in event["metadata"]["diagnoses"]
             if diagnosis["name"] == A_HYPERTENSIVE_EMERGENCY
             and diagnosis["icd10_code"] == ESSENTIAL_HYPERTENSION]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_note_quotes_the_old_code_for_an_emergency(cohort):
    quoted = [mrn for mrn, events in THE_CHARTS[cohort].items() for event in events
              if AS_THE_NOTE_QUOTES_IT in str(event["note"]["note"])]
    assert quoted == []


def test_the_three_visits_now_read_i16_1():
    codes = {(mrn, index): diagnosis["icd10_code"]
             for mrn, index in (("PT000173", 14), ("PT000901", 1), ("PT001386", 2))
             for event in THE_CHARTS["train"][mrn] if event["metadata"]["event_index"] == index
             for diagnosis in event["metadata"]["diagnoses"] if diagnosis["name"] == A_HYPERTENSIVE_EMERGENCY}
    assert set(codes.values()) == {HYPERTENSIVE_EMERGENCY}


def test_a_wrong_code_is_corrected_once():
    event = _event(ESSENTIAL_HYPERTENSION)
    assert the_code_settled(event) == 1
    assert event["metadata"]["diagnoses"][0]["icd10_code"] == HYPERTENSIVE_EMERGENCY
    assert the_code_settled(event) == 0


def test_the_sentence_that_quotes_the_code_is_corrected():
    event = _event(ESSENTIAL_HYPERTENSION, assessment=f"1. Stroke. 2. {AS_THE_NOTE_QUOTES_IT}.")
    the_code_settled(event)
    assert event["note"]["note"]["assessment"] == f"1. Stroke. 2. {AS_THE_NOTE_NOW_READS}."


def test_a_correct_code_is_left_alone():
    event = _event(HYPERTENSIVE_EMERGENCY)
    before = copy.deepcopy(event)
    assert the_code_settled(event) == 0
    assert event == before


def test_essential_hypertension_under_its_own_name_is_left_alone():
    event = {"metadata": {"diagnoses": [{"name": "Essential hypertension", "icd10_code": "I10"}]},
             "note": {"note": {}}}
    assert the_code_settled(event) == 0
