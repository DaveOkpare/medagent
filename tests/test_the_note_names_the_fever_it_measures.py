"""Keeping an examination's word for a temperature the word the figure beside it supports.

Two faults hide here. An examination can call a patient afebrile in the same sentence as the
febrile temperature it states -- "Craig is afebrile at 38.4 °C" -- and an examination can call a
temperature low-grade that the corpus puts well above that band, which it sets at 37.6 to 37.9.

Both are read sentence by sentence, because the only honest form of this check compares a word with
a figure stated beside it. An inpatient narrative saying a patient was afebrile by day three is not
a contradiction of the arrival temperature in `vitals`, so nothing here reads one against the other.
"""

import json
import pathlib
import re

import pytest

from sampling.encounter_vitals import FEVER_MIN_C

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")
EXAMINATION_FIELDS = ("objective", "observations", "hospital_course_narrative")

SENTENCE = re.compile(r"(?:[.;]\s+|\n+)")
A_DEGREE_CELSIUS = re.compile(r"(\d\d(?:\.\d)?)[\s  ]*°?[\s ]*C\b")
CALLS_IT_ABSENT = re.compile(r"afebrile|\bno fever\b|without fever|\bnot febrile\b|normothermic",
                             re.I)
CALLS_IT_LOW_GRADE = re.compile(r"low[\s  ‑‐–-]*grade[\s ]+fever", re.I)
# A temperature is a plausible body temperature; a room temperature or a storage range is not.
A_BODY_TEMPERATURE = (35.0, 42.0)
# A low-grade fever runs to about 38.3; the corpus narrows that to 37.6-37.9 when it writes one
# into an examination, and 38.0 to 38.2 beside the words is nobody's fault. Above 38.3 it is.
HOTTEST_A_LOW_GRADE_FEVER_RUNS_C = 38.3


def _examination_sentences(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        for encounter in encounters:
            body = (encounter.get("note") or {}).get("note") or {}
            for field in EXAMINATION_FIELDS:
                for sentence in SENTENCE.split(str(body.get(field) or "")):
                    yield f"{mrn} E{encounter['metadata']['event_index']} {field}", sentence


def _temperatures_stated(sentence):
    low, high = A_BODY_TEMPERATURE
    return [reading for reading in (float(figure) for figure in A_DEGREE_CELSIUS.findall(sentence))
            if low <= reading <= high]


def _only_febrile(sentence):
    """Whether every temperature the sentence states is a fever.

    A sentence tracing a stay states both ends of it -- "from 39.6 °C on Day 1 to afebrile
    (36.5 °C) by Day 3" -- and the word belongs to the cooler of them.
    """
    stated = _temperatures_stated(sentence)
    return bool(stated) and all(reading >= FEVER_MIN_C for reading in stated)


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_examination_calls_a_febrile_temperature_afebrile(emr_file):
    contradictions = [f"{where}: {sentence.strip()[:90]}"
                      for where, sentence in _examination_sentences(emr_file)
                      if CALLS_IT_ABSENT.search(sentence) and _only_febrile(sentence)]
    assert not contradictions, contradictions


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_examination_calls_a_temperature_above_the_band_low_grade(emr_file):
    too_hot = [f"{where}: {sentence.strip()[:90]}"
               for where, sentence in _examination_sentences(emr_file)
               if CALLS_IT_LOW_GRADE.search(sentence)
               and any(reading > HOTTEST_A_LOW_GRADE_FEVER_RUNS_C
                       for reading in _temperatures_stated(sentence))]
    assert not too_hot, too_hot
