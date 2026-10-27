"""Every discharge summary's admission recital states what its own admission screen found.

Covers `let_the_admission_recital_be_the_admission_screen`, and carries the audit itself: no
course narrative in either cohort still recites the template's white cell count, and no recital
names a finding the screen beside it denies.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_admission_recital_be_the_admission_screen import (
    AS_THE_RECITAL_IS_EXEMPT, A_CLAUSE_IS_ABOUT, A_NORMAL_SCREEN, BESIDE, ON_ONE_LINE,
    THE_TEMPLATE_COUNT, as_the_prose_spells_it, the_admission_screen_of, the_recital_in,
    the_recital_rebuilt, the_side_of_the_range, what_the_screen_found)

THE_CHARTS = {"emr": "train", "emr_eval": "eval"}
A_CHART = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
           for name in THE_CHARTS}


def the_narratives_of(chart):
    """Every course narrative in one chart, with the patient and visit it belongs to."""
    for mrn, events in chart.items():
        for event in events:
            written = (event.get("note") or {}).get("note") or {}
            body = written.get("hospital_course_narrative")
            if body:
                yield mrn, (event.get("metadata") or {}).get("event_index"), event, body


@pytest.mark.parametrize("name, cohort", sorted(THE_CHARTS.items()))
def test_no_recital_states_a_count_its_own_screen_denies(name, cohort):
    """PT000330's admission screen really does hold 16.8, which is the one coincidence."""
    exempt = {(row.mrn, row.at) for row in AS_THE_RECITAL_IS_EXEMPT[cohort]}
    reciting = []
    for mrn, at, event, body in the_narratives_of(A_CHART[name]):
        if not THE_TEMPLATE_COUNT.search(body) or (mrn, at) in exempt:
            continue
        screen = the_admission_screen_of(event) or {}
        drawn = [str(metric.get("observed_value")) for metric in screen.get("metrics") or []
                 if re.search(r"white (blood )?cell", (metric.get("name") or ""), re.I)]
        if not any(figure.startswith("16.8") for figure in drawn):
            reciting.append((mrn, at, drawn))
    assert reciting == []


@pytest.mark.parametrize("name, cohort", sorted(THE_CHARTS.items()))
def test_every_rebuilt_recital_settles(name, cohort):
    exempt = {(row.mrn, row.at) for row in AS_THE_RECITAL_IS_EXEMPT[cohort]}
    unsettled = []
    for mrn, at, event, body in the_narratives_of(A_CHART[name]):
        recital = the_recital_in(body)
        if recital is None or (mrn, at) in exempt:
            continue
        flat = ON_ONE_LINE.sub(" ", recital).strip()
        screen = the_admission_screen_of(event)
        if screen is None:
            continue
        if the_recital_rebuilt(flat, what_the_screen_found(screen)) != flat:
            unsettled.append((mrn, at))
    assert unsettled == []


@pytest.mark.parametrize("name, cohort", sorted(THE_CHARTS.items()))
def test_every_exempt_recital_is_one_sentence_of_one_visit(name, cohort):
    for row in AS_THE_RECITAL_IS_EXEMPT[cohort]:
        bodies = [body for mrn, at, _, body in the_narratives_of(A_CHART[name])
                  if mrn == row.mrn and at == row.at]
        assert len(bodies) == 1, (row.mrn, row.at)
        assert THE_TEMPLATE_COUNT.search(bodies[0]), (row.mrn, row.at)
        assert row.because.strip()


def test_a_clause_is_told_apart_from_the_other_aemias():
    about = {analyte: [item for analyte_, names in A_CLAUSE_IS_ABOUT
                       for item in [analyte_] if names.search(clause)][:1]
             for analyte, clause in (
                 ("sodium", "hyponatraemia (Na 131 mmol/L)"),
                 ("potassium", "hypokalaemia (K 3.2 mmol/L)"),
                 ("glucose", "hypoglycaemia (RBG 3.1 mmol/L)"),
                 ("white cells", "marked leukocytosis (WCC 16.8 x10^9/L)"),
                 ("creatinine", "acute kidney injury (Cr 162 umol/L)"),
                 ("haemoglobin", "a normocytic anaemia (Hb 9.4 g/dL)"))}
    assert about == {analyte: [analyte] for analyte in about}


@pytest.mark.parametrize("value, band, side", [
    ("9.4 g/dL", "12.0-16.0 g/dL", "low"),
    ("16.8 x10^9/L", "4.0-11.0 x10^9/L", "high"),
    ("136 mmol/L", "135-145 mmol/L", "normal"),
    ("Positive", "Negative", None),
])
def test_which_side_of_its_range_a_result_fell_on(value, band, side):
    assert the_side_of_the_range({"observed_value": value, "reference_range": band}) == side


def test_a_figure_is_written_the_way_the_prose_writes_one():
    assert as_the_prose_spells_it("162 umol/L", 0) == "162" + BESIDE + "µmol/L"
    assert as_the_prose_spells_it("16.8 x10^9/L", 1) == "16.8" + BESIDE + "×10⁹/L"
    assert as_the_prose_spells_it("12 g/dL", 1) == "12.0" + BESIDE + "g/dL"


def test_a_recital_its_screen_denies_becomes_what_the_screen_says():
    sentence = ("Initial labs showed anaemia (Hb 9.6 g/dL), marked leukocytosis "
                "(WCC 16.8 x10^9/L), all consistent with a secondary bacterial infection.")
    assert the_recital_rebuilt(sentence, {"haemoglobin": "", "white cells": ""}) == A_NORMAL_SCREEN


def test_a_recital_keeps_a_result_its_screen_does_not_measure():
    sentence = "Laboratory admission screen showed Hb 9.4 g/dL and CRP 145 mg/L."
    assert the_recital_rebuilt(sentence, {"haemoglobin": ""}) == (
        "Laboratory admission screen showed CRP 145 mg/L.")


def test_a_recital_names_each_analyte_once():
    sentence = ("Full blood count showed anaemia (Hb 11.0 g/dL); electrolytes revealed "
                "hyponatraemia, hypokalaemia (Na 131 mmol/L, K 3.2 mmol/L).")
    rebuilt = the_recital_rebuilt(sentence, {"haemoglobin": "anaemia (Hb 10.0 g/dL)",
                                             "sodium": "hyponatraemia (Na 130 mmol/L)",
                                             "potassium": "hypokalaemia (K 3.1 mmol/L)"})
    assert rebuilt.count("hyponatraemia") == 1
    assert rebuilt.count("hypokalaemia") == 1


def test_a_comment_on_the_findings_is_joined_with_a_comma():
    sentence = ("Repeat full blood count and renal panel showed marked leukocytosis "
                "(WCC 16.8 x10^9/L) and mild hyponatraemia, which were monitored closely.")
    rebuilt = the_recital_rebuilt(sentence, {"white cells": "leukocytosis (WCC 12.0 x10^9/L)",
                                             "sodium": "hyponatraemia (Na 131 mmol/L)"})
    assert rebuilt.endswith("(Na 131 mmol/L), which were monitored closely.")


def test_a_sentence_with_no_lead_in_cannot_be_rebuilt():
    assert the_recital_rebuilt("Day 1 was marked by pain (WCC 16.8 x10^9/L).", {}) is None
