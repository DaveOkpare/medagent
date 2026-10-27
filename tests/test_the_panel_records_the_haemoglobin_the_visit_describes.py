"""A panel records the haemoglobin the rest of its visit reasons from.

Covers `let_the_panel_record_the_haemoglobin_the_visit_describes`: nine blood counts contradicted a
claim their own note makes twice -- severe anaemia named among the WHO criteria for severe malaria,
pallor in a seven-year-old recorded above an adult's upper limit, anaemia named in an assessment.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import clinical_rules
from data.corpus_files import DATA_DIR
from data.lab_values import outside_range
from sampling.let_the_panel_record_the_haemoglobin_the_visit_describes import (
    AS_HAEMOGLOBIN_IS_NAMED, AS_THE_VISIT_DESCRIBES_IT, AsTheVisitDescribesIt, the_count_redrawn)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: {patient["mrn_no"]: patient for patient in
                      json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))}
               for name in ("patients", "patient_eval")}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
# What the WHO calls severe anaemia in an adult with malaria.
SEVERE_ANAEMIA_BELOW = 7.0
# Where this corpus puts a child's upper limit, below the adult range its panels quote.
A_CHILD_IS_BELOW = 16.0
A_CHILD_IS_UNDER_YEARS = 12.0


def _the_visits():
    """Every corrected visit, with the patient that owns it and the reading that describes it."""
    for chart, roster in ((THE_CHARTS["emr"], THE_ROSTERS["patients"]),
                          (THE_CHARTS["emr_eval"], THE_ROSTERS["patient_eval"])):
        for mrn, readings in AS_THE_VISIT_DESCRIBES_IT.items():
            if mrn not in chart:
                continue
            for reading in readings:
                visit = next(v for v in chart[mrn]
                             if v["metadata"]["event_index"] == reading.event_index)
                yield mrn, roster[mrn], visit, reading


def _the_haemoglobins(visit):
    """Every haemoglobin this visit's panels hold, by exact name -- not a mean cell haemoglobin."""
    return [metric for panel in visit.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if str(metric.get("name")) in AS_HAEMOGLOBIN_IS_NAMED]


def _the_figure(metric):
    """One metric's value as a number, or `None` when it does not read as one."""
    found = A_FIGURE.search(str(metric.get("observed_value") or ""))
    return float(found.group()) if found else None


def test_every_corrected_panel_records_the_figure_its_visit_describes():
    for mrn, _, visit, reading in _the_visits():
        stated = [str(metric.get("observed_value"))
                  for metric in _the_haemoglobins(visit)]
        assert reading.instead in stated, f"{mrn} event {reading.event_index}: {stated}"
        assert reading.was not in stated, f"{mrn} event {reading.event_index}: {stated}"


def test_every_corrected_haemoglobin_is_flagged_by_its_own_range():
    for mrn, _, visit, reading in _the_visits():
        for metric in _the_haemoglobins(visit):
            beyond = outside_range(metric.get("observed_value"), metric.get("reference_range"))
            if beyond is not None:
                assert metric["is_abnormal"] == beyond, f"{mrn} event {reading.event_index}"


def test_every_corrected_count_keeps_its_haematocrit_with_its_haemoglobin():
    for mrn, _, visit, reading in _the_visits():
        for panel in visit.get("lab_results") or []:
            haemoglobin = haematocrit = None
            for metric in panel.get("metrics") or []:
                name = str(metric.get("name") or "")
                if name in AS_HAEMOGLOBIN_IS_NAMED:
                    haemoglobin = _the_figure(metric)
                if "aematocrit" in name or "ematocrit" in name:
                    haematocrit = _the_figure(metric)
            if haemoglobin is None or haematocrit is None:
                continue
            expected = haemoglobin * clinical_rules.HAEMATOCRIT_PER_HAEMOGLOBIN
            assert abs(haematocrit - expected) <= clinical_rules.HAEMATOCRIT_TOLERANCE, (
                f"{mrn} event {reading.event_index}: Hb {haemoglobin} "
                f"with haematocrit {haematocrit}")


def test_a_severe_malaria_visit_records_the_severe_anaemia_it_names():
    for mrn, _, visit, reading in _the_visits():
        body = visit["note"]["note"]
        prose = " ".join(str(body.get(field) or "")
                         for field in ("subjective", "objective", "assessment", "plan"))
        if "severe anaemia" not in prose.lower():
            continue
        recorded = [_the_figure(metric) for metric in
                    _the_haemoglobins(visit)]
        assert min(figure for figure in recorded if figure) < SEVERE_ANAEMIA_BELOW, (
            f"{mrn} event {reading.event_index} names severe anaemia and records {recorded}")


def test_no_childs_panel_records_an_adults_upper_limit():
    for mrn, patient, visit, reading in _the_visits():
        if float(patient["age"]) >= A_CHILD_IS_UNDER_YEARS:
            continue
        for metric in _the_haemoglobins(visit):
            assert _the_figure(metric) < A_CHILD_IS_BELOW, f"{mrn} event {reading.event_index}"


def test_every_corrected_highlight_quotes_the_figure_recorded():
    for mrn, patient, visit, reading in _the_visits():
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") != reading.event_index:
                continue
            for highlight in json.dumps(entry, ensure_ascii=False).split('"'):
                quoted = re.search(r"Ha?emoglobin (\d+(?:\.\d+)?) g/dL", highlight)
                if quoted:
                    assert f"{quoted.group(1)} g/dL" == reading.instead, (
                        f"{mrn} event {reading.event_index}: highlight says {quoted.group(1)}")


def test_a_visit_holding_neither_figure_is_refused():
    reading = AsTheVisitDescribesIt(4, "13.7 g/dL", "4.9 g/dL")
    visit = {"metadata": {"event_index": 4},
             "lab_results": [{"panel_name": "Full Blood Count",
                              "metrics": [{"name": "Hemoglobin", "observed_value": "11.0 g/dL",
                                           "reference_range": "11.5-16.5 g/dL"}]}]}
    with pytest.raises(ValueError, match="holds no blood count reading"):
        the_count_redrawn({"mrn_no": "PT000000"}, visit, reading)


def test_a_count_already_corrected_is_left_alone():
    reading = AsTheVisitDescribesIt(4, "13.7 g/dL", "4.9 g/dL")
    visit = {"metadata": {"event_index": 4},
             "lab_results": [{"panel_name": "Full Blood Count",
                              "metrics": [{"name": "Hemoglobin", "observed_value": "4.9 g/dL",
                                           "reference_range": "11.5-16.5 g/dL"}]}]}
    assert the_count_redrawn({"mrn_no": "PT000000"}, visit, reading) == 0
