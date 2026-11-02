"""A child's kidney is read against a child's range, and the record says what it found.

Forty creatinine lines in seven records printed the adult range beside a child's result; one figure
exceeded what a four-kilogram neonate produces; and five visits recorded a severe renal result their
notes never mentioned.
"""

import json
import pathlib
import re

from data.lab_values import outside_range
from data.paediatric_reference import ADULT_FROM_AGE, written_range
from sampling.let_a_childs_kidney_be_read_as_a_childs import (
    ADULT_RANGES_ON_A_CHILD,
    AN_ADULT_CREATININE_RANGE,
    AS_THE_NOTE_READS,
    AS_THE_PANEL_READS,
    CREATININE,
    OF_THOSE_THE_DEHYDRATED_UREA,
    RECORDS_THOSE_SIT_IN,
    RESULTS_ABOVE_THE_ADULT_CEILING,
    it_is_an_adult_range_on_a_child,
    the_figure_settled,
    the_note_settled,
    the_ranges_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
IT_MENTIONS_THE_KIDNEY = re.compile(
    r"kidney|renal|creatinin|nephro|dialys|\bAKI\b|uraemi|uremi|glomerul|filtration|"
    r"urine output|anuri|oliguri", re.IGNORECASE)


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_childs_creatinine_is_judged_against_the_adult_range():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            age = patient.get("age")
            if not isinstance(age, (int, float)) or age >= ADULT_FROM_AGE:
                continue
            for encounter in emr.get(str(patient["mrn_no"])) or []:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        assert not it_is_an_adult_range_on_a_child(metric), patient["mrn_no"]


def test_every_moved_line_now_carries_its_own_age_band():
    moved = 0
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            age = patient.get("age")
            if not isinstance(age, (int, float)) or age >= ADULT_FROM_AGE:
                continue
            wanted = written_range(CREATININE, float(age))
            for encounter in emr.get(str(patient["mrn_no"])) or []:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        if str(metric.get("name") or "") != CREATININE:
                            continue
                        if str(metric.get("reference_range") or "") == wanted:
                            moved += 1
    assert moved >= ADULT_RANGES_ON_A_CHILD


def test_the_class_the_docstring_counted_is_what_it_says():
    assert RESULTS_ABOVE_THE_ADULT_CEILING == 91
    assert OF_THOSE_THE_DEHYDRATED_UREA == 35
    assert ADULT_RANGES_ON_A_CHILD == 40
    assert RECORDS_THOSE_SIT_IN == 7


def test_the_adult_range_pattern_catches_both_spellings_and_nothing_else():
    assert AN_ADULT_CREATININE_RANGE.match("60-110 umol/L")
    assert AN_ADULT_CREATININE_RANGE.match("53-106 umol/L")
    assert not AN_ADULT_CREATININE_RANGE.match("26-65 umol/L")
    assert not AN_ADULT_CREATININE_RANGE.match("14-35 umol/L")
    assert not AN_ADULT_CREATININE_RANGE.match("2-6.5 mmol/L")


def test_every_metric_still_agrees_with_its_own_range():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        abnormal = outside_range(metric.get("observed_value"),
                                                 metric.get("reference_range"))
                        if abnormal is None:
                            continue
                        assert abnormal == bool(metric.get("is_abnormal")), mrn


def test_the_neonates_peak_is_one_that_body_reaches():
    _, emr = _cohort("main")
    for row in AS_THE_PANEL_READS:
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        found = [metric for panel in encounter["lab_results"]
                 for metric in panel["metrics"] if metric["name"] == row.metric]
        assert any(str(one.get("observed_value")) == row.instead for one in found)
        assert not any(str(one.get("observed_value")) == row.was for one in found)


def test_the_neonates_series_still_recovers():
    _, emr = _cohort("main")
    encounter = next(one for one in emr["PT000225"]
                     if (one.get("metadata") or {}).get("event_index") == 3)
    series = [str(metric.get("observed_value")) for panel in encounter["lab_results"]
              for metric in panel["metrics"] if metric["name"] == CREATININE]
    assert series[0].startswith("220")
    assert series[-1].startswith("16")


def test_every_severe_renal_result_is_now_mentioned_in_its_note():
    for row in AS_THE_NOTE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.clause in written
        assert IT_MENTIONS_THE_KIDNEY.search(written)


def test_each_added_clause_names_the_injury_and_its_recovery():
    for row in AS_THE_NOTE_READS:
        assert "kidney injury" in row.clause
        assert any(word in row.clause for word in
                   ("recover", "returning", "improving", "resolve"))


def test_a_child_with_no_creatinine_is_left_alone():
    assert the_ranges_settled([], 4.0) == 0
    assert the_ranges_settled([{"metadata": {"event_index": 1}}], 4.0) == 0


def test_an_adults_creatinine_keeps_the_adult_range():
    # The pass gates on age before it reaches the ranges, so an adult's panel is never read. What
    # would be wrong is an adult left on a child's band, which is what this checks for.
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            age = patient.get("age")
            if not isinstance(age, (int, float)) or age < ADULT_FROM_AGE:
                continue
            for encounter in emr.get(str(patient["mrn_no"])) or []:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        if str(metric.get("name") or "") != CREATININE:
                            continue
                        assert str(metric.get("reference_range") or "") != "14-35 umol/L", (
                            patient["mrn_no"])


def test_a_range_moves_once():
    encounters = [{"metadata": {"event_index": 1}, "lab_results": [
        {"metrics": [{"name": CREATININE, "reference_range": "60-110 umol/L",
                      "observed_value": "70 umol/L", "is_abnormal": False}]}]}]
    assert the_ranges_settled(encounters, 2.0) == 1
    assert the_ranges_settled(encounters, 2.0) == 0
    metric = encounters[0]["lab_results"][0]["metrics"][0]
    assert metric["reference_range"] == written_range(CREATININE, 2.0)
    assert metric["is_abnormal"] is True


def test_a_record_without_the_visit_is_left_alone():
    assert the_figure_settled([], AS_THE_PANEL_READS[0]) == 0
    assert the_note_settled([], AS_THE_NOTE_READS[0]) == 0


def test_a_clause_already_written_is_not_written_twice():
    row = AS_THE_NOTE_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: row.after + row.clause}}}]
    assert the_note_settled(encounters, row) == 0
