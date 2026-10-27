"""Every blood glucose states a figure, in the unit the range beside it is written in.

Covers `let_a_glucose_be_the_figure_its_visit_measured`, and carries the audit itself: no glucose
in either cohort describes itself instead of stating a figure, none carries a severity word the
flag beside it already states, and none in milligrams is judged against a millimole range.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.lab_values import outside_range
from sampling.let_a_glucose_be_the_figure_its_visit_measured import (
    AS_THE_VISIT_MEASURED_IT, A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST,
    describes_a_glucose_rather_than_stating_one, is_a_glucose,
    the_milligram_glucose_judged_in_milligrams, the_severity_word_dropped, the_unit_of)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
# A range with limits to read, as against "Not stated" and its kind.
A_BAND = re.compile(r"^\s*[\d.]")


def the_glucoses_of(chart):
    """Every blood glucose reading in one chart, with the patient and visit it was drawn at."""
    for mrn, events in chart.items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    if is_a_glucose(metric):
                        yield mrn, at, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_glucose_describes_itself_instead_of_stating_a_figure(cohort):
    described = [(mrn, at, metric.get("observed_value"))
                 for mrn, at, metric in the_glucoses_of(THE_CHARTS[cohort])
                 if describes_a_glucose_rather_than_stating_one(metric)]
    assert described == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_glucose_carries_a_severity_word_its_flag_already_states(cohort):
    labelled = [(mrn, at, metric.get("observed_value"))
                for mrn, at, metric in the_glucoses_of(THE_CHARTS[cohort])
                if the_severity_word_dropped(dict(metric))]
    assert labelled == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_glucose_in_milligrams_is_judged_against_a_millimole_range(cohort):
    misjudged = [(mrn, at, metric.get("observed_value"), metric.get("reference_range"))
                 for mrn, at, metric in the_glucoses_of(THE_CHARTS[cohort])
                 if the_milligram_glucose_judged_in_milligrams(dict(metric))]
    assert misjudged == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_glucose_is_flagged_by_the_range_beside_it(cohort):
    denied = [(mrn, at, metric.get("observed_value"), metric.get("reference_range"),
               metric.get("is_abnormal"))
              for mrn, at, metric in the_glucoses_of(THE_CHARTS[cohort])
              if A_BAND.match(str(metric.get("reference_range") or ""))
              and the_unit_of(str(metric.get("observed_value") or ""))
              == the_unit_of(str(metric.get("reference_range") or ""))
              and outside_range(metric.get("observed_value"), metric.get("reference_range"))
              not in (None, bool(metric.get("is_abnormal")))]
    assert denied == []


@pytest.mark.parametrize("cohort, roster", sorted(AS_THE_VISIT_MEASURED_IT.items()))
def test_every_rostered_glucose_now_reads_as_its_visit_measured_it(cohort, roster):
    chart = THE_CHARTS["emr" if cohort == "train" else "emr_eval"]
    for row in roster:
        drawn = [str(metric.get("observed_value")) for mrn, at, metric in the_glucoses_of(chart)
                 if mrn == row.mrn and at == row.at]
        assert row.instead in drawn, (row.mrn, row.at)


@pytest.mark.parametrize("cohort, roster", sorted(AS_THE_VISIT_MEASURED_IT.items()))
def test_every_rostered_figure_says_where_it_was_read_from(cohort, roster):
    for row in roster:
        assert row.measured_by.strip()
        assert the_unit_of(row.instead) is not None
        assert the_unit_of(row.instead) == the_unit_of(row.judged_against)


def test_a_described_glucose_is_told_apart_from_a_stated_one():
    assert describes_a_glucose_rather_than_stating_one(
        {"observed_value": "severely elevated (>400-600 mg/dL)"})
    assert not describes_a_glucose_rather_than_stating_one({"observed_value": "810 mg/dL"})


def test_a_severity_word_goes_and_a_baseline_note_stays():
    labelled = {"observed_value": "45" + chr(0x202F) + "mg/dL (hypoglycemia)"}
    assert the_severity_word_dropped(labelled)
    assert labelled["observed_value"] == "45" + chr(0x202F) + "mg/dL"
    kept = {"observed_value": "9.1 g/dL (patient's own baseline)"}
    assert not the_severity_word_dropped(kept)


def test_a_milligram_glucose_takes_the_range_printed_for_it():
    reading = {"name": "Glucose", "observed_value": "48 mg/dL",
               "reference_range": "3.9-7.8 mmol/L", "is_abnormal": True}
    assert the_milligram_glucose_judged_in_milligrams(reading)
    assert reading["reference_range"] == A_RANDOM_GLUCOSE_IN_MILLIGRAMS_IS_JUDGED_AGAINST
    assert reading["is_abnormal"] is True


def test_a_millimole_glucose_keeps_its_millimole_range():
    assert not the_milligram_glucose_judged_in_milligrams(
        {"name": "Glucose", "observed_value": "5.4 mmol/L", "reference_range": "3.9-7.8 mmol/L"})


def test_a_urine_glucose_is_still_a_glucose_and_a_creatinine_is_not():
    assert is_a_glucose({"name": "Glucose (Urine)"})
    assert not is_a_glucose({"name": "Creatinine"})
