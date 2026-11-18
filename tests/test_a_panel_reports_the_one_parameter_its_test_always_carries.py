"""A panel reports the one parameter its test always carries.

Covers `let_a_panel_report_the_one_parameter_its_test_always_carries`: the four train reports that
lacked a platelet count, ketones or a fibrinogen now carry it, in the place and range the corpus
uses, and a panel that already has it is left alone.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.audit_clinical_correlation import incomplete_panels
from sampling.let_a_panel_report_the_one_parameter_its_test_always_carries import (
    AS_THE_PANEL_IS_REPORTED, CHART_FILES, AsThePanelIsReported, _the_panel_at, reported)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
THE_ROWS = [(cohort, row) for cohort, rows in AS_THE_PANEL_IS_REPORTED.items() for row in rows]
A_PLATELET_ROW = AsThePanelIsReported("PT000001", 1, "Full Blood Count", "Platelet Count",
                                      "200 x10^9/L", "150-400 x10^9/L", False, None, "a test")


def _a_panel(*names):
    return {"panel_name": "Full Blood Count",
            "metrics": [{"name": name, "observed_value": "1", "reference_range": "1-2",
                         "is_abnormal": False} for name in names]}


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_every_row_is_already_reported(cohort, row):
    panel = _the_panel_at(THE_CHARTS[cohort][row.mrn], row)
    assert reported(panel, row) is False


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_the_parameter_is_written_with_its_figure_and_range(cohort, row):
    panel = _the_panel_at(THE_CHARTS[cohort][row.mrn], row)
    written = [metric for metric in panel["metrics"] if metric["name"] == row.name]
    assert written == [{"name": row.name, "observed_value": row.observed_value,
                        "reference_range": row.reference_range, "is_abnormal": row.is_abnormal}]


def test_no_train_report_is_missing_a_parameter_the_audit_expects():
    left = [(mrn, panel, absent) for mrn, events in THE_CHARTS["train"].items()
            for event in events for panel, absent in incomplete_panels(event)]
    assert left == []


def test_a_missing_parameter_is_written_at_the_end_of_the_panel():
    panel = _a_panel("Hemoglobin", "Hematocrit")
    assert reported(panel, A_PLATELET_ROW) is True
    assert [metric["name"] for metric in panel["metrics"]] == ["Hemoglobin", "Hematocrit",
                                                                "Platelet Count"]


def test_a_parameter_is_written_after_the_one_a_row_names():
    row = A_PLATELET_ROW._replace(after="Hemoglobin")
    panel = _a_panel("Hemoglobin", "Hematocrit")
    reported(panel, row)
    assert [metric["name"] for metric in panel["metrics"]][1] == "Platelet Count"


def test_a_panel_that_has_the_parameter_is_not_written_twice():
    panel = _a_panel("Hemoglobin")
    reported(panel, A_PLATELET_ROW)
    assert reported(panel, A_PLATELET_ROW) is False
    assert sum(metric["name"] == "Platelet Count" for metric in panel["metrics"]) == 1


def test_a_row_for_a_missing_visit_is_refused():
    with pytest.raises(ValueError, match="No 'Full Blood Count'"):
        _the_panel_at([], A_PLATELET_ROW)


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_the_figure_agrees_with_its_own_range(cohort, row):
    if row.observed_value[0].isdigit():
        figure = float(row.observed_value.split()[0])
        low, high = (float(part) for part in row.reference_range.split()[0].split("-"))
        assert (not low <= figure <= high) == row.is_abnormal
    else:
        assert (row.observed_value != row.reference_range) == row.is_abnormal
