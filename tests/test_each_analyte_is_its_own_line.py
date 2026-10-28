"""No panel reports several analytes in one line.

Covers `let_each_analyte_be_its_own_line`, and carries the audit itself: in neither cohort does a
metric hold a figure for more than one analyte, so every result in the corpus can be read against
the range printed beside it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.lab_values import outside_range
from sampling.let_each_analyte_be_its_own_line import (
    COHORT_FILES, THE_ANALYTES_SHARING_A_LINE, apart, shares_its_line, the_lines_read_apart,
    the_panel_already_says_it, the_unit_at_the_end_of)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in COHORT_FILES.items()}
A_RESULT_WORTH_TRUSTING = {"train": 50000, "eval": 10000}
A_READABLE_ELECTROLYTE = {"Sodium", "Potassium", "Chloride"}


def the_results_of(cohort):
    """Every reading in one chart, with the patient, visit and panel it was drawn in."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    yield mrn, at, panel, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_results_rather_than_finding_none(cohort):
    assert len(list(the_results_of(cohort))) >= A_RESULT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_metric_reports_a_figure_for_several_analytes(cohort):
    shared = [(mrn, at, metric.get("name"), metric.get("observed_value"))
              for mrn, at, _, metric in the_results_of(cohort) if shares_its_line(metric)]
    assert shared == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_electrolyte_read_apart_is_judged_against_its_own_range(cohort):
    unreadable = [(mrn, at, metric.get("name"), metric.get("observed_value"),
                   metric.get("reference_range"))
                  for mrn, at, _, metric in the_results_of(cohort)
                  if str(metric.get("name") or "") in A_READABLE_ELECTROLYTE
                  and outside_range(metric.get("observed_value"),
                                    metric.get("reference_range")) is None]
    assert unreadable == []


def test_a_composite_is_read_apart_into_the_results_it_contains():
    assert the_lines_read_apart({
        "observed_value": "Na 140 mmol/L, K 4.2 mmol/L, Cl 102 mmol/L",
        "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"}) == [
        {"name": "Sodium", "observed_value": "140 mmol/L",
         "reference_range": "135-145 mmol/L", "is_abnormal": False},
        {"name": "Potassium", "observed_value": "4.2 mmol/L",
         "reference_range": "3.5-5.0 mmol/L", "is_abnormal": False},
        {"name": "Chloride", "observed_value": "102 mmol/L",
         "reference_range": "98-107 mmol/L", "is_abnormal": False}]


def test_a_composite_whose_figures_carry_no_unit_takes_the_one_at_the_end():
    apart_now = the_lines_read_apart({"observed_value": "Na 138, K 4.2, Cl 102 mmol/L",
                                      "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"})
    assert [metric["observed_value"] for metric in apart_now] == [
        "138 mmol/L", "4.2 mmol/L", "102 mmol/L"]


def test_a_composite_carries_the_flag_its_own_limits_earn():
    apart_now = the_lines_read_apart({"observed_value": "Na 128 mmol/L, K 6.4 mmol/L, Cl 102 mmol/L",
                                      "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"})
    assert [metric["is_abnormal"] for metric in apart_now] == [True, True, False]


def test_a_band_does_not_swallow_the_comma_that_ends_it():
    apart_now = the_lines_read_apart({"observed_value": "Na 140 mmol/L, K 4.2 mmol/L, Cl 102 mmol/L",
                                      "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"})
    assert apart_now[0]["reference_range"] == "135-145 mmol/L"


def test_a_line_short_of_three_results_is_refused():
    with pytest.raises(ValueError, match="Not three results"):
        the_lines_read_apart({"observed_value": "Na 140 mmol/L, K 4.2 mmol/L",
                              "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"})


def test_a_composite_with_no_figure_does_not_share_its_line():
    assert shares_its_line({"name": "Electrolytes (Na+, K+, Cl-)", "observed_value": "Normal"}) is False


def test_an_ordinary_metric_does_not_share_its_line():
    assert shares_its_line({"name": "Sodium", "observed_value": "138 mmol/L"}) is False


def test_a_composite_is_recognised_however_its_initials_are_punctuated():
    for named in ("Electrolytes (Na+, K+, Cl-)", "Electrolytes (Na, K, Cl)",
                  "Serum Electrolytes (Na+, K+, Cl-)"):
        assert shares_its_line({"name": named, "observed_value": "Na 138, K 4.2, Cl 102 mmol/L"})


def test_a_panel_already_stating_each_analyte_drops_the_composite():
    panel = {"metrics": [
        {"name": "Electrolytes (Na+, K+, Cl-)",
         "observed_value": "Na 138 mmol/L, K 4.2 mmol/L, Cl 102 mmol/L",
         "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"},
        {"name": "Sodium", "observed_value": "138 mmol/L"},
        {"name": "Potassium", "observed_value": "4.2 mmol/L"},
        {"name": "Chloride", "observed_value": "102 mmol/L"}]}
    assert apart(panel) == "a composite the panel already states line by line"
    assert [metric["name"] for metric in panel["metrics"]] == ["Sodium", "Potassium", "Chloride"]


def test_a_composite_is_read_apart_where_the_panel_says_nothing_else():
    panel = {"metrics": [
        {"name": "Creatinine", "observed_value": "0.6 mg/dL"},
        {"name": "Electrolytes (Na+, K+, Cl-)",
         "observed_value": "Na 138 mmol/L, K 4.2 mmol/L, Cl 102 mmol/L",
         "reference_range": "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L"}]}
    assert apart(panel) == "a composite read apart into its own analytes"
    assert [metric["name"] for metric in panel["metrics"]] == [
        "Creatinine", "Sodium", "Potassium", "Chloride"]


def test_a_panel_with_nothing_shared_is_left_alone():
    panel = {"metrics": [{"name": "Sodium", "observed_value": "138 mmol/L"}]}
    assert apart(panel) is None
    assert len(panel["metrics"]) == 1


def test_a_panel_stating_only_some_analytes_is_not_already_saying_it():
    assert the_panel_already_says_it({"metrics": [{"name": "Sodium"}, {"name": "Potassium"}]}) is False


def test_a_unit_is_read_from_after_the_last_result():
    assert the_unit_at_the_end_of("Na 138, K 4.2, Cl 102 mmol/L") == "mmol/L"
    assert the_unit_at_the_end_of("Na 138, K 4.2, Cl 102") == ""


def test_every_analyte_sharing_a_line_names_a_metric():
    assert {row.measures for row in THE_ANALYTES_SHARING_A_LINE} == A_READABLE_ELECTROLYTE
