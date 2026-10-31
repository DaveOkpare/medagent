"""An adult's result is judged against an adult's reference band.

Covers `let_an_adults_result_be_judged_against_an_adults_band`: 136 results in 32 records printing
a child's band beside an adult's figure.
"""

import json
import pathlib
import re

import pytest

from sampling.let_an_adults_kidney_be_measured_as_an_adults import (
    AN_ADULTS_FLOOR_IS_AT_LEAST as AN_ADULTS_CREATININE_FLOOR,
)
from sampling.let_an_adults_result_be_judged_against_an_adults_band import (
    AN_ADULT,
    A_BAND_MUST_BE_USED,
    A_CHILDS_BAND,
    COHORT_FILES,
    ADULT_CREATININES_UNDER_THEIR_OWN_FLOOR,
    AS_A_LOW_CREATININE_IS_LEFT,
    CREATININES_WHOSE_FIGURE_IS_ALSO_A_CHILDS,
    RESULTS_AGAINST_A_CHILDS_BAND,
    THE_RECORDS_THEY_SIT_IN,
    THE_VISITS_THEY_SIT_IN,
    every_metric_of,
    judged_against_an_adults_band,
    the_age_at,
    the_bands_the_corpus_uses,
    the_results_against_a_childs_band,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_BAND = re.compile(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)")
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")


@pytest.fixture(scope="module")
def cohorts():
    """Each cohort's chart paired with its patients by record number."""
    held = []
    for chart_file, record_file in COHORT_FILES.values():
        chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        by_record = {one["mrn_no"]: one
                     for one in json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))}
        held.append((chart, by_record))
    return held


def every_visit(cohorts):
    """Every visit in the corpus with the patient it belongs to."""
    for chart, by_record in cohorts:
        for mrn, visits in chart.items():
            record = by_record.get(mrn)
            if record is None:
                continue
            for visit in visits:
                yield record, visit


def test_no_adults_result_is_read_against_a_childs_band(cohorts):
    left = [(record["mrn_no"],) + tuple(row)
            for chart, by_record in cohorts for mrn, visits in chart.items()
            if (record := by_record.get(mrn))
            for row in the_results_against_a_childs_band(record, visits)]
    assert left == []


def test_a_child_still_has_a_childs_band(cohorts):
    kept = [record["mrn_no"] for record, visit in every_visit(cohorts)
            if the_age_at(record, visit) < AN_ADULT
            for metric in every_metric_of(visit)
            if A_CHILDS_BAND.get(metric.get("name")) == metric.get("reference_range")]
    assert kept, "the paediatric bands should survive in children"


def test_the_bands_the_pass_uses_are_the_corpus_own(cohorts):
    settled = the_bands_the_corpus_uses(cohorts)
    assert settled == {"Creatinine": "53-106 umol/L",
                       "White cell count": "4.0-11.0 x10^9/L",
                       "Haemoglobin": "12.0-16.0 g/dL",
                       "Mean Cell Volume": "80-100 fL",
                       "Mean Cell Haemoglobin": "27-33 pg"}


def test_every_band_the_pass_chose_is_none_of_the_childrens(cohorts):
    for metric, band in the_bands_the_corpus_uses(cohorts).items():
        assert band != A_CHILDS_BAND[metric]


def test_every_flag_agrees_with_the_band_printed_beside_it(cohorts):
    """The flag owner runs after this pass, so no adult result may disagree with its own band."""
    wrong = []
    for record, visit in every_visit(cohorts):
        if the_age_at(record, visit) < AN_ADULT:
            continue
        for metric in every_metric_of(visit):
            if metric.get("name") not in A_CHILDS_BAND:
                continue
            band = A_BAND.search(str(metric.get("reference_range") or ""))
            got = A_FIGURE.search(str(metric.get("observed_value") or ""))
            if not band or not got:
                continue
            low, high = (float(one) for one in band.groups())
            inside = low <= float(got.group(0)) <= high
            if inside == bool(metric.get("is_abnormal")):
                wrong.append((record["mrn_no"], metric["name"], metric.get("observed_value"),
                              metric.get("reference_range"), metric.get("is_abnormal")))
    assert wrong == []


def test_the_pass_leaves_no_low_creatinine_behind(cohorts):
    """The six this pass once deferred are lifted by the pass that measured the whole class.

    This pass moves a band and not a figure, so when its band move exposed six creatinines no
    adult band could call normal it left them and said so. `CREATININES_WHOSE_FIGURE_IS_ALSO_A_CHILDS`
    records that it found six; `let_an_adults_kidney_be_measured_as_an_adults` lifts every adult
    creatinine under forty micromoles a litre, those six among them.
    """
    assert AS_A_LOW_CREATININE_IS_LEFT == ()
    assert CREATININES_WHOSE_FIGURE_IS_ALSO_A_CHILDS == 6
    charts = {mrn: visits for chart, _ in cohorts for mrn, visits in chart.items()}
    for mrn, at in (("PT000779", 1), ("PT000998", 1), ("PT000998", 2),
                    ("PT001241", 1), ("PT001443", 1)):
        visit = next(one for one in charts[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
        for metric in every_metric_of(visit):
            if metric.get("name") != "Creatinine":
                continue
            band = A_BAND.search(str(metric["reference_range"]))
            figure = A_FIGURE.search(str(metric["observed_value"]))
            if band is None or figure is None:
                continue
            # the lifting pass guarantees no adult figure under forty micromoles a litre; a
            # figure between forty and the band's floor is low-normal and stays
            assert float(figure.group(0)) >= AN_ADULTS_CREATININE_FLOOR, (mrn, at, metric)
            assert metric["reference_range"] != A_CHILDS_BAND["Creatinine"]


def test_the_wider_low_creatinine_class_is_the_size_the_docstring_counted(cohorts):
    low = 0
    for record, visit in every_visit(cohorts):
        if the_age_at(record, visit) < AN_ADULT:
            continue
        for metric in every_metric_of(visit):
            if metric.get("name") != "Creatinine":
                continue
            got = A_FIGURE.search(str(metric.get("observed_value") or ""))
            band = A_BAND.search(str(metric.get("reference_range") or ""))
            if got and band and float(got.group(0)) < float(band.group(1)):
                low += 1
    assert low == ADULT_CREATININES_UNDER_THEIR_OWN_FLOOR


def test_the_census_adds_up():
    assert THE_VISITS_THEY_SIT_IN >= THE_RECORDS_THEY_SIT_IN
    assert RESULTS_AGAINST_A_CHILDS_BAND > THE_VISITS_THEY_SIT_IN


def test_a_child_is_left_alone_by_the_writer():
    record = {"age": 4, "mrn_no": "PT000000"}
    visit = {"metadata": {"date_offset": "-1 year"},
             "lab_results": [{"metrics": [{"name": "Creatinine", "reference_range": "16-40 umol/L"}]}]}
    assert judged_against_an_adults_band(record, visit, {"Creatinine": "53-106 umol/L"}) == 0


def test_an_adults_band_is_written_once_and_then_settles():
    record = {"age": 60, "mrn_no": "PT000000"}
    visit = {"metadata": {"date_offset": "-1 year"},
             "lab_results": [{"metrics": [{"name": "Creatinine", "reference_range": "16-40 umol/L"}]}]}
    bands = {"Creatinine": "53-106 umol/L"}
    assert judged_against_an_adults_band(record, visit, bands) == 1
    assert judged_against_an_adults_band(record, visit, bands) == 0


def test_a_metric_the_corpus_has_no_adult_band_for_is_left_alone():
    record = {"age": 60, "mrn_no": "PT000000"}
    visit = {"metadata": {"date_offset": "-1 year"},
             "lab_results": [{"metrics": [{"name": "Creatinine", "reference_range": "16-40 umol/L"}]}]}
    assert judged_against_an_adults_band(record, visit, {}) == 0


def test_a_band_needs_enough_adult_panels_behind_it():
    assert A_BAND_MUST_BE_USED >= 20
