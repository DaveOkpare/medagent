"""A differential written as a share is banded as a share.

A hundred and forty-four metrics across fifteen visits printed the absolute-count band beside a
percentage, and a hundred and three normal cell lines were flagged abnormal on that reading.
"""

import pathlib

from data.corpus_files import read
from data.lab_values import outside_range
from sampling.let_a_differential_be_banded_as_a_share import (
    AS_A_COUNT_IS_BANDED,
    AS_A_SHARE_IS_BANDED,
    METRICS_BANDED_AS_A_COUNT,
    OF_THOSE_WRITING_A_SHARE,
    PANELS_WHOSE_FIGURES_ARE_COUNTS,
    it_is_banded_wrongly,
    the_band_settled,
    the_figure_in,
    the_shares_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}


def _cohort(cohort):
    return read(DATA_DIR / COHORTS[cohort])


def _panels():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    yield mrn, panel


def test_no_panel_reporting_shares_still_bands_one_as_a_count():
    for mrn, panel in _panels():
        assert the_shares_of(panel) == (), mrn


def test_every_share_is_flagged_against_the_band_beside_it():
    for mrn, panel in _panels():
        for metric in panel.get("metrics") or ():
            band = str(metric.get("reference_range") or "")
            if str(metric.get("name")) not in AS_A_SHARE_IS_BANDED or band not in \
                    AS_A_SHARE_IS_BANDED.values():
                continue
            assert bool(metric.get("is_abnormal")) == \
                outside_range(str(metric.get("observed_value")), band), (mrn, metric["name"])


def test_no_differential_anywhere_still_carries_a_count_band():
    left = sum(1 for _, panel in _panels()
               for metric in panel.get("metrics") or ()
               if str(metric.get("name")) in AS_A_SHARE_IS_BANDED
               and str(metric.get("observed_value") or "").rstrip().endswith("%")
               and AS_A_COUNT_IS_BANDED.match(str(metric.get("reference_range") or "")))
    assert left == 0


def test_a_differential_summing_to_its_white_cell_count_is_not_read_as_shares():
    counts = {"metrics": [{"name": "White Blood Cell Count", "observed_value": "9.5 x10⁹/L"},
                          {"name": "Neutrophils", "observed_value": "6.5 %",
                           "reference_range": "2.0-7.5 %"},
                          {"name": "Lymphocytes", "observed_value": "2.8 %",
                           "reference_range": "1.0-3.0 %"},
                          {"name": "Monocytes", "observed_value": "0.15 %",
                           "reference_range": "0.2-0.8 %"},
                          {"name": "Eosinophils", "observed_value": "0.04 %",
                           "reference_range": "0.0-0.5 %"},
                          {"name": "Basophils", "observed_value": "0.01 %",
                           "reference_range": "0.0-0.2 %"}]}
    assert the_shares_of(counts) == ()


def test_the_metrics_measured_divide_between_the_two_passes():
    assert METRICS_BANDED_AS_A_COUNT - OF_THOSE_WRITING_A_SHARE == 10
    assert PANELS_WHOSE_FIGURES_ARE_COUNTS == 2


def test_every_cell_line_has_one_band():
    assert sorted(AS_A_SHARE_IS_BANDED) == ["Basophils", "Eosinophils", "Lymphocytes",
                                            "Monocytes", "Neutrophils"]
    assert all(band.endswith(" %") for band in AS_A_SHARE_IS_BANDED.values())


def test_a_settled_band_moves_nothing():
    metric = {"name": "Monocytes", "observed_value": "7 %",
              "reference_range": AS_A_SHARE_IS_BANDED["Monocytes"], "is_abnormal": False}
    assert the_band_settled(metric) == 0


def test_a_moved_band_takes_the_flag_with_it():
    metric = {"name": "Monocytes", "observed_value": "7 %",
              "reference_range": "0.2-0.8 %", "is_abnormal": True}
    assert the_band_settled(metric) == 1
    assert metric["reference_range"] == AS_A_SHARE_IS_BANDED["Monocytes"]
    assert metric["is_abnormal"] is False


def test_a_share_outside_its_band_stays_abnormal():
    metric = {"name": "Neutrophils", "observed_value": "85 %",
              "reference_range": "2.0-7.5 %", "is_abnormal": True}
    assert the_band_settled(metric) == 1
    assert metric["is_abnormal"] is True


def test_a_result_opening_with_no_number_reads_as_nothing():
    assert the_figure_in("Not stated") == 0.0
    assert the_figure_in("") == 0.0
    assert the_figure_in("0.0 %") == 0.0
    assert the_figure_in("-1.5 %") == -1.5


def test_a_panel_with_no_differential_is_not_a_panel_of_shares():
    assert the_shares_of({"metrics": []}) == ()
    assert the_shares_of({}) == ()


def test_the_whole_span_is_a_wrong_band_for_a_share():
    assert it_is_banded_wrongly("0-100 %")
    assert it_is_banded_wrongly("0\u2011100 %")


def test_a_count_band_spelled_with_a_non_breaking_hyphen_is_a_wrong_band():
    assert it_is_banded_wrongly("2.0\u20117.5 %")


def test_a_real_share_band_is_not_a_wrong_band():
    assert not it_is_banded_wrongly("40-70 %")
    assert not it_is_banded_wrongly("0-1 %")


def test_a_differential_over_the_whole_span_is_banded_and_flagged():
    shares = {"Neutrophils": "80 %", "Lymphocytes": "12 %", "Monocytes": "5 %",
              "Eosinophils": "2 %", "Basophils": "1 %"}
    panel = {"metrics": [{"name": name, "observed_value": value, "reference_range": "0-100 %",
                          "is_abnormal": False} for name, value in shares.items()]}
    for metric in the_shares_of(panel):
        the_band_settled(metric)
    flags = {metric["name"]: metric["is_abnormal"] for metric in panel["metrics"]}
    assert flags == {"Neutrophils": True, "Lymphocytes": True, "Monocytes": False,
                     "Eosinophils": False, "Basophils": False}


def test_no_stored_share_is_banded_over_the_whole_span():
    left = [metric for _, panel in _panels() for metric in panel.get("metrics") or ()
            if str(metric.get("reference_range")).strip() == "0-100 %"]
    assert left == []
