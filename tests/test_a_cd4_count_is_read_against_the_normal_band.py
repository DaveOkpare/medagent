"""A CD4 count is read against the band this corpus calls normal.

Three counts just above 500 were banded 200-500 and flagged abnormal, while their own notes called
them normal in the same visit.
"""

import json
import pathlib
import re

from data.lab_values import outside_range
from sampling.let_a_cd4_count_be_read_against_the_normal_band import (
    AS_THE_BAND_READS,
    COUNTS_BANDED_AT_FIVE_HUNDRED,
    IT_IS_A_CD4_COUNT,
    the_band_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
A_BAND = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s*[-–‑]\s*([\d,]+(?:\.\d+)?)")
A_FIGURE = re.compile(r"\s*([\d,]+(?:\.\d+)?)")


def the_figure_in(written):
    """The leading number of a written result or bound, thousands separators removed."""
    found = A_FIGURE.match(written)
    return float(found.group(1).replace(",", "")) if found else None


def _cohort(cohort):
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _counts():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        if IT_IS_A_CD4_COUNT.search(str(metric.get("name") or "")):
                            yield mrn, metric


def test_no_cd4_count_sits_above_the_top_of_its_own_band():
    """A band ending at 500 is a band of adequate immune function, and 550 is above it.

    Where a count sits inside such a band and its note calls it adequate rather than normal, the
    two agree and the band stays -- PT000167 at 350, PT000732 at 420 and PT000054 at 520.
    """
    for mrn, metric in _counts():
        band = A_BAND.match(str(metric.get("reference_range") or ""))
        figure = the_figure_in(str(metric.get("observed_value") or ""))
        if band is None or figure is None:
            continue
        assert figure <= float(band.group(2).replace(",", "")), \
            (mrn, metric.get("observed_value"), metric.get("reference_range"))


def test_every_moved_count_reads_the_band_its_record_uses():
    for row in AS_THE_BAND_READS:
        held = [metric for mrn, metric in _counts() if mrn == row.mrn
                and metric.get("reference_range") == row.instead]
        assert held, row.mrn


def test_every_cd4_count_is_flagged_against_a_band_it_can_be_read_in():
    for mrn, metric in _counts():
        band = str(metric.get("reference_range") or "")
        if not band.startswith(("500-1500", "500‑1500")):
            continue
        assert bool(metric.get("is_abnormal")) == \
            outside_range(str(metric.get("observed_value")), band), mrn


def test_a_settled_band_moves_nothing():
    for row in AS_THE_BAND_READS:
        encounters = _cohort(row.cohort)[row.mrn]
        assert the_band_settled(encounters, row) == 0, row.mrn


def test_a_visit_without_the_band_is_left_alone():
    row = AS_THE_BAND_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "lab_results": [{"metrics": [{"name": "CD4 Count",
                                                 "observed_value": "550 cells/µL",
                                                 "reference_range": "500-1500 cells/µL",
                                                 "is_abnormal": False}]}]}]
    assert the_band_settled(encounters, row) == 0


def test_the_census_counts_every_row():
    assert len(AS_THE_BAND_READS) == COUNTS_BANDED_AT_FIVE_HUNDRED
    assert len({(row.mrn, row.at) for row in AS_THE_BAND_READS}) == COUNTS_BANDED_AT_FIVE_HUNDRED
