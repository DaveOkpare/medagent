"""A blood count is drawn once, not twice into the same panel.

Five counts across two admissions held two copies of themselves, stating two haemoglobins for one
draw. PT000294's haematocrit decided which copy was the draw; PT000495's discharge summary quoted
the total, and two of her surviving readings hid a flag behind a band of "Not stated".
"""

import json
import pathlib

from data.lab_values import outside_range
from sampling.let_a_blood_count_be_drawn_once import (
    AS_A_COUNT_IS_BANDED,
    AS_THE_DIFFERENTIAL_IS_NAMED,
    AS_THE_NARRATIVE_QUOTES_IT,
    AS_THE_PANEL_IS_DRAWN,
    PANELS_NAMING_ONE_ANALYTE_TWICE,
    READINGS_DRAWN_TWICE,
    THE_PANELS_WHOSE_TOTAL_IS_ITS_DIFFERENTIAL,
    WHERE_THE_TOTAL_IS,
    the_duplicates_dropped,
    the_figure_in,
    the_quoted_reading_kept,
    the_total_recomputed,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
IT_IS_A_BLOOD_COUNT = ("full blood count", "complete blood count")
# A haemoglobin is about a third of its haematocrit, which is what says which copy is the draw.
AS_THE_HAEMATOCRIT_IMPLIES = 3.0
WHAT_THAT_RATIO_ALLOWS = 0.15
# A band stating nothing, which cannot flag the figure beside it.
IT_STATES_NO_BAND = ("not stated", "none", "not applicable", "")


def _cohort(cohort):
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _panels():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    yield mrn, panel


def _the_panel(row):
    encounter = next(one for one in _cohort(row.cohort)[row.mrn]
                     if (one.get("metadata") or {}).get("event_index") == row.at)
    return (encounter.get("lab_results") or ())[row.panel]


def test_no_blood_count_names_one_analyte_twice():
    """The hourly glucose and ketone series repeat an analyte on purpose; a blood count does not."""
    for mrn, panel in _panels():
        if str(panel.get("panel_name") or "").lower() not in IT_IS_A_BLOOD_COUNT:
            continue
        names = [str(metric.get("name")) for metric in panel.get("metrics") or ()]
        assert len(names) == len(set(names)), (mrn, panel.get("day"))


def test_every_recomputed_total_is_the_sum_of_its_differential():
    for row in THE_PANELS_WHOSE_TOTAL_IS_ITS_DIFFERENTIAL:
        held = {str(metric.get("name")): metric for metric in _the_panel(row).get("metrics") or ()}
        lines = [the_figure_in(str(held[name].get("observed_value") or ""))
                 for name in AS_THE_DIFFERENTIAL_IS_NAMED]
        total = the_figure_in(str(held[WHERE_THE_TOTAL_IS].get("observed_value") or ""))
        assert total == round(sum(lines), 1), (row.mrn, total, sum(lines))


def test_a_quoted_total_is_not_recomputed():
    """PT000495's narrative fixes her total, so her differential is allowed not to sum to it."""
    quoted = [row for row in AS_THE_PANEL_IS_DRAWN
              if (row.mrn, row.at, row.panel) in AS_THE_NARRATIVE_QUOTES_IT]
    assert quoted
    for row in quoted:
        assert row not in THE_PANELS_WHOSE_TOTAL_IS_ITS_DIFFERENTIAL, row.mrn
        held = {str(metric.get("name")): metric for metric in _the_panel(row).get("metrics") or ()}
        stated = next(one for one in AS_THE_NARRATIVE_QUOTES_IT[(row.mrn, row.at, row.panel)]
                      if one.name == WHERE_THE_TOTAL_IS)
        assert held[WHERE_THE_TOTAL_IS]["observed_value"] == stated.observed_value, row.mrn


def test_every_moved_panel_keeps_the_copy_its_haematocrit_agrees_with():
    for row in AS_THE_PANEL_IS_DRAWN:
        held = {str(metric.get("name")): metric for metric in _the_panel(row).get("metrics") or ()}
        haemoglobin = the_figure_in(str(held["Haemoglobin"].get("observed_value") or ""))
        implied = the_figure_in(str(held["Haematocrit"].get("observed_value") or "")) \
            / AS_THE_HAEMATOCRIT_IMPLIES
        assert abs(haemoglobin - implied) / implied <= WHAT_THAT_RATIO_ALLOWS, row.mrn


def test_no_surviving_reading_of_a_moved_panel_hides_its_flag():
    for row in AS_THE_PANEL_IS_DRAWN:
        for metric in _the_panel(row).get("metrics") or ():
            band = str(metric.get("reference_range") or "").strip().lower()
            assert band not in IT_STATES_NO_BAND, (row.mrn, metric.get("name"))


def test_no_cell_line_of_a_moved_panel_carries_a_shares_sign():
    for row in AS_THE_PANEL_IS_DRAWN:
        for metric in _the_panel(row).get("metrics") or ():
            if str(metric.get("name")) not in AS_A_COUNT_IS_BANDED:
                continue
            assert not str(metric.get("observed_value") or "").rstrip().endswith("%"), row.mrn
            assert bool(metric.get("is_abnormal")) == \
                outside_range(str(metric["observed_value"]),
                              str(metric["reference_range"])), (row.mrn, metric["name"])


def test_a_settled_panel_moves_nothing_more():
    for row in AS_THE_PANEL_IS_DRAWN:
        panel = _the_panel(row)
        quoted = AS_THE_NARRATIVE_QUOTES_IT.get((row.mrn, row.at, row.panel))
        if quoted:
            assert the_quoted_reading_kept(panel, quoted) == 0, row.mrn
        assert the_duplicates_dropped(panel) == 0, row.mrn
        if row in THE_PANELS_WHOSE_TOTAL_IS_ITS_DIFFERENTIAL:
            assert the_total_recomputed(panel) == 0, row.mrn


def test_a_panel_without_a_whole_differential_keeps_its_total():
    panel = {"metrics": [{"name": WHERE_THE_TOTAL_IS, "observed_value": "7.0 x10⁹/L",
                          "reference_range": "4.0-11.0 x10⁹/L"},
                         {"name": "Neutrophils", "observed_value": "5.0 x10⁹/L"}]}
    assert the_total_recomputed(panel) == 0
    assert panel["metrics"][0]["observed_value"] == "7.0 x10⁹/L"


def test_a_result_opening_with_no_number_reads_as_nothing():
    assert the_figure_in("Not stated") is None
    assert the_figure_in("") is None
    assert the_figure_in("0.0 x10⁹/L") == 0.0


def test_the_census_counts_every_panel():
    assert len(AS_THE_PANEL_IS_DRAWN) == PANELS_NAMING_ONE_ANALYTE_TWICE
    assert len({(row.mrn, row.at, row.panel) for row in AS_THE_PANEL_IS_DRAWN}) == \
        PANELS_NAMING_ONE_ANALYTE_TWICE
    assert READINGS_DRAWN_TWICE == 25
