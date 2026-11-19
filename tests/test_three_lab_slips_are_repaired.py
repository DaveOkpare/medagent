"""The three result rows a review found disagreeing with themselves, after their repair."""

from pathlib import Path

import pytest

from data.corpus_files import read
from data.lab_values import outside_range
from sampling.let_three_lab_slips_be_repaired import (
    EGFR_NAME, INFANT_CREATININE_RANGE, RED_CELL_RANGE, chloride_taken_from_the_next_visit,
    creatinine_read_in_its_own_unit_and_falling, red_cell_range_in_its_own_unit)

DATA = Path(__file__).resolve().parents[1] / "src" / "data"
EVAL = read(DATA / "emr_eval.json")
TRAIN = read(DATA / "emr.json")


def _metrics(events, index, name):
    visit = next(event for event in events if event["metadata"]["event_index"] == index)
    return [metric for panel in visit["lab_results"] for metric in panel["metrics"] if metric["name"] == name]


def test_the_chloride_is_a_chloride_not_the_bicarbonate():
    chloride = _metrics(EVAL["EV000125"], 2, "Chloride")[0]
    assert chloride["observed_value"] == "102 mmol/L" and chloride["is_abnormal"] is False


def test_the_chloride_sits_beside_the_next_visits():
    assert _metrics(EVAL["EV000125"], 3, "Chloride")[0]["observed_value"] == "102 mmol/L"


def test_the_infants_creatinine_range_is_in_the_unit_of_its_figure():
    for metric in _metrics(EVAL["EV000214"], 3, "Creatinine"):
        assert metric["reference_range"] == INFANT_CREATININE_RANGE
        assert outside_range(metric["observed_value"], metric["reference_range"]) is metric["is_abnormal"]


def test_the_infants_creatinine_falls_as_the_note_says():
    figures = [float(m["observed_value"].split()[0]) for m in _metrics(EVAL["EV000214"], 3, "Creatinine")]
    assert figures == sorted(figures, reverse=True) and figures[0] > figures[-1]


def test_each_egfr_still_goes_with_its_creatinine():
    creatinines = _metrics(EVAL["EV000214"], 3, "Creatinine")
    rates = _metrics(EVAL["EV000214"], 3, EGFR_NAME)
    pairs = {(c["observed_value"], r["observed_value"]) for c, r in zip(creatinines, rates)}
    assert pairs == {("99 umol/L", "30 mL/min/1.73m2"), ("35 umol/L", "84 mL/min/1.73m2")}


def test_the_red_cell_count_range_is_the_one_the_first_visit_prints():
    ranges = {m["reference_range"] for index in (1, 2) for m in _metrics(TRAIN["PT001130"], index, "Red Blood Cell Count")}
    assert RED_CELL_RANGE in ranges and "10⁹/L" not in " ".join(r for r in ranges if "x10" in r or "10⁹" in r)


def _visit(index, panel):
    return {"metadata": {"event_index": index}, "lab_results": [panel]}


def test_a_repair_finds_nothing_in_a_record_it_has_already_repaired():
    assert chloride_taken_from_the_next_visit(EVAL["EV000125"]) == 0
    assert creatinine_read_in_its_own_unit_and_falling(EVAL["EV000214"]) == 0
    assert red_cell_range_in_its_own_unit(TRAIN["PT001130"]) == 0


def test_a_chloride_that_is_not_six_is_left_alone():
    panel = {"metrics": [{"name": "Chloride", "observed_value": "98 mmol/L", "is_abnormal": False}]}
    assert chloride_taken_from_the_next_visit([_visit(2, panel)]) == 0


def test_a_record_with_no_such_visit_is_refused():
    with pytest.raises(ValueError, match="No visit"):
        chloride_taken_from_the_next_visit([])
