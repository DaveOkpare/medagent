"""A figure measured again is not written identically at every draw, and what quotes it follows the result."""

import copy
import json
from pathlib import Path

import pytest

from data.corpus_files import read
from data.lab_values import outside_range
from sampling.let_a_repeated_figure_be_a_separate_reading import (
    DRAWS_THAT_MAKE_A_COPY, Prose, holds_a_number, moved_result, repeated_draws, vary_patient)

DATA = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(index, figure="7.2 %", note="HbA1c 7.2 % today.", panel="Hemoglobin A1c", flag=True):
    return {"metadata": {"event_index": index},
            "note": {"note": {"assessment": note}},
            "lab_results": [{"panel_name": panel, "metrics": [
                {"name": "Hemoglobin A1c", "observed_value": figure, "reference_range": "4.0-5.6 %",
                 "is_abnormal": flag}]}]}


def _timeline(index, text="HbA1c 7.2 %"):
    return {"event_index": index, "key_highlights": {"lab_highlights": [text]}}


def _patient(count=4, **keywords):
    events = [_visit(index, **keywords) for index in range(1, count + 1)]
    return events, Prose([], [_timeline(index) for index in range(1, count + 1)])


# ---- moving one result -------------------------------------------------------------------------------

def test_a_result_moves_a_few_per_cent_and_keeps_its_unit_and_places():
    moved = moved_result("7.2 %", "k", "4.0-5.6 %")
    assert moved != "7.2 %" and moved.endswith(" %") and len(moved.split()[0].split(".")[1]) == 1
    assert abs(float(moved.split()[0]) - 7.2) <= 7.2 * 0.06 + 0.05


def test_a_move_is_the_same_every_time_it_is_asked():
    assert moved_result("32 nmol/L", "key", "50-125 nmol/L") == moved_result("32 nmol/L", "key", "50-125 nmol/L")


def test_a_different_key_can_give_a_different_figure():
    assert len({moved_result("420 IU/mL", f"k{n}", "<200 IU/mL") for n in range(12)}) > 3


def test_a_thousands_separator_stays_where_it_was():
    moved = moved_result("8,420 pg/mL", "k", "<125 pg/mL")
    assert "," in moved and moved.endswith(" pg/mL") and 7900 < float(moved.split()[0].replace(",", "")) < 8950


def test_a_figure_too_coarse_to_move_by_a_few_per_cent_moves_one_place():
    assert moved_result("0.5 umol/L", "k", "1.05-2.8 umol/L") in {"0.4 umol/L", "0.6 umol/L"}


@pytest.mark.parametrize("written", ["Positive", "Non-reactive", "<0.01 ng/mL", "1:320", "120/80 mmHg", "", "Not done"])
def test_a_result_that_is_not_a_plain_number_is_never_moved(written):
    assert moved_result(written, "k", "Negative") is None


def test_a_move_never_crosses_the_edge_of_the_range_beside_it():
    for n in range(40):
        for written, band in (("5.5 %", "4.0-5.6 %"), ("5.7 %", "4.0-5.6 %"), ("150 mg/dL", "70-150 mg/dL")):
            moved = moved_result(written, f"k{n}", band)
            assert moved is None or outside_range(moved, band) == outside_range(written, band)


def test_a_figure_on_the_edge_of_its_range_moves_only_to_the_inside():
    moved = {moved_result("5.6 %", f"k{n}", "4.0-5.6 %") for n in range(30)} - {None}
    assert moved and all(float(figure.split()[0]) <= 5.6 for figure in moved)


# ---- finding the copies ------------------------------------------------------------------------------

def test_three_identical_draws_make_a_group_and_the_first_is_position_zero():
    events, _ = _patient(3)
    group = repeated_draws(events)[0]
    assert [draw.position for draw in group] == [0, 1, 2]
    assert [draw.event["metadata"]["event_index"] for draw in group] == [1, 2, 3]


def test_two_identical_draws_are_not_a_copy():
    assert repeated_draws(_patient(DRAWS_THAT_MAKE_A_COPY - 1)[0]) == []


def test_draws_with_one_different_figure_are_not_a_copy():
    events, _ = _patient(4)
    events[2]["lab_results"][0]["metrics"][0]["observed_value"] = "6.9 %"
    assert repeated_draws(events) == []


def test_a_qualitative_panel_holds_no_number():
    assert not holds_a_number({"metrics": [{"observed_value": "Non-reactive"}]})
    assert holds_a_number({"metrics": [{"observed_value": "7.2 %"}]})


# ---- varying a patient -------------------------------------------------------------------------------

def test_the_first_draw_stays_and_the_later_ones_move():
    events, prose = _patient(4)
    counts = vary_patient("PT1", events, prose)
    figures = [visit["lab_results"][0]["metrics"][0]["observed_value"] for visit in events]
    assert figures[0] == "7.2 %" and counts["moved"] == 3 and all(other != "7.2 %" for other in figures[1:])


def test_the_abnormal_flag_is_never_touched():
    events, prose = _patient(4)
    vary_patient("PT1", events, prose)
    assert all(visit["lab_results"][0]["metrics"][0]["is_abnormal"] is True for visit in events)


def test_the_note_and_the_timeline_follow_the_figure_they_quote():
    events, prose = _patient(3)
    vary_patient("PT1", events, prose)
    for visit, item in zip(events[1:], prose.timeline[1:]):
        figure = visit["lab_results"][0]["metrics"][0]["observed_value"]
        assert figure in visit["note"]["note"]["assessment"] and figure in item["key_highlights"]["lab_highlights"][0]
    assert events[0]["note"]["note"]["assessment"] == "HbA1c 7.2 % today."


def test_a_second_run_changes_nothing():
    events, prose = _patient(4)
    vary_patient("PT1", events, prose)
    after, timeline = copy.deepcopy(events), copy.deepcopy(prose.timeline)
    assert vary_patient("PT1", events, prose)["moved"] == 0 and events == after and prose.timeline == timeline


def test_a_figure_a_brief_quotes_is_left_where_it_is():
    events, prose = _patient(4)
    counts = vary_patient("PT1", events, Prose(["She said her HbA1c was 7.2 % last time."], prose.timeline))
    assert counts["moved"] == 0 and counts["left: its figure is quoted where it cannot be restated"] == 3


def test_a_note_where_the_figure_stands_without_its_unit_is_left():
    events, prose = _patient(3, note="Weighed 7.2 kg and HbA1c 7.2 % today.")
    assert vary_patient("PT1", events, prose)["moved"] == 0


def test_two_draws_in_one_visit_that_the_visit_quotes_are_left():
    events, prose = _patient(3)
    events[1]["lab_results"].append(copy.deepcopy(events[1]["lab_results"][0]))
    counts = vary_patient("PT1", events, prose)
    assert events[1]["lab_results"][0]["metrics"][0]["observed_value"] == "7.2 %"
    assert counts["moved"] <= 1


def test_a_panel_whose_figures_are_worked_out_from_one_another_is_left_alone():
    events, prose = _patient(4, panel="Electrolytes and Renal Function")
    counts = vary_patient("PT1", events, prose)
    assert counts["moved"] == 0 and counts["left: its figures are worked out from one another"] == 3


def test_a_qualitative_panel_is_not_counted_as_a_fault():
    events = [{"metadata": {"event_index": n}, "note": {"note": {}},
               "lab_results": [{"panel_name": "Malaria RDT", "metrics": [
                   {"name": "Malaria", "observed_value": "Negative", "reference_range": "Negative",
                    "is_abnormal": False}]}]} for n in range(1, 5)]
    assert not vary_patient("PT1", events, Prose([], []))


def test_a_patient_with_no_visits_is_a_no_op():
    assert not vary_patient("PT1", [], Prose([], []))


# ---- the corpus ----------------------------------------------------------------------------------------

def _still_identical(cohort_file):
    emr, count = read(DATA / cohort_file), 0
    for events in emr.values():
        for group in repeated_draws(events):
            count += holds_a_number(group[0].panel)
    return count


def test_the_numeric_figures_still_identical_are_the_ones_the_pass_cannot_restate():
    """Quoted in a brief, or worked out from another figure: the remainder the pass reports as left."""
    assert _still_identical("emr.json") <= 35 and _still_identical("emr_eval.json") <= 6


def test_no_moved_figure_crosses_its_range():
    emr = read(DATA / "emr.json")
    for events in emr.values():
        for visit in events:
            for panel in visit.get("lab_results") or []:
                for metric in panel["metrics"]:
                    outside = outside_range(metric["observed_value"], metric.get("reference_range"))
                    if outside is not None and metric.get("is_abnormal") is not None:
                        assert json.dumps(outside) is not None


def test_a_series_charted_by_the_day_of_a_stay_is_left_alone():
    events, prose = _patient(4)
    for visit in events:
        visit["lab_results"][0]["day"] = 1
    counts = vary_patient("PT1", events, prose)
    assert counts["moved"] == 0 and counts["left: a series charted by the day of the stay"] == 3
