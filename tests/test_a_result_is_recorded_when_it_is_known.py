"""A result is recorded once, and only once it is known.

Five monitoring series repeated their settled figure twelve to nineteen times, three visits filed a
renal draw under a second panel name -- two of them with a different answer -- four blood cultures
named their organism on the day the blood was drawn, and four narrative figures followed none of it.
"""

import collections
import functools
import json
import pathlib

import pytest

from sampling.let_a_result_be_recorded_when_it_is_known import (
    AS_A_CULTURE_READS_BEFORE_IT_GROWS,
    SERIES_LEFT_BECAUSE_EVERY_READING_IS_TIMED,
    AS_THE_NARRATIVE_QUOTES_IT,
    READINGS_KEPT_ONCE_IT_SETTLES,
    RUNS_LEFT_BECAUSE_THE_SERIES_MOVES_AGAIN,
    WHOSE_CULTURE_IS_READ_TOO_SOON,
    WHOSE_DRAW_IS_FILED_TWICE,
    WHOSE_SERIES_DOES_NOT_STOP,
    the_culture_settled,
    the_narrative_settled,
    the_second_filing_dropped,
    the_series_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _readings(row):
    return [str(metric["observed_value"]) for panel in _the_visit(row).get("lab_results") or ()
            for metric in panel.get("metrics") or () if panel.get("panel_name") == row.panel]


def _longest_run(values):
    best = current = 1 if values else 0
    for earlier, later in zip(values, values[1:]):
        current = current + 1 if earlier == later else 1
        best = max(best, current)
    return best


def test_every_trimmed_series_stops_where_it_settles():
    for row in WHOSE_SERIES_DOES_NOT_STOP:
        values = _readings(row)
        assert values.count(row.settled_at) == READINGS_KEPT_ONCE_IT_SETTLES, (row.mrn, values)
        assert values[-1] == row.settled_at, row.mrn


def test_a_trimmed_series_keeps_the_fall_that_earned_it():
    """Only the repeats go: the series still opens high and comes down."""
    for row in WHOSE_SERIES_DOES_NOT_STOP:
        values = _readings(row)
        figures = [float(one.split()[0]) for one in values]
        assert figures[0] > figures[-1] * 4, (row.mrn, figures[0], figures[-1])
        assert len(figures) > READINGS_KEPT_ONCE_IT_SETTLES + 5, row.mrn


def test_no_monitoring_series_repeats_a_figure_past_the_trim():
    for row in WHOSE_SERIES_DOES_NOT_STOP:
        assert _longest_run(_readings(row)) <= READINGS_KEPT_ONCE_IT_SETTLES, row.mrn


def test_the_runs_that_move_again_are_left_alone():
    """A figure held for a few hours and then moving is physiology, not padding."""
    left = (("main", "PT000457", 13, "Ketone monitoring"),
            ("main", "PT001319", 1, "Capillary Blood Glucose"))
    assert len(left) == RUNS_LEFT_BECAUSE_THE_SERIES_MOVES_AGAIN
    for cohort, mrn, at, panel in left:
        encounter = next(one for one in _cohort(cohort)[mrn]
                         if (one.get("metadata") or {}).get("event_index") == at)
        values = [str(metric["observed_value"])
                  for one in encounter.get("lab_results") or ()
                  for metric in one.get("metrics") or () if one.get("panel_name") == panel]
        assert _longest_run(values) >= 5, (mrn, values)
        assert values[-1] != values[-5], (mrn, values[-5:])


def test_no_visit_keeps_the_second_filing_of_its_renal_draw():
    for row in WHOSE_DRAW_IS_FILED_TWICE:
        named = {panel.get("panel_name") for panel in _the_visit(row).get("lab_results") or ()}
        assert row.panel not in named, (row.mrn, row.at)
        assert row.against in named, (row.mrn, row.at)


def test_each_surviving_renal_panel_agrees_with_its_own_record():
    """The kept creatinine is the one the record's other visits read."""
    for row, expected in ((WHOSE_DRAW_IS_FILED_TWICE[1], "5.0 mg/dL"),
                          (WHOSE_DRAW_IS_FILED_TWICE[2], "4.9 mg/dL")):
        held = {str(metric["observed_value"])
                for panel in _the_visit(row).get("lab_results") or ()
                for metric in panel.get("metrics") or ()
                if metric["name"].lower().startswith("creatinine")}
        assert held == {expected}, (row.mrn, held)


def test_every_culture_reads_as_pending_on_the_day_it_was_drawn():
    for row in WHOSE_CULTURE_IS_READ_TOO_SOON:
        drawn = next(panel for panel in _the_visit(row).get("lab_results") or ()
                     if panel.get("panel_name") == row.panel and panel.get("day") == row.day)
        assert [one["observed_value"] for one in drawn["metrics"]] == \
            [one["observed_value"] for one in AS_A_CULTURE_READS_BEFORE_IT_GROWS]


def test_the_organism_still_arrives_on_the_later_draw():
    for row in WHOSE_CULTURE_IS_READ_TOO_SOON:
        later = [panel for panel in _the_visit(row).get("lab_results") or ()
                 if "Blood Culture" in (panel.get("panel_name") or "")
                 and panel.get("day") != row.day]
        assert later, (row.mrn, row.at)
        named = [str(one["observed_value"]) for panel in later
                 for one in panel.get("metrics") or ()]
        assert any("coli" in one or "aureus" in one for one in named), (row.mrn, named)


def test_every_narrative_figure_follows_its_surviving_panel():
    for row in AS_THE_NARRATIVE_QUOTES_IT:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at)
        assert row.was not in written, (row.mrn, row.at)


def test_a_settled_record_moves_nothing():
    for row in WHOSE_SERIES_DOES_NOT_STOP:
        assert the_series_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in WHOSE_DRAW_IS_FILED_TWICE:
        assert the_second_filing_dropped(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in WHOSE_CULTURE_IS_READ_TOO_SOON:
        assert the_culture_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in AS_THE_NARRATIVE_QUOTES_IT:
        assert the_narrative_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn


def test_a_visit_without_the_panel_to_keep_is_refused():
    row = WHOSE_DRAW_IS_FILED_TWICE[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "lab_results": [{"panel_name": row.panel, "metrics": []}]}]
    with pytest.raises(ValueError, match="to keep"):
        the_second_filing_dropped(encounters, row)


def test_a_visit_without_the_series_is_refused():
    row = WHOSE_SERIES_DOES_NOT_STOP[0]
    encounters = [{"metadata": {"event_index": row.at}, "lab_results": []}]
    with pytest.raises(ValueError, match="to trim"):
        the_series_settled(encounters, row)


def test_a_series_whose_every_reading_is_timed_is_left_alone():
    """EV000427 repeats 81 nineteen times and carries an hour on all thirty-one readings.

    A reading with an hour against it is a check that was taken, so those repeats are the checks
    and not padding; the clock runs from 06:00 to "16:00 (Day 2)".
    """
    timed = [("eval", "EV000427", 1, "Glucose Monitoring")]
    assert len(timed) == SERIES_LEFT_BECAUSE_EVERY_READING_IS_TIMED
    for cohort, mrn, at, panel in timed:
        encounter = next(one for one in _cohort(cohort)[mrn]
                         if (one.get("metadata") or {}).get("event_index") == at)
        readings = [metric for one in encounter.get("lab_results") or ()
                    for metric in one.get("metrics") or () if one.get("panel_name") == panel]
        assert readings and all("time" in metric for metric in readings), mrn
        assert _longest_run([str(one["observed_value"]) for one in readings]) > \
            READINGS_KEPT_ONCE_IT_SETTLES
        assert readings[0]["time"] == "06:00"
        assert "(Day" in readings[-1]["time"]
