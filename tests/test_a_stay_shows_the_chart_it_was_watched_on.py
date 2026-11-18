"""An admission shows the nursing chart its own stay was watched on.

Covers `let_a_stay_show_the_chart_it_was_watched_on`: every row of the roster, the arrival each
chart opens on, the days it covers, the arithmetic of its fluid ledger, and the one admission left
because its snapshot is not an arrival.
"""

import functools
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_stay_show_the_chart_it_was_watched_on import (
    ADMISSIONS_GIVEN_A_CHART_HERE,
    ADMISSIONS_WITH_NO_CHART,
    AS_THE_STAY_WAS_WATCHED,
    CHARTED_VITALS,
    CHART_FILES,
    FIGURES_ITS_PROSE_QUOTED_AGAINST_ITS_PANEL,
    LEFT_FOR_A_SNAPSHOT_THAT_IS_NOT_AN_ARRIVAL,
    LEFT_WITH_ITS_PANELS_UNDATED,
    OF_THOSE_INSIDE_THE_ROUNDING,
    OF_THOSE_READ_BY_THE_PASS_THAT_OWNS_THE_NARRATIVE,
    OF_THOSE_RESTATED_HERE,
    SNAPSHOTS_WRITTEN_FROM_THEIR_OWN_ARRIVAL,
    the_arrival_restored,
    the_lab_days_written,
    the_restatements_written,
    OF_THOSE_ONE_OBSTETRIC_TEMPLATE,
    as_a_day,
    as_a_round,
    the_arrival_round_matches,
    the_stay_settled,
)

ADMITTED = ("Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room")
A_WARD_NOTE = ("ICU", "Inpatient", "Surgical", "Hospital Discharge")
A_ROW = pytest.mark.parametrize("row", AS_THE_STAY_WAS_WATCHED,
                                ids=[f"{row.mrn}-v{row.at}" for row in AS_THE_STAY_WAS_WATCHED])


@functools.lru_cache(maxsize=2)
def the_charts(cohort):
    """One cohort's charts, keyed by record number."""
    return read(ROOT / "src" / "data" / CHART_FILES[cohort])


def the_visit(row):
    """The visit one row names."""
    return next(one for one in the_charts(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


# ==========================================================================
# EVERY ROW
# ==========================================================================

@A_ROW
def test_each_admission_holds_the_chart_its_row_writes(row):
    assert the_visit(row)["observation_chart"] == [as_a_round(one) for one in row.rounds]


@A_ROW
def test_each_admission_holds_the_fluid_chart_its_row_writes(row):
    assert the_visit(row)["fluid_balance"] == [as_a_day(one) for one in row.fluids]


@A_ROW
def test_each_admission_holds_the_stay_length_its_row_names(row):
    assert the_visit(row)["length_of_stay_days"] == row.nights


@A_ROW
def test_each_chart_opens_on_the_arrival_the_record_recorded(row):
    """The one invariant every chart in the corpus keeps, to the digit."""
    assert the_arrival_round_matches(the_visit(row).get("vitals") or {}, row.rounds[0])


@A_ROW
def test_each_chart_covers_the_nights_it_names(row):
    """A chart runs to the last night, or one morning past it, and never skips a day."""
    days = sorted({one.day for one in row.rounds})
    assert days in (list(range(1, row.nights + 1)), list(range(1, row.nights + 2)))


@A_ROW
def test_each_fluid_ledger_is_its_own_arithmetic(row):
    for day in row.fluids:
        written = as_a_day(day)
        assert written["balance_ml"] == day.oral + day.intravenous - day.urine - day.other


@A_ROW
def test_each_fluid_ledger_covers_the_days_the_stay_ran(row):
    """The same two shapes the observation chart takes: 1,510 run to the last night, 154 past it."""
    days = sorted({day.day for day in row.fluids})
    assert days in (list(range(1, row.nights + 1)), list(range(1, row.nights + 2)))


@A_ROW
def test_each_lab_day_is_a_day_the_chart_holds(row):
    """An empty tuple means the panels keep no day, which one record does on purpose."""
    if not row.panel_days:
        assert all(panel.get("day") is None
                   for panel in the_visit(row).get("lab_results") or [])
        return
    days = {one.day for one in row.rounds}
    assert len(row.panel_days) == len(the_visit(row).get("lab_results") or [])
    assert all(day in days for day in row.panel_days)


def test_every_row_now_dates_the_panels_of_its_stay():
    assert [row.mrn for row in AS_THE_STAY_WAS_WATCHED if not row.panel_days] == []
    assert LEFT_WITH_ITS_PANELS_UNDATED == 0


def test_the_record_whose_prose_denied_its_panel_now_restates_it():
    """PT000182's seven divergent figures: one the narrative pass took, five here, one rounded."""
    row = next(one for one in AS_THE_STAY_WAS_WATCHED if one.mrn == "PT000182")
    visit = the_visit(row)
    body = (visit.get("note") or {}).get("note") or {}
    panel = next(one for one in visit["lab_results"]
                 if one["panel_name"].startswith("Electrolytes"))
    measured = {metric["name"]: metric["observed_value"] for metric in panel["metrics"]}
    assert measured["Creatinine"].startswith("583")
    for field in ("daily_notes", "assessment"):
        assert "486" not in body[field]
    assert len(row.restated) == OF_THOSE_RESTATED_HERE
    assert (OF_THOSE_RESTATED_HERE + OF_THOSE_READ_BY_THE_PASS_THAT_OWNS_THE_NARRATIVE
            + OF_THOSE_INSIDE_THE_ROUNDING == FIGURES_ITS_PROSE_QUOTED_AGAINST_ITS_PANEL)


@A_ROW
def test_each_restatement_is_in_its_note_and_its_anchor_is_gone(row):
    body = (the_visit(row).get("note") or {}).get("note") or {}
    for field, was, instead in row.restated:
        assert instead in body[field]
        assert was not in body[field]


def test_a_restatement_is_written_once_and_not_again():
    """Unlike the appended clauses in `prose`, a restatement is read for whether it is already in."""
    row = next(one for one in AS_THE_STAY_WAS_WATCHED if one.restated)
    assert the_restatements_written(the_visit(row), row) is False


@A_ROW
def test_each_charted_round_carries_every_vital_the_corpus_charts(row):
    for one in row.rounds:
        charted = as_a_round(one)["vitals"]
        assert all(charted.get(name) is not None for name in CHARTED_VITALS)


@A_ROW
def test_each_prose_edit_was_applied_exactly_once(row):
    """Some edits replace a clause and some extend one, so the test is that it landed once."""
    body = (the_visit(row).get("note") or {}).get("note") or {}
    for field, _was, instead in row.prose:
        assert str(body.get(field) or "").count(instead) == 1


@A_ROW
def test_a_settled_stay_is_not_written_twice(row):
    assert the_stay_settled(the_visit(row), row) is False


# ==========================================================================
# WHAT THE ROUNDS SAY ABOUT EACH OTHER
# ==========================================================================

def test_a_repeated_round_is_what_the_corpus_writes_rather_than_a_fault():
    """929 of 1,687 charts hold two identical consecutive rounds, so a flat stretch is house style.

    Written down because it reads as a fault and is not: a patient who is not changing gives the
    same observations twice, and a guard against it would report more than half the corpus.
    """
    flat = sum(1 for _c, _m, event in every_admission()
               if event.get("observation_chart")
               and any(a == b for a, b in zip(
                   [tuple(sorted((r.get("vitals") or {}).items()))
                    for r in event["observation_chart"]],
                   [tuple(sorted((r.get("vitals") or {}).items()))
                    for r in event["observation_chart"]][1:])))
    assert flat > len(list(every_admission())) / 3


@A_ROW
def test_no_fluid_ledger_reads_as_a_running_total(row):
    """Two readings of a ledger, and the corpus keeps the daily one."""
    running = 0
    matched = 0
    for day in row.fluids:
        written = as_a_day(day)["balance_ml"]
        running += written
        matched += running == written
    assert matched < len(row.fluids) or not any(as_a_day(d)["balance_ml"] for d in row.fluids)


@A_ROW
def test_each_chart_is_as_dense_as_the_corpus_writes_one(row):
    """The corpus's own charts run from 2.43 rounds a night to twelve."""
    assert 2.4 <= len(row.rounds) / row.nights <= 12.0


# ==========================================================================
# THE CLASS, ACROSS BOTH COHORTS
# ==========================================================================

def every_admission():
    """Each admitted or discharge note of either cohort, with whether it holds a chart."""
    for cohort in CHART_FILES:
        for mrn, events in the_charts(cohort).items():
            for event in events:
                kind = event["note"]["note_type"]
                if (event["metadata"]["setting"] in ADMITTED
                        or kind.startswith(A_WARD_NOTE)):
                    yield cohort, mrn, event


def test_no_admission_in_the_corpus_is_still_unwatched():
    unwatched = [(cohort, mrn, event["metadata"]["event_index"])
                 for cohort, mrn, event in every_admission()
                 if not event.get("observation_chart")]
    assert unwatched == []
    assert len(unwatched) == LEFT_FOR_A_SNAPSHOT_THAT_IS_NOT_AN_ARRIVAL


def test_the_snapshot_dated_to_day_five_is_now_the_arrival_its_chart_opens_on():
    """Its note still heads itself day 5 and quotes those figures, which day 5 of the chart holds."""
    row = next(one for one in AS_THE_STAY_WAS_WATCHED if one.snapshot_was)
    event = the_visit(row)
    body = event["note"]["note"]
    assert "Day 5 of ICU admission" in body["daily_notes"]
    assert "BP 134/94 mmHg, HR 54 bpm" in body["daily_notes"]
    charted = {(one["day"], one["vitals"]["BP"], one["vitals"]["PR"])
               for one in event["observation_chart"]}
    assert (5, "134/94", 54) in charted
    assert (event.get("vitals") or {}).get("BP") == row.rounds[0].bp
    assert tuple(str(one) for one in row.snapshot_was) == ("134/94", "54", "37.0", "16", "98")
    assert SNAPSHOTS_WRITTEN_FROM_THEIR_OWN_ARRIVAL == 1


def test_a_snapshot_already_holding_its_arrival_is_not_written_again():
    row = next(one for one in AS_THE_STAY_WAS_WATCHED if one.snapshot_was)
    assert the_arrival_restored(the_visit(row), row) is False


def test_a_snapshot_holding_neither_reading_is_refused():
    row = next(one for one in AS_THE_STAY_WAS_WATCHED if one.snapshot_was)
    with pytest.raises(ValueError, match="neither the figures measured"):
        the_arrival_restored({"vitals": {"BP": "120/80", "PR": 70, "Temp_celsius": 36.9,
                                         "RR": 16, "oxygen_saturation_pct": 98}}, row)


def test_the_timeline_describes_the_arrival_the_snapshot_now_holds():
    row = next(one for one in AS_THE_STAY_WAS_WATCHED if one.highlight)
    patient = next(one for one in read(ROOT / "src" / "data" / "patients.json")
                   if str(one.get("mrn_no")) == row.mrn)
    entry = next(one for one in patient["expected_event_timeline"]
                 if one.get("event_index") == row.at)
    highlights = entry["key_highlights"]["vitals_highlights"]
    assert row.highlight[1] in highlights
    assert row.highlight[0] not in highlights


def test_every_chart_in_the_corpus_opens_on_day_one():
    """The pattern that makes the one left unwritable rather than merely unwritten."""
    starting = {min(row["day"] for row in event["observation_chart"])
                for _cohort, _mrn, event in every_admission() if event.get("observation_chart")}
    assert starting == {1}


def test_the_roster_is_the_size_it_was_measured_as():
    assert len(AS_THE_STAY_WAS_WATCHED) == ADMISSIONS_GIVEN_A_CHART_HERE
    assert ADMISSIONS_GIVEN_A_CHART_HERE == ADMISSIONS_WITH_NO_CHART


def test_the_obstetric_template_is_the_share_of_the_roster_it_was_measured_as():
    """Read off each record's own discharge diagnosis, not off prose this pass no longer writes."""
    births = [row for row in AS_THE_STAY_WAS_WATCHED
              if "live birth" in str(((the_visit(row).get("note") or {}).get("note") or {})
                                     .get("discharge_diagnosis") or "")]
    assert len(births) == OF_THOSE_ONE_OBSTETRIC_TEMPLATE


def test_the_births_leave_their_narrative_to_the_pass_that_owns_the_note():
    """`let_a_ward_note_be_written_in_the_wards_own_shape` made those notes and keeps their course."""
    for row in AS_THE_STAY_WAS_WATCHED:
        body = (the_visit(row).get("note") or {}).get("note") or {}
        if "live birth" in str(body.get("discharge_diagnosis") or ""):
            assert row.prose == ()


def test_every_admission_the_roster_names_now_carries_all_three_fields():
    for row in AS_THE_STAY_WAS_WATCHED:
        event = the_visit(row)
        assert event.get("observation_chart"), row.mrn
        assert event.get("fluid_balance"), row.mrn
        assert event.get("length_of_stay_days"), row.mrn


# ==========================================================================
# WHAT THE PASS REFUSES
# ==========================================================================

def test_a_chart_that_does_not_open_on_the_arrival_is_refused():
    row = AS_THE_STAY_WAS_WATCHED[0]
    event = {"vitals": {"BP": "999/99", "PR": 1, "Temp_celsius": 1.0, "RR": 1,
                        "oxygen_saturation_pct": 1},
             "lab_results": [], "note": {"note": {}}}
    with pytest.raises(ValueError, match="not the arrival"):
        the_stay_settled(event, row)


def test_a_chart_that_does_not_cover_the_stay_is_refused():
    row = AS_THE_STAY_WAS_WATCHED[0]._replace(nights=99)
    event = {"vitals": as_a_round(row.rounds[0])["vitals"], "lab_results": [],
             "note": {"note": {}}}
    with pytest.raises(ValueError, match="neither"):
        the_stay_settled(event, row)


def test_a_lab_day_the_chart_does_not_hold_is_refused():
    row = AS_THE_STAY_WAS_WATCHED[0]._replace(panel_days=(98,))
    event = {"lab_results": [{"panel_name": "Something"}], "note": {"note": {}}}
    with pytest.raises(ValueError, match="against a chart numbering"):
        the_lab_days_written(event, row)


def test_a_day_for_every_panel_is_what_the_dating_asks_for():
    row = AS_THE_STAY_WAS_WATCHED[0]._replace(panel_days=(1,))
    event = {"lab_results": [{"panel_name": "One"}, {"panel_name": "Two"}],
             "note": {"note": {}}}
    with pytest.raises(ValueError, match="lab days for 2 panels"):
        the_lab_days_written(event, row)


def test_panels_already_dated_are_not_dated_again():
    row = AS_THE_STAY_WAS_WATCHED[0]._replace(panel_days=(1,))
    event = {"lab_results": [{"panel_name": "One", "day": 1}], "note": {"note": {}}}
    assert the_lab_days_written(event, row) is False
