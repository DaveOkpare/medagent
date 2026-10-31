"""An interval counts the days between the visits.

Covers `let_an_interval_count_the_days_between_the_visits`. Every figure is re-derived from the
visit offsets rather than compared with the words in the roster, so a later re-dating of any of
these visits fails here instead of leaving a stale interval behind.
"""

import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

from sampling.let_an_interval_count_the_days_between_the_visits import (
    AN_INTERVAL_MISCOUNTED,
    NO_VISIT_TO_COUNT_FROM,
    the_note_recounted,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
AN_EVAL_RECORD = "EV"
# A claim is a claim and not a measurement: the corpus writes coarse offsets, so a month of
# slack is what "approximately six weeks" is entitled to.
HOW_FAR_A_FIGURE_MAY_SIT_FROM_ITS_GAP = 0.25
PER_UNIT = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
SPELT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "eighteen": 18, "twenty": 20}
A_FIGURE_AND_ITS_UNIT = re.compile(
    r"(\d{1,3}|" + "|".join(SPELT) + r")\s*[‐-―  -]?\s*(day|week|month|year)s?",
    re.I)


@pytest.fixture(scope="module")
def charts():
    main = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    main.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return main


def the_days_in(reading):
    """The interval a reading states, in days.

    Args:
        reading: The replacement text of one claim.

    Returns:
        The number of days it comes to, or `None` where it states no interval.
    """
    found = A_FIGURE_AND_ITS_UNIT.search(reading)
    if found is None:
        return None
    figure = found.group(1)
    count = float(figure) if figure.isdigit() else float(SPELT[figure.lower()])
    return count * PER_UNIT[found.group(2).lower()]


def the_visit_at(chart, index):
    for visit in chart:
        if (visit.get("metadata") or {}).get("event_index") == index:
            return visit
    return None


@pytest.mark.parametrize("row", AN_INTERVAL_MISCOUNTED, ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_the_record_now_reads_the_new_way(charts, row):
    visit = the_visit_at(charts[row.mrn], row.at)
    passage = visit["note"]["note"][row.field]
    assert row.instead in passage
    assert row.was not in passage


@pytest.mark.parametrize("row", AN_INTERVAL_MISCOUNTED, ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_a_new_reading_is_not_hidden_inside_the_old_one(row):
    """A replacement its own anchor contains leaves the old reading in the text."""
    assert row.instead not in row.was
    assert row.was not in row.instead


@pytest.mark.parametrize(
    "row", [one for one in AN_INTERVAL_MISCOUNTED if one.counts_from is not NO_VISIT_TO_COUNT_FROM],
    ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_the_figure_is_the_gap_the_record_holds(charts, row):
    chart = charts[row.mrn]
    here = days_ago(the_visit_at(chart, row.at)["metadata"]["date_offset"])
    counted_from = the_visit_at(chart, row.counts_from)
    assert counted_from is not None, f"{row.mrn} holds no visit {row.counts_from}"
    gap = days_ago(counted_from["metadata"]["date_offset"]) - here
    assert gap > 0, f"{row.mrn} E{row.counts_from} is not earlier than E{row.at}"
    stated = the_days_in(row.instead)
    assert stated is not None, f"{row.instead!r} states no interval"
    assert abs(stated - gap) <= HOW_FAR_A_FIGURE_MAY_SIT_FROM_ITS_GAP * gap


@pytest.mark.parametrize(
    "row", [one for one in AN_INTERVAL_MISCOUNTED if one.counts_from is not NO_VISIT_TO_COUNT_FROM],
    ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_the_old_figure_was_not_the_gap(charts, row):
    """Each row answers a real miscount, not a rewording of a figure that was already right."""
    chart = charts[row.mrn]
    here = days_ago(the_visit_at(chart, row.at)["metadata"]["date_offset"])
    gap = days_ago(the_visit_at(chart, row.counts_from)["metadata"]["date_offset"]) - here
    was = the_days_in(row.was)
    assert was is None or abs(was - gap) > HOW_FAR_A_FIGURE_MAY_SIT_FROM_ITS_GAP * gap


@pytest.mark.parametrize(
    "row", [one for one in AN_INTERVAL_MISCOUNTED if one.counts_from is NO_VISIT_TO_COUNT_FROM],
    ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_a_struck_clause_states_no_interval(row):
    """Where no visit answers the claim, the clause goes rather than taking a new figure."""
    assert the_days_in(row.instead) is None or the_days_in(row.was) is None


def test_the_pass_settles(charts):
    """Re-reading a corrected note moves nothing."""
    for row in AN_INTERVAL_MISCOUNTED:
        assert not the_note_recounted(the_visit_at(charts[row.mrn], row.at), row)


# What makes one of these a claim about an earlier event rather than a duration: the figure is
# followed by a word that looks back. "After a course completed" and "thirteen months ago" both
# do, and neither names the visit that recorded it.
LOOKS_BACK = re.compile(r"\b(?:after|since|following|ago)\b", re.I)


def test_a_claim_looks_back_from_the_visit_writing_it(charts):
    """Every row states an interval and the direction it is counted in."""
    for row in AN_INTERVAL_MISCOUNTED:
        if row.counts_from is NO_VISIT_TO_COUNT_FROM:
            continue
        assert LOOKS_BACK.search(row.instead), f"{row.instead!r} counts in no direction"
        assert the_days_in(row.instead) is not None, f"{row.instead!r} states no interval"


def test_the_two_refuted_claims_are_left_alone(charts):
    """PT000309's injury predates its chart and PT000274's seizure is inside its own history."""
    touched = {(row.mrn, row.at) for row in AN_INTERVAL_MISCOUNTED}
    assert ("PT000309", 4) not in touched
    assert ("PT000274", 3) not in touched
    assert "six months after the initial head injury" in \
        the_visit_at(charts["PT000309"], 4)["note"]["note"]["subjective"]
    earliest = min(days_ago(v["metadata"]["date_offset"]) for v in charts["PT000309"])
    assert earliest < days_ago(the_visit_at(charts["PT000309"], 4)["metadata"]["date_offset"]) + 180
