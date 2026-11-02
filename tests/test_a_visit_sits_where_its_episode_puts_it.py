"""A visit sits where its own episode puts it.

PT000031's hypertensive emergency planned an admission and the ward stay was dated four days later.
EV000309's two postpartum visits were dated correctly and held each other's consultation: the
earlier one opened as a review of an initial visit that did not exist before it.
"""

import functools
import json
import pathlib

import pytest

from sampling.let_a_visit_sit_where_its_episode_puts_it import (
    AS_THE_DAY_IS_DATED,
    AS_THE_REVIEW_IS_SPACED,
    WHAT_A_CONSULTATION_HOLDS,
    WHOSE_CONSULTATIONS_ARE_CROSSED,
    the_consultations_uncrossed,
    the_day_settled,
    the_review_settled,
)
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
PATIENTS = {"main": "patients.json", "eval": "patient_eval.json"}
# The corpus dates an emergency attendance and the ward stay it sends a day apart.
A_DAY_APART = 1


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def _patients(cohort):
    """Read one cohort's patients once."""
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / PATIENTS[cohort]).read_text(encoding="utf-8"))}


def _the_visit(row, at=None):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == (at or row.at))


def test_the_admission_follows_the_attendance_that_sent_it_by_a_day():
    row = AS_THE_DAY_IS_DATED[0]
    ward = parse_date_offset_days_ago(_the_visit(row)["metadata"]["date_offset"])
    sent = parse_date_offset_days_ago(_the_visit(row, row.at - 1)["metadata"]["date_offset"])
    assert sent - ward == A_DAY_APART


def test_the_planned_timeline_carries_the_day_the_chart_gives():
    for row in AS_THE_DAY_IS_DATED:
        planned = next(one for one in _patients(row.cohort)[row.mrn]["expected_event_timeline"]
                       if one["event_index"] == row.at)
        assert planned["planned_date_offset"] == row.instead
        assert _the_visit(row)["metadata"]["date_offset"] == row.instead


def test_the_earlier_of_the_crossed_visits_is_now_the_initial_consultation():
    row = WHOSE_CONSULTATIONS_ARE_CROSSED[0]
    earlier = (_the_visit(row, row.earlier).get("note") or {}).get("note") or {}
    later = (_the_visit(row, row.later).get("note") or {}).get("note") or {}
    assert "returns for review" not in earlier["subjective"]
    assert "returns for review" in later["subjective"]


def test_each_of_the_crossed_visits_now_matches_its_recorded_severity():
    row = WHOSE_CONSULTATIONS_ARE_CROSSED[0]
    for at, named in ((row.earlier, "moderate"), (row.later, "mild")):
        visit = _the_visit(row, at)
        assert visit["metadata"]["severity"].lower() == named
        assert named in ((visit.get("note") or {}).get("note") or {})["assessment"].lower()


def test_the_moved_consultation_brought_its_panels_and_observations():
    row = WHOSE_CONSULTATIONS_ARE_CROSSED[0]
    earlier, later = _the_visit(row, row.earlier), _the_visit(row, row.later)
    def haemoglobin(visit):
        return next(one["observed_value"] for panel in visit.get("lab_results") or ()
                    for one in panel.get("metrics") or () if one["name"] == "Hemoglobin")
    # The initial count comes first and the follow-up's "persists" reading after it.
    assert float(haemoglobin(earlier).split()[0]) > float(haemoglobin(later).split()[0])
    for held in WHAT_A_CONSULTATION_HOLDS:
        assert earlier.get(held) is not None and later.get(held) is not None


def test_every_interval_counts_from_the_day_its_consultation_sits_on():
    for row in AS_THE_REVIEW_IS_SPACED:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at, row.field)
        assert row.was not in written, (row.mrn, row.at, row.field)


def test_a_settled_record_moves_nothing():
    for row in AS_THE_DAY_IS_DATED:
        assert the_day_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in WHOSE_CONSULTATIONS_ARE_CROSSED:
        assert the_consultations_uncrossed(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in AS_THE_REVIEW_IS_SPACED:
        assert the_review_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)


def test_a_visit_dated_neither_way_is_refused():
    row = AS_THE_DAY_IS_DATED[0]
    encounters = [{"metadata": {"event_index": row.at, "date_offset": "-2 years"}}]
    with pytest.raises(ValueError, match="is dated"):
        the_day_settled(encounters, row)


def test_a_record_missing_one_of_the_crossed_visits_is_refused():
    row = WHOSE_CONSULTATIONS_ARE_CROSSED[0]
    with pytest.raises(ValueError, match="to uncross"):
        the_consultations_uncrossed([{"metadata": {"event_index": row.earlier}}], row)
