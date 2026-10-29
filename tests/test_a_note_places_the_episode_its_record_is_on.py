"""A note places the episode its own record is on.

Covers `let_a_note_place_the_episode_its_record_is_on`: ten visits coding a first episode with an
earlier one on the same chart, the five of those that are second episodes calling themselves
first, and the fifteen notes that date an episode at their own visit's date.
"""

import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_note_place_the_episode_its_record_is_on import (
    AN_EPILEPSY_CODE,
    AS_THE_EPISODE_IS_CODED,
    AS_THE_PASSAGE_SHOULD_READ,
    AN_ESTABLISHED_EPILEPSY,
    AND_WITHIN_THIS_SHARE_OF_IT,
    A_DATE_AND_ITS_OWN_OFFSET,
    A_RECURRENT_HERPES,
    NOTES_CLAIMING_A_RECURRENCE_AND_A_FIRST_EPISODE_AT_ONCE,
    NOTES_DATING_AN_EPISODE_AT_THEIR_OWN_DATE,
    NOTES_WHOSE_INTERVAL_WAS_A_DAY_OUT,
    OF_THOSE_A_FOLLOW_UP_OF_THE_FIRST,
    OF_THOSE_A_REGISTERED_CONDITION_EVERY_VISIT_REPEATS,
    OF_THOSE_A_REVIEW_DATED_ON_ITS_OWN_ATTENDANCE,
    OF_THOSE_RE_DATED_TO_A_REAL_EARLIER_EPISODE,
    OF_THOSE_WHOSE_COMPARISON_IS_DROPPED,
    SECOND_EPISODES_CALLING_THEMSELVES_FIRST,
    VISITS_CODING_A_FIRST_EPISODE_WITH_AN_EARLIER_ONE,
    the_note_of,
    the_visit_at,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = ("emr.json", "emr_eval.json")
WORDS = {"one": 1, "a": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "eighteen": 18,
         "twenty": 20, "twenty-one": 21}
DAYS_PER = {"day": 1.0, "days": 1.0, "week": 7.0, "weeks": 7.0, "month": 30.4375,
            "months": 30.4375, "year": 365.25, "years": 365.25}
LOOKS_BACK = re.compile(
    r"(?:similar to|same as|like) the episode[^.;]{0,60}?([0-9]+|" + "|".join(WORDS) +
    r")[\s  ]*(day|days|week|weeks|month|months|year|years)\s*"
    r"(?:ago|prior|previously|before)", re.I)
A_CHART_WORTH_TRUSTING = 1900


def the_charts():
    """Every chart in either cohort, keyed by patient."""
    for chart_file in CHART_FILES:
        yield json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))


def days_ago(visit):
    """When one visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((visit.get("metadata") or {}).get("date_offset") or "")) or 0.0


def the_notes_dating_an_episode_at_their_own_date():
    """Each note comparing its visit to an episode dated at that visit's own date."""
    for charts in the_charts():
        for mrn, events in charts.items():
            for visit in events:
                when = days_ago(visit)
                for field, written in the_note_of(visit).items():
                    if not isinstance(written, str):
                        continue
                    for found in LOOKS_BACK.finditer(written):
                        said = found.group(1).lower()
                        count = float(said) if said.isdigit() else WORDS.get(said)
                        if count is None:
                            continue
                        named = count * DAYS_PER[found.group(2).lower()]
                        apart = abs(named - when)
                        if (apart <= A_DATE_AND_ITS_OWN_OFFSET
                                and apart <= AND_WITHIN_THIS_SHARE_OF_IT * when):
                            yield mrn, visit["metadata"]["event_index"], field


def test_the_audit_reads_the_charts_rather_than_finding_none():
    assert sum(len(charts) for charts in the_charts()) >= A_CHART_WORTH_TRUSTING


def test_no_note_dates_an_episode_at_its_own_visits_date():
    assert sorted(the_notes_dating_an_episode_at_their_own_date()) == []


def test_the_census_the_docstring_states_adds_up():
    assert (OF_THOSE_A_FOLLOW_UP_OF_THE_FIRST + OF_THOSE_A_REVIEW_DATED_ON_ITS_OWN_ATTENDANCE
            + OF_THOSE_A_REGISTERED_CONDITION_EVERY_VISIT_REPEATS
            + SECOND_EPISODES_CALLING_THEMSELVES_FIRST
            == VISITS_CODING_A_FIRST_EPISODE_WITH_AN_EARLIER_ONE)
    assert (OF_THOSE_RE_DATED_TO_A_REAL_EARLIER_EPISODE + OF_THOSE_WHOSE_COMPARISON_IS_DROPPED
            == NOTES_DATING_AN_EPISODE_AT_THEIR_OWN_DATE)
    assert NOTES_WHOSE_INTERVAL_WAS_A_DAY_OUT == 1


def test_the_note_that_was_a_day_out_counts_from_the_day_it_was_written():
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    said = str(the_note_of(the_visit_at(charts["PT000019"], 4)).get("subjective") or "")
    assert "the episode five days ago" in said


def test_every_second_episode_the_roster_names_is_one_row_of_the_census():
    assert len(AS_THE_EPISODE_IS_CODED) == SECOND_EPISODES_CALLING_THEMSELVES_FIRST


def test_no_coded_diagnosis_the_roster_names_still_calls_itself_the_first():
    for charts in the_charts():
        for row in AS_THE_EPISODE_IS_CODED:
            visit = the_visit_at(charts.get(row.mrn), row.index)
            if visit is None:
                continue
            coded = (visit.get("metadata") or {}).get("diagnoses") or []
            names = [str(one.get("name") or "") for one in coded]
            assert row.was not in names
            assert row.instead in names
            codes = [str(one.get("icd10_code") or "") for one in coded
                     if str(one.get("name") or "") == row.instead]
            assert codes == [row.code]


def test_two_seizures_a_month_apart_become_a_newly_diagnosed_epilepsy():
    seizures = [row for row in AS_THE_EPISODE_IS_CODED if "seizure" in row.was.lower()]
    assert len(seizures) == 3
    for row in seizures:
        assert row.instead == AN_ESTABLISHED_EPILEPSY
        assert row.code == AN_EPILEPSY_CODE


def test_a_second_herpes_attendance_becomes_a_recurrent_episode():
    herpes = [row for row in AS_THE_EPISODE_IS_CODED if "herpes" in row.was.lower()]
    assert len(herpes) == 2
    for row in herpes:
        assert row.instead == A_RECURRENT_HERPES


def test_the_visit_heading_is_left_as_what_the_visit_was_for():
    """The heading names the attendance, not which episode of the illness it is."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    headings = {(row.mrn, row.index): (the_visit_at(charts.get(row.mrn), row.index) or {})
                for row in AS_THE_EPISODE_IS_CODED if row.mrn in charts}
    for (mrn, index), visit in headings.items():
        assert (visit.get("metadata") or {}).get("linked_condition") in (
            "New-onset seizure evaluation", "Herpes simplex virus infection")


def test_no_passage_the_roster_rewrote_still_reads_the_old_way():
    for charts in the_charts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            visit = the_visit_at(charts.get(row.mrn), row.index)
            if visit is None:
                continue
            written = str(the_note_of(visit).get(row.field) or "")
            assert row.was not in written, f"{row.mrn} {row.index} {row.field} still says it"
            assert row.instead in written, f"{row.mrn} {row.index} {row.field} does not say it"


def test_the_one_note_holding_both_readings_now_holds_one():
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    said = str(the_note_of(the_visit_at(charts["PT000127"], 10)).get("assessment") or "")
    assert "first episode" in said
    assert "recurrence" not in said
    both = [row for row in AS_THE_PASSAGE_SHOULD_READ
            if "represent a recurrence" in row.was]
    assert len(both) == NOTES_CLAIMING_A_RECURRENCE_AND_A_FIRST_EPISODE_AT_ONCE


def test_a_row_naming_a_visit_the_chart_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="holds no visit"):
        the_visit_of("PT000137", [], 15)
