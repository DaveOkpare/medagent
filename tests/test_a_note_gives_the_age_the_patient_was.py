"""Every age in prose is the age its own patient was at the visit describing it.

Covers `let_a_note_give_the_age_the_patient_was`, and carries the audit itself over all four places
an age is written in words: a visit's note, a plan's encounter summary, and a session brief, in both
cohorts.

A record states an age today and dates every visit by an offset, so the age at a visit is derivable
and the prose is answerable to it.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_note_give_the_age_the_patient_was import (
    AS_THE_AGE_IS_GIVEN, CHART_FILES, RECORD_FILES, given, the_age_at, the_figure_in,
    the_visit_at, the_years_of)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
THE_SEEDS = {"train": json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8")),
             "eval": json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8"))}
AN_AGE_IN_YEARS = re.compile(r"\b(\d{1,3})[\s‑‐-]*(?:year|yr)[\s‑‐-]*old\b",
                             re.I)
AN_AGE_IN_MONTHS = re.compile(r"\b(\d{1,2})[\s‑‐-]*month[\s‑‐-]*old\b", re.I)
# How far a stated age may sit from the derived one. A year is written in whole years, so a year
# and a half covers rounding either way; a month-old is written in whole months.
WITHIN_YEARS = 1.5
WITHIN_MONTHS = 0.3
WHEN_AN_AGE_IS_WRITTEN_IN_MONTHS = 5
AN_AGE_WORTH_TRUSTING = 2000
MONTHS_IN_A_YEAR = 12.0


def the_ages_stated_in(text, age):
    """Every age a passage states that its own figure denies."""
    for found in AN_AGE_IN_YEARS.finditer(str(text or "")):
        if abs(int(found.group(1)) - age) > WITHIN_YEARS:
            yield found.group(0), age
    if age < WHEN_AN_AGE_IS_WRITTEN_IN_MONTHS:
        for found in AN_AGE_IN_MONTHS.finditer(str(text or "")):
            if abs(int(found.group(1)) / MONTHS_IN_A_YEAR - age) > WITHIN_MONTHS:
                yield found.group(0), age


def the_notes_of(cohort):
    """Every note of one chart, with the age its own patient was at that visit."""
    ages = {one["mrn_no"]: the_figure_in(one.get("age")) or 0.0 for one in THE_RECORDS[cohort]}
    for mrn, events in THE_CHARTS[cohort].items():
        if mrn not in ages:
            continue
        for event in events:
            age = the_age_at(event, ages[mrn])
            for field, written in (((event.get("note") or {}).get("note") or {})).items():
                if isinstance(written, str):
                    yield mrn, (event.get("metadata") or {}).get("event_index"), field, written, age


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_notes_rather_than_finding_none(cohort):
    counted = sum(len(AN_AGE_IN_YEARS.findall(written))
                  for _, _, _, written, _ in the_notes_of(cohort))
    assert counted >= (AN_AGE_WORTH_TRUSTING if cohort == "train" else 1)


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_gives_an_age_its_own_visit_denies(cohort):
    wrong = [(mrn, at, field, said, round(age, 2))
             for mrn, at, field, written, age in the_notes_of(cohort)
             for said, _ in the_ages_stated_in(written, age)]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_plan_summary_gives_an_age_its_own_visit_denies(cohort):
    wrong = []
    for patient in THE_RECORDS[cohort]:
        now = the_figure_in(patient.get("age")) or 0.0
        for item in patient.get("expected_event_timeline") or []:
            age = max(0.0, now + the_years_of(item.get("planned_date_offset")))
            wrong += [(patient["mrn_no"], item["event_index"], said)
                      for said, _ in the_ages_stated_in(item.get("encounter_summary"), age)]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_brief_gives_an_age_its_own_session_denies(cohort):
    ages = {one["mrn_no"]: the_figure_in(one.get("age")) or 0.0 for one in THE_RECORDS[cohort]}
    wrong = []
    for mrn, seed in THE_SEEDS[cohort].items():
        if mrn not in ages:
            continue
        for session in seed.get("sessions") or []:
            age = max(0.0, ages[mrn] + the_years_of(session.get("date_offset")))
            for segment in session.get("segments") or []:
                wrong += [(mrn, session.get("session_id"), said)
                          for said, _ in the_ages_stated_in(segment.get("details"), age)]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_AGE_IS_GIVEN))
def test_every_measured_note_already_gives_the_age_it_should(cohort):
    chart = THE_CHARTS[cohort]
    assert all(given(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_AGE_IS_GIVEN[cohort])


@pytest.mark.parametrize("offset, years", [("-18 months", -1.5), ("-545 days", -1.49),
                                           ("-2 years", -2.0), ("-7 weeks", -0.134),
                                           ("", 0.0), (None, 0.0)])
def test_an_offset_is_read_in_whatever_unit_it_is_written_in(offset, years):
    assert the_years_of(offset) == pytest.approx(years, abs=0.01)


def test_an_age_at_a_visit_never_goes_below_nothing():
    assert the_age_at({"metadata": {"date_offset": "-20 years"}}, 2.0) == 0.0


def test_an_age_is_written_once_and_then_left_alone():
    row = AS_THE_AGE_IS_GIVEN["train"][0]
    event = {"note": {"note": {row.field: f"The son reports that his {row.was} father fell."}}}
    assert given(event, row) is True
    written = event["note"]["note"][row.field]
    assert row.instead in written
    assert written.startswith("The son reports")
    assert written.endswith("father fell.")
    assert given(event, row) is False


def test_a_note_that_does_not_state_the_age_is_refused():
    row = AS_THE_AGE_IS_GIVEN["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        given({"note": {"note": {row.field: "The son reports a fall."}}}, row)
