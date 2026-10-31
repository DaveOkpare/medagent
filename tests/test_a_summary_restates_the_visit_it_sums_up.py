"""A planned summary restates the visit it sums up.

Covers `let_a_summary_restate_the_visit_it_sums_up`. Every figure is re-derived from the visit's own
vitals or its own narrative rather than compared with the roster's words.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_summary_restate_the_visit_it_sums_up import (
    AN_OBSERVATION_RESTATED,
    A_NURSING_WEIGHT_RESTATED,
    A_READING_RESTATED,
    A_SUMMARY_REWRITTEN,
    A_VITAL_RESTATED,
    WHERE_THE_PLAN_SUMS_IT_UP,
    the_entry_at,
    the_note_field_restated,
    the_summary_restated,
    the_visit_at,
    where_the_reading_sits,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_WEIGHT_STATED = re.compile(
    r"(?:weight|weighs|weighing|weighed)(?:\s+(?:of|at|was|is))?\s+([\d.]+)\s*kg", re.I)
# A summary restates a measurement rather than re-taking it.
HOW_FAR_A_RESTATEMENT_MAY_SIT = 0.05
A_PULSE_NO_ADULT_SUSTAINS = 140
A_RATE_NO_ADULT_SUSTAINS = 32
AN_ADULT = 18.0


@pytest.fixture(scope="module")
def charts():
    main = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    main.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return main


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one
                 for one in json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


@pytest.mark.parametrize("row", A_READING_RESTATED,
                         ids=lambda r: f"{r.mrn}-E{r.at}-{r.field or 'summary'}")
def test_the_reading_now_reads_the_new_way(charts, records, row):
    if row.field is None:
        passage = the_entry_at(records[row.mrn], row.at).get(WHERE_THE_PLAN_SUMS_IT_UP) or ""
    else:
        passage = the_visit_at(charts[row.mrn], row.at)["note"]["note"][row.field]
    assert where_the_reading_sits(passage, row.instead) >= 0
    assert where_the_reading_sits(passage, row.was) < 0


@pytest.mark.parametrize("row", A_READING_RESTATED,
                         ids=lambda r: f"{r.mrn}-E{r.at}-{r.field or 'summary'}")
def test_a_new_reading_is_not_hidden_inside_the_old_one(row):
    assert row.instead not in row.was
    assert row.was not in row.instead


@pytest.mark.parametrize("row", A_READING_RESTATED,
                         ids=lambda r: f"{r.mrn}-E{r.at}-{r.field or 'summary'}")
def test_the_new_figure_is_the_charted_weight(charts, row):
    """Each restated weight is the one its own visit measured."""
    charted = (the_visit_at(charts[row.mrn], row.at).get("vitals") or {}).get("weight_kg")
    stated = A_WEIGHT_STATED.search(row.instead)
    assert isinstance(charted, (int, float)) and charted > 0
    assert stated is not None, f"{row.instead!r} states no weight"
    assert abs(float(stated.group(1)) - charted) <= HOW_FAR_A_RESTATEMENT_MAY_SIT * charted


def test_every_summary_restates_its_own_charted_weight(charts, records):
    """No summary this pass touched states a weight its visit denies."""
    for mrn, at in {(row.mrn, row.at) for row in A_READING_RESTATED} | set(A_SUMMARY_REWRITTEN):
        charted = (the_visit_at(charts[mrn], at).get("vitals") or {}).get("weight_kg")
        summary = the_entry_at(records[mrn], at).get(WHERE_THE_PLAN_SUMS_IT_UP) or ""
        for found in A_WEIGHT_STATED.finditer(summary):
            stated = float(found.group(1))
            assert abs(stated - charted) <= HOW_FAR_A_RESTATEMENT_MAY_SIT * charted, \
                f"{mrn} E{at} summary says {stated} kg, chart {charted} kg"


@pytest.mark.parametrize("row", A_VITAL_RESTATED, ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_the_vital_now_holds_the_new_figure(charts, row):
    assert (the_visit_at(charts[row.mrn], row.at).get("vitals") or {})[row.field] == row.instead


def test_the_rewritten_summaries_are_in_place(records):
    for (mrn, at), summary in A_SUMMARY_REWRITTEN.items():
        assert the_entry_at(records[mrn], at)[WHERE_THE_PLAN_SUMS_IT_UP] == summary


def test_the_second_admission_no_longer_repeats_the_first(records):
    """The two summaries were word for word; they are now two visits."""
    first, second = (the_entry_at(records["PT001141"], at)[WHERE_THE_PLAN_SUMS_IT_UP]
                     for at in (1, 2))
    assert first != second
    assert "Recurrent bacterial meningitis" in second
    assert "thirteen months after the first episode" in second


def test_a_child_does_not_stand_still_for_a_year(charts):
    """Her two admissions are thirteen months apart, so her weight and height move."""
    weights = {(visit.get("vitals") or {}).get("weight_kg") for visit in charts["PT001141"]}
    heights = {(visit.get("vitals") or {}).get("height_cm") for visit in charts["PT001141"]}
    assert len(weights) == 2 and len(heights) == 2


def test_the_observation_chart_states_what_the_narrative_does(charts):
    """Every restated row holds the readings its discharge narrative times."""
    for (mrn, day, clock), wanted in AN_OBSERVATION_RESTATED.items():
        rows = [one for one in the_visit_at(charts[mrn], 1).get("observation_chart") or []
                if one.get("day") == day and one.get("clock_time") == clock]
        assert rows, f"{mrn} has no row for day {day} at {clock}"
        for field, reading in wanted.items():
            assert rows[0]["vitals"][field] == reading


def test_the_observation_chart_is_no_longer_a_toddlers(charts, records):
    """Her pulse and rate are an adult's at every hour of the admission."""
    visit = the_visit_at(charts["PT000780"], 1)
    assert records["PT000780"]["age"] >= AN_ADULT
    for row in visit.get("observation_chart") or []:
        assert row["vitals"]["PR"] < A_PULSE_NO_ADULT_SUSTAINS
        assert row["vitals"]["RR"] < A_RATE_NO_ADULT_SUSTAINS
    for row in A_NURSING_WEIGHT_RESTATED:
        notes = " ".join(str(one.get("nursing_note") or "")
                         for one in visit.get("observation_chart") or [])
        assert where_the_reading_sits(notes, row.was) < 0
        assert where_the_reading_sits(notes, row.instead) >= 0


def test_the_pass_settles(charts, records):
    """Re-reading a corrected reading moves nothing."""
    for row in A_READING_RESTATED:
        if row.field is None:
            assert not the_summary_restated(the_entry_at(records[row.mrn], row.at), row)
        else:
            assert not the_note_field_restated(the_visit_at(charts[row.mrn], row.at), row)
