"""A pregnancy is not mentioned for a patient it cannot touch.

Covers `let_a_pregnancy_not_be_mentioned_for_a_patient_it_cannot_touch`: the note sentences that
screened a man or a woman past fifty-five for a pregnancy, and the vitamin A "lower daily dosing if
pregnant" parenthetical in a man's timeline and briefs, are gone, and each row was justified by the
patient's sex or by their age on the visit day.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_pregnancy_not_be_mentioned_for_a_patient_it_cannot_touch import (
    AS_THE_NOTE_READS, CHART_FILES, PATIENT_FILES, SEED_FILES, THE_CLAUSE_A_MAN_DOES_NOT_NEED,
    AsTheNoteReads, _the_event_at, the_clause_removed, the_pregnancy_left_out)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
THE_PATIENTS = {cohort: read(DATA_DIR / name) for cohort, name in PATIENT_FILES.items()}
THE_ROWS = [(cohort, row) for cohort, rows in AS_THE_NOTE_READS.items() for row in rows]
THE_LAST_AGE_OF_A_PREGNANCY = 55
DAYS_PER_YEAR = 365.25


def _the_event(cohort, row):
    return _the_event_at(THE_CHARTS[cohort][row.mrn], row)


def _an_event(text):
    return {"metadata": {"event_index": 1}, "note": {"note": {"plan": text}}}


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_the_sentence_a_row_replaces_has_gone(cohort, row):
    assert row.was not in _the_event(cohort, row)["note"]["note"][row.section]


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_what_a_row_writes_instead_is_there(cohort, row):
    assert row.instead in _the_event(cohort, row)["note"]["note"][row.section]


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_no_row_leaves_a_pregnancy_word_in_what_it_wrote(cohort, row):
    assert "pregnan" not in row.instead.lower()


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_every_row_is_a_man_or_a_woman_past_a_pregnancy_on_the_visit_day(cohort, row):
    patient = next(p for p in THE_PATIENTS[cohort] if p["mrn_no"] == row.mrn)
    days = parse_date_offset_days_ago(_the_event(cohort, row)["metadata"]["date_offset"]) or 0
    age_then = patient["age"] - days / DAYS_PER_YEAR
    assert patient["sex"] == "M" or age_then > THE_LAST_AGE_OF_A_PREGNANCY


@pytest.mark.parametrize("cohort", sorted(PATIENT_FILES))
def test_no_mans_timeline_carries_the_vitamin_a_pregnancy_clause(cohort):
    held = [p["mrn_no"] for p in THE_PATIENTS[cohort] if p["sex"] == "M"
            and THE_CLAUSE_A_MAN_DOES_NOT_NEED in str(p["expected_event_timeline"])]
    assert held == []


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_no_mans_brief_carries_the_vitamin_a_pregnancy_clause(cohort):
    men = {p["mrn_no"] for p in THE_PATIENTS[cohort] if p["sex"] == "M"}
    seeds = read(DATA_DIR / SEED_FILES[cohort])
    assert [mrn for mrn in men if THE_CLAUSE_A_MAN_DOES_NOT_NEED in str(seeds.get(mrn))] == []


def test_a_woman_keeps_her_dosing_clause():
    held = [p for p in THE_PATIENTS["train"] if p["sex"] == "F"
            and THE_CLAUSE_A_MAN_DOES_NOT_NEED in str(p["expected_event_timeline"])]
    assert held != []


def test_a_sentence_is_replaced_once_and_not_again():
    row = AsTheNoteReads("PT1", 1, "plan", " (if pregnant)", "")
    event = _an_event("Give vitamin A (if pregnant) daily.")
    assert the_pregnancy_left_out(event, row) is True
    assert event["note"]["note"]["plan"] == "Give vitamin A daily."
    assert the_pregnancy_left_out(event, row) is False


def test_a_sentence_that_has_gone_is_left_alone():
    row = AsTheNoteReads("PT1", 1, "plan", "not there", "x")
    assert the_pregnancy_left_out(_an_event("Give vitamin A."), row) is False


def test_a_row_for_a_missing_section_is_refused():
    row = AsTheNoteReads("PT1", 1, "assessment", "a", "b")
    with pytest.raises(ValueError, match="No 'assessment'"):
        _the_event_at([_an_event("text")], row)


def test_the_clause_is_removed_from_a_nest_of_dicts_and_lists():
    node = {"a": ["dose 1 (lower daily dosing if pregnant), diet", {"b": "x (lower daily dosing if pregnant)"}],
            "c": "untouched"}
    assert the_clause_removed(node) == 2
    assert node == {"a": ["dose 1, diet", {"b": "x"}], "c": "untouched"}
    assert the_clause_removed(node) == 0


def test_a_nest_with_no_clause_reports_nothing():
    assert the_clause_removed({"a": [1, None, "text"]}) == 0
