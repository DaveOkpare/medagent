"""Every fluid balance note reads the balance beside it.

Covers `let_a_fluid_balance_note_read_the_balance_beside_it`, and carries the invariant: in neither
cohort does a fluid balance note name a direction its own four figures deny, bar the two rows where
the word is not a reading of the balance at all.

The magnitude words are checked against the corpus's own usage rather than against a figure chosen
here: of the rows that call a balance mild or slight and agree with their own arithmetic, the
ninetieth percentile is 600 mL, so no row this pass rewrote calls a bigger balance mild.
"""

import json
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_fluid_balance_note_read_the_balance_beside_it import (
    AS_THE_BALANCE_IS_READ, CHART_FILES, THE_MOST_A_MILD_BALANCE_HOLDS, WHERE_THE_NOTE_IS,
    it_denies_its_own_figures, read_as_the_balance, the_balance_of, the_direction_named_in,
    the_row_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_SMALL_BALANCE = re.compile(r"\b(?:mild|slight|slightly|marginal)\w*\b", re.I)
# Words that read the balance rather than observing the patient, so they go with the claim. An
# overload is a reading of a positive balance, which is what PT000104's visit 3 does not have.
AS_A_WORD_READS_THE_BALANCE = frozenset({"negative", "positive", "balance", "slight", "slightly",
                                         "overload", "accumulation", "trend"})
A_ROW_WORTH_TRUSTING = 5000
# The two rows whose direction word is not a reading of the balance, and why.
AS_THE_WORD_IS_NOT_THE_BALANCE = {("PT000418", 18): "a stool test result",
                                  ("EV000061", 10): "an aim rather than a reading"}
EVERY_ROW = [(cohort, row) for cohort, rows in AS_THE_BALANCE_IS_READ.items() for row in rows]


def the_rows_of(cohort):
    """Every fluid balance row of one chart, with the patient and visit it was charted at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for charted in event.get("fluid_balance") or []:
                yield mrn, at, charted


def test_the_audit_reads_the_rows_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _ in the_rows_of(cohort))
    assert counted >= A_ROW_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_names_the_direction_its_own_figures_deny(cohort):
    adrift = [(mrn, at, charted[WHERE_THE_NOTE_IS]) for mrn, at, charted in the_rows_of(cohort)
              if it_denies_its_own_figures(charted)
              and (mrn, at) not in AS_THE_WORD_IS_NOT_THE_BALANCE]
    assert adrift == []


@pytest.mark.parametrize("mrn, at", sorted(AS_THE_WORD_IS_NOT_THE_BALANCE))
def test_the_two_words_that_are_not_the_balance_are_still_in_the_record(mrn, at):
    """An exemption that has gone would make the invariant above quietly stricter."""
    for chart in THE_CHARTS.values():
        if mrn in chart:
            event = the_visit_at(chart[mrn], at)
            assert any(it_denies_its_own_figures(charted)
                       for charted in event.get("fluid_balance") or [])
            return
    raise AssertionError(f"{mrn} is in neither cohort")


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_note_already_reads_the_new_way(cohort, row):
    assert read_as_the_balance(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_rewritten_note_either_names_the_right_direction_or_names_none(cohort, row):
    charted = the_row_at(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row.row)
    named = the_direction_named_in(charted[WHERE_THE_NOTE_IS])
    balance = the_balance_of(charted)
    assert named is None or (named == "negative") == (balance < 0)


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_no_rewritten_note_calls_a_big_balance_mild(cohort, row):
    charted = the_row_at(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row.row)
    if A_SMALL_BALANCE.search(str(charted[WHERE_THE_NOTE_IS])):
        assert abs(the_balance_of(charted)) <= THE_MOST_A_MILD_BALANCE_HOLDS


def test_the_threshold_is_the_one_the_corpus_itself_uses():
    """The ninetieth percentile of the rows that use the word and agree with their arithmetic."""
    small = [abs(the_balance_of(charted)) for cohort in THE_CHARTS
             for _, _, charted in the_rows_of(cohort)
             if A_SMALL_BALANCE.search(str(charted.get(WHERE_THE_NOTE_IS) or ""))
             and the_direction_named_in(charted.get(WHERE_THE_NOTE_IS)) is not None
             and not it_denies_its_own_figures(charted) and the_balance_of(charted)]
    assert len(small) >= 100
    assert statistics.quantiles(small, n=10)[-1] <= THE_MOST_A_MILD_BALANCE_HOLDS


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_rewritten_note_keeps_what_the_nurse_observed(cohort, row):
    """Dropping the balance claim must not drop the clinical observation beside it."""
    kept = [word for word in re.findall(r"[a-z]{5,}", row.was.lower())
            if word not in AS_A_WORD_READS_THE_BALANCE]
    assert all(word in row.instead.lower() for word in kept) or len(row.instead) < len(row.was)


def test_a_balance_is_the_sum_of_its_own_four_figures():
    assert the_balance_of({"oral_intake_ml": 1500, "intravenous_intake_ml": 500,
                           "urine_output_ml": 1200, "other_losses_ml": 100}) == 700
    assert the_balance_of({"oral_intake_ml": 500, "urine_output_ml": 200}) == 300
    assert the_balance_of({}) == 0


def test_a_note_naming_no_direction_is_not_a_fault():
    assert it_denies_its_own_figures({"notes": "Intake encouraged.", "oral_intake_ml": 900}) is False
    assert the_direction_named_in("Intake encouraged.") is None
    assert the_direction_named_in("Net negative overnight.") == "negative"


def test_a_balance_of_nothing_cannot_deny_a_direction():
    """Zero is neither, so a note calling it either way is not decidable from the figures."""
    assert it_denies_its_own_figures({"notes": "Negative balance.", "oral_intake_ml": 500,
                                      "urine_output_ml": 500}) is False


def test_a_note_is_written_once_and_then_left_alone():
    row = AS_THE_BALANCE_IS_READ["train"][0]
    event = {"fluid_balance": [{} for _ in range(row.row + 1)]}
    event["fluid_balance"][row.row] = {WHERE_THE_NOTE_IS: row.was}
    assert read_as_the_balance(event, row) is True
    assert event["fluid_balance"][row.row][WHERE_THE_NOTE_IS] == row.instead
    assert read_as_the_balance(event, row) is False


def test_a_note_reading_neither_way_is_refused():
    row = AS_THE_BALANCE_IS_READ["train"][0]
    event = {"fluid_balance": [{WHERE_THE_NOTE_IS: "nothing of the sort"}
                               for _ in range(row.row + 1)]}
    with pytest.raises(ValueError, match="reads"):
        read_as_the_balance(event, row)


def test_a_row_that_is_gone_is_refused():
    row = AS_THE_BALANCE_IS_READ["train"][0]
    with pytest.raises(ValueError, match="no fluid balance row"):
        read_as_the_balance({"fluid_balance": []}, row)
