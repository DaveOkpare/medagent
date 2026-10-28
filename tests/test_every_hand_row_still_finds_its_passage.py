"""Every hand-written row still finds the passage it was written for.

A pass with a roster of prose repairs counts the rows it cannot apply -- `let_the_urea_follow_the_creatinine_beside_it`
reports them as "a passage whose wording has since changed, left for a reading by hand" -- and that
counter is a to-do list, not a tally. Two rows sat in it: one whose replacement named the wrong
pronoun, and one whose replacement would have scored a CURB-65 by a criterion the score does not
have. This reads every row against the corpus so neither kind can sit unnoticed again.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_urea_follow_the_creatinine_beside_it import (
    A_PASSAGE_THE_PANEL_DENIES, the_visit)

THE_CHARTS = {"main": json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")),
              "eval": json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))}
A_ROW_WORTH_TRUSTING = 30


def the_prose_of(cohort, mrn, index, field):
    """One field of one visit's note, as the corpus holds it."""
    visit = the_visit(THE_CHARTS[cohort].get(mrn) or [], index)
    return str((((visit or {}).get("note") or {}).get("note") or {}).get(field) or "")


def test_the_roster_holds_the_rows_it_says_it_does():
    assert len(A_PASSAGE_THE_PANEL_DENIES) >= A_ROW_WORTH_TRUSTING


def test_every_row_finds_the_passage_it_was_written_for():
    adrift = [(cohort, mrn, index, field, written)
              for cohort, mrn, index, field, written, instead in A_PASSAGE_THE_PANEL_DENIES
              for prose in [the_prose_of(cohort, mrn, index, field)]
              if written not in prose and instead not in prose]
    assert adrift == []


def test_every_row_has_already_been_applied():
    """The pass settles, so each row's own replacement is the one in the corpus."""
    unapplied = [(cohort, mrn, index, field)
                 for cohort, mrn, index, field, written, instead in A_PASSAGE_THE_PANEL_DENIES
                 if instead not in the_prose_of(cohort, mrn, index, field)]
    assert unapplied == []


def test_no_row_names_a_visit_the_corpus_has_lost():
    missing = [(cohort, mrn, index) for cohort, mrn, index, _, _, _ in A_PASSAGE_THE_PANEL_DENIES
               if the_visit(THE_CHARTS[cohort].get(mrn) or [], index) is None]
    assert missing == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_row_names_a_cohort_that_exists(cohort):
    assert any(row[0] == cohort for row in A_PASSAGE_THE_PANEL_DENIES) or cohort == "eval"
