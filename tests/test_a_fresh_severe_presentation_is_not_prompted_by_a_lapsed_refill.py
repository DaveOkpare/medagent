"""A fresh severe presentation was not prompted by running out of the tablets.

Covers `let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill`: the clause is gone from a
severe or life-threatening brand-new problem, and stays where a lapsed refill is the story or nothing
new is being presented.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.presentation_axes import _RAN_OUT_OF_TABLETS
from sampling.let_a_dispatch_be_prompted_by_something_urgent import SEED_FILES, the_clause_removed
from sampling.let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill import (
    WHAT_THE_CENSUS_FOUND, is_a_fresh_severe_presentation)

THE_SEEDS = {cohort: read(DATA_DIR / filename) for cohort, filename in SEED_FILES.items()}
A_NEW_CASE = "New Case Presentation -> Triage -> Recommendation/Booking"
A_FRESH_PROBLEM = "Acute / New Presentation"


def _segments(cohort):
    for record in THE_SEEDS[cohort].values():
        for sitting in record.get("sessions") or []:
            yield from sitting.get("segments") or []


def _segment(**fields):
    return {"acuity": A_FRESH_PROBLEM, "severity": "Severe", "discussion_type": A_NEW_CASE, **fields}


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_fresh_severe_presentation_carries_a_lapsed_refill(cohort):
    held = [segment["segment_id"] for segment in _segments(cohort)
            if is_a_fresh_severe_presentation(segment) and _RAN_OUT_OF_TABLETS in segment["details"]]
    assert held == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_motive_is_still_there_where_it_is_true(cohort):
    kept = [segment for segment in _segments(cohort)
            if not is_a_fresh_severe_presentation(segment) and _RAN_OUT_OF_TABLETS in segment["details"]]
    assert len(kept) >= WHAT_THE_CENSUS_FOUND[cohort]


@pytest.mark.parametrize("severity", ["Severe", "Life Threatening"])
def test_a_severe_or_life_threatening_new_problem_is_a_fresh_severe_presentation(severity):
    assert is_a_fresh_severe_presentation(_segment(severity=severity))


@pytest.mark.parametrize("fields", [
    {"severity": "Moderate"},
    {"acuity": "Chronic - Acute Decompensation / Exacerbation"},
    {"acuity": "Chronic - Stable / Routine Follow-up"},
    {"discussion_type": "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"},
    {"discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease education)"},
])
def test_a_decompensation_a_milder_case_or_a_question_is_not(fields):
    assert not is_a_fresh_severe_presentation(_segment(**fields))


def test_a_new_presentation_read_against_a_past_visit_is_one_too():
    assert is_a_fresh_severe_presentation(_segment(
        discussion_type="New Presentation Contextually Grounded in a Past Visit"))


def test_removing_the_lapsed_refill_leaves_the_other_motives_reading_on():
    details = f"Persona: a relative who kept pushing; {_RAN_OUT_OF_TABLETS}; a bad night."
    assert the_clause_removed(details, _RAN_OUT_OF_TABLETS) == "Persona: a relative who kept pushing; a bad night."
