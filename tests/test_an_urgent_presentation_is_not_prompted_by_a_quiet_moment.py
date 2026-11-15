"""A severe presentation referred urgently was not prompted by a quiet moment.

Covers `let_an_urgent_presentation_not_be_prompted_by_a_quiet_moment`, the tier below the dispatch
pass: the two clauses that say nothing is happening are gone from those briefs, and stay where they
are true, on a walkthrough, a retrieval or a presentation below severe.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_dispatch_be_prompted_by_something_urgent import SEED_FILES, the_clause_removed
from sampling.let_an_urgent_presentation_not_be_prompted_by_a_quiet_moment import (
    THE_QUIET_MOMENTS, WHAT_THE_CENSUS_FOUND, is_an_urgent_presentation, the_quiet_moments_in)

THE_SEEDS = {cohort: read(DATA_DIR / filename) for cohort, filename in SEED_FILES.items()}
A_NEW_CASE = "New Case Presentation -> Triage -> Recommendation/Booking"


def _segments(cohort):
    for record in THE_SEEDS[cohort].values():
        for sitting in record.get("sessions") or []:
            yield from sitting.get("segments") or []


def _segment(**fields):
    return {"expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "severity": "Severe",
            "discussion_type": A_NEW_CASE, **fields}


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_urgent_presentation_carries_a_quiet_moment(cohort):
    held = [segment["segment_id"] for segment in _segments(cohort)
            if is_an_urgent_presentation(segment) and the_quiet_moments_in(segment["details"])]
    assert held == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_motive_is_still_there_where_it_is_true(cohort):
    kept = [segment for segment in _segments(cohort)
            if not is_an_urgent_presentation(segment) and the_quiet_moments_in(segment["details"])]
    assert len(kept) >= WHAT_THE_CENSUS_FOUND[cohort]


def test_a_severe_new_case_referred_urgently_is_an_urgent_presentation():
    assert is_an_urgent_presentation(_segment())


@pytest.mark.parametrize("fields", [
    {"severity": "Moderate"},
    {"expected_outcome": "EMR_DETAIL_CLARIFIED"},
    {"expected_outcome": "ROUTINE_CLINIC_REFERRAL"},
    {"discussion_type": "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"},
])
def test_a_walkthrough_a_routine_referral_or_a_moderate_case_is_not(fields):
    assert not is_an_urgent_presentation(_segment(**fields))


def test_the_quiet_moments_are_the_two_clauses_that_say_nothing_is_happening():
    assert len(THE_QUIET_MOMENTS) == 2
    assert "nothing new" in THE_QUIET_MOMENTS[0]
    assert "quiet hour" in THE_QUIET_MOMENTS[1]


def test_removing_a_quiet_moment_leaves_the_other_motives_reading_on():
    details = f"Persona: {THE_QUIET_MOMENTS[0]}; a relative who kept pushing."
    assert the_clause_removed(details, THE_QUIET_MOMENTS[0]) == "Persona: a relative who kept pushing."
