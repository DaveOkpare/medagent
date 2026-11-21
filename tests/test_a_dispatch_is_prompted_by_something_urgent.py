"""No emergency dispatch says it was prompted by a quiet moment.

Covers `let_a_dispatch_be_prompted_by_something_urgent`. The eight motives an emergency can
survive are left wherever they fall, which is most of them.
"""

import sys
from pathlib import Path
from typing import Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
import data.presentation_axes as axes
from data.presentation_axes import WHAT_PROMPTED_TODAY
from sampling.let_a_dispatch_be_prompted_by_something_urgent import (
    A_DISPATCH, SEED_FILES, WHAT_AN_EMERGENCY_DENIES, WHAT_THE_CENSUS_FOUND,
    the_clause_removed, what_an_emergency_denies_in)

THE_SEEDS = {cohort: read(DATA_DIR / name) for cohort, name in SEED_FILES.items()}
# One fewer on the train side: PT000664's severe malaria is a question about the medicine she is
# taking rather than a presentation of the illness, and this corpus ends none of its two hundred
# and forty-eight questions about an emergency-floor illness in an ambulance.
# Two fewer train dispatches: `let_a_presentation_not_outrank_its_condition` graded PT000071's sinusitis and
# PT000129's weight loss at their condition's ceiling of Severe, an urgent referral.
DISPATCHES = {"train": 485, "eval": 192}


def every_dispatch(cohort: str) -> Iterator[Tuple[str, str, str, str]]:
    """Every segment of one cohort that ends in an ambulance, with its brief."""
    for mrn, record in THE_SEEDS[cohort].items():
        for sitting in record.get("sessions") or []:
            for segment in sitting.get("segments") or []:
                if segment.get("expected_outcome") == A_DISPATCH:
                    yield (mrn, str(sitting.get("session_id")), str(segment.get("segment_id")),
                           str(segment.get("details") or ""))


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_the_audit_reads_the_dispatches_rather_than_finding_none(cohort: str) -> None:
    assert sum(1 for _ in every_dispatch(cohort)) == DISPATCHES[cohort]


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_no_dispatch_says_nothing_urgent_brought_them(cohort: str) -> None:
    """The invariant. A segment ending with an ambulance did not begin with nothing new."""
    denied = [f"{mrn} {session}/{segment}" for mrn, session, segment, details
              in every_dispatch(cohort) if what_an_emergency_denies_in(details)]
    assert not denied, denied[:5]


@pytest.mark.parametrize("cohort", sorted(SEED_FILES))
def test_the_motives_an_emergency_survives_are_left_where_they_fall(cohort: str) -> None:
    """Eight of the ten still appear on dispatches, which is the point of naming only two."""
    surviving = {motive for motive in WHAT_PROMPTED_TODAY
                 if motive not in WHAT_AN_EMERGENCY_DENIES
                 and any(motive in details for *_r, details in every_dispatch(cohort))}
    assert len(surviving) >= 6, sorted(surviving)


def every_motive_the_corpus_draws() -> set:
    """Every reason for coming in today that the generator can write.

    The shared pool is only part of it: a patient's work, the cost of their last refill, their
    faith and the distance to the facility each widen it, and two of the motives named below are
    drawn from the work pool rather than the shared one.
    """
    found = set()
    for name in dir(axes):
        held = getattr(axes, name)
        pools = [held] if isinstance(held, tuple) else (
            list(held.values()) if isinstance(held, dict) else [])
        for pool in pools:
            if isinstance(pool, tuple):
                found |= {said for said in pool if isinstance(said, str)
                          and said.startswith("what brought them here today is")}
    return found


def test_every_urgency_denying_motive_is_one_the_corpus_itself_writes() -> None:
    """A sweep may only name motives the generator draws, never a phrasing of its own."""
    drawn = every_motive_the_corpus_draws()
    for motive in WHAT_AN_EMERGENCY_DENIES:
        assert motive in drawn, f"{motive!r} is not a motive the corpus draws"


def test_the_named_motives_are_the_eight_the_census_was_taken_on() -> None:
    assert len(WHAT_AN_EMERGENCY_DENIES) == 8
    assert WHAT_THE_CENSUS_FOUND == {"train": 135, "eval": 70}


@pytest.mark.parametrize("said, wanted", [
    ("one; two; three", "one; three"),
    ("two; three", "three"),
    ("one; two", "one"),
    ("one; three", "one; three"),
])
def test_a_clause_is_taken_out_with_one_separator(said: str, wanted: str) -> None:
    assert the_clause_removed(said, "two") == wanted


def test_a_brief_holding_no_such_clause_is_left_alone() -> None:
    assert the_clause_removed("one; three", "two") == "one; three"
