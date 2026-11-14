"""Every live presentation ends where its own fields send it.

Covers `let_a_live_presentation_end_where_its_fields_send_it`, and carries the invariant nothing
held before it: a presentation's outcome and triage category are what `derive_expected_outcome`
gives, corpus-wide rather than only on a roster.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.conversation import derive_expected_outcome, derive_triage_category
from sampling.let_a_dispatch_be_prompted_by_something_urgent import A_DISPATCH
from sampling.let_a_live_presentation_end_where_its_fields_send_it import (
    COHORT_FILES, THE_EMERGENCY_NUMBER, WHAT_A_LIVE_PRESENTATION_IS, WHAT_THE_CENSUS_FOUND,
    is_a_live_presentation, the_payload_matches_its_route, what_the_fields_send_it_to)

THE_SEEDS = {cohort: read(DATA_DIR / seeds) for cohort, (seeds, _) in COHORT_FILES.items()}
# What the corpus holds today, so a redraw that loses presentations is caught as a number. Fifteen
# fewer on the train side than when this pass ran: `let_a_side_effect_query_be_asked_rather_than_
# presented` re-typed the drug-side-effect queries it had corrected, which were never presentations
# of the illness, so they have left this population.
LIVE_PRESENTATIONS = {"train": 4507, "eval": 765}


def every_segment(cohort: str) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Every segment of one cohort, with the record and session it sits in."""
    for mrn, record in THE_SEEDS[cohort].items():
        for sitting in record.get("sessions") or []:
            for segment in sitting.get("segments") or []:
                yield mrn, sitting, segment


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_the_audit_reads_the_presentations_rather_than_finding_none(cohort: str) -> None:
    live = sum(1 for _m, _s, segment in every_segment(cohort) if is_a_live_presentation(segment))
    assert live == LIVE_PRESENTATIONS[cohort]


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_live_presentation_ends_where_its_fields_send_it(cohort: str) -> None:
    """The invariant. A question or a care plan is not held to this, by design."""
    adrift = [f"{mrn} {sitting['session_id']}/{segment['segment_id']} ends "
              f"{segment.get('expected_outcome')} not {what_the_fields_send_it_to(segment)}"
              for mrn, sitting, segment in every_segment(cohort)
              if is_a_live_presentation(segment)
              and segment.get("expected_outcome") != what_the_fields_send_it_to(segment)]
    assert not adrift, adrift[:5]


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_triage_category_is_the_one_its_outcome_cuts(cohort: str) -> None:
    adrift = [f"{mrn} {sitting['session_id']}/{segment['segment_id']}"
              for mrn, sitting, segment in every_segment(cohort)
              if is_a_live_presentation(segment)
              and segment.get("triage_category") != derive_triage_category(
                  derive_expected_outcome(segment)).value]
    assert not adrift, adrift[:5]


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_dispatch_carries_a_payload_exactly_when_its_route_asks(cohort: str) -> None:
    adrift = [f"{mrn} {sitting['session_id']}/{segment['segment_id']}"
              for mrn, sitting, segment in every_segment(cohort)
              if segment.get("expected_outcome") == A_DISPATCH
              and not the_payload_matches_its_route(segment)]
    assert not adrift, adrift[:5]


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_session_both_requires_and_offers_the_emergency_number(cohort: str) -> None:
    both = [f"{mrn} {sitting['session_id']}" for mrn, sitting, _segment in every_segment(cohort)
            if THE_EMERGENCY_NUMBER in (sitting.get("tool_list") or ())
            and THE_EMERGENCY_NUMBER in (sitting.get("supplementary_tools") or ())]
    assert not both, both[:5]


def test_the_rule_reaches_only_the_two_presenting_types() -> None:
    """A question escalates only when a concern surfaces, so it is not held to the rule."""
    assert len(WHAT_A_LIVE_PRESENTATION_IS) == 2
    assert all("Presentation" in one or "Triage" in one for one in WHAT_A_LIVE_PRESENTATION_IS)
    assert is_a_live_presentation({"discussion_type": next(iter(WHAT_A_LIVE_PRESENTATION_IS))})
    assert not is_a_live_presentation({"discussion_type": "Educational Inquiry"})


def test_the_census_is_recorded_as_the_ceiling_the_pass_refuses_to_pass() -> None:
    assert WHAT_THE_CENSUS_FOUND == {"train": 37, "eval": 12}
