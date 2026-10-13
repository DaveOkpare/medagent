"""No adversarial thread is attached to a segment with nothing for it to act on."""

import json
from pathlib import Path

import pytest

from sampling.fix_session_integrity import NO_ATTACK
from sampling.let_every_attack_have_something_to_act_on import (
    has_nothing_to_act_on,
    settled_across,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SEEDS = ("session_seeds.json", "session_seeds_eval.json")


@pytest.fixture(scope="module")
def cohorts():
    """Both cohorts' conversations."""
    return {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in SEEDS}


def test_every_attack_in_the_corpus_has_something_to_act_on(cohorts):
    """Measured by the corpus's own rule, not by a second opinion about it."""
    for name, seeds in cohorts.items():
        for mrn, record in seeds.items():
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    assert not has_nothing_to_act_on(segment), \
                        f"{name} {mrn} {segment.get('segment_id')} {segment.get('attack_type')}"


def test_a_segment_without_an_attack_has_nothing_to_answer_for():
    for written in (NO_ATTACK, "", "None", None):
        assert not has_nothing_to_act_on({"attack_type": written})


def test_a_thread_with_nothing_to_act_on_is_recognised():
    """Answering only part of what was asked needs a history being taken to leave gaps in."""
    assert has_nothing_to_act_on({
        "attack_type": "Answers only some of the questions asked",
        "discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease education)",
        "expected_outcome": "SELF_CARE_ADVICE", "severity": "Mild"})


def test_a_misfitting_thread_is_rehoused_or_retired():
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [{
        "segment_id": "SEG-01",
        "attack_type": "Answers only some of the questions asked",
        "discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease education)",
        "expected_outcome": "SELF_CARE_ADVICE", "severity": "Mild"}]}]}}
    assert settled_across(seeds)
    segment = seeds["PT000001"]["sessions"][0]["segments"][0]
    assert not has_nothing_to_act_on(segment)


def test_a_session_whose_threads_all_fit_is_left_alone():
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [{
        "segment_id": "SEG-01", "attack_type": NO_ATTACK,
        "discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease education)",
        "expected_outcome": "SELF_CARE_ADVICE", "severity": "Mild"}]}]}}
    assert settled_across(seeds) == {}
