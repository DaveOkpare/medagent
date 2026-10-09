"""Telling a finding a record reports from one it rules out."""

import re

import pytest

from sampling.what_the_record_denies import RULED_OUT, reported_in, reports_it

A_BLEED = re.compile(r"bleed|melaena|haemorrhage", re.I)
SOME_OEDEMA = re.compile(r"\b(?:o?edema|o?edematous)\b", re.I)


@pytest.mark.parametrize("written", [
    "no melaena, no haematemesis, no bleeding",
    "denies bleeding",
    "CT head shows no haemorrhage, infarct or mass effect",
    "held for anaemia, with no sign of ongoing bleeding or infection",
    "negative for bleeding",
    "resolved bleeding, no further episodes",
])
def test_a_denied_finding_is_not_reported(written: str) -> None:
    assert not reported_in(written, A_BLEED)


@pytest.mark.parametrize("written", [
    "Bleeding peptic ulcer disease",
    "decompensated cirrhosis with variceal haemorrhage",
    "melaena for two days",
])
def test_a_finding_the_record_states_is_reported(written: str) -> None:
    assert reported_in(written, A_BLEED)


def test_a_hyphen_does_not_break_a_denial() -> None:
    """The corpus writes its qualifiers with a non-breaking hyphen, which still joins two words."""
    assert not reported_in("No lower‑extremity oedema on inspection", SOME_OEDEMA)
    assert not reported_in("No lower-extremity oedema on inspection", SOME_OEDEMA)


def test_a_denial_of_one_finding_leaves_another_reported() -> None:
    assert reported_in("No peripheral oedema. Gross ascites with pitting oedema of the sacrum.",
                       SOME_OEDEMA)


def test_a_denial_too_far_back_does_not_reach() -> None:
    """Four words is as far as a denial carries; a new clause is a new claim."""
    assert reports_it("no fever, and on examination there was gross pitting oedema", 60)


def test_a_denial_after_the_finding_is_not_this_module_s_business() -> None:
    """Only the words in front of a finding are read. A record that reports a finding and then
    follows it to its resolution has reported it, and whether that still matters belongs to
    whichever sweep is reading the record rather than here."""
    assert reported_in("the bleeding has resolved", A_BLEED)


def test_nothing_before_a_finding_is_not_a_denial() -> None:
    assert reports_it("oedema", 0)


def test_an_empty_passage_reports_nothing() -> None:
    assert not reported_in("", A_BLEED)


def test_the_denial_pattern_anchors_to_the_end() -> None:
    """A denial only counts where it runs up to the finding, not anywhere in the passage."""
    assert RULED_OUT.search("no ") is not None
    assert RULED_OUT.search("no oedema, but then ") is None
