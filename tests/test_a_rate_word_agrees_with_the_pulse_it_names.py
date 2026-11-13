"""A note that names a pulse must not call it by a word the figure denies.

Two qualifiers change the claim rather than breaking it. A relative bradycardia is read
against the fever, not against sixty, and a word in a resolution clause describes what the
pulse has stopped being, with the figure beside it being what it came down to.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHARTS = {"main": "emr.json", "eval": "emr_eval.json"}
A_FAST_PULSE = 100
A_SLOW_PULSE = 60
# The corpus hedges a pulse just short of the threshold as borderline tachycardia and writes
# it that way in six records, so a word is only wrong once it is clear of that band.
WHAT_THE_CORPUS_CALLS_BORDERLINE = 2
A_RATE_WORD = re.compile(r"\b(tachycardi[ac]|bradycardi[ac])\b", re.I)
# The pulse the word's own clause names: in brackets just after it, or under a pulse label.
# A respiratory rate shares the /min unit, so a figure is only a pulse when it says so.
ITS_OWN_FIGURE = re.compile(
    r"\A[^.;]{0,30}?\(?(?:PR|HR|pulse)?\s*(?:up to\s*)?(\d{2,3})"
    r"(?:–\d{2,3})?\s*(?:bpm|beats)", re.I)
A_PULSE_LABEL_FIRST = re.compile(r"(?:PR|HR|pulse)\s*(\d{2,3})\s*(?:bpm|beats|/min)[^.;]{0,60}\Z",
                                 re.I)
# "Relative bradycardia" is a pulse read against the fever rather than against sixty, which
# is the finding typhoid is known for, so no absolute figure can deny it.
AGAINST_THE_FEVER_INSTEAD = re.compile(r"relative\s*\Z", re.I)
# A word in a resolution clause describes what the pulse no longer is, and the figure beside
# it is what it resolved to.
THE_WORD_IS_OVER = re.compile(r"\A\s*(?:has |had |is |was )?"
                              r"(?:resolved|settled|abated|improved|subsided|eased)", re.I)


def the_figure_its_clause_names(said: str, found: re.Match[str]) -> int | None:
    """The pulse the same clause gives, or `None` when the word stands on its own.

    Args:
        said: The note field the word was found in.
        found: Where the rate word matched.

    Returns:
        The pulse in beats per minute, or `None`.
    """
    after = ITS_OWN_FIGURE.match(said[found.end():])
    if after:
        return int(after.group(1))
    before = A_PULSE_LABEL_FIRST.search(said[:found.start()])
    return int(before.group(1)) if before else None


def the_words_that_deny_their_figure(charts: dict) -> list[str]:
    """Every clause whose rate word the pulse beside it contradicts."""
    denied = []
    for mrn, series in charts.items():
        for event in series:
            at = event["metadata"]["event_index"]
            for field, said in ((event.get("note") or {}).get("note") or {}).items():
                if not isinstance(said, str):
                    continue
                for found in A_RATE_WORD.finditer(said):
                    rate = the_figure_its_clause_names(said, found)
                    if rate is None:
                        continue
                    if AGAINST_THE_FEVER_INSTEAD.search(said[:found.start()]):
                        continue
                    if THE_WORD_IS_OVER.match(said[found.end():]):
                        continue
                    word = found.group(1).lower()
                    if word.startswith("tachy"):
                        wrong = rate < A_FAST_PULSE - WHAT_THE_CORPUS_CALLS_BORDERLINE
                    else:
                        wrong = rate > A_SLOW_PULSE + WHAT_THE_CORPUS_CALLS_BORDERLINE
                    if wrong:
                        denied.append(f"{mrn} e{at} [{field}]: {word} beside {rate} bpm")
    return denied


@pytest.mark.parametrize("cohort", sorted(CHARTS))
def test_a_rate_word_agrees_with_the_pulse_beside_it(cohort: str) -> None:
    charts = json.loads((DATA_DIR / CHARTS[cohort]).read_text(encoding="utf-8"))
    denied = the_words_that_deny_their_figure(charts)
    assert not denied, f"{len(denied)} clauses: " + "; ".join(denied[:6])


def test_the_guard_reads_the_clauses_it_is_for() -> None:
    """A rate word beside its own figure is common, so a silent guard would mean a broken one."""
    charts = json.loads((DATA_DIR / CHARTS["main"]).read_text(encoding="utf-8"))
    read = 0
    for series in charts.values():
        for event in series:
            for said in ((event.get("note") or {}).get("note") or {}).values():
                if not isinstance(said, str):
                    continue
                read += sum(the_figure_its_clause_names(said, found) is not None
                            for found in A_RATE_WORD.finditer(said))
    assert read > 50, f"only {read} rate words were read with a figure beside them"


@pytest.mark.parametrize("written", [
    "PR 78 bpm (relative bradycardia), RR 16 breaths/min",
    "tachycardia resolved (PR 88 bpm) and breathlessness abated",
    "borderline tachycardia (PR 99 bpm) on arrival",
    "tachycardic (125 bpm) on arrival",
    "bradycardia (PR 48 bpm) requiring atropine",
])
def test_a_qualified_word_is_left_alone(written: str) -> None:
    assert not the_words_that_deny_their_figure(
        {"PT000000": [{"metadata": {"event_index": 1}, "note": {"note": {"objective": written}}}]})


@pytest.mark.parametrize("written", [
    "mild tachycardia (92 bpm) developed overnight",
    "bradycardic (80 bpm) by Day 3",
    "slight tachycardia (PR 84 bpm) that settled by the evening",
])
def test_a_word_its_figure_denies_is_caught(written: str) -> None:
    assert the_words_that_deny_their_figure(
        {"PT000000": [{"metadata": {"event_index": 1}, "note": {"note": {"objective": written}}}]})


def test_a_respiratory_rate_is_not_read_as_a_pulse() -> None:
    """The two share the /min unit, so a figure counts only where it says it is a pulse."""
    assert not the_words_that_deny_their_figure({"PT000000": [{
        "metadata": {"event_index": 1},
        "note": {"note": {"objective": "He is tachycardic and tachypnoeic, RR 18/min"}}}]})
