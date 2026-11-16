"""A note breaks its lines where it means to, rather than printing the escape for a newline.

Covers `let_a_note_break_its_lines_where_it_means_to`: the census of the class, the guard that
nothing but the break changed, and the corpus read back for any that is left.
"""

import functools
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_note_break_its_lines_where_it_means_to import (
    ACROSS_RECORDS,
    CHART_FILES,
    IN_FIELDS,
    LITERAL_NEWLINES,
    OF_THOSE_AFTER_A_SENTENCE_ENDS,
    OF_THOSE_BEFORE_ANOTHER_OF_THE_SAME,
    OF_THOSE_BEFORE_A_BULLET,
    OF_THOSE_BEFORE_A_CAPITAL,
    OF_THOSE_BEFORE_A_DAY_OF_THE_STAY,
    OF_THOSE_BEFORE_A_LETTERED_SUB_ITEM,
    OF_THOSE_BEFORE_A_NUMBERED_ITEM,
    OF_THOSE_BEFORE_A_WARD_CLOCK_TIME,
    OF_THOSE_BEFORE_INDENTED_SPACE,
    THE_ESCAPE,
    nothing_but_the_break_changed,
    the_breaks_written,
    the_lines_broken,
)


@functools.lru_cache(maxsize=2)
def the_charts(cohort):
    return read(ROOT / "src" / "data" / CHART_FILES[cohort])


def every_note_field():
    """Each note field of either cohort, with the record it belongs to."""
    for cohort in CHART_FILES:
        for mrn, events in the_charts(cohort).items():
            for event in events:
                for field, text in ((event.get("note") or {}).get("note") or {}).items():
                    if isinstance(text, str):
                        yield cohort, mrn, (event.get("metadata") or {}).get("event_index"), \
                            field, text


# ==========================================================================
# THE CORPUS, READ BACK
# ==========================================================================

def test_no_note_field_prints_the_escape_for_a_newline():
    printing = [(cohort, mrn, at, field) for cohort, mrn, at, field, text in every_note_field()
                if THE_ESCAPE in text]
    assert printing == []


def test_the_notes_still_break_their_lines():
    """A repair that dropped the break instead of writing it would leave none behind."""
    breaking = sum(text.count("\n") for *_rest, text in every_note_field())
    assert breaking >= LITERAL_NEWLINES


def test_the_census_of_what_followed_each_adds_up():
    assert (OF_THOSE_BEFORE_A_NUMBERED_ITEM
            + OF_THOSE_BEFORE_A_DAY_OF_THE_STAY
            + OF_THOSE_BEFORE_A_LETTERED_SUB_ITEM
            + OF_THOSE_BEFORE_ANOTHER_OF_THE_SAME
            + OF_THOSE_BEFORE_A_BULLET
            + OF_THOSE_BEFORE_A_WARD_CLOCK_TIME
            + OF_THOSE_BEFORE_A_CAPITAL
            + OF_THOSE_BEFORE_INDENTED_SPACE == LITERAL_NEWLINES)
    assert OF_THOSE_AFTER_A_SENTENCE_ENDS < LITERAL_NEWLINES
    assert ACROSS_RECORDS > 0 and IN_FIELDS == 8


def test_the_repair_changed_nothing_but_the_break():
    """Read against the committed state: every field is the old one with the escape replaced."""
    import json
    for cohort, name in CHART_FILES.items():
        was = json.loads(subprocess.run(["git", "show", f"HEAD:src/data/{name}"],
                                        capture_output=True, cwd=ROOT).stdout)
        now = the_charts(cohort)
        assert set(was) == set(now)
        for mrn in was:
            for before, after in zip(was[mrn], now[mrn]):
                old = ((before.get("note") or {}).get("note") or {})
                new = ((after.get("note") or {}).get("note") or {})
                assert set(old) == set(new), mrn
                for field, text in old.items():
                    if not isinstance(text, str):
                        continue
                    assert nothing_but_the_break_changed(text, new[field]), f"{mrn} {field}"


# ==========================================================================
# WHAT THE GUARD ACCEPTS AND REFUSES
# ==========================================================================

@pytest.mark.parametrize("written, broken", [
    ("one." + THE_ESCAPE + "2. two", "one.\n2. two"),
    (THE_ESCAPE + THE_ESCAPE + "Day 2", "\n\nDay 2"),
    ("nothing to break", "nothing to break"),
    ("", ""),
])
def test_the_escape_is_written_as_the_break_it_stands_for(written, broken):
    assert the_lines_broken(written) == broken


def test_a_rewrite_that_keeps_every_figure_is_accepted():
    written = "Weight 70.0 kg." + THE_ESCAPE + "2. Glucose 5.4 mmol/L."
    assert nothing_but_the_break_changed(written, the_lines_broken(written))


def test_a_rewrite_that_loses_a_figure_is_refused():
    written = "Weight 70.0 kg." + THE_ESCAPE + "2. Glucose 5.4 mmol/L."
    assert not nothing_but_the_break_changed(written, "Weight 70.0 kg.\n2. Glucose mmol/L.")


def test_a_rewrite_that_changes_a_word_is_refused():
    written = "Afebrile." + THE_ESCAPE + "2. Settled."
    assert not nothing_but_the_break_changed(written, "Febrile.\n2. Settled.")


def test_a_field_whose_rewrite_would_lose_a_figure_raises():
    """The pass checks each field before writing it, so a lossy replace cannot land."""
    event = {"metadata": {"mrn_no": "PT000000", "event_index": 1},
             "note": {"note": {"plan": "Dose 5.0 mg." + THE_ESCAPE + "2. Review."}}}
    assert the_breaks_written(event) == (1, 1)
    assert event["note"]["note"]["plan"] == "Dose 5.0 mg.\n2. Review."


def test_a_note_holding_no_escape_is_left_alone():
    event = {"metadata": {"mrn_no": "PT000000", "event_index": 1},
             "note": {"note": {"plan": "Dose 5.0 mg.\n2. Review."}}}
    assert the_breaks_written(event) == (0, 0)
