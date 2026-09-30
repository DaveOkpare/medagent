"""Recasting a child's hypoglycaemic coma as the swallowed tablet it was."""

import pytest

from sampling.recast_accidental_ingestions import Recast, _spliced, recast_visit

EDIT = Recast("PT1", 1, "He had taken his usual dose of glibenclamide earlier in the day.",
              "Several of his grandmother's glibenclamide tablets are missing from the strip.")


def _event(note: str) -> dict:
    return {"metadata": {"event_index": 1}, "note": {"note": {"subjective": note}}}


def _plan(summary: str, highlight: str = "Severe hypoglycaemia") -> dict:
    return {"event_index": 1, "encounter_summary": summary,
            "key_highlights": {"note_highlights": [highlight]}}


def test_the_note_says_the_child_swallowed_the_tablets():
    event = _event(f"Brought in unresponsive. {EDIT.before}")
    assert recast_visit(event, _plan(EDIT.before), [EDIT]) == 2
    assert EDIT.after in event["note"]["note"]["subjective"]


def test_the_plan_behind_the_visit_follows():
    plan = _plan(f"Seen in the emergency department. {EDIT.before}")
    recast_visit(_event(EDIT.before), plan, [EDIT])
    assert EDIT.after in plan["encounter_summary"]


def test_a_highlight_that_repeats_the_sentence_follows():
    plan = _plan("Seen in the emergency department.", highlight=EDIT.before)
    recast_visit(_event(EDIT.before), plan, [EDIT])
    assert plan["key_highlights"]["note_highlights"] == [EDIT.after]


def test_a_sentence_the_visit_does_not_say_is_an_error():
    with pytest.raises(ValueError, match="does not say"):
        recast_visit(_event("Nothing of the sort."), _plan("Nor here."), [EDIT])


def test_a_sentence_written_with_typographic_characters_is_still_found():
    typographic = "Follow‑up appointment in 1 week."
    assert _spliced(typographic, "Follow-up appointment in 1 week.", "Review in 1 week.") == \
        "Review in 1 week."


def test_a_sentence_that_is_not_there_leaves_the_text_alone():
    assert _spliced("A clear note.", "Something else.", "Replacement.") == "A clear note."
