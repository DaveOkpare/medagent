"""Telling a discharge summary from a note that was left unwritten."""

from typing import Any, Dict

from sampling.let_the_note_say_what_the_visit_found import (
    A_DISCHARGE_SUMMARY_INSTEAD_HOLDS,
    WHAT_THE_VISIT_FOUND,
    counted_across,
    filled_in,
    is_a_discharge_summary,
    says_nothing_it_found,
)


def a_discharge_summary(**overrides: Any) -> Dict[str, Any]:
    note = {field: "written" for field in A_DISCHARGE_SUMMARY_INSTEAD_HOLDS}
    note.update(overrides)
    return note


def test_a_discharge_summary_has_no_assessment_and_that_is_correct() -> None:
    note = a_discharge_summary()
    assert is_a_discharge_summary(note)
    assert not says_nothing_it_found(note)


def test_a_discharge_summary_missing_one_field_is_not_one() -> None:
    note = a_discharge_summary()
    del note["hospital_course_narrative"]
    assert not is_a_discharge_summary(note)


def test_a_soap_note_with_an_empty_assessment_says_nothing_it_found() -> None:
    assert says_nothing_it_found({"subjective": "x", "objective": "y", "assessment": "",
                                  "plan": ""})


def test_a_soap_note_with_an_assessment_is_complete() -> None:
    assert not says_nothing_it_found({"subjective": "x", "assessment": "Malaria.", "plan": "z"})


def test_whitespace_is_not_an_assessment() -> None:
    assert says_nothing_it_found({"assessment": "   \n ", "plan": ""})


def test_a_note_with_no_assessment_field_at_all_is_not_judged() -> None:
    assert not says_nothing_it_found({"subjective": "x", "objective": "y"})


def test_the_blank_fields_are_written_and_the_written_ones_left() -> None:
    note = {"subjective": "x", "objective": "y", "assessment": "", "plan": "Already here."}
    assert filled_in(note) == 1
    assert note["assessment"] == WHAT_THE_VISIT_FOUND["assessment"]
    assert note["plan"] == "Already here."


def test_filling_in_twice_writes_nothing_the_second_time() -> None:
    note = {"assessment": "", "plan": ""}
    assert filled_in(note) == 2
    assert filled_in(note) == 0


def test_the_assessment_names_the_renal_failure_no_visit_coded() -> None:
    assessment = WHAT_THE_VISIT_FOUND["assessment"]
    assert "renal failure" in assessment
    assert "Helicobacter pylori" in assessment
    assert "non-steroidal" in assessment


def test_the_plan_does_what_a_renal_failure_obliges() -> None:
    plan = WHAT_THE_VISIT_FOUND["plan"]
    assert "no non-steroidal anti-inflammatory is to be given again" in plan
    assert "renal clinic" in plan
    assert "endoscopy" in plan


def test_the_corpus_holds_no_unwritten_note_any_more() -> None:
    counted = counted_across(("emr.json", "emr_eval.json"))
    assert counted["notes that should hold an assessment and hold none"] == 0
    assert counted["discharge summaries, complete in their own shape"] > 900
