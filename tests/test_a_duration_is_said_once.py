"""Saying a duration once where a template wrote the onset into it."""

from typing import Any, Dict

from sampling.let_a_duration_be_said_once import (
    the_duration_said_once,
    the_pilot_settled,
    the_summaries_settled,
)


def patient(summary: str, highlight: str = "") -> Dict[str, Any]:
    return {"mrn_no": "PT1",
            "expected_event_timeline": [
                {"event_index": 1, "encounter_summary": summary,
                 "key_highlights": {"note_highlights": [highlight] if highlight else []}}]}


def test_the_doubling_is_undone() -> None:
    assert the_duration_said_once("leg cramps for since this morning, with vomiting") == (
        "leg cramps since this morning, with vomiting")


def test_a_duration_said_properly_is_left_alone() -> None:
    for written in ("chest pain for 3 days", "since this morning", "for overnight monitoring"):
        assert the_duration_said_once(written) == written


def test_a_summary_is_settled() -> None:
    one = patient("loin pain for since this morning")
    assert the_summaries_settled(one) == 1
    assert one["expected_event_timeline"][0]["encounter_summary"] == (
        "loin pain since this morning")


def test_a_highlight_is_settled_with_it() -> None:
    one = patient("loin pain for since this morning", "loin pain for since this morning")
    assert the_summaries_settled(one) == 2


def test_it_settles() -> None:
    one = patient("loin pain for since this morning")
    the_summaries_settled(one)
    assert the_summaries_settled(one) == 0


def test_the_pilot_extract_is_settled_wherever_it_is_written() -> None:
    held = [{"patient": {"expected_event_timeline": [{"encounter_summary": "cramps for since this morning"}]},
             "emr_timeline": [{"note": {"note": {"subjective": "cramps for since this morning"}}}]}]
    settled = the_pilot_settled(held)
    assert "for since" not in str(settled)
    assert settled[0]["emr_timeline"][0]["note"]["note"]["subjective"] == "cramps since this morning"
