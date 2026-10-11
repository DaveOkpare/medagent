"""Keeping a record's sense of time to the corpus's own clock."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_the_record_keep_its_own_clock import (
    AND_MOVES_NO_FURTHER_BACK_THAN,
    A_CONVERSATION_IS_WITHIN_DAYS,
    brought_inside_on_its_own,
    dates_taken_out,
    may_move_on_its_own,
    the_conversation_outside_the_window,
    the_shift_that_brings_it_inside,
    without_calendar_dates,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SEEDS = ("session_seeds.json", "session_seeds_eval.json")


def visit(index: int, offset: str, diagnosis: str = "Routine review") -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"objective": "Reviewed."}}}


def session(name: str, offset: str, *linked: int) -> Dict[str, Any]:
    return {"session_id": name, "date_offset": offset,
            "segments": [{"segment_id": "SEG-01", "linked_emr_event_indices": list(linked)}]}


# ---- a calendar date in the prose -----------------------------------------------------------------


def test_a_calendar_date_goes_and_the_day_label_stays() -> None:
    assert without_calendar_dates("Day 1 (08-Sep-2026): afebrile") == "Day 1: afebrile"


def test_a_date_written_with_a_non_breaking_hyphen_goes_too() -> None:
    """Every other date in the corpus is an offset, and these were written with a hyphen the
    viewer's own date check could not see."""
    assert "2026" not in without_calendar_dates("reviewed on 26‑April‑2026")


def test_a_passage_with_no_date_is_returned_untouched() -> None:
    """The tidying below a removal would otherwise reformat a thousand passages it was not about."""
    written = "Observations  were  stable   throughout ."
    assert without_calendar_dates(written) == written


def test_a_note_whose_dates_go_is_counted() -> None:
    encounters = [visit(1, "-2 months")]
    encounters[0]["note"]["note"]["objective"] = "Seen on 08-Sep-2026, afebrile."
    assert dates_taken_out(encounters) == 1


# ---- shifting a whole record ----------------------------------------------------------------------


def test_a_record_inside_the_window_does_not_move() -> None:
    assert the_shift_that_brings_it_inside([visit(1, "-10 months")],
                                           {"sessions": [session("S-001", "-9 months")]}) == 0.0


def test_a_record_that_cannot_move_without_reaching_the_future_stays() -> None:
    """Shifting a record whose most recent visit is last week would date it after today."""
    encounters = [visit(1, "-40 months"), visit(2, "-7 days")]
    record = {"sessions": [session("S-001", "-39 months")]}
    assert the_shift_that_brings_it_inside(encounters, record) == 0.0


# ---- moving one stray conversation ----------------------------------------------------------------


def test_the_one_conversation_outside_the_window_is_found() -> None:
    record = {"sessions": [session("S-001", "-39 months"), session("S-002", "-12 months")]}
    assert the_conversation_outside_the_window(record)["session_id"] == "S-001"


def test_a_record_with_two_conversations_outside_the_window_is_left_to_the_shift() -> None:
    """Moving them one at a time would lose the gap between them, which the shift keeps."""
    record = {"sessions": [session("S-001", "-39 months"), session("S-002", "-30 months")]}
    assert the_conversation_outside_the_window(record) is None


def test_a_record_wholly_inside_the_window_has_none() -> None:
    assert the_conversation_outside_the_window({"sessions": [session("S-001", "-9 months")]}) is None


def test_a_stray_conversation_moves_to_the_edge_of_the_window() -> None:
    patient: Dict[str, Any] = {"mrn_no": "PT1"}
    encounters = [visit(1, "-40 months"), visit(2, "-7 days")]
    record = {"sessions": [session("S-001", "-39 months", 1), session("S-002", "-12 months")]}
    assert brought_inside_on_its_own(patient, encounters, record) == 1
    moved = parse_date_offset_days_ago(record["sessions"][0]["date_offset"])
    assert moved == AND_MOVES_NO_FURTHER_BACK_THAN
    assert moved <= A_CONVERSATION_IS_WITHIN_DAYS


def test_a_move_onto_a_conversation_already_at_the_edge_is_refused() -> None:
    """It has to keep its place in the order, and the edge of the window is one place. Where
    another conversation already sits at or beyond it, moving this one there would put the two
    of them in the wrong order or on the same day."""
    record = {"sessions": [session("S-001", "-39 months"), session("S-002", "-700 days")]}
    assert not may_move_on_its_own(record["sessions"][0], record, [])


def test_a_later_conversation_well_inside_the_window_does_not_block_the_move() -> None:
    record = {"sessions": [session("S-001", "-39 months"), session("S-002", "-3 months")]}
    assert may_move_on_its_own(record["sessions"][0], record, [])


def test_a_move_that_would_strand_the_visit_it_is_about_is_refused() -> None:
    """A conversation revisiting an acute illness from years earlier is a worse thing to say
    than one dated five years ago."""
    record = {"sessions": [session("S-001", "-39 months", 1)]}
    assert not may_move_on_its_own(record["sessions"][0], record, [visit(1, "-10 years")])


def test_a_record_the_shift_can_settle_is_left_to_the_shift() -> None:
    patient: Dict[str, Any] = {"mrn_no": "PT1"}
    encounters = [visit(1, "-40 months")]
    record = {"sessions": [session("S-001", "-39 months")]}
    assert brought_inside_on_its_own(patient, encounters, record) == 0


# ---- the invariant, asserted against the stored cohorts -------------------------------------------


@pytest.mark.parametrize("name", SEEDS)
def test_every_conversation_sits_inside_the_window(name: str) -> None:
    seeds = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    for mrn, record in seeds.items():
        for held in record.get("sessions") or []:
            when = parse_date_offset_days_ago(str(held.get("date_offset") or ""))
            assert when is None or when <= A_CONVERSATION_IS_WITHIN_DAYS, \
                f"{mrn} {held.get('session_id')} is {when} days back"
