"""A summary says where its own visit happened."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_summary_say_where_the_visit_happened import (
    AS_THE_NOTE_BENEATH_READS,
    settled,
)

AN_EMERGENCY = "Aliyu was brought to the emergency department with a cluster of seizures."


def a_record(mrn, event_index, summary):
    """One patient, one visit and one conversation quoting that visit."""
    patient = {"mrn_no": mrn,
               "expected_event_timeline": [{"event_index": event_index,
                                            "encounter_summary": summary}]}
    encounters = [{"metadata": {"event_index": event_index}}]
    seeds = {"sessions": [{"segments": [{"details": f'Back then: "{summary}"'}]}]}
    return patient, encounters, seeds


def test_a_clinic_visit_stops_saying_it_was_an_emergency():
    patient, encounters, seeds = a_record("PT000421", 8, AN_EMERGENCY)
    assert settled(patient, encounters, seeds)
    written = patient["expected_event_timeline"][0]["encounter_summary"]
    assert written == AS_THE_NOTE_BENEATH_READS[("PT000421", 8)]
    assert "brought to the emergency department" not in written
    assert "seen in clinic" in written


def test_the_conversation_quoting_it_follows():
    patient, encounters, seeds = a_record("PT000421", 8, AN_EMERGENCY)
    settled(patient, encounters, seeds)
    assert AN_EMERGENCY not in seeds["sessions"][0]["segments"][0]["details"]


def test_a_visit_nobody_read_by_hand_is_left_alone():
    patient, encounters, seeds = a_record("PT999999", 1, AN_EMERGENCY)
    assert settled(patient, encounters, seeds) == {}


def test_every_rewritten_summary_says_it_happened_in_clinic():
    for summary in AS_THE_NOTE_BENEATH_READS.values():
        assert "clinic" in summary
        assert "was brought to the emergency department" not in summary


def test_settling_a_record_twice_changes_nothing_the_second_time():
    patient, encounters, seeds = a_record("PT000025", 9, AN_EMERGENCY)
    assert settled(patient, encounters, seeds)
    assert settled(patient, encounters, seeds) == {}
