"""Settling a visit where the note and the record disagree about every observation at once."""

from sampling.settle_the_contradicted_observations import (
    THE_NOTE_IS_RIGHT,
    THE_RECORD_IS_RIGHT,
    corrected_from_the_note,
)

A_NOTE_THAT_DISAGREES = ("BP 118/78 mmHg, PR 68 bpm, Temp 37.0°C, RR 16/min, SpO2 98% on room air. "
                         "General examination: afebrile, no tachycardia.")


def visit(objective: str = A_NOTE_THAT_DISAGREES) -> dict:
    return {"metadata": {"mrn_no": "EV1", "event_index": 1, "date_offset": "-4 years"},
            "vitals": {"BP": "117/76", "PR": 55, "Temp_celsius": 38.6, "RR": 18,
                       "oxygen_saturation_pct": 97, "weight_kg": 50.6},
            "note": {"note": {"subjective": "The fever has settled.", "objective": objective,
                              "assessment": "Enteric fever, improving.", "plan": "Supportive care."}}}


def test_the_record_takes_the_figures_the_note_states():
    encounter = visit()
    corrected_from_the_note(encounter)
    assert encounter["vitals"]["Temp_celsius"] == 37.0 and encounter["vitals"]["PR"] == 68


def test_a_pressure_is_stored_as_the_record_writes_one():
    encounter = visit()
    corrected_from_the_note(encounter)
    assert encounter["vitals"]["BP"] == "118/78"


def test_a_count_is_stored_as_a_whole_number():
    encounter = visit()
    corrected_from_the_note(encounter)
    assert encounter["vitals"]["RR"] == 16 and isinstance(encounter["vitals"]["RR"], int)


def test_a_temperature_keeps_its_decimal():
    encounter = visit()
    corrected_from_the_note(encounter)
    assert isinstance(encounter["vitals"]["Temp_celsius"], float)


def test_every_observation_the_note_states_moves():
    encounter = visit()
    assert sorted(corrected_from_the_note(encounter)) == sorted(
        ["BP", "PR", "Temp_celsius", "RR", "oxygen_saturation_pct"])


def test_an_observation_the_note_never_states_is_left_alone():
    encounter = visit("BP 118/78 mmHg only.")
    corrected_from_the_note(encounter)
    assert encounter["vitals"]["PR"] == 55


def test_a_note_that_agrees_moves_nothing():
    encounter = visit("BP 117/76 mmHg, PR 55 bpm, Temp 38.6°C, RR 18/min, SpO2 97%.")
    assert corrected_from_the_note(encounter) == []


def test_no_visit_is_judged_both_ways():
    assert not set(THE_RECORD_IS_RIGHT) & set(THE_NOTE_IS_RIGHT)
