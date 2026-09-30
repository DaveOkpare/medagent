"""Tidying a written note, and writing in a pregnancy the visit did not mention."""

from collections import Counter

from sampling.note_the_pregnancy import _add_sentence, note_pregnancies
from sampling.tidy_written_notes import without_stutters


def test_a_word_written_three_times_is_written_once():
    assert without_stutters("consult for definitive definitive definitive therapy") == \
        "consult for definitive therapy"


def test_a_two_letter_stutter_is_tidied_too():
    assert without_stutters("swelling in in the left leg") == "swelling in the left leg"


def test_the_worms_own_name_survives():
    assert without_stutters("Loa loa microfilariae seen") == "Loa loa microfilariae seen"


def test_a_word_this_corpus_repeats_on_purpose_survives():
    assert without_stutters("she eats small small") == "she eats small small"


def test_two_numbers_are_not_read_as_one_stuttered():
    assert without_stutters("call 555 555") == "call 555 555"


def test_a_word_ending_one_line_and_opening_the_next_is_a_layout():
    assert without_stutters("Day\nDay") == "Day\nDay"


def _event(index: int, note: dict) -> dict:
    return {"metadata": {"event_index": index, "diagnoses": [{"name": "Malaria", "icd10_code": "B50.9"}]},
            "note": {"note": note}}


def test_the_pregnancy_reaches_the_diagnoses_the_history_and_the_plan():
    event = _event(1, {"subjective": "She arrived by ambulance.", "plan": "Admit for observation."})
    assert note_pregnancies([event], {1: 27}, Counter()) == 1
    assert "27 weeks' gestation" in event["metadata"]["diagnoses"][-1]["name"]
    assert "27 weeks pregnant" in event["note"]["note"]["subjective"]
    assert "Obstetric review" in event["note"]["note"]["plan"]


def test_a_visit_outside_a_pregnancy_is_left_alone():
    event = _event(2, {"subjective": "She arrived by ambulance."})
    assert note_pregnancies([event], {1: 27}, Counter()) == 0
    assert len(event["metadata"]["diagnoses"]) == 1


def test_a_sentence_goes_into_the_first_field_the_note_actually_wrote():
    event = _event(1, {"subjective": "", "interval_history": "Seen last month."})
    _add_sentence(event, ("subjective", "interval_history"), "She is 20 weeks pregnant.")
    assert event["note"]["note"]["interval_history"].endswith("She is 20 weeks pregnant.")
