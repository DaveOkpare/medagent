"""No two visits of one patient share a summary word for word."""

import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_no_two_visits_read_word_for_word import (
    THE_ORDINALS,
    as_a_list,
    settled,
    the_sentence_for,
    what_was_measured_at,
)

A_NOTE = {"objective": "Blood pressure 110/68 mmHg, weight 38.3 kg, temperature 37.0 °C."}


def test_the_measurements_are_read_out_of_the_note():
    assert what_was_measured_at(A_NOTE) == ["blood pressure 110/68 mmHg", "weight 38.3 kg",
                                            "temperature 37.0 °C"]


def test_a_note_with_nothing_measured_yields_nothing():
    assert what_was_measured_at({"objective": "Examination unremarkable."}) == []


def test_several_measurements_read_as_a_person_would_say_them():
    assert as_a_list(["a"]) == "a"
    assert as_a_list(["a", "b", "c"]) == "a, b and c"


def test_the_sentence_names_which_episode_it_is():
    assert the_sentence_for(1, A_NOTE).startswith("This was the second such episode recorded, with")
    assert the_sentence_for(2, {}) == "This was the third such episode recorded."
    assert the_sentence_for(len(THE_ORDINALS), A_NOTE) is None


def test_the_first_visit_keeps_its_summary_and_the_second_does_not():
    summary = "Innocent was seen in clinic with itching between the toes."
    patient = {"mrn_no": "PT000001",
               "expected_event_timeline": [{"event_index": 1, "encounter_summary": summary},
                                           {"event_index": 8, "encounter_summary": summary}]}
    encounters = [{"metadata": {"event_index": 8}, "note": {"note": A_NOTE}}]
    seeds = {"sessions": [{"segments": [{"details": f'Back then: "{summary}"'}]}]}
    assert settled(patient, encounters, seeds)
    first, second = patient["expected_event_timeline"]
    assert first["encounter_summary"] == summary
    assert second["encounter_summary"].startswith(summary)
    assert "second such episode" in second["encounter_summary"]
    assert settled(patient, encounters, seeds) == {}


def test_no_patient_in_the_corpus_has_two_visits_reading_alike():
    for name in ("patients.json", "patient_eval.json"):
        for patient in read(ROOT / "src" / "data" / name):
            said = collections.Counter(
                str(entry.get("encounter_summary") or "")
                for entry in patient.get("expected_event_timeline") or []
                if entry.get("encounter_summary"))
            repeated = [text for text, times in said.items() if times > 1]
            assert not repeated, f"{patient['mrn_no']}: {repeated[0][:60]}"
