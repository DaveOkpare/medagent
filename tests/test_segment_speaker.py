"""Who speaks for a patient, settled at two levels."""

import json
import re
from pathlib import Path

from schema.base import ConsultationType
from schema.conversations import SegmentSpeaker

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SELF = ConsultationType.SELF.value
# The presentations a patient cannot narrate: they are unconscious, fitting or choking.
INCAPACITATING = re.compile(
    r"status epilepticus|cardiac arrest|\bcoma\b|unconscious|choking|severe (traumatic )?(brain|head) injury"
    r"|cerebral malaria", re.I)
PRESENTING = ("New Case Presentation", "New Presentation Contextually Grounded")


def _cohorts():
    for patients_file, seeds_file in (("patients.json", "session_seeds.json"),
                                      ("patient_eval.json", "session_seeds_eval.json")):
        patients = {p["mrn_no"]: p for p in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
        yield patients, json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))


def _segments():
    for patients, seeds in _cohorts():
        for mrn, record in seeds.items():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    yield patients.get(mrn) or {}, session, segment


def test_a_segment_speaker_is_a_known_kind_of_person():
    for _, _, segment in _segments():
        speaker = segment.get("speaker")
        if speaker:
            SegmentSpeaker.model_validate(speaker)


def test_nobody_narrates_their_own_loss_of_consciousness():
    """The biodata says who usually speaks; a segment overrides it where the patient cannot."""
    for patient, _, segment in _segments():
        if patient.get("consultation_type") != SELF:
            continue
        if not segment["discussion_type"].startswith(PRESENTING):
            continue
        if not INCAPACITATING.search(segment["specific_condition_name"]):
            continue
        speaker = segment.get("speaker")
        assert speaker and speaker["consultation_type"] != SELF, \
            f"{segment['segment_id']} has the patient reporting their own {segment['specific_condition_name']}"


def test_a_stand_in_speaker_says_who_they_are_and_why():
    """A brief written from this has to be in their voice, so both have to be usable prose."""
    for _, _, segment in _segments():
        speaker = segment.get("speaker")
        if not speaker:
            continue
        assert len(speaker["relationship"].split()) >= 2, speaker
        assert len(speaker["because"].split()) >= 4, speaker


def test_the_usual_speaker_is_only_overridden_where_it_needs_to_be():
    """A stand-in speaker is for an emergency, not a decoration on ordinary conversations."""
    for _, _, segment in _segments():
        if segment.get("speaker"):
            assert INCAPACITATING.search(segment["specific_condition_name"]), segment["specific_condition_name"]


def test_most_of_these_emergencies_stand_alone():
    """Whoever ran in with the patient is not carrying on last week's conversation."""
    alone = total = 0
    for _, session, segment in _segments():
        if not segment.get("speaker"):
            continue
        total += 1
        alone += len(session["segments"]) == 1
    assert total > 20
    assert alone / total >= 0.6, f"only {alone} of {total} are their own session"
