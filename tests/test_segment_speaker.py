"""Who speaks for a patient, settled at two levels."""

from pathlib import Path

from clinical_rules import INCAPACITATING_PRESENTATIONS as INCAPACITATING
from data.corpus_files import read
from sampling.let_somebody_present_who_can_speak import (
    NOBODY_TYPES_THROUGH,
    dispatched_as_unconscious,
    the_stay_it_is_held_during,
    the_stays_nobody_types_through,
)
from schema.base import ConsultationType
from schema.conversations import SegmentSpeaker

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SELF = ConsultationType.SELF.value
PRESENTING = ("New Case Presentation", "New Presentation Contextually Grounded")


def _cohorts():
    for patients_file, seeds_file in (("patients.json", "session_seeds.json"),
                                      ("patient_eval.json", "session_seeds_eval.json")):
        patients = {p["mrn_no"]: p for p in read(DATA_DIR / patients_file)}
        yield patients, read(DATA_DIR / seeds_file)


def _segments():
    for patients, seeds in _cohorts():
        for mrn, record in seeds.items():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    yield patients.get(mrn) or {}, session, segment


def _held_during_an_intensive_care_stay(patient, session):
    """Whether the patient was nursed in intensive care for a presentation nobody types through that day."""
    charts_file = "emr.json" if patient["mrn_no"].startswith("PT") else "emr_eval.json"
    charts = read(DATA_DIR / charts_file)
    stays = the_stays_nobody_types_through(charts.get(patient["mrn_no"]))
    return the_stay_it_is_held_during(session, stays) is not None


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
    """A stand-in speaker is for an emergency the patient cannot narrate, not a decoration.

    That is a presentation nobody types through, a dispatch request that reports the patient not
    conscious, or a day the patient was in intensive care for one.
    """
    unexplained = [(patient, session, segment) for patient, session, segment in _segments()
                   if segment.get("speaker")
                   and not INCAPACITATING.search(segment["specific_condition_name"])
                   and not NOBODY_TYPES_THROUGH.search(segment["specific_condition_name"])
                   and not dispatched_as_unconscious(segment)]
    held_in_intensive_care = [one for one in unexplained if _held_during_an_intensive_care_stay(one[0], one[1])]
    assert [(one[0]["mrn_no"], one[2]["segment_id"]) for one in unexplained
            if one not in held_in_intensive_care] == []


def test_a_stand_in_is_named_under_one_key():
    """`segment_speaker` was the second key the corpus named a stand-in under; the schema has one."""
    assert [segment["segment_id"] for _, _, segment in _segments() if "segment_speaker" in segment] == []


def test_nobody_types_through_a_dispatch_that_reports_them_unconscious():
    """A control room is told the patient is not conscious, so the patient is not the one typing."""
    for patient, _, segment in _segments():
        if patient.get("consultation_type") != SELF or not segment["discussion_type"].startswith(PRESENTING):
            continue
        if dispatched_as_unconscious(segment):
            speaker = segment.get("speaker")
            assert speaker and speaker["consultation_type"] != SELF, \
                f"{patient['mrn_no']} {segment['segment_id']} types through their own unconscious dispatch"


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
