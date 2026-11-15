"""A brief's diversity note is written for the kind of conversation the segment is.

Covers `let_the_diversity_note_match_its_conversation`, and carries the audit itself: in neither
cohort does a live presentation carry the inquiry form of the note, nor any other conversation the
presentation form, which would tell the assistant to keep the patient's version of a complaint
their own in an exchange where the patient has no complaint.

Two figures are recorded here rather than asserted away. Two thousand eight hundred and ninety
notes in the right form no longer reproduce from their own keys, and the pass leaves every one of
them: each fragment is a stable choice over the patient, the session, the segment and the
condition, so a segment whose condition was renamed draws a different fragment from the same pool,
which is different prose rather than wrong prose. And two briefs carry no note at all because a
hand wrote them.
"""

import pathlib

import pytest

from data.corpus_files import read
from data.presentation_axes import _INQUIRY_PREFACE, _PRESENTATION_PREFACE
from sampling.add_segment_details import _diversity_note
from sampling.integrity_rules import DT, PRESENTING_TYPES
from sampling.let_the_brief_name_the_day_the_clock_says import A_WEEKDAY
from sampling.let_the_diversity_note_match_its_conversation import (
    BRIEFS_A_HAND_WROTE_WITHOUT_ONE,
    NOTES_THEIR_OWN_KEYS_NO_LONGER_REPRODUCE,
    NOTES_PUT_ONTO_THE_STAMPED_DAY,
    NOTES_WHOSE_MOTIVE_AN_EMERGENCY_DENIES,
    NOTES_WHOSE_CONVERSATION_MOVED_TO_ANOTHER_PATIENT,
    NOTES_WHOSE_MOTIVE_THE_RECORD_RULES_OUT,
    NOTES_WHOSE_SEGMENT_TOPIC_WAS_RENAMED,
    NOTES_WHOSE_SEGMENT_WAS_REPOINTED,
    NOTES_WHOSE_STIGMA_LABEL_WAS_WRITTEN,
    NOTES_WRITTEN_FOR_THE_WRONG_KIND,
    OF_THOSE_A_CARE_PLAN,
    OF_THOSE_ABOUT_A_PAST_VISIT,
    OF_THOSE_AN_INQUIRY_OR_AN_ERRAND,
    OF_THOSE_A_LIVE_PRESENTATION,
    THE_PREFACES,
    the_form_its_kind_reads_in,
    the_note_settled,
    the_note_standing,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json")}
A_NOTE_WORTH_TRUSTING = 10000
A_WALKTHROUGH = DT.EMR_VISIT_EXPLANATION.value
A_PRESENTATION = DT.NEW_CASE_TRIAGE.value


def the_segments():
    """Every segment in either cohort, with the patient and the sitting it belongs to."""
    for patient_file, seed_file in COHORTS.values():
        people = {one["mrn_no"]: one
                  for one in read(DATA_DIR / patient_file)}
        seeds = read(DATA_DIR / seed_file)
        for mrn, record in seeds.items():
            patient = people.get(mrn)
            if patient is None:
                continue
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    yield mrn, session, segment, patient


def test_the_audit_reads_the_notes_rather_than_finding_none():
    counted = sum(1 for _, _, segment, _ in the_segments()
                  if the_note_standing(segment["details"]) is not None)
    assert counted >= A_NOTE_WORTH_TRUSTING


def test_no_note_is_written_for_another_kind_of_conversation():
    wrong = [(mrn, session["session_id"], segment["segment_id"])
             for mrn, session, segment, _ in the_segments()
             if (found := the_note_standing(segment["details"])) is not None
             and not segment["details"][found[0]:].startswith(the_form_its_kind_reads_in(segment))]
    assert wrong == []


def test_every_brief_carries_one_note_and_only_one():
    for mrn, _, segment, _ in the_segments():
        held = sum(segment["details"].count(preface) for preface in THE_PREFACES)
        assert held <= 1, (mrn, segment["segment_id"])


def test_the_briefs_a_hand_wrote_without_one_are_left_without_one():
    counted = sum(1 for _, _, segment, _ in the_segments()
                  if the_note_standing(segment["details"]) is None)
    assert counted == BRIEFS_A_HAND_WROTE_WITHOUT_ONE


def test_the_notes_their_own_keys_no_longer_reproduce_are_left_as_they_are():
    """A fragment redrawn under a moved key is different prose, not wrong prose."""
    counted = 0
    for _, session, segment, patient in the_segments():
        found = the_note_standing(segment["details"])
        if found is None:
            continue
        said = segment["details"][found[0]:found[1]].strip()
        if said != _diversity_note(segment, patient, session).strip():
            counted += 1
    # The notes this pass stopped reproducing are the seven whose weekday the clock stamp
    # overrode, which is the one thing in the note that does not answer to the draw, and the five
    # whose segment was later re-pointed off a malnutrition its patient's body refutes.
    assert counted == (NOTES_THEIR_OWN_KEYS_NO_LONGER_REPRODUCE
                       + NOTES_PUT_ONTO_THE_STAMPED_DAY
                       + NOTES_WHOSE_SEGMENT_WAS_REPOINTED
                       + NOTES_WHOSE_STIGMA_LABEL_WAS_WRITTEN
                       + NOTES_WHOSE_SEGMENT_TOPIC_WAS_RENAMED
                       + NOTES_WHOSE_MOTIVE_AN_EMERGENCY_DENIES
                       + NOTES_WHOSE_MOTIVE_THE_RECORD_RULES_OUT
                       + NOTES_WHOSE_CONVERSATION_MOVED_TO_ANOTHER_PATIENT)


A_DAY_THE_POOL_NAMES = "Monday"
A_STAMPED_DAY = "Friday"


def test_a_rewritten_note_is_put_onto_the_day_the_clock_stamp_holds():
    """One fragment of the pool names a weekday, and the stamp is the authority on which."""
    segment = _segment(A_WALKTHROUGH, f"{_PRESENTATION_PREFACE} they lead with a wheeze.")
    segment["when"] = {"weekday": A_STAMPED_DAY}
    assert the_note_settled(segment, _patient(), _session())
    assert A_DAY_THE_POOL_NAMES not in segment["details"]


def test_no_brief_a_rewritten_note_sits_in_names_a_day_its_clock_contradicts():
    faulted = [(mrn, segment["segment_id"])
               for mrn, _, segment, patient in the_segments()
               if (stamped := str((segment.get("when") or {}).get("weekday") or ""))
               and (said := set(A_WEEKDAY.findall(segment["details"]))
                    - set(A_WEEKDAY.findall(str(patient.get("name") or ""))))
               and len(said) == 1 and stamped not in said]
    assert faulted == []


def test_the_census_is_what_it_was_measured_to_be():
    """The figures the docstring states, so a later reader can check them against the corpus."""
    assert NOTES_WRITTEN_FOR_THE_WRONG_KIND == (OF_THOSE_ABOUT_A_PAST_VISIT
                                                + OF_THOSE_A_CARE_PLAN
                                                + OF_THOSE_AN_INQUIRY_OR_AN_ERRAND
                                                + OF_THOSE_A_LIVE_PRESENTATION)
    assert NOTES_PUT_ONTO_THE_STAMPED_DAY == 7


def _patient():
    return {"mrn_no": "PT1", "name": "Ada Obi", "age": 40.0, "sex": "F", "occupation": "Teacher",
            "health_literacy": "Moderate", "disposition": "Cooperative", "has_insurance": True,
            "sociocultural": {"health_decision_maker": "Self",
                              "socioeconomic_status": "Middle Income",
                              "traditional_medicine_use":
                                  "Does not use traditional or complementary medicine",
                              "digital_access": {"device_type": "Own smartphone"}}}


def _session():
    return {"session_id": "S-001"}


def _segment(discussion_type, note):
    return {"segment_id": "SEG-01", "discussion_type": discussion_type,
            "specific_condition_name": "Asthma", "category": "Respiratory Health",
            "details": f"Ada wants help. {note} By the end of this segment: something."}


def test_a_presentation_reads_in_the_presentation_form():
    assert the_form_its_kind_reads_in(
        _segment(A_PRESENTATION, "")) == _PRESENTATION_PREFACE


@pytest.mark.parametrize("kind", sorted(
    {one.value for one in DT} - set(PRESENTING_TYPES)))
def test_every_other_kind_reads_in_the_inquiry_form(kind):
    assert the_form_its_kind_reads_in(_segment(kind, "")) == _INQUIRY_PREFACE


def test_a_note_is_bounded_by_the_clause_that_follows_it_rather_than_a_full_stop():
    segment = _segment(A_WALKTHROUGH, f"{_INQUIRY_PREFACE} they ask about e.g. honey; and more.")
    opens, closes = the_note_standing(segment["details"])
    assert segment["details"][opens:closes].strip() == (
        f"{_INQUIRY_PREFACE} they ask about e.g. honey; and more.")


def test_a_brief_with_no_note_is_left_alone():
    segment = {"segment_id": "SEG-01", "discussion_type": A_WALKTHROUGH,
               "specific_condition_name": "Asthma", "category": "Respiratory Health",
               "details": "Ada wants help. By the end of this segment: something."}
    before = segment["details"]
    assert not the_note_settled(segment, _patient(), _session())
    assert segment["details"] == before


def test_a_note_in_the_wrong_form_is_rewritten_and_the_tail_kept():
    segment = _segment(A_WALKTHROUGH, f"{_PRESENTATION_PREFACE} they lead with a wheeze.")
    assert the_note_settled(segment, _patient(), _session())
    assert segment["details"].startswith("Ada wants help. ")
    assert segment["details"].endswith(" By the end of this segment: something.")
    assert _PRESENTATION_PREFACE not in segment["details"]
    assert _INQUIRY_PREFACE in segment["details"]
    assert not the_note_settled(segment, _patient(), _session())


def test_a_presentation_carrying_the_inquiry_form_is_rewritten():
    segment = _segment(A_PRESENTATION, f"{_INQUIRY_PREFACE} they open with one blunt line.")
    assert the_note_settled(segment, _patient(), _session())
    assert segment["details"].count(_PRESENTATION_PREFACE) == 1
    assert _INQUIRY_PREFACE not in segment["details"]


def test_a_note_in_the_right_form_is_left_byte_for_byte_even_if_its_keys_draw_another():
    """This is the pass's whole restraint: the form is corrected, the draw is not re-rolled."""
    segment = _segment(A_WALKTHROUGH, f"{_INQUIRY_PREFACE} nothing this pool would ever draw.")
    before = segment["details"]
    assert not the_note_settled(segment, _patient(), _session())
    assert segment["details"] == before


def test_the_rewritten_note_is_the_one_the_generator_writes():
    segment = _segment(A_WALKTHROUGH, f"{_PRESENTATION_PREFACE} they lead with a wheeze.")
    the_note_settled(segment, _patient(), _session())
    assert _diversity_note(segment, _patient(), _session()) in segment["details"]
