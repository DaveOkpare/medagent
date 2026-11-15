"""Every brief is written by whoever its patient's header says is at the keyboard.

Covers `let_a_brief_speak_in_the_voice_its_header_names`: a spouse who speaks for a patient with a
dementia is named in the briefs as well as the header, a patient who asks for themselves is not
voiced by a partner, a header does not contradict its own proxy line, and the pass has nothing left
to do.
"""

import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.add_segment_details import speaker_relation
from sampling.let_a_brief_speak_in_the_voice_its_header_names import (
    A_SPOUSE_OR_PARTNER, A_YOUNGER_SIBLING, COHORT_FILES, NOT_MARRIED, THE_PATIENT_THEMSELVES,
    settled, the_brief_in_the_voice, the_first_name, the_opener_for, the_persona_naming_its_speaker,
    the_type_the_proxy_line_names, the_voice_a_brief_uses)

THE_CORPUS = {cohort: (read(DATA_DIR / patients), read(DATA_DIR / seeds))
              for cohort, (patients, seeds) in COHORT_FILES.items()}


def _segments(cohort):
    patients, seeds = THE_CORPUS[cohort]
    for patient in patients:
        for session in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                yield patient, segment


def test_a_spouse_is_a_relation_a_brief_can_name():
    assert speaker_relation({"consultation_type": A_SPOUSE_OR_PARTNER}) == "spouse"


def test_a_patient_asking_for_themselves_has_no_relation():
    assert speaker_relation({"consultation_type": THE_PATIENT_THEMSELVES}) is None


def test_the_friend_keeps_the_words_its_label_has_always_had():
    held = {"consultation_type": "Friend, colleague or neighbor acting as a proxy"}
    assert speaker_relation(held) == "friend/neighbor (acting as proxy)"


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_every_brief_opens_in_the_voice_its_header_names(cohort):
    wrong = [(patient["mrn_no"], segment["segment_id"])
             for patient, segment in _segments(cohort)
             if the_voice_a_brief_uses(segment["details"], the_first_name(patient))
             != speaker_relation(patient)]
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_the_persona_sentence_names_the_speaker_the_header_does(cohort):
    wrong = []
    for patient, segment in _segments(cohort):
        first, relation = the_first_name(patient), speaker_relation(patient)
        if the_persona_naming_its_speaker(segment["details"], first, relation) != segment["details"]:
            wrong.append((patient["mrn_no"], segment["segment_id"]))
    assert wrong == []


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_no_spouse_speaks_for_a_patient_who_has_none(cohort):
    patients, _ = THE_CORPUS[cohort]
    spouse_typed = [patient for patient in patients
                    if patient.get("consultation_type") == A_SPOUSE_OR_PARTNER]
    assert [patient["mrn_no"] for patient in spouse_typed
            if patient.get("marital_status") in NOT_MARRIED] == []
    assert [patient["mrn_no"] for patient in spouse_typed
            if the_type_the_proxy_line_names(patient)] == []


def test_a_proxy_line_naming_a_sibling_outranks_a_spouse_type():
    held = {"consultation_type": A_SPOUSE_OR_PARTNER,
            "proxy_details": "Younger sibling presenting history for their 59-year-old sibling"}
    assert the_type_the_proxy_line_names(held) == A_YOUNGER_SIBLING


def test_a_spouse_line_agreeing_with_a_spouse_type_names_nothing_else():
    held = {"consultation_type": A_SPOUSE_OR_PARTNER,
            "proxy_details": "Wife presenting on behalf of her 64-year-old husband"}
    assert the_type_the_proxy_line_names(held) is None


def test_the_opener_of_a_proxy_names_whose_behalf_it_speaks_on():
    assert the_opener_for("spouse", "Tumelo") == (
        "Tumelo's spouse, speaking on Tumelo's behalf rather than Tumelo directly,")
    assert the_opener_for(None, "Tumelo") == "Tumelo"


def test_a_reworded_opener_is_changed_by_its_name_and_a_reworded_sentence_is_left():
    stored = "Tumelo and the AI are working out together how to manage Otitis. Tumelo is Calm. Kept."
    old_build = "Tumelo and the AI are building a plan. Tumelo is Calm. Kept."
    new_build = ("Tumelo's spouse, speaking on Tumelo's behalf rather than Tumelo directly, and the AI "
                 "are building a plan. Tumelo's spouse is Calm. Kept.")
    brief, missed = the_brief_in_the_voice(
        stored, old_build, new_build, "Tumelo", the_opener_for("spouse", "Tumelo"), "Tumelo")
    assert brief.startswith("Tumelo's spouse, speaking on Tumelo's behalf rather than Tumelo directly, "
                            "and the AI are working out together")
    assert "Tumelo's spouse is Calm." in brief
    assert missed == 0


def test_a_sentence_a_pass_has_reworded_is_counted_rather_than_guessed():
    stored = "Tumelo asks. A reworded line."
    brief, missed = the_brief_in_the_voice(
        stored, "Tumelo asks. Tumelo is Calm.", "Tumelo's spouse asks. Tumelo's spouse is Calm.",
        "Tumelo", "Tumelo's spouse", "Tumelo")
    assert missed == 1
    assert brief.endswith("A reworded line.")


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_the_pass_has_nothing_left_to_do(cohort):
    patients, seeds = THE_CORPUS[cohort]
    changed = sum((settled(patient, seeds.get(patient["mrn_no"]) or {}) for patient in patients),
                  start=Counter())
    assert dict(changed) == {}
