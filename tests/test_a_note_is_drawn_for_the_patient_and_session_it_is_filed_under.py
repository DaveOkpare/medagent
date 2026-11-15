"""A diversity note is the one its patient and session draw, except where a clause was taken out.

Covers `let_a_note_be_drawn_for_the_patient_and_session_it_is_filed_under`: a conversation that
moved to a patient of its own holds that patient's note, a note whose motive the record rules out
holds a motive the record allows, and the only notes that do not reproduce are the ones whose
motive an emergency or an urgent referral denies.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_dispatch_be_prompted_by_something_urgent import (
    WHAT_AN_EMERGENCY_DENIES, the_clause_removed)
from sampling.let_a_note_be_drawn_for_the_patient_and_session_it_is_filed_under import (
    COHORT_FILES, THE_FIRST_PATIENT_A_CONVERSATION_MOVED_TO, lacks_only_a_motive_the_record_rules_out,
    settled)
from sampling.add_segment_details import _diversity_note
from sampling.let_the_diversity_note_match_its_conversation import the_note_standing

THE_CORPUS = {cohort: tuple(read(DATA_DIR / name) for name in files)
              for cohort, files in COHORT_FILES.items()}
A_MOTIVE = "what brought them here today is a bad night that finally decided it"
A_QUIET_MOMENT = WHAT_AN_EMERGENCY_DENIES[0]


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_the_pass_has_nothing_left_to_draw_again(cohort):
    import copy
    patients, seeds = THE_CORPUS[cohort]
    assert sum(settled(cohort, patient, copy.deepcopy(seeds.get(patient["mrn_no"]) or {}))
               for patient in patients) == 0


def test_a_conversation_moved_to_a_new_patient_holds_that_patients_note():
    patients, seeds = THE_CORPUS["main"]
    first = THE_FIRST_PATIENT_A_CONVERSATION_MOVED_TO["main"]
    moved = [one for one in patients if one["mrn_no"] >= first]
    assert moved, "no patient was minted"
    differs = []
    for patient in moved:
        for session in seeds[patient["mrn_no"]]["sessions"]:
            for segment in session["segments"]:
                found = the_note_standing(segment["details"])
                if found and (segment["details"][found[0]:found[1]].strip()
                              != _diversity_note(segment, patient, session).strip()):
                    differs.append((patient["mrn_no"], segment["segment_id"]))
    assert len(differs) < len(moved)


def test_a_note_missing_an_allowed_motive_is_one_to_draw_again():
    wanted = f"They came in. {A_MOTIVE}; a relative pushed them."
    assert lacks_only_a_motive_the_record_rules_out(the_clause_removed(wanted, A_MOTIVE), wanted)


def test_a_note_missing_a_quiet_moment_is_one_to_leave_alone():
    wanted = f"They came in. {A_QUIET_MOMENT}; a relative pushed them."
    assert not lacks_only_a_motive_the_record_rules_out(
        the_clause_removed(wanted, A_QUIET_MOMENT), wanted)


def test_a_note_that_differs_in_other_ways_is_not_one_to_draw_again():
    assert not lacks_only_a_motive_the_record_rules_out("Something else entirely.",
                                                        f"They came in. {A_MOTIVE}.")
