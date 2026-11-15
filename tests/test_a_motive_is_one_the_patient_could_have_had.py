"""The reason a brief gives for the chat is one the patient's own record allows.

Covers `let_a_motive_be_one_the_patient_could_have_had` and the narrowing in
`presentation_axes.prompts_open_to` that keeps a rebuild from restoring what it removed.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.presentation_axes import (
    WHAT_PROMPTED_TODAY, prompted_today, prompts_open_to,
    what_a_patient_could_not_have_been_prompted_by)
from sampling.let_a_motive_be_one_the_patient_could_have_had import COHORT_FILES, settled

RAN_OUT = "what brought them here today is that they have run out of the tablets they were managing on"
FAST = "what brought them here today is a fast coming up that they are not sure their condition allows"
BABY = "what brought them here today is that the baby has been different for two nights running"
NOTE_HOME = "what brought them here today is a note sent home from school about it"
THE_CORPUS = {cohort: tuple(read(DATA_DIR / name) for name in files)
              for cohort, files in COHORT_FILES.items()}


def _patient(**fields):
    base = {"age": 40, "occupation": "teacher", "medical_conditions": ["Hypertension"],
            "sociocultural": {"religion": "Sunni Islam"}, "has_insurance": True}
    return {**base, **fields}


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_no_brief_gives_a_motive_its_patients_record_rules_out(cohort):
    patients, seeds = THE_CORPUS[cohort]
    held = [(patient["mrn_no"], segment["segment_id"])
            for patient in patients
            for session in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []
            for segment in session.get("segments") or []
            if any(motive in segment["details"]
                   for motive in what_a_patient_could_not_have_been_prompted_by(patient))]
    assert held == []


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_the_pass_has_nothing_left_to_do(cohort):
    patients, seeds = THE_CORPUS[cohort]
    import copy
    assert sum(settled(patient, copy.deepcopy(seeds.get(patient["mrn_no"]) or {}))
               for patient in patients) == 0


def test_a_patient_with_no_condition_has_no_tablets_to_run_out_of():
    assert RAN_OUT in prompts_open_to(_patient())
    assert RAN_OUT not in prompts_open_to(_patient(medical_conditions=[]))


def test_a_young_child_has_no_fast_coming_up():
    assert FAST in prompts_open_to(_patient())
    assert FAST not in prompts_open_to(_patient(age=6))


def test_a_pre_school_child_is_the_one_the_baby_has_been_different_for():
    assert BABY not in prompts_open_to(_patient(age=30))
    assert BABY in prompts_open_to(_patient(age=1, occupation="none (infant)"))


def test_a_university_student_has_no_note_sent_home():
    student = _patient(age=21, occupation="university student")
    assert NOTE_HOME not in prompts_open_to(student)


def test_what_a_patient_cannot_be_prompted_by_is_taken_from_the_pool_they_would_draw_from():
    patient = _patient(medical_conditions=[])
    assert not set(what_a_patient_could_not_have_been_prompted_by(patient)) & set(prompts_open_to(patient))


def test_a_motive_is_always_drawn_from_what_is_open():
    patient = _patient(medical_conditions=[])
    for key in range(30):
        assert prompted_today(patient, "seed", str(key)) in prompts_open_to(patient)


def test_the_shared_pool_is_still_ten_motives():
    assert len(WHAT_PROMPTED_TODAY) == 10
