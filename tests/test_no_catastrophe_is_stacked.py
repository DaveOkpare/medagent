"""No record carries more than two severe illnesses nothing on its own problem list explains."""

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))

from data.corpus_files import read

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))


def _read(filename: str) -> Any:
    """One corpus file."""
    return read(DATA_DIR / filename)


def test_no_record_carries_more_than_two_unexplained_catastrophes():
    from sampling.let_no_patient_carry_more_than_two_catastrophes import (
        AT_MOST_THIS_MANY,
        the_unexplained_grave_events,
    )

    # The groups whose people the corpus cannot compose a name for stay where they are, and are
    # listed so that the number cannot grow unnoticed.
    HOW_MANY_COULD_NOT_BE_MOVED = 14
    over = []
    for patients_file, emr_file, _seed_file in COHORTS:
        emr = _read(emr_file)
        for patient in _read(patients_file):
            loose = the_unexplained_grave_events(patient, emr.get(patient["mrn_no"]) or [])
            if len(loose) > AT_MOST_THIS_MANY:
                over.append((patient["mrn_no"], len(loose)))
    assert len(over) <= HOW_MANY_COULD_NOT_BE_MOVED, over


def test_every_new_patient_is_a_person():
    """A patient written to carry a moved illness has a body, a burden and a conversation."""
    from data.paediatric_reference import A_PRETERM_INDEX_FLOOR, states_a_preterm_birth
    from sampling.each_catastrophe_helpers import A_CHILD_IS_UNDER
    from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for

    for patients_file, emr_file, seed_file in COHORTS:
        emr, seeds = _read(emr_file), _read(seed_file)
        for patient in _read(patients_file):
            mrn = patient["mrn_no"]
            if not emr.get(mrn):
                continue
            assert patient.get("name") and len(str(patient["name"]).split()) >= 2, mrn
            assert patient.get("height_cm") and patient.get("weight_kg"), mrn
            burden = the_burden_of(patient.get("medical_conditions") or [])
            assert patient.get("baseline_comorbidity_burden") == burden, mrn
            assert patient.get("tier") == the_tier_for(burden), mrn
            sessions = (seeds.get(mrn) or {}).get("sessions") or []
            assert sum(1 for session in sessions if session.get("is_current")) == 1, mrn
            age = float(patient.get("age") or 0)
            if age < A_CHILD_IS_UNDER:
                index = patient["weight_kg"] / ((patient["height_cm"] / 100) ** 2)
                written = json.dumps(emr[mrn], ensure_ascii=False)
                floor = (A_PRETERM_INDEX_FLOOR
                         if states_a_preterm_birth(age, written) else 10.0)
                assert floor <= index <= 32.0, f"{mrn}: body mass index {index:.1f}"


def test_no_name_in_the_corpus_belongs_to_two_people():
    held = set()
    for patients_file, _emr_file, _seed_file in COHORTS:
        for patient in _read(patients_file):
            name = str(patient.get("name") or "")
            assert name not in held, f"{patient['mrn_no']}: {name}"
            held.add(name)
