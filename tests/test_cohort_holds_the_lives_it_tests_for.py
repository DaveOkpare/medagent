"""The training cohort holds the displaced patients the benchmark scores it on."""

import json
import re
from pathlib import Path

import pytest

from schema.patients import ResidenceType, SocioeconomicStatus
from sampling.let_the_cohort_hold_the_lives_it_tests_for import (
    A_SHELTER_HOLDS,
    A_STATED_AGE,
    DISPLACED_BY,
    FROM_ANY_ONE_COUNTRY_AT_MOST,
    the_age_the_notes_state,
    the_emergencies_among,
    the_shelter_that_fits,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_CAMP = ResidenceType.DISPLACED_CAMP.value
A_SPOUSE = re.compile(r"\b(husband|wife)\b", re.I)
HER = re.compile(r"\bher\b")
HIS = re.compile(r"\bhis\b")


@pytest.fixture(scope="module")
def cohorts():
    """Both cohorts' patients."""
    return {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
            for name in ("patients.json", "patient_eval.json")}


@pytest.fixture(scope="module")
def records():
    """The training cohort's visits and conversations."""
    return (json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")),
            json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8")))


def _camp(patients):
    return [patient for patient in patients
            if (patient.get("sociocultural") or {}).get("residence_type") == A_CAMP]


def test_training_holds_at_least_as_many_displaced_patients_as_the_benchmark_tests(cohorts):
    """A category the benchmark scores and training never shows cannot be learned."""
    assert len(_camp(cohorts["patients.json"])) >= len(_camp(cohorts["patient_eval.json"]))


def test_every_displaced_patient_says_what_displaced_them(cohorts):
    for patient in _camp(cohorts["patients.json"]):
        stated = (patient.get("sociocultural") or {}).get("displacement_status")
        assert isinstance(stated, str) and stated.strip(), patient["mrn_no"]


def test_what_displaced_them_is_an_event_of_their_own_country(cohorts):
    for patient in _camp(cohorts["patients.json"]):
        nationality = str(patient.get("nationality") or "")
        if nationality not in DISPLACED_BY:
            continue
        stated = (patient.get("sociocultural") or {}).get("displacement_status")
        assert stated in [one.because for one in DISPLACED_BY[nationality]], patient["mrn_no"]


def test_no_one_country_supplies_too_many_of_them(cohorts):
    """Closing one narrowness with another would be no gain."""
    built = [patient for patient in _camp(cohorts["patients.json"])
             if str(patient.get("nationality")) in DISPLACED_BY
             and (patient.get("sociocultural") or {}).get("displacement_status")
             in [one.because for one in DISPLACED_BY[str(patient.get("nationality"))]]]
    from collections import Counter
    counted = Counter(str(patient.get("nationality")) for patient in built)
    for nationality, held in counted.items():
        assert held <= FROM_ANY_ONE_COUNTRY_AT_MOST, nationality


def test_nobody_in_a_camp_is_comfortably_off(cohorts):
    for patient in _camp(cohorts["patients.json"]):
        assert ((patient.get("sociocultural") or {}).get("socioeconomic_status")
                != SocioeconomicStatus.UPPER_INCOME.value), patient["mrn_no"]


def test_every_displaced_patient_arrives_with_a_history(cohorts, records):
    """A patient built out of nothing would teach the label and not the life."""
    emr, seeds = records
    for patient in _camp(cohorts["patients.json"]):
        assert emr.get(patient["mrn_no"]), patient["mrn_no"]
        assert (seeds.get(patient["mrn_no"]) or {}).get("sessions"), patient["mrn_no"]


def test_the_shelter_names_nobody_the_patient_does_not_have(cohorts):
    for patient in _camp(cohorts["patients.json"]):
        household = str((patient.get("sociocultural") or {}).get("household_structure") or "")
        if A_SPOUSE.search(household):
            assert "Married" in str(patient.get("marital_status")), patient["mrn_no"]
        if patient.get("sex") == "F":
            assert not HIS.search(household), patient["mrn_no"]
        if patient.get("sex") == "M":
            assert not HER.search(household), patient["mrn_no"]


def test_a_shelter_is_chosen_for_the_person_it_houses():
    widow = {"mrn_no": "PT000001", "sex": "F", "age": 70, "marital_status": "Widowed"}
    import random
    for seed in range(12):
        holds = the_shelter_that_fits(widow, random.Random(seed))
        assert holds is not None
        assert not A_SPOUSE.search(holds)
        assert not HIS.search(holds)


def test_a_child_is_not_housed_as_an_adult():
    import random
    child = {"mrn_no": "PT000002", "sex": "M", "age": 9, "marital_status": "Single"}
    for seed in range(12):
        holds = the_shelter_that_fits(child, random.Random(seed))
        assert "grandchildren" not in holds
        assert not A_SPOUSE.search(holds)


def test_every_shelter_is_reachable_by_somebody():
    """A sentence no patient can ever be given is dead weight."""
    import random
    people = [{"mrn_no": "x", "sex": sex, "age": age, "marital_status": status}
              for sex in ("M", "F") for age in (9, 16, 25, 40, 50, 70, 90)
              for status in ("Single, never married", "Married", "Widowed", "Divorced")]
    reachable = set()
    for person in people:
        for seed in range(40):
            holds = the_shelter_that_fits(person, random.Random(seed))
            if holds:
                reachable.add(holds)
    assert reachable == {shelter.holds for shelter in A_SHELTER_HOLDS}


def test_a_stated_age_is_read_through_the_corpus_own_hyphen():
    """Written with a non-breaking hyphen, which an ordinary one does not match."""
    assert A_STATED_AGE.search("Godfrey, a 73‑year‑old man with hypertension")
    assert A_STATED_AGE.search("a 73-year-old man")


def test_the_age_the_notes_state_is_the_age_they_imply_today():
    visits = [{"metadata": {"date_offset": "-24 months"},
               "note": {"note": {"assessment": "a 73-year-old man with hypertension"}}}]
    assert the_age_the_notes_state(visits) == 75


def test_the_age_is_read_from_prose_the_note_field_does_not_hold():
    """The age that needed correcting was in the visit summary, not in the note."""
    visits = [{"metadata": {"date_offset": "-24 months",
                            "encounter_summary": "a 60-year-old woman seen in clinic"}}]
    assert the_age_the_notes_state(visits) == 62


def test_the_age_is_unknown_where_no_note_states_one():
    assert the_age_the_notes_state([{"metadata": {"date_offset": "-18 months"},
                                     "note": {"note": {"assessment": "a man with hypertension"}}}]) is None


def test_the_age_is_unknown_where_there_are_no_visits():
    assert the_age_the_notes_state([]) is None


def test_an_emergency_is_recognised_by_its_name_or_its_ward():
    visits = [{"metadata": {"event_index": 1, "severity": "Life Threatening"}},
              {"metadata": {"event_index": 2, "setting": "ICU / Intensive Care"}},
              {"metadata": {"event_index": 3, "severity": "Moderate",
                            "setting": "Outpatient Clinic"}}]
    assert the_emergencies_among(visits) == {1, 2}
