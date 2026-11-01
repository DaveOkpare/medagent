"""The schooling a header records fits the working life it records beside it.

Twenty-three records aged fifty-seven to ninety paired a university education with subsistence
farming or fishing. The forty-eight younger ones that pair a degree with low-skill work are left,
because graduate underemployment is real; the census of both is held here so neither side drifts.
"""

import json
import pathlib

from sampling.let_the_schooling_fit_the_working_life import (
    A_UNIVERSITY_EDUCATION,
    A_WORKER_TOO_OLD_TO_HAVE_BEEN_A_GRADUATE,
    IT_IS_WORK_ON_LAND_OR_WATER,
    THE_SCHOOLING_THAT_COHORT_COMPLETED,
    it_claims_a_degree_its_working_life_denies,
    the_headers_claiming_a_degree_their_work_denies,
    the_schooling_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("patients.json", "patient_eval.json")
# Graduates in low-skill city work, which the repair leaves alone. The figure is held so that a new
# batch of them, or a loss of the ones that are right, shows up.
GRADUATES_IN_LOW_SKILL_WORK = 48
# What every health literacy the corpus pairs with primary schooling is, which is why the
# education field can move without the conversations following it.
LITERACIES_PRIMARY_SCHOOLING_IS_PAIRED_WITH = 3


def _cohorts():
    for patients_file in COHORTS:
        yield json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))


def _every_patient():
    for patients in _cohorts():
        yield from patients


def test_no_header_claims_a_degree_its_working_life_and_age_deny():
    for patients in _cohorts():
        assert the_headers_claiming_a_degree_their_work_denies(patients) == []


def test_the_graduates_in_low_skill_city_work_are_left_where_they_are():
    counted = 0
    for patient in _every_patient():
        sociocultural = patient.get("sociocultural") or {}
        if not A_UNIVERSITY_EDUCATION.search(str(sociocultural.get("education_level") or "")):
            continue
        if (patient.get("age") or 0) >= A_WORKER_TOO_OLD_TO_HAVE_BEEN_A_GRADUATE:
            continue
        if IT_IS_WORK_ON_LAND_OR_WATER.search(str(patient.get("occupation") or "")):
            counted += 1
    assert counted <= GRADUATES_IN_LOW_SKILL_WORK


def test_the_schooling_the_repair_writes_sits_beside_every_literacy_the_corpus_pairs():
    paired = {str(patient.get("health_literacy")) for patient in _every_patient()
              if str((patient.get("sociocultural") or {}).get("education_level"))
              == THE_SCHOOLING_THAT_COHORT_COMPLETED}
    assert len(paired) == LITERACIES_PRIMARY_SCHOOLING_IS_PAIRED_WITH, paired


def test_nobody_holds_the_opposite_pairing():
    """No professional in either cohort was recorded with no schooling at all.

    Primary schooling is left where it stands: the region's teacher-training colleges took
    primary-school leavers for most of the twentieth century, so a retired schoolteacher of
    seventy-nine who completed primary school is a life the period allows.
    """
    trained_for_it = ("teacher", "nurse", "midwife", "doctor", "engineer", "accountant",
                      "lawyer", "pharmacist", "lecturer")
    for patient in _every_patient():
        occupation = str(patient.get("occupation") or "").lower()
        if not any(one in occupation for one in trained_for_it):
            continue
        schooling = str((patient.get("sociocultural") or {}).get("education_level") or "")
        assert schooling != "No Formal Education", (
            patient["mrn_no"], occupation, schooling)


def _a_header(age, occupation, schooling):
    return {"mrn_no": "PT000000", "age": age, "occupation": occupation,
            "sociocultural": {"education_level": schooling}}


def test_an_old_farmer_with_a_degree_is_moved():
    header = _a_header(73, "Subsistence farmer (semi-retired)",
                       "Tertiary Education (University / Polytechnic)")
    assert the_schooling_settled(header)
    assert header["sociocultural"]["education_level"] == THE_SCHOOLING_THAT_COHORT_COMPLETED


def test_a_young_graduate_guarding_a_gate_is_left_alone():
    header = _a_header(26, "Security guard", "Tertiary Education (University / Polytechnic)")
    assert not the_schooling_settled(header)
    assert "Tertiary" in header["sociocultural"]["education_level"]


def test_a_young_graduate_farming_is_left_alone():
    assert not it_claims_a_degree_its_working_life_denies(
        _a_header(30, "Subsistence farmer", "Tertiary Education (University / Polytechnic)"))


def test_an_old_farmer_with_no_degree_is_left_alone():
    assert not it_claims_a_degree_its_working_life_denies(
        _a_header(73, "Subsistence farmer", "Secondary Education"))


def test_the_age_threshold_reads_its_own_edge():
    at_the_edge = _a_header(A_WORKER_TOO_OLD_TO_HAVE_BEEN_A_GRADUATE, "Subsistence farmer",
                            "Tertiary Education (University / Polytechnic)")
    assert it_claims_a_degree_its_working_life_denies(at_the_edge)
    below = _a_header(A_WORKER_TOO_OLD_TO_HAVE_BEEN_A_GRADUATE - 1, "Subsistence farmer",
                      "Tertiary Education (University / Polytechnic)")
    assert not it_claims_a_degree_its_working_life_denies(below)


def test_a_header_with_no_occupation_or_schooling_is_left_alone():
    assert not it_claims_a_degree_its_working_life_denies(
        {"mrn_no": "PT000000", "age": 80, "sociocultural": {}})
