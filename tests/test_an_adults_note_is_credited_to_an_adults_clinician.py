"""An adult's note is credited to a clinician an adult would be seen by.

Covers `let_an_adults_note_be_credited_to_an_adults_clinician`: 53 visits of patients eighteen or
older authored by a paediatric cadre, each moved inside its own cadre's enum.
"""

import json
import pathlib
import typing

import pytest

from schema.profession import ClinicalOfficer, Doctor, Nurse
from sampling.let_an_adults_note_be_credited_to_an_adults_clinician import (
    AN_ADULT,
    AS_A_CADRE_KEEPS_ITS_OWN,
    A_CONDITION_MUST_BE_SEEN,
    A_DOCTORS_SPECIALTY,
    A_GENERALIST,
    A_PAEDIATRIC_SPECIALTY,
    COHORT_FILES,
    OF_THOSE_BETWEEN_FIFTEEN_AND_EIGHTEEN,
    OF_THOSE_WHOSE_PATIENT_WAS_AN_ADULT,
    VISITS_A_PAEDIATRIC_CADRE_AUTHORED,
    it_needs_an_adults_clinician,
    the_age_at,
    the_commonest_of,
    the_specialties_the_corpus_gives,
    the_specialty_of,
    the_visits_a_paediatric_cadre_wrote_for_an_adult,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_CLINICAL_OFFICERS_SPECIALTY = frozenset(
    typing.get_args(ClinicalOfficer.model_fields["specialty"].annotation))
A_NURSES_SPECIALTY = frozenset(typing.get_args(Nurse.model_fields["specialty"].annotation))
A_TITLE = "Dr."


@pytest.fixture(scope="module")
def cohorts():
    """Each cohort's chart paired with its patients by record number."""
    held = []
    for chart_file, record_file in COHORT_FILES.values():
        chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        by_record = {one["mrn_no"]: one
                     for one in json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))}
        held.append((chart, by_record))
    return held


def every_visit(cohorts):
    """Every visit in the corpus with the patient it belongs to."""
    for chart, by_record in cohorts:
        for mrn, visits in chart.items():
            record = by_record.get(mrn)
            if record is None:
                continue
            for visit in visits:
                yield record, visit


def test_no_adults_visit_is_credited_to_a_paediatric_cadre(cohorts):
    left = [(record["mrn_no"], (visit.get("metadata") or {}).get("event_index"))
            for record, visit in every_visit(cohorts)
            if it_needs_an_adults_clinician(record, visit)]
    assert left == []


def test_an_adolescent_keeps_their_paediatrician(cohorts):
    kept = [record["mrn_no"] for record, visit in every_visit(cohorts)
            if 15.0 <= the_age_at(record, visit) < AN_ADULT
            and the_specialty_of(visit) in A_PAEDIATRIC_SPECIALTY]
    assert len(kept) == OF_THOSE_BETWEEN_FIFTEEN_AND_EIGHTEEN


def test_a_child_still_keeps_their_paediatrician(cohorts):
    kept = [record["mrn_no"] for record, visit in every_visit(cohorts)
            if the_age_at(record, visit) < 15.0
            and the_specialty_of(visit) in A_PAEDIATRIC_SPECIALTY]
    assert len(kept) == (VISITS_A_PAEDIATRIC_CADRE_AUTHORED
                         - OF_THOSE_WHOSE_PATIENT_WAS_AN_ADULT
                         - OF_THOSE_BETWEEN_FIFTEEN_AND_EIGHTEEN)


def test_every_specialty_this_pass_would_write_belongs_to_a_cadre(cohorts):
    """Whatever the vote settles on has to be a value some cadre's own enum holds."""
    from sampling.let_an_adults_note_be_credited_to_an_adults_clinician import (
        the_clinician_an_adult_would_see)
    by_condition, by_setting = the_specialties_the_corpus_gives(cohorts)
    every = A_DOCTORS_SPECIALTY | A_CLINICAL_OFFICERS_SPECIALTY | A_NURSES_SPECIALTY
    for record, visit in every_visit(cohorts):
        if the_age_at(record, visit) < AN_ADULT:
            continue
        for specialty in A_PAEDIATRIC_SPECIALTY:
            pretend = {"metadata": visit.get("metadata"),
                       "note": {"author_role": {"specialty": specialty}}}
            assert the_clinician_an_adult_would_see(pretend, by_condition, by_setting) in every


def test_each_cadre_kept_its_own_enum():
    for paediatric, general in AS_A_CADRE_KEEPS_ITS_OWN.items():
        for enum in (A_CLINICAL_OFFICERS_SPECIALTY, A_NURSES_SPECIALTY):
            if paediatric in enum:
                assert general in enum, paediatric


def test_the_generalist_fallback_is_a_doctors_specialty():
    assert A_GENERALIST in A_DOCTORS_SPECIALTY


def test_the_vote_counts_only_a_doctors_own_specialties(cohorts):
    by_condition, by_setting = the_specialties_the_corpus_gives(cohorts)
    for votes in list(by_condition.values()) + list(by_setting.values()):
        assert set(votes) <= A_DOCTORS_SPECIALTY


def test_the_vote_excludes_the_visits_the_pass_is_about(cohorts):
    by_condition, _ = the_specialties_the_corpus_gives(cohorts)
    for votes in by_condition.values():
        assert not (set(votes) & A_PAEDIATRIC_SPECIALTY)


def test_a_thin_vote_does_not_decide():
    from collections import Counter
    assert the_commonest_of(Counter({"Cardiology": 2}), A_CONDITION_MUST_BE_SEEN) is None
    assert the_commonest_of(Counter({"Cardiology": 3}), A_CONDITION_MUST_BE_SEEN) == "Cardiology"


def test_a_tie_goes_to_the_alphabetically_first():
    from collections import Counter
    assert the_commonest_of(Counter({"Neurology": 4, "Cardiology": 4}), 3) == "Cardiology"


def test_an_empty_vote_decides_nothing():
    from collections import Counter
    assert the_commonest_of(Counter(), 1) is None


def test_a_child_is_not_flagged_by_the_predicate():
    record = {"age": 4, "mrn_no": "PT000000"}
    visit = {"metadata": {"date_offset": "-1 year"},
             "note": {"author_role": {"specialty": "Pediatrics"}}}
    assert it_needs_an_adults_clinician(record, visit) is False


def test_an_adult_with_a_paediatric_author_is_flagged():
    record = {"age": 60, "mrn_no": "PT000000"}
    visit = {"metadata": {"date_offset": "-1 year"},
             "note": {"author_role": {"specialty": "Pediatrics"}}}
    assert it_needs_an_adults_clinician(record, visit) is True


def test_the_lister_names_the_visit_and_the_specialty():
    record = {"age": 60, "mrn_no": "PT000000"}
    encounters = [{"metadata": {"event_index": 3, "date_offset": "-1 year"},
                   "note": {"author_role": {"specialty": "Pediatric Nurse"}}}]
    assert the_visits_a_paediatric_cadre_wrote_for_an_adult(record, encounters) == [
        (3, "Pediatric Nurse")]
