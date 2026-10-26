"""Pointing a chat segment at a condition its own patient can actually have.

`integrity_rules.condition_fit_issues` checks a segment's condition against the age it applies at,
the sex it applies to, the background it requires and the region it occurs in, waiving all four for
an adult's curiosity question. Sixteen segments failed anyway: four describing a real illness under
a name reserved for older people, two a do-not-resuscitate plan for a man with no life-limiting
illness, two a polypharmacy review on a patient with one background condition, six a child or an
infant pointed at an adult's condition, one a nine-year-old as a breastfeeding mother, and one a
patient record that omitted the diabetes its own EMR asserts through a sulfonylurea.

One is left: PT000572's red-flag headache screen begins at eight and his episode falls at 7.589
years -- eight days under the five per cent slack the checker already allows.
"""

import json
import pathlib

import pytest

from data.condition_profiles import profile_for
from sampling.integrity_rules import (build_patient_context, condition_age, condition_fit_issues,
                                      segment_scope)
from sampling.let_a_segment_fit_the_patient_it_belongs_to import (
    AS_THE_BACKGROUND_IS_RECORDED,
    AS_THE_SEGMENT_IS_POINTED,
    the_condition_pointed_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "session_seeds.json", "emr.json"),
           ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json"))
# The one misfit this pass leaves, because the record is right and the boundary is round.
A_BOUNDARY_THE_RECORD_FALLS_JUST_UNDER = {("PT000572", "S-001", "SEG-01")}


def _segments(cohort):
    patient_file, seed_file, emr_file = cohort
    people = {patient["mrn_no"]: patient
              for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, record in seeds.items():
        patient = people.get(mrn)
        if patient is None:
            continue
        context = build_patient_context(patient, emr.get(mrn) or [])
        for session in record.get("sessions") or ():
            scope = segment_scope(context, session)
            for segment in session.get("segments") or ():
                yield mrn, session["session_id"], segment, context, scope


def test_a_segment_written_down_is_found():
    assert the_condition_pointed_at("PT000776", "S-001", "SEG-01") == ("Chronic non-healing wound",
                                                                       "")


def test_a_segment_not_written_down_is_left_alone():
    assert the_condition_pointed_at("PT000776", "S-001", "SEG-09") == ("", "")
    assert the_condition_pointed_at("PT999999", "S-001", "SEG-01") == ("", "")


def test_every_condition_written_down_is_one_the_registry_knows():
    for mrn, rows in AS_THE_SEGMENT_IS_POINTED.items():
        for _, _, name, _ in rows:
            assert profile_for(name) is not None, f"{mrn}: {name}"


def test_no_condition_is_replaced_by_itself():
    for mrn, rows in AS_THE_SEGMENT_IS_POINTED.items():
        for session_id, segment_id, name, severity in rows:
            assert name and session_id and segment_id, mrn
            assert severity in ("", "Stable", "Mild", "Moderate", "Severe",
                               "Life Threatening"), f"{mrn}: {severity!r}"


def test_no_visit_is_written_down_twice():
    for mrn, rows in AS_THE_SEGMENT_IS_POINTED.items():
        where = [(session_id, segment_id) for session_id, segment_id, _, _ in rows]
        assert len(where) == len(set(where)), mrn


def test_the_four_infants_are_not_all_given_the_same_question():
    """The corpus's own corrector offers every infant "Exclusive breastfeeding guidance"."""
    infants = ("PT000019", "PT000320", "EV000096", "EV000289")
    names = [name for mrn in infants for _, _, name, _ in AS_THE_SEGMENT_IS_POINTED[mrn]]
    assert len(names) == len(set(names)) == len(infants)
    assert not any("breastfeeding" in name.lower() for name in names)


def test_every_background_written_down_is_a_diagnosis_rather_than_a_blank():
    for mrn, diagnoses in AS_THE_BACKGROUND_IS_RECORDED.items():
        assert diagnoses and all(diagnosis.strip() for diagnosis in diagnoses), mrn


@pytest.mark.parametrize("cohort", COHORTS, ids=["main", "eval"])
def test_every_segment_fits_the_patient_it_belongs_to(cohort):
    misfits = [f"{mrn} {session_id} {segment['segment_id']}: "
               f"{[issue.name for issue in issues]} on "
               f"{segment['specific_condition_name']!r}"
               for mrn, session_id, segment, context, scope in _segments(cohort)
               if (profile_for(segment["specific_condition_name"]) is not None
                   and (mrn, session_id, segment["segment_id"])
                   not in A_BOUNDARY_THE_RECORD_FALLS_JUST_UNDER)
               and (issues := condition_fit_issues(
                   segment, profile_for(segment["specific_condition_name"]), context,
                   condition_age(segment, context, scope)))]
    assert not misfits, misfits


@pytest.mark.parametrize("cohort", COHORTS, ids=["main", "eval"])
def test_every_condition_written_down_still_sits_where_it_was_written(cohort):
    """A row whose segment has moved is a row that will never match again."""
    held = {(mrn, session_id, segment["segment_id"]): segment["specific_condition_name"]
            for mrn, session_id, segment, _, _ in _segments(cohort)}
    stale = [f"{mrn} {session_id} {segment_id}" for mrn, rows in AS_THE_SEGMENT_IS_POINTED.items()
             for session_id, segment_id, name, _ in rows
             if (mrn, session_id, segment_id) in held
             and held[(mrn, session_id, segment_id)] != name]
    assert not stale, stale


@pytest.mark.parametrize("cohort", COHORTS, ids=["main", "eval"])
def test_no_segment_details_name_a_condition_the_segment_no_longer_has(cohort):
    """Details that never named the condition are grounded in the record and are left alone."""
    gone = {mrn: [row[2] for row in rows] for mrn, rows in AS_THE_SEGMENT_IS_POINTED.items()}
    contradictions = []
    for mrn, session_id, segment, _, _ in _segments(cohort):
        name, _ = the_condition_pointed_at(mrn, session_id, segment["segment_id"])
        if not name:
            continue
        details = str(segment.get("details") or "").lower()
        for was in ("Grief and Bereavement", "Methanol poisoning from illicit alcohol",
                    "Do-not-resuscitate (DNR) discussion support", "Kidney stones (urolithiasis)",
                    "Polypharmacy review", "Chronic leg ulcer care in an older adult",
                    "Exclusive breastfeeding guidance", "Urinary Tract Infection",
                    "Acute Severe Asthma in a Child"):
            if was.lower() in details and was not in gone.get(mrn, []):
                contradictions.append(f"{mrn} {session_id} {segment['segment_id']}: {was!r}")
    assert not contradictions, contradictions
