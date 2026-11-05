"""A rehabilitation stands on the event it follows.

Three prerequisites name an event rather than a standing diagnosis -- `Requirement.AMPUTATION`,
`Requirement.OPERATION`, `Requirement.HEAD_INJURY` -- and the four rehabilitation topics that
assert one now state it, so the sampler cannot put an amputee's prosthetic care on a record with
both legs again.

What each predicate reads is the point of most of these. A record carries an event the way it
carries a stroke: by the lasting state it left, coded on the problem list or at a visit. It is
notes that mention an event in order to rule it out -- "no antecedent head injury", "if surgery
was required" -- and reading them is what let four of these conversations stand.
"""

import json
import pathlib

import pytest

from data.condition_profiles import Requirement, profile_for
from sampling.corpus_rebalance.synthesis import _BACKGROUND_FOR_REQUIREMENT
from sampling.integrity_rules import (
    DT,
    IssueCode,
    _general_question_waivers,
    _OPERATION_KEYWORDS,
    build_patient_context,
    clinical_issues,
    satisfies,
    segment_scope,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"

# The topic that asserts each event, as the profile table states it.
THE_EVENT_EACH_REHABILITATION_NEEDS = {
    "Amputee rehabilitation / prosthetic care": Requirement.AMPUTATION,
    "Conflict-related limb loss (landmine/blast injury, regional relevance)": Requirement.AMPUTATION,
    "Physiotherapy for post-surgical recovery": Requirement.OPERATION,
    "Traumatic brain injury rehabilitation": Requirement.HEAD_INJURY,
}
AN_EVENT_PREREQUISITE = (Requirement.AMPUTATION, Requirement.OPERATION, Requirement.HEAD_INJURY)
# Sixty-nine of the seventy-five the four topics held, every one standing on a coded event. The
# other six took the concern their own chart grounds instead.
REHABILITATIONS_THE_TABLE_GOVERNS = 69
# The operation PT000074's own note reports and no code of hers named.
HER_OPERATION_IS_CODED_AT = ("PT000074", 10)
HER_OPERATION_READS = "Acquired absence of both cervix and uterus, status post radical hysterectomy"
# Both ask what prosthetic care involves, neither has lost a limb.
A_QUESTION_ABOUT_SOMEBODY_ELSES_AMPUTATION = ("PT000158", "PT000419")
AN_OPERATING_ROOM = "Surgical Inpatient Ward / Operating Room"
A_CLINIC = "Outpatient Clinic"


@pytest.fixture(scope="module")
def seeds():
    both = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


def a_record(conditions=(), visits=()):
    """A patient and their visits, with only the fields a prerequisite reads."""
    patient = {"medical_conditions": list(conditions), "age": 40.0, "sex": "F",
               "consultation_type": "Patient querying for self"}
    return build_patient_context(patient, list(visits))


def a_visit(index=1, setting=A_CLINIC, diagnoses=(), note=""):
    """One visit, coded as the corpus codes one."""
    return {"metadata": {"event_index": index, "setting": setting, "date_offset": "-6 months",
                         "diagnoses": [{"name": name} for name in diagnoses]},
            "note": {"note": {"subjective": note}}}


# ---- the table states what each rehabilitation needs -------------------------------------------

@pytest.mark.parametrize("named", sorted(THE_EVENT_EACH_REHABILITATION_NEEDS))
def test_every_rehabilitation_for_an_event_states_the_event_it_needs(named):
    assert THE_EVENT_EACH_REHABILITATION_NEEDS[named] in profile_for(named).requires


def test_the_conflict_limb_loss_needs_the_limb_as_well_as_the_conflict():
    """Being displaced is not having lost a leg, and the topic asserts both."""
    requires = profile_for(
        "Conflict-related limb loss (landmine/blast injury, regional relevance)").requires
    assert {Requirement.AMPUTATION, Requirement.CONFLICT_OR_DISPLACEMENT} <= requires


@pytest.mark.parametrize("requirement", AN_EVENT_PREREQUISITE)
def test_every_event_prerequisite_is_decidable(requirement):
    """`satisfies` raises on a requirement with neither words of its own nor a predicate."""
    assert satisfies(a_record(), requirement) is False


def test_no_operation_is_read_from_the_word_operative():
    """Every note calls its patient cooperative, and the charts that chose against say
    non-operative."""
    assert not [word for word in _OPERATION_KEYWORDS if "operative" in word]


# ---- a record carries an event as the state it left --------------------------------------------

def test_an_amputation_on_the_problem_list_meets_the_prerequisite():
    held = a_record(conditions=["Below-knee amputation after a landmine blast"])
    assert satisfies(held, Requirement.AMPUTATION)


def test_an_amputation_coded_at_a_visit_meets_the_prerequisite():
    held = a_record(visits=[a_visit(diagnoses=["Acquired absence of lower limb"])])
    assert satisfies(held, Requirement.AMPUTATION)


def test_a_record_naming_no_amputation_fails_the_prerequisite():
    held = a_record(conditions=["Type 2 Diabetes Mellitus"],
                    visits=[a_visit(diagnoses=["Diabetic foot with gangrene"])])
    assert not satisfies(held, Requirement.AMPUTATION)


def test_a_coded_operation_meets_the_operation_prerequisite():
    held = a_record(visits=[a_visit(diagnoses=["Rehabilitation after orthopaedic surgery"])])
    assert satisfies(held, Requirement.OPERATION)


def test_an_admission_to_a_theatre_meets_the_operation_prerequisite():
    """Some charts record only the bed: a theatre admission for an abscess is an operation."""
    held = a_record(visits=[a_visit(setting=AN_OPERATING_ROOM,
                                    diagnoses=["Acute exacerbation of chronic osteomyelitis"])])
    assert satisfies(held, Requirement.OPERATION)


def test_a_clinic_record_with_no_operation_fails_the_operation_prerequisite():
    held = a_record(conditions=["Post-polio syndrome / residual paralysis"],
                    visits=[a_visit(diagnoses=["Chronic non-healing leg ulcer"])])
    assert not satisfies(held, Requirement.OPERATION)


def test_a_head_injury_coded_at_a_visit_meets_the_prerequisite():
    held = a_record(visits=[a_visit(diagnoses=["Late effects of traumatic brain injury"])])
    assert satisfies(held, Requirement.HEAD_INJURY)


def test_a_note_denying_a_head_injury_does_not_meet_the_prerequisite():
    """The reading that let three brain-injury rehabilitations stand on a chart denying one."""
    held = a_record(visits=[a_visit(diagnoses=["Acute severe headache under evaluation"],
                                    note="No antecedent head injury, fever or neck stiffness.")])
    assert not satisfies(held, Requirement.HEAD_INJURY)


def test_a_note_making_an_operation_conditional_does_not_meet_the_prerequisite():
    held = a_record(visits=[a_visit(diagnoses=["Chronic non-healing leg ulcer"],
                                    note="If surgery was required, refer to physiotherapy.")])
    assert not satisfies(held, Requirement.OPERATION)


@pytest.mark.parametrize("requirement", AN_EVENT_PREREQUISITE)
def test_an_empty_record_meets_none_of_the_three(requirement):
    """A hundred and thirteen records hold no chart at all, which is not an event."""
    assert not satisfies(a_record(), requirement)


# ---- the generator can build a patient for one -------------------------------------------------

@pytest.mark.parametrize("requirement", AN_EVENT_PREREQUISITE)
def test_the_generator_can_satisfy_every_event_prerequisite(requirement):
    """A synthesized patient carries no chart, so the background row has to be enough on its own."""
    background = _BACKGROUND_FOR_REQUIREMENT[requirement]
    assert satisfies(a_record(conditions=[background]), requirement)


# ---- the corpus ---------------------------------------------------------------------------------

def the_rehabilitations_in(seeds):
    """Every segment on a topic the table now governs, with its session."""
    for mrn, record in seeds.items():
        for session in record.get("sessions") or []:
            for segment in session.get("segments") or []:
                if segment.get("specific_condition_name") in THE_EVENT_EACH_REHABILITATION_NEEDS:
                    yield mrn, session, segment


def test_the_corpus_holds_the_rehabilitations_the_table_governs(seeds):
    assert len(list(the_rehabilitations_in(seeds))) == REHABILITATIONS_THE_TABLE_GOVERNS


def test_no_rehabilitation_leaves_its_prerequisite_unmet(seeds, records, charts):
    """The class, closed: every one of them stands on an event its own codes carry."""
    unmet = []
    for mrn, session, segment in the_rehabilitations_in(seeds):
        held = build_patient_context(records[mrn], charts.get(mrn) or [])
        if IssueCode.REQUIREMENT_UNMET in clinical_issues(
                segment, held, segment_scope(held, session)):
            unmet.append((mrn, session["session_id"], segment["segment_id"]))
    assert unmet == []


@pytest.mark.parametrize("mrn", A_QUESTION_ABOUT_SOMEBODY_ELSES_AMPUTATION)
def test_a_question_about_a_rehabilitation_needs_no_event(mrn, seeds, records, charts):
    """An eleven-year-old's parent and a fourteen-year-old, neither of whom has lost a limb."""
    held = build_patient_context(records[mrn], charts.get(mrn) or [])
    assert not satisfies(held, Requirement.AMPUTATION)
    asked = [(session, segment) for owner, session, segment in the_rehabilitations_in(seeds)
             if owner == mrn]
    assert asked, mrn
    for session, segment in asked:
        assert segment["discussion_type"] == DT.EDUCATIONAL_INQUIRY.value
        assert IssueCode.REQUIREMENT_UNMET not in clinical_issues(
            segment, held, segment_scope(held, session))


def test_the_operation_her_own_note_reports_is_coded_on_that_visit(charts):
    """Nothing invents the admission her chart lacks; the visit that reports it names it."""
    mrn, index = HER_OPERATION_IS_CODED_AT
    visit = next(one for one in charts[mrn] if one["metadata"]["event_index"] == index)
    assert HER_OPERATION_READS in [one["name"] for one in visit["metadata"]["diagnoses"]]


# ---- a question asserts nothing, at any age ----------------------------------------------------

@pytest.mark.parametrize("age", (11.0, 14.0, 40.0))
def test_an_educational_inquiry_waives_the_prerequisite_at_every_age(age):
    """Anybody may ask what prosthetic care involves, whatever their own legs are doing."""
    named = "Amputee rehabilitation / prosthetic care"
    waived = _general_question_waivers({"discussion_type": DT.EDUCATIONAL_INQUIRY.value},
                                       profile_for(named), a_record(), age)
    assert "requirements" in waived


def test_a_presentation_waives_nothing():
    """A conversation about the patient's own condition stands on the event behind it."""
    named = "Physiotherapy for post-surgical recovery"
    waived = _general_question_waivers(
        {"discussion_type": DT.NEW_CASE_TRIAGE.value}, profile_for(named), a_record(), 40.0)
    assert waived == frozenset()
