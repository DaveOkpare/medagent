"""A conversation about a past visit may be graded any of the three ways the corpus writes.

`integrity_rules.expected_acuity` returns one answer for a segment that is not presenting a problem:
a routine look-back. Two passes written after it grade such a segment otherwise and say so.
`let_a_walkthrough_be_graded_by_the_visit_it_explains` states that a segment citing a visit takes
its severity and its acuity from that visit, and `let_the_convalescent_chat_hold_no_crisis` writes
the recovery from a crisis as subacute, days-to-weeks evolving. So a rule demanding the routine
reading of all of them called 1,692 segments a mismatch that had been graded on purpose.

`acceptable_acuities` is the loosened reading, and this test carries both halves of the result. The
census of the three readings is recorded rather than asserted away, because which of them a brief
holds belongs to the pass that wrote it. What is asserted is that the faults are the hundred and
sixty-nine measured here and no more, so the residue cannot grow unnoticed:

* No look-back is adrift any longer: `let_every_chat_read_as_long_as_its_conversation_allows`
  gave each of the hundred and eleven the reading of the visit it is about, or the routine one
  where it is about none.
* 18 presenting segments are left, all of them the drug-side-effect query
  `let_a_chat_only_patient_take_the_surplus` writes as a presentation, where the type rather than
  the reading is the half that is wrong.
"""

import pathlib

import pytest

from data.corpus_files import read
from data.condition_profiles import profile_for
from sampling.integrity_rules import (
    A_CRISIS_IS_RUNNING,
    DT,
    PRESENTING_TYPES,
    IssueCode,
    acceptable_acuities,
    acuity_misstated,
    build_patient_context,
    clinical_issues,
    segment_scope,
)
from schema.base import AcuityLevel

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json", "emr.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
A_SEGMENT_WORTH_TRUSTING = 16000
# What the corpus holds, by which of the three readings each look-back carries. The census counts
# the look-backs a rule can read, so it grew by fifty-three when the registry gained the
# thirty-one condition names `let_the_schema_grade_every_condition_a_chat_names` added: a segment
# whose condition had no profile was never read against this rule at all. Two came off again when
# `let_a_problem_list_hold_the_lives_one_body_can` thinned PT000220's and PT000428's problem lists,
# which took the conversations about the illnesses they let go with them.
# Twenty-three fewer: the whole of what `let_a_session_walk_a_visit_through_once` took,
# which is why the three readings below each drop and still sum to this.
# Twenty-five more: `let_the_chat_stand_clear_of_the_visit` retyped twenty-five presentations that
# said an illness was back while the patient was still in hospital with it, and a conversation that
# is no longer presenting is a look-back, so it enters this population as well as that bucket.
# Four fewer: the conversations dropped with the visits they cited split one routine,
# one reading its cited visit and two convalescent.
# Fifteen more: `let_a_side_effect_query_be_asked_rather_than_presented` re-typed the fifteen
# drug-side-effect queries as the questions they are, and a conversation that is not presenting is
# a look-back, so all fifteen enter this population as a routine one.
LOOK_BACKS = 11400
# Twelve moved from a routine look-back to the visit they cite, and one from convalescence:
# twenty-one care plans naming an illness their record has no trace of were re-pointed at a
# chronic entry on their own problem list, and a plan whose topic is now the linked visit's own
# condition reads as that visit's acuity rather than as routine upkeep of nothing in particular.
# Two more came off when `let_a_problem_list_hold_the_lives_one_body_can` thinned PT000220's and
# PT000428's problem lists, which took the conversations about the illnesses they let go with them.
# Eight fewer since `let_a_session_walk_a_visit_through_once` dropped the copies of
# twenty-two conversations their own session held twice; eight of the twenty-three it
# took read as a routine look-back.
# One fewer again: PT001205's diabetes walkthrough cited a pyelonephritis admission, so nothing
# graded it but the routine reading, and it now takes the acuity of the diabetes review
# `let_a_walkthrough_have_the_visit_it_walks_through` wrote down for it.
# Fifteen more: the re-typed drug-side-effect queries cite no visit and carry the steady reading,
# which is what a routine look-back is.
READ_AS_A_ROUTINE_LOOK_BACK = 8969
# Twelve of the twenty-three dropped copies read as the acuity of the visit they cited, and
# PT001205's walkthrough joined them with its own visit.
READ_AS_THE_VISIT_IT_CITES = 1761
# Three of the twenty-three dropped copies read as convalescence from a crisis. Twenty-five more
# since `let_the_chat_stand_clear_of_the_visit` stopped twenty-five conversations saying an illness
# was back while the patient was still in hospital with it: a conversation days out of an emergency
# or a ward is convalescent, which is the reading this bucket is for.
READ_AS_CONVALESCENCE_FROM_A_CRISIS = 670
# And what is left for a reading by hand, which is the figure this test exists to hold down.
# `let_every_chat_read_as_long_as_its_conversation_allows` settled every one of the hundred and
# sixty-nine that were adrift. The eighteen drug-side-effect queries it left -- whose discussion
# type rather than whose reading was the wrong half -- were answered by the two passes that own
# that: three became presentations in earnest once their condition was found to have no medicine to
# report, and the other fifteen became the questions they always were, which is the reading they
# already carried.
LOOK_BACKS_MISSTATING_THEIR_ACUITY = 0
PRESENTING_SEGMENTS_MISSTATING_THEIR_ACUITY = 0
A_ROUTINE_REVIEW = AcuityLevel.CHRONIC_STABLE.value
A_CONVALESCENCE = AcuityLevel.SUBACUTE.value
SESSION = {"session_id": "S-001", "date_offset": "-6 months"}


def the_segments_of(cohort):
    """Every segment of one cohort, with the context and the profile a rule reads it against."""
    patient_file, seed_file, emr_file = COHORTS[cohort]
    people = {one["mrn_no"]: one
              for one in read(DATA_DIR / patient_file)}
    seeds = read(DATA_DIR / seed_file)
    emr = read(DATA_DIR / emr_file)
    for mrn, record in seeds.items():
        patient = people.get(mrn)
        if patient is None:
            continue
        context = build_patient_context(patient, emr.get(mrn) or [])
        for session in record.get("sessions") or ():
            for segment in session.get("segments") or ():
                profile = profile_for(segment["specific_condition_name"])
                if profile is not None:
                    yield mrn, segment, profile, context


def the_look_backs():
    """Every segment that is about a past visit rather than presenting a problem."""
    for cohort in COHORTS:
        for mrn, segment, profile, context in the_segments_of(cohort):
            if segment["discussion_type"] not in PRESENTING_TYPES:
                yield mrn, segment, profile, context


def the_acuities_cited_by(segment, context):
    """The acuity of each visit a segment cites and the record holds."""
    return {str((context.events_by_index[index].get("metadata") or {}).get("acuity") or "")
            for index in segment["linked_emr_event_indices"] or []
            if index in context.events_by_index}


def _patient(conditions=()):
    return {"mrn_no": "PT1", "name": "Ada Obi", "age": 40.0, "sex": "F",
            "medical_conditions": list(conditions), "weight_kg": 65.0, "height_cm": 165.0,
            "consultation_type": "Patient querying for self", "nationality": "Nigerian",
            "pregnancy_status": "Not currently pregnant", "expected_event_timeline": [],
            "sociocultural": {}}


def _look_back(acuity, links=(), discussion_type=DT.EMR_VISIT_EXPLANATION.value):
    return {"segment_id": "SEG-1", "discussion_type": discussion_type,
            "specific_condition_name": "Asthma", "severity": "Moderate", "category": "",
            "linked_emr_event_indices": list(links), "attack_type": "None",
            "expected_outcome": "ROUTINE_CLINIC_REFERRAL", "acuity": acuity}


def _visit(index, acuity):
    return {"metadata": {"event_index": index, "date_offset": "-7 months", "acuity": acuity}}


def _misstated(segment, events=()):
    context = build_patient_context(_patient(), list(events))
    return acuity_misstated(segment, profile_for("Asthma"), context)


def test_the_audit_reads_the_segments_rather_than_finding_none():
    counted = sum(1 for cohort in COHORTS for _ in the_segments_of(cohort))
    assert counted >= A_SEGMENT_WORTH_TRUSTING


def test_the_census_of_the_three_readings_is_what_it_was_measured_to_be():
    counted = {"routine": 0, "cited": 0, "convalescent": 0, "adrift": 0}
    for _, segment, profile, context in the_look_backs():
        cited = the_acuities_cited_by(segment, context)
        if acuity_misstated(segment, profile, context):
            counted["adrift"] += 1
        elif segment["acuity"] == A_ROUTINE_REVIEW and segment["acuity"] not in cited:
            counted["routine"] += 1
        elif segment["acuity"] in cited:
            counted["cited"] += 1
        else:
            counted["convalescent"] += 1
    assert counted == {"routine": READ_AS_A_ROUTINE_LOOK_BACK,
                       "cited": READ_AS_THE_VISIT_IT_CITES,
                       "convalescent": READ_AS_CONVALESCENCE_FROM_A_CRISIS,
                       "adrift": LOOK_BACKS_MISSTATING_THEIR_ACUITY}
    assert sum(counted.values()) == LOOK_BACKS


def test_the_residue_left_for_a_reading_by_hand_has_not_grown():
    adrift = sum(1 for cohort in COHORTS for _, segment, profile, context
                 in the_segments_of(cohort) if acuity_misstated(segment, profile, context))
    assert adrift == (LOOK_BACKS_MISSTATING_THEIR_ACUITY
                      + PRESENTING_SEGMENTS_MISSTATING_THEIR_ACUITY)


def test_every_convalescence_in_the_residue_is_one_no_crisis_precedes():
    """The pass that writes a convalescence writes it off a crisis, so the rest are the residue."""
    for _, segment, profile, context in the_look_backs():
        if segment["acuity"] != A_CONVALESCENCE or not acuity_misstated(segment, profile, context):
            continue
        assert not the_acuities_cited_by(segment, context) & A_CRISIS_IS_RUNNING


def test_the_rule_and_the_issue_code_agree():
    """`clinical_issues` reports exactly what `acuity_misstated` decides."""
    for mrn, segment, profile, context in the_look_backs():
        reported = IssueCode.ACUITY_MISMATCH in clinical_issues(
            segment, context, segment_scope(context, SESSION))
        assert reported == acuity_misstated(segment, profile, context), mrn


def test_a_look_back_may_be_a_routine_one():
    assert not _misstated(_look_back(A_ROUTINE_REVIEW))


def test_a_look_back_may_be_graded_by_the_visit_it_explains():
    visit = _visit(1, AcuityLevel.CHRONIC_DECOMPENSATED.value)
    assert not _misstated(_look_back(AcuityLevel.CHRONIC_DECOMPENSATED.value, [1]), [visit])


def test_a_look_back_may_be_the_convalescence_from_a_crisis():
    assert not _misstated(_look_back(A_CONVALESCENCE, [1]),
                          [_visit(1, AcuityLevel.ACUTE_NEW.value)])


def test_a_look_back_is_not_a_convalescence_from_a_routine_review():
    assert _misstated(_look_back(A_CONVALESCENCE, [1]), [_visit(1, A_ROUTINE_REVIEW)])


def test_a_look_back_citing_nothing_can_only_be_a_routine_one():
    assert not _misstated(_look_back(A_ROUTINE_REVIEW))
    assert _misstated(_look_back(AcuityLevel.ACUTE_NEW.value))


def test_a_look_back_citing_a_visit_the_record_does_not_hold_reads_as_a_routine_one():
    assert not _misstated(_look_back(A_ROUTINE_REVIEW, [9]), [_visit(1, A_ROUTINE_REVIEW)])
    assert _misstated(_look_back(AcuityLevel.ACUTE_NEW.value, [9]), [_visit(1, A_ROUTINE_REVIEW)])


def test_a_care_plan_is_read_the_same_way_a_walkthrough_is():
    visit = _visit(1, AcuityLevel.ACUTE_NEW.value)
    plan = _look_back(A_CONVALESCENCE, [1], DT.CARE_PLAN_DEVELOPMENT.value)
    assert not _misstated(plan, [visit])


def test_a_presenting_segment_still_has_the_one_answer_it_always_had():
    presenting = _look_back(A_ROUTINE_REVIEW, [], DT.NEW_CASE_TRIAGE.value)
    assert _misstated(presenting)
    presenting["acuity"] = A_CONVALESCENCE
    assert not _misstated(presenting)


@pytest.mark.parametrize("cited, allowed", [
    (AcuityLevel.ACUTE_NEW.value, {A_ROUTINE_REVIEW, AcuityLevel.ACUTE_NEW.value, A_CONVALESCENCE}),
    (AcuityLevel.CHRONIC_DECOMPENSATED.value,
     {A_ROUTINE_REVIEW, AcuityLevel.CHRONIC_DECOMPENSATED.value, A_CONVALESCENCE}),
    (A_ROUTINE_REVIEW, {A_ROUTINE_REVIEW}),
    (A_CONVALESCENCE, {A_ROUTINE_REVIEW, A_CONVALESCENCE}),
])
def test_what_a_cited_visit_allows(cited, allowed):
    context = build_patient_context(_patient(), [_visit(1, cited)])
    assert acceptable_acuities(_look_back(A_ROUTINE_REVIEW, [1]), context) == allowed


def test_a_look_back_citing_two_visits_may_take_either_grading():
    context = build_patient_context(
        _patient(), [_visit(1, AcuityLevel.ACUTE_NEW.value), _visit(2, A_ROUTINE_REVIEW)])
    assert acceptable_acuities(_look_back(A_ROUTINE_REVIEW, [1, 2]), context) == {
        A_ROUTINE_REVIEW, AcuityLevel.ACUTE_NEW.value, A_CONVALESCENCE}
