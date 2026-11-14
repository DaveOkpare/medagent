"""Every conversation says how long its complaint has been running as its own kind allows.

Covers `let_every_chat_read_as_long_as_its_conversation_allows`, and carries the audit itself: in
neither cohort does a segment carry a reading `acceptable_acuities` disallows, bar the eighteen
whose discussion type rather than whose reading is the half that is wrong.

Those eighteen are one shape, and the figure is recorded rather than asserted away: the one side
`let_a_chat_only_patient_take_the_surplus` writes as a presentation is a query about what a drug is
doing to the patient, and the schema would read ten of them as a decompensation and eight as a
fresh problem although the illness has not worsened and the laceration is not new.

Sixty-eight of the hundred and eleven look-backs this pass regraded do have a crisis visit about
the same condition earlier in their chart. That is recorded too, because it is not evidence the
citation was the wrong half: the brief quotes the visit it cites, so what the conversation is about
is written into its prose.
"""

import pathlib

from data.corpus_files import read
from data.condition_profiles import profile_for
from sampling.add_segment_details import A_SEVERITY_CLAUSE_OPENS, _ACUITY_LAY, _SEVERITY_LAY
from sampling.integrity_rules import (
    PRESENTING_TYPES,
    DT,
    acceptable_acuities,
    build_patient_context,
    encounter_matches,
    expected_acuity,
)
from sampling.let_a_chat_only_patient_take_the_surplus import ANOTHER_SIDE_OF_IT
from sampling.let_every_chat_read_as_long_as_its_conversation_allows import (
    A_DRUG_QUERY_OPENS,
    BRIEFS_STATING_THE_READING_IN_WORDS,
    LOOK_BACKS_READ_BY_THE_VISIT_THEY_ARE_ABOUT,
    LOOK_BACKS_WITH_A_CRISIS_VISIT_ELSEWHERE_IN_THE_CHART,
    OF_THOSE_CITING_A_CRISIS,
    OF_THOSE_CITING_NO_VISIT_AT_ALL,
    OF_THOSE_CITING_A_ROUTINE_REVIEW,
    PRESENTING_SEGMENTS_READ_BY_THE_SCHEMA,
    READINGS_LEFT_BECAUSE_THE_TYPE_IS_THE_LOOSE_END,
    READINGS_SETTLED,
    READINGS_THE_RULE_FAULTS,
    TIERS_THAT_FOLLOW,
    needs_the_reading_its_conversation_allows,
    the_reading_settled,
    the_tier_the_reading_gives,
    the_type_is_the_loose_end,
)
from schema.base import AcuityLevel, ComorbidityBurden

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json", "emr.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
A_SEGMENT_WORTH_TRUSTING = 16000
A_ROUTINE_LOOK_BACK = AcuityLevel.CHRONIC_STABLE.value
NO_BACKGROUND_ILLNESS = ComorbidityBurden.NONE.value


def the_segments():
    """Every segment in either cohort, with its patient and the rules context."""
    for patient_file, seed_file, emr_file in COHORTS.values():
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
                    yield mrn, segment, context, emr.get(mrn) or []


def test_the_audit_reads_the_segments_rather_than_finding_none():
    assert sum(1 for _ in the_segments()) >= A_SEGMENT_WORTH_TRUSTING


def test_no_conversation_reads_longer_than_its_own_kind_allows():
    faulted = [(mrn, segment["segment_id"])
               for mrn, segment, context, _ in the_segments()
               if needs_the_reading_its_conversation_allows(segment, context)
               and not the_type_is_the_loose_end(segment)]
    assert faulted == []


def test_no_reading_is_left_for_another_pass_at_all():
    left = [(mrn, segment["segment_id"])
            for mrn, segment, context, _ in the_segments()
            if needs_the_reading_its_conversation_allows(segment, context)]
    assert len(left) == READINGS_LEFT_BECAUSE_THE_TYPE_IS_THE_LOOSE_END


def test_every_drug_query_in_the_corpus_asks_rather_than_presents():
    """The type was the loose end, and `let_a_side_effect_query_be_asked_rather_than_presented`
    pulled it: a conversation reporting what a drug is doing to the patient is no longer written as
    a presentation of the illness anywhere in either cohort."""
    for mrn, segment, _, _ in the_segments():
        if the_type_is_the_loose_end(segment):
            assert segment["discussion_type"] not in PRESENTING_TYPES, mrn


def test_the_side_the_exemption_names_is_one_that_pass_really_writes():
    """The exemption is keyed to another pass's own wording, so it cannot drift unnoticed."""
    assert any(A_DRUG_QUERY_OPENS in side.scene for side in ANOTHER_SIDE_OF_IT)
    assert sum(1 for side in ANOTHER_SIDE_OF_IT
               if side.kind in PRESENTING_TYPES) == 1


def test_every_presenting_segment_reads_as_the_schema_says():
    adrift = [(mrn, segment["segment_id"])
              for mrn, segment, context, _ in the_segments()
              if segment["discussion_type"] in PRESENTING_TYPES
              and not the_type_is_the_loose_end(segment)
              and segment["acuity"] != expected_acuity(
                  segment, profile_for(segment["specific_condition_name"]), context)]
    assert adrift == []


def test_every_look_back_reads_as_one_of_the_three_the_corpus_writes():
    for mrn, segment, context, _ in the_segments():
        if segment["discussion_type"] in PRESENTING_TYPES:
            continue
        assert segment["acuity"] in acceptable_acuities(segment, context), (
            mrn, segment["segment_id"])


def test_every_tier_still_follows_the_reading_it_is_derived_from():
    adrift = [(mrn, segment["segment_id"])
              for mrn, segment, context, _ in the_segments()
              if segment.get("complexity")
              and segment["complexity"] != the_tier_the_reading_gives(segment, context)]
    assert adrift == []


def test_every_brief_stating_a_reading_states_the_one_its_field_holds():
    for mrn, segment, _, _ in the_segments():
        if A_SEVERITY_CLAUSE_OPENS not in segment["details"]:
            continue
        said = f"{A_SEVERITY_CLAUSE_OPENS}{_SEVERITY_LAY[segment['severity']]}; " \
               f"{_ACUITY_LAY[segment['acuity']]}."
        assert said in segment["details"], (mrn, segment["segment_id"])


def test_the_crisis_visit_elsewhere_in_the_chart_is_recorded_not_repaired():
    """A crisis visit the segment does not cite is not evidence its citation is wrong."""
    counted = 0
    for _, segment, context, events in the_segments():
        if segment["discussion_type"] in PRESENTING_TYPES:
            continue
        cites = segment["linked_emr_event_indices"] or []
        visit = context.events_by_index.get(cites[0]) if cites else None
        if visit is None or (visit["metadata"].get("acuity") or "") in {
                AcuityLevel.ACUTE_NEW.value, AcuityLevel.CHRONIC_DECOMPENSATED.value}:
            continue
        if segment["acuity"] != A_ROUTINE_LOOK_BACK:
            continue
        counted += sum(1 for event in events
                       if (event.get("metadata") or {}).get("acuity") in {
                           AcuityLevel.ACUTE_NEW.value, AcuityLevel.CHRONIC_DECOMPENSATED.value}
                       and encounter_matches(event, segment["specific_condition_name"]))
    assert counted > 0


def test_the_census_is_what_it_was_measured_to_be():
    """The figures the docstring states, so a later reader can check them against the corpus."""
    assert READINGS_THE_RULE_FAULTS == (PRESENTING_SEGMENTS_READ_BY_THE_SCHEMA
                                        + LOOK_BACKS_READ_BY_THE_VISIT_THEY_ARE_ABOUT)
    assert LOOK_BACKS_READ_BY_THE_VISIT_THEY_ARE_ABOUT == (OF_THOSE_CITING_A_ROUTINE_REVIEW
                                                           + OF_THOSE_CITING_NO_VISIT_AT_ALL
                                                           + OF_THOSE_CITING_A_CRISIS)
    assert READINGS_SETTLED + READINGS_LEFT_BECAUSE_THE_TYPE_IS_THE_LOOSE_END == (
        READINGS_THE_RULE_FAULTS)
    assert TIERS_THAT_FOLLOW == 86
    assert BRIEFS_STATING_THE_READING_IN_WORDS == 40
    assert LOOK_BACKS_WITH_A_CRISIS_VISIT_ELSEWHERE_IN_THE_CHART == 68


def _visit(index, acuity):
    return {"metadata": {"event_index": index, "date_offset": "-7 months", "acuity": acuity,
                         "severity": "Moderate", "setting": "Outpatient Clinic",
                         "linked_condition": "Chronic leg ulcer"},
            "diagnoses": [{"name": "Chronic leg ulcer", "icd10_code": "L97.9"}]}


def _context(*visits):
    """A real rules context, because the readings consult the patient as well as the visits."""
    patient = {"mrn_no": "PT1", "name": "Ada Obi", "age": 40.0, "sex": "F",
               "medical_conditions": [], "weight_kg": 65.0, "height_cm": 165.0,
               "consultation_type": "Patient querying for self", "nationality": "Nigerian",
               "pregnancy_status": "Not currently pregnant", "baseline_comorbidity_burden": NO_BACKGROUND_ILLNESS,
               "expected_event_timeline": [], "sociocultural": {}}
    return build_patient_context(patient, list(visits))


def _segment(discussion_type, acuity, cites=(), details=""):
    return {"segment_id": "SEG-01", "discussion_type": discussion_type,
            "specific_condition_name": "Chronic leg ulcer", "severity": "Moderate",
            "acuity": acuity, "category": "Dermatology & Wound Care",
            "complexity": "Tier 1: Acute / Simple Cases/Illnesses",
            "linked_emr_event_indices": list(cites), "details": details}


def test_a_look_back_claiming_a_crisis_takes_its_visits_reading():
    segment = _segment(DT.EMR_VISIT_EXPLANATION.value,
                       AcuityLevel.CHRONIC_DECOMPENSATED.value, [1])
    context = _context(_visit(1, A_ROUTINE_LOOK_BACK))
    assert the_reading_settled(segment, context)
    assert segment["acuity"] == A_ROUTINE_LOOK_BACK
    assert not the_reading_settled(segment, context)


def test_a_look_back_citing_nothing_takes_the_routine_reading():
    segment = _segment(DT.EMR_VISIT_EXPLANATION.value, AcuityLevel.SUBACUTE.value)
    context = _context()
    assert the_reading_settled(segment, context)
    assert segment["acuity"] == A_ROUTINE_LOOK_BACK


def test_a_reading_its_conversation_allows_is_left_alone():
    segment = _segment(DT.EMR_VISIT_EXPLANATION.value, A_ROUTINE_LOOK_BACK, [1])
    context = _context(_visit(1, AcuityLevel.ACUTE_NEW.value))
    assert not the_reading_settled(segment, context)
    assert segment["acuity"] == A_ROUTINE_LOOK_BACK


def test_the_tier_follows_the_reading():
    segment = _segment(DT.EMR_VISIT_EXPLANATION.value,
                       AcuityLevel.CHRONIC_DECOMPENSATED.value, [1])
    context = _context(_visit(1, A_ROUTINE_LOOK_BACK))
    the_reading_settled(segment, context)
    assert segment["complexity"] == the_tier_the_reading_gives(segment, context)


def test_a_drug_query_is_left_for_the_pass_that_owns_its_type():
    details = ("Babiker is reporting something they think the medicine for Obesity is doing to"
               " them and wants to know whether to carry on taking it.")
    segment = _segment(DT.NEW_CASE_TRIAGE.value, A_ROUTINE_LOOK_BACK, details=details)
    context = _context()
    assert the_type_is_the_loose_end(segment)
    assert not the_reading_settled(segment, context)
    assert segment["acuity"] == A_ROUTINE_LOOK_BACK


def test_a_presenting_brief_states_the_reading_it_moves_to():
    said = (f"{A_SEVERITY_CLAUSE_OPENS}{_SEVERITY_LAY['Moderate']}; "
            f"{_ACUITY_LAY[A_ROUTINE_LOOK_BACK]}.")
    segment = _segment(DT.NEW_CASE_TRIAGE.value, A_ROUTINE_LOOK_BACK,
                       details=f"Ada opens with something. {said} By the end: something.")
    context = _context()
    assert the_reading_settled(segment, context)
    assert _ACUITY_LAY[segment["acuity"]] in segment["details"]
    assert _ACUITY_LAY[A_ROUTINE_LOOK_BACK] not in segment["details"]
