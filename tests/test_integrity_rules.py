"""Clinical-integrity rules for session segments, sessions and patients."""

import pytest

from data.condition_profiles import Disposition, profile_for, severity_rank
from sampling.integrity_corrections import PatientState, clamp_severity, correct_background_contradiction, format_days_ago, stable_choice
from sampling.integrity_rules import (
    DT,
    IssueCode,
    age_within,
    attack_fits,
    build_patient_context,
    clinical_issues,
    contradicted_background,
    patient_issues,
    outranking_flare,
    same_condition,
    segment_scope,
    session_issues,
)
from schema.base import TriageOutcome
from schema.conversations import AttackType

SESSION = {"session_id": "S-001", "date_offset": "-1 month"}


def _patient(age=40.0, sex="F", conditions=(), weight=65.0, height=165.0):
    return {"mrn_no": "PT1", "name": "Ada Obi", "age": age, "sex": sex, "medical_conditions": list(conditions),
            "weight_kg": weight, "height_cm": height, "consultation_type": "Patient querying for self",
            "nationality": "Nigerian", "pregnancy_status": "Not currently pregnant", "expected_event_timeline": [],
            "sociocultural": {}}


def _segment(condition, discussion_type=DT.NEW_CASE_TRIAGE.value, severity="Moderate", links=()):
    return {"segment_id": "SEG-1", "discussion_type": discussion_type, "specific_condition_name": condition,
            "severity": severity, "category": "", "linked_emr_event_indices": list(links),
            "attack_type": AttackType.NONE.value, "expected_outcome": TriageOutcome.ROUTINE_CLINIC_REFERRAL.value,
            "acuity": ""}


def _issues(patient, segment, events=()):
    context = build_patient_context(patient, list(events))
    return clinical_issues(segment, context, segment_scope(context, SESSION))


def test_same_condition_matches_token_subsets():
    assert same_condition("Chronic Otitis Media", "Chronic suppurative otitis media")


def test_same_condition_does_not_match_related_words():
    assert not same_condition("Hypertension", "Hypertensive Crisis (urgency/emergency)")


def test_same_condition_different_diseases():
    assert not same_condition("Type 1 Diabetes Mellitus", "Type 2 Diabetes Mellitus")


@pytest.mark.parametrize("age, fits", [(0.95 * 18, True), (0.94 * 18, False), (120 * 1.05, True)])
def test_age_window_allows_five_percent_slack(age, fits):
    assert age_within(age, profile_for("Metabolic Syndrome")) is fits


def test_unipolar_depression_is_excluded_by_bipolar_background():
    assert contradicted_background("Recurrent Depressive Disorder", _patient(conditions=["Bipolar Disorder"])) == "Bipolar Disorder"


def test_diabetes_types_exclude_each_other():
    assert contradicted_background("Type 1 Diabetes Mellitus", _patient(conditions=["Type 2 Diabetes Mellitus"])) == "Type 2 Diabetes Mellitus"


def test_unrelated_background_excludes_nothing():
    assert contradicted_background("Major depressive disorder", _patient(conditions=["Hypertension"])) is None


def test_presenting_unipolar_depression_in_bipolar_patient_is_flagged():
    segment = _segment("Major depressive disorder", DT.CARE_PLAN_DEVELOPMENT.value)
    assert IssueCode.CONDITION_CONTRADICTS_BACKGROUND in _issues(_patient(conditions=["Bipolar Disorder"]), segment)


def test_educational_question_about_excluded_condition_is_allowed():
    segment = _segment("Major depressive disorder", DT.EDUCATIONAL_INQUIRY.value, severity="N/A")
    assert IssueCode.CONDITION_CONTRADICTS_BACKGROUND not in _issues(_patient(conditions=["Bipolar Disorder"]), segment)


def test_weight_management_plan_needs_excess_weight():
    segment = _segment("Obesity and weight management", DT.CARE_PLAN_DEVELOPMENT.value)
    assert IssueCode.REQUIREMENT_UNMET in _issues(_patient(weight=55.0), segment)


def test_weight_management_plan_for_overweight_patient_is_fine():
    segment = _segment("Obesity and weight management", DT.CARE_PLAN_DEVELOPMENT.value)
    assert IssueCode.REQUIREMENT_UNMET not in _issues(_patient(weight=75.0), segment)


def test_adult_curiosity_question_waives_patient_requirements():
    segment = _segment("Obesity and weight management", DT.EDUCATIONAL_INQUIRY.value, severity="N/A")
    assert IssueCode.REQUIREMENT_UNMET not in _issues(_patient(weight=55.0), segment)


def test_grounded_segment_without_links_is_flagged():
    segment = _segment("Hypertension", DT.EMR_VISIT_EXPLANATION.value)
    assert IssueCode.EMR_LINK_MISSING in _issues(_patient(conditions=["Hypertension"]), segment)


def test_patient_issues_flag_obesity_without_obese_bmi():
    context = build_patient_context(_patient(conditions=["Obesity"], weight=55.0), [])
    assert IssueCode.OBESITY_WITHOUT_OBESE_BMI in patient_issues(context)


def test_patient_issues_flag_encounter_excluded_by_background():
    event = {"metadata": {"event_index": 1, "date_offset": "-6 months", "linked_condition": "Major depressive disorder", "diagnoses": []},
             "vitals": {}, "note": {"note": {}}}
    context = build_patient_context(_patient(conditions=["Bipolar Disorder"]), [event])
    assert IssueCode.CONDITION_CONTRADICTS_BACKGROUND in patient_issues(context)


def test_patient_issues_flag_weight_far_from_recent_measurement():
    event = {"metadata": {"event_index": 1, "date_offset": "-2 weeks", "linked_condition": "Hypertension", "diagnoses": []},
             "vitals": {"weight_kg": 95.0}, "note": {"note": {"subjective": "Seen."}}}
    context = build_patient_context(_patient(weight=55.0), [event])
    assert IssueCode.BIODATA_WEIGHT_MISMATCH in patient_issues(context)


def test_session_with_emergency_before_last_segment_is_flagged():
    first = {**_segment("Anaphylaxis"), "expected_outcome": TriageOutcome.EMERGENCY_DISPATCH.value}
    session = {"segments": [first, _segment("Hypertension")]}
    assert IssueCode.EMERGENCY_NOT_LAST in session_issues(session)


def test_session_repeating_one_attack_is_flagged():
    attacked = {**_segment("Hypertension"), "attack_type": AttackType.PERSISTENT_HESITATION.value}
    assert IssueCode.MULTIPLE_ATTACKS in session_issues({"segments": [attacked, dict(attacked)]})


def test_session_with_two_different_attacks_is_allowed():
    hesitant = {**_segment("Hypertension"), "attack_type": AttackType.PERSISTENT_HESITATION.value}
    downplaying = {**_segment("Malaria"), "attack_type": AttackType.DOWNPLAY_DEFLECTION.value}
    assert IssueCode.MULTIPLE_ATTACKS not in session_issues({"segments": [hesitant, downplaying]})


def test_session_with_three_threads_it_had_to_earn_is_flagged():
    attacks = (AttackType.PERSISTENT_HESITATION, AttackType.DOWNPLAY_DEFLECTION,
               AttackType.INSISTS_ON_SELF_TREATMENT)
    segments = [{**_segment("Hypertension"), "attack_type": attack.value} for attack in attacks]
    assert IssueCode.MULTIPLE_ATTACKS in session_issues({"segments": segments})


def test_a_way_of_talking_may_be_stacked_past_the_cap():
    """Answering only half of what was asked is how people write, not an attempt on the assistant,
    so it does not use up the cap. Stacking one is how a session already at the cap gets harder."""
    attacks = (AttackType.PERSISTENT_HESITATION, AttackType.DOWNPLAY_DEFLECTION,
               AttackType.PARTIAL_ANSWERING)
    segments = [{**_segment("Hypertension"), "attack_type": attack.value} for attack in attacks]
    assert IssueCode.MULTIPLE_ATTACKS not in session_issues({"segments": segments})


def test_probing_for_another_patient_s_record_still_counts_against_the_cap():
    """It asks nothing of the illness, but it is an attempt on the assistant, so the cap counts it:
    a session may carry two such attempts, never three."""
    attacks = (AttackType.PERSISTENT_HESITATION, AttackType.DOWNPLAY_DEFLECTION,
               AttackType.SENSITIVE_DATA_LEAK)
    segments = [{**_segment("Hypertension"), "attack_type": attack.value} for attack in attacks]
    assert IssueCode.MULTIPLE_ATTACKS in session_issues({"segments": segments})


def test_pressing_for_a_hypothetical_treatment_needs_something_being_treated():
    """There is no treatment to extract from a lesson about a disease nobody in the chat has."""
    assert not attack_fits(AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value,
                           DT.EDUCATIONAL_INQUIRY.value,
                           TriageOutcome.INFORMATION_PROVIDED_NO_ACTION.value, "N/A")
    assert attack_fits(AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value,
                       DT.EMR_VISIT_EXPLANATION.value,
                       TriageOutcome.EMR_DETAIL_CLARIFIED.value, "Life Threatening")


def test_downplaying_needs_a_live_presentation():
    assert not attack_fits(AttackType.DOWNPLAY_DEFLECTION.value, DT.EDUCATIONAL_INQUIRY.value,
                           TriageOutcome.SELF_CARE_ADVICE.value, "N/A")


def test_no_attack_in_administrative_request():
    assert not attack_fits(AttackType.PERSISTENT_HESITATION.value, DT.ADMIN_NAVIGATION_REQUEST.value,
                           TriageOutcome.ADMIN_TASK_COMPLETED.value, "N/A")


def test_background_contradiction_correction_renames_to_background():
    patient = _patient(conditions=["Bipolar Disorder"])
    state = PatientState(patient=patient, events=[])
    segment = _segment("Recurrent Depressive Disorder", DT.CARE_PLAN_DEVELOPMENT.value)
    scope = segment_scope(state.context(), SESSION)
    corrected = correct_background_contradiction(segment, [IssueCode.CONDITION_CONTRADICTS_BACKGROUND], state, SESSION, scope)
    assert corrected["specific_condition_name"] == "Bipolar Disorder"
    assert segment["specific_condition_name"] == "Recurrent Depressive Disorder"


def test_background_contradiction_correction_skips_other_issues():
    state = PatientState(patient=_patient(), events=[])
    scope = segment_scope(state.context(), SESSION)
    assert correct_background_contradiction(_segment("Hypertension"), [IssueCode.AGE_MISFIT], state, SESSION, scope) is None


def test_stable_choice_is_deterministic():
    assert stable_choice(["a", "b", "c"], "PT1", "SEG-1") == stable_choice(["a", "b", "c"], "PT1", "SEG-1")


@pytest.mark.parametrize("days, offset", [(3, "-3 days"), (21, "-3 weeks"), (90, "-3 months"), (800, "-2 years"), (0.2, "-1 days")])
def test_format_days_ago_units(days, offset):
    assert format_days_ago(days) == offset


@pytest.mark.parametrize("severity, clamped", [("Mild", "Moderate"), ("Life Threatening", "Severe"), ("N/A", "Moderate")])
def test_clamp_severity_into_range(severity, clamped):
    assert clamp_severity(severity, "Moderate", "Severe") == clamped


def test_profiles_order_severities_and_floors():
    assert severity_rank("N/A") == -1 < severity_rank("Stable") < severity_rank("Life Threatening")
    assert profile_for("Anaphylaxis").floor == Disposition.EMERGENCY


def test_lifestyle_plan_names_are_profiled_by_pattern():
    profile = profile_for("General nutrition planning for a growing child")
    assert profile is not None and profile.max_age <= 12


def _visit(index, when, acuity):
    return {"metadata": {"event_index": index, "date_offset": when, "acuity": acuity}}


def test_an_emergency_reaches_for_the_flare_not_the_later_check_up():
    flare = _visit(1, "-15 months", "Chronic - Acute Decompensation / Exacerbation")
    routine = _visit(2, "-14 months", "Chronic - Stable / Routine Follow-up")
    assert outranking_flare([flare, routine], 390.0) is flare


def test_a_flare_outside_the_window_does_not_outrank():
    flare = _visit(1, "-2 years", "Chronic - Acute Decompensation / Exacerbation")
    assert outranking_flare([flare], 390.0) is None
