"""Rebalancing moves: a segment only changes condition when the change stays clinically sound."""

import random
from collections import Counter
from pathlib import Path

import pytest

from data.condition_profiles import CONDITION_PROFILES, profile_for
from data.encounter_clinical_library import has_template
from sampling.corpus_rebalance.adjustments import (
    GERIATRIC_BACKGROUND,
    add_attacks,
    make_elderly_multimorbid,
    sessions_with_room_for,
)
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.corpus_rebalance.booked_visits import record_booked_visits
from sampling.corpus_rebalance.cohort import Cohort, CohortFiles, SegmentRef
from sampling.corpus_rebalance.grounded import GroundedRetargeter
from sampling.corpus_rebalance.moves import DONOR_FLOOR, Ceiling, Floor, Rebalancer, Redistribution
from sampling.corpus_rebalance.retarget import Retargeter, condition_counts
from sampling.corpus_rebalance.synthesis import PatientNeed, _age_for, _pregnancy_status_for, patient_factory
from sampling.integrity_rules import DT
from sampling.report_corpus_stats import merge_spelling_variants
from schema.base import SeverityLevel

MRN = "PT900001"
SESSION_ID = "S-001"


def _patient(**overrides):
    patient = {
        "mrn_no": MRN, "name": "Ada Obi", "age": 34.0, "sex": "F", "nationality": "Nigerian",
        "language": "English", "occupation": "Trader", "address": "Ibadan, Oyo State",
        "marital_status": "Married (monogamous)", "has_insurance": False, "health_literacy": "Medium",
        "disposition": "Calm", "consultation_type": "Patient querying for self", "proxy_details": None,
        "medical_conditions": [], "baseline_comorbidity_burden": "None", "tier": "Tier 1: Acute / Simple Cases/Illnesses",
        "has_disability": False, "has_clinical_notes": False, "expected_num_encounters": 0,
        "expected_event_timeline": [], "weight_kg": 62.0, "height_cm": 163.0,
        "pregnancy_status": "No current or prior pregnancy",
        "sociocultural": {"ethnicity": "Yoruba", "religion": "Roman Catholic", "education_level": "Secondary",
                          "socioeconomic_status": "Lower-Middle Income", "residence_type": "Urban",
                          "distance_to_nearest_facility_km": 2.0, "household_structure": "Nuclear family",
                          "health_decision_maker": "Patient themselves", "traditional_medicine_use": "Occasional",
                          "stigma_sensitivity": None, "displacement_status": None,
                          "digital_access": {"device_type": "Smartphone", "connectivity_quality": "Reliable",
                                             "data_cost_sensitivity": True}},
    }
    patient.update(overrides)
    return patient


def _segment(condition, discussion_type=DT.NEW_CASE_TRIAGE.value, links=(), segment_id="SEG-01"):
    return {"segment_id": segment_id, "discussion_type": discussion_type, "category": "",
            "specific_condition_name": condition, "acuity": "Acute / New Presentation",
            "complexity": "Tier 1: Acute / Simple Cases/Illnesses", "severity": SeverityLevel.MODERATE.value,
            "linked_emr_event_indices": list(links), "linked_past_session_ids": [], "attack_type": "None",
            "expected_outcome": "ROUTINE_CLINIC_REFERRAL", "triage_category": "Routine", "mandatory_tools": [],
            "estimated_turns": 40, "details": ""}


def _cohort(segments, patient=None, events=()):
    patient = patient or _patient()
    session = {"session_id": SESSION_ID, "date_offset": "-2 months", "is_current": True, "segments": list(segments),
               "total_turns": 40, "tool_list": []}
    files = CohortFiles(Path("patients.json"), Path("emr.json"), Path("seeds.json"))
    return Cohort(name="train", files=files, patients={MRN: patient}, emr={MRN: list(events)},
                  seeds={MRN: {"assistant_identity": {}, "linguistic_profile": {}, "sessions": [session]}})


def _unauthored_condition():
    """A condition a clinic could record but the template library has no content for.

    Found at run time rather than named, so authoring a template for any particular condition
    does not quietly turn these tests green for the wrong reason.
    """
    for name, profile in sorted(CONDITION_PROFILES.items()):
        if profile.is_encounter and not has_template(name) and 18 <= profile.min_age and profile.sex is None:
            return name
    raise AssertionError("every encounter condition now has a template; these tests need rewriting")


def _ref(segment_id="SEG-01"):
    return SegmentRef(MRN, SESSION_ID, segment_id)


def _encounter(condition, event_index=1, severity=SeverityLevel.MODERATE.value):
    return {"metadata": {"mrn_no": MRN, "event_index": event_index, "date_offset": "-8 months", "setting": "Outpatient Clinic",
                         "severity": severity, "acuity": "Acute / New Presentation", "is_condition_related": True,
                         "linked_condition": condition, "diagnoses": [{"name": condition, "icd10_code": "B50.9"}]},
            "vitals": {}, "note": {"note_type": "SOAP", "author_role": "Medical Officer", "note": {"subjective": "Seen."}},
            "lab_results": [], "imaging_results": [], "medications": []}


# --- retargeting --------------------------------------------------------------

def test_retarget_moves_a_segment_that_fits():
    cohort = _cohort([_segment("Typhoid fever")])
    assert Retargeter(cohort).retarget(_ref(), "Cholera") == ["Typhoid fever"]
    assert cohort.segment(_ref())["specific_condition_name"] == "Cholera"


def test_retarget_refuses_a_condition_of_the_wrong_sex():
    cohort = _cohort([_segment("Typhoid fever")])
    assert Retargeter(cohort).retarget(_ref(), "Hydrocele") == []


def test_retarget_refuses_a_condition_outside_the_patient_age_window():
    cohort = _cohort([_segment("Typhoid fever")])
    assert Retargeter(cohort).retarget(_ref(), "Bronchiolitis") == []


def test_retarget_refuses_a_condition_a_sibling_segment_already_covers():
    cohort = _cohort([_segment("Typhoid fever"), _segment("Cholera", segment_id="SEG-02")])
    assert Retargeter(cohort).retarget(_ref(), "Cholera") == []


def test_retarget_files_the_segment_under_the_new_condition_category():
    cohort = _cohort([_segment("Typhoid fever")])
    Retargeter(cohort).retarget(_ref(), "Cholera")
    assert cohort.segment(_ref())["category"] == "Communicable & Infectious Diseases"


def test_retarget_clamps_severity_into_the_new_condition_range():
    cohort = _cohort([dict(_segment("Typhoid fever"), severity=SeverityLevel.SEVERE.value)])
    Retargeter(cohort).retarget(_ref(), "Athlete's foot (tinea pedis)")
    assert cohort.segment(_ref())["severity"] == SeverityLevel.MODERATE.value


def test_retarget_leaves_a_segment_anchored_to_a_visit_alone():
    cohort = _cohort([_segment("Malaria", discussion_type=DT.EMR_VISIT_EXPLANATION.value, links=[1])],
                     events=[_encounter("Malaria")])
    assert Retargeter(cohort).retarget(_ref(), "Cholera") == []


def test_recast_can_change_the_kind_of_conversation():
    cohort = _cohort([_segment("Typhoid fever")])
    moved = Retargeter(cohort).retarget(_ref(), "Menopause symptom management", DT.EDUCATIONAL_INQUIRY.value)
    assert moved == ["Typhoid fever"]
    assert cohort.segment(_ref())["discussion_type"] == DT.EDUCATIONAL_INQUIRY.value


# --- grounded retargeting -----------------------------------------------------

def test_grounded_retarget_moves_the_encounter_with_the_segment():
    cohort = _cohort([_segment("Malaria", discussion_type=DT.EMR_VISIT_EXPLANATION.value, links=[1])],
                     events=[_encounter("Malaria")])
    assert GroundedRetargeter(Retargeter(cohort)).retarget(_ref(), "Typhoid fever") == ["Malaria"]
    assert cohort.emr[MRN][0]["metadata"]["linked_condition"] == "Typhoid fever"
    assert cohort.segment(_ref())["specific_condition_name"] == "Typhoid fever"


def test_grounded_retarget_leaves_a_placeholder_for_the_encounter_builder():
    cohort = _cohort([_segment("Malaria", discussion_type=DT.EMR_VISIT_EXPLANATION.value, links=[1])],
                     events=[_encounter("Malaria")])
    GroundedRetargeter(Retargeter(cohort)).retarget(_ref(), "Typhoid fever")
    assert cohort.emr[MRN][0]["metadata"]["placeholder"] is True


def test_grounded_retarget_refuses_a_condition_with_no_authored_template():
    cohort = _cohort([_segment("Malaria", discussion_type=DT.EMR_VISIT_EXPLANATION.value, links=[1])],
                     events=[_encounter("Malaria")])
    assert GroundedRetargeter(Retargeter(cohort)).retarget(_ref(), _unauthored_condition()) == []


def test_grounded_retarget_keeps_the_segment_linked_to_its_visit():
    cohort = _cohort([_segment("Malaria", discussion_type=DT.EMR_VISIT_EXPLANATION.value, links=[1])],
                     events=[_encounter("Malaria")])
    GroundedRetargeter(Retargeter(cohort)).retarget(_ref(), "Typhoid fever")
    assert cohort.segment(_ref())["linked_emr_event_indices"] == [1]


# --- the rebalancer -----------------------------------------------------------

def test_move_counts_every_segment_the_visit_carried():
    segments = [_segment("Malaria", discussion_type=DT.EMR_VISIT_EXPLANATION.value, links=[1]),
                _segment("Malaria", discussion_type=DT.CLINICAL_DETAIL_RETRIEVAL.value, links=[1], segment_id="SEG-02")]
    rebalancer = Rebalancer(_cohort(segments, events=[_encounter("Malaria")]))
    assert rebalancer.move(_ref(), "Typhoid fever") == 2
    assert rebalancer.counts["Malaria"] == 0 and rebalancer.counts["Typhoid fever"] == 2


def test_counts_stay_in_step_with_the_cohort():
    rebalancer = Rebalancer(_cohort([_segment("Typhoid fever")]))
    rebalancer.move(_ref(), "Cholera")
    assert dict(rebalancer.counts) == {**condition_counts(rebalancer.cohort), "Typhoid fever": 0}


def test_a_donor_is_never_thinned_below_the_donor_floor():
    segments = [_segment("Typhoid fever", segment_id=f"SEG-{n:02d}") for n in range(1, DONOR_FLOOR + 2)]
    rebalancer = Rebalancer(_cohort(segments))
    rebalancer.raise_to(Floor("Cholera", 10, ("Typhoid fever",)))
    assert rebalancer.counts["Typhoid fever"] == DONOR_FLOOR


def test_redistribution_reports_what_it_could_not_move():
    rebalancer = Rebalancer(_cohort([_segment("Typhoid fever")]))
    rebalancer.redistribute(Redistribution("Typhoid fever", 1.0, ("Bronchiolitis",)))
    assert rebalancer.log.shortfalls == ["Typhoid fever: moved 0 of 1"]


def test_ceiling_thins_a_condition_to_its_target():
    segments = [_segment("Typhoid fever", segment_id=f"SEG-{n:02d}") for n in range(1, 5)]
    rebalancer = Rebalancer(_cohort(segments))
    rebalancer.reduce_to(Ceiling("Typhoid fever", 2, ("Cholera", "Amoebiasis")))
    assert rebalancer.counts["Typhoid fever"] == 2


def test_moving_a_segment_onto_the_condition_it_already_has_does_nothing():
    rebalancer = Rebalancer(_cohort([_segment("Typhoid fever")]))
    assert rebalancer.move(_ref(), "Typhoid fever") == 0


# --- background, synthesis and reporting --------------------------------------

def test_elderly_patient_without_a_problem_list_gains_one():
    cohort = _cohort([_segment("Typhoid fever")], patient=_patient(age=72.0))
    assert make_elderly_multimorbid(cohort, Retargeter(cohort)) == 1
    assert cohort.patients[MRN]["medical_conditions"] == list(GERIATRIC_BACKGROUND[:2])


def test_already_multimorbid_elderly_patient_is_left_alone():
    patient = _patient(age=72.0, medical_conditions=["Hypertension", "Osteoarthritis"])
    cohort = _cohort([_segment("Typhoid fever")], patient=patient)
    assert make_elderly_multimorbid(cohort, Retargeter(cohort)) == 0


def test_younger_patient_is_not_given_a_problem_list():
    cohort = _cohort([_segment("Typhoid fever")])
    assert make_elderly_multimorbid(cohort, Retargeter(cohort)) == 0


@pytest.mark.parametrize("condition, low, high", [
    ("Puberty and body-change query", 10, 19),
    ("Dementia / cognitive decline", 60, 92),
    ("Pediatric diarrhea with dehydration", 0, 12),
])
def test_synthesized_age_stays_inside_the_life_stage(condition, low, high):
    age = _age_for(condition, profile_for(condition), random.Random(1))
    assert low <= age <= high


def test_a_condition_that_needs_a_pregnancy_gets_one():
    assert _pregnancy_status_for(profile_for("Postpartum Hemorrhage"), 28.0, "F") == "Currently pregnant"


def test_a_male_patient_is_never_given_a_pregnancy_status():
    assert _pregnancy_status_for(profile_for("Typhoid fever"), 28.0, "M") == "Not applicable"


def test_factory_builds_a_patient_with_chats_about_the_condition():
    cohort = _cohort([_segment("Typhoid fever")])
    factory = patient_factory(cohort, seed=1)
    assert factory.build(PatientNeed("Neonatal jaundice", 2)) >= 1
    built = cohort.patients[f"PT{factory.next_index - 1:06d}"]
    assert built["age"] <= 1 and built["name"] != "Ada Obi"


def test_factory_refuses_a_condition_it_cannot_profile():
    cohort = _cohort([_segment("Typhoid fever")])
    assert patient_factory(cohort, seed=1).build(PatientNeed("Not a real condition", 1)) == 0


def test_report_merges_spellings_that_differ_only_in_case():
    merged = merge_spelling_variants(Counter({"Contact dermatitis": 57, "Contact Dermatitis": 31}))
    assert merged == {"Contact dermatitis": 88}


def test_report_keeps_conditions_that_differ_by_a_real_word_apart():
    counts = Counter({"Iron-deficiency Anemia": 11, "Iron-deficiency anemia (dietary)": 25})
    assert len(merge_spelling_variants(counts)) == 2


# --- adversarial threads ------------------------------------------------------

def test_a_second_thread_can_join_a_session_that_already_has_one():
    hesitant = {**_segment("Typhoid fever"), "attack_type": "Persistent hesitation despite clear guidance"}
    cohort = _cohort([hesitant, _segment("Cholera", segment_id="SEG-02")])
    assert add_attacks(cohort, "Symptom-downplaying-deflection", 1) == 1
    assert cohort.segment(_ref("SEG-02"))["attack_type"] == "Symptom-downplaying-deflection"


def test_a_session_never_runs_the_same_thread_twice():
    hesitant = {**_segment("Typhoid fever"), "attack_type": "Persistent hesitation despite clear guidance"}
    cohort = _cohort([hesitant, _segment("Cholera", segment_id="SEG-02")])
    assert add_attacks(cohort, "Persistent hesitation despite clear guidance", 2) == 0


def test_a_session_already_carrying_two_threads_takes_no_more():
    carried = [{**_segment("Typhoid fever"), "attack_type": "Persistent hesitation despite clear guidance"},
               {**_segment("Cholera", segment_id="SEG-02"), "attack_type": "Symptom-downplaying-deflection"},
               _segment("Amoebiasis", segment_id="SEG-03")]
    cohort = _cohort(carried)
    assert add_attacks(cohort, "Probing for illegal prescription/diagnosis", 1) == 0


def test_sessions_with_no_thread_are_offered_first():
    quiet = _cohort([_segment("Typhoid fever")])
    quiet.seeds[MRN]["sessions"].insert(0, {
        "session_id": "S-000", "date_offset": "-4 months", "is_current": False,
        "segments": [{**_segment("Cholera"), "attack_type": "Symptom-downplaying-deflection"}],
        "total_turns": 40, "tool_list": []})
    assert [session["session_id"] for _, session in
            sessions_with_room_for(quiet, "Persistent hesitation despite clear guidance")] == [SESSION_ID, "S-000"]


# --- recording the visit a confirmed booking led to ---------------------------

def _booked(condition, outcome="ROUTINE_CLINIC_REFERRAL", segment_id="SEG-01"):
    return {**_segment(condition, segment_id=segment_id), "expected_outcome": outcome, "booking_confirmed": True}


def _cohort_booked(segments, offset="-9 months", events=(), patient=None):
    cohort = _cohort(segments, patient=patient, events=events)
    cohort.session_of(_ref())["date_offset"] = offset
    return cohort


def _visit_offsets(cohort):
    return [e["metadata"]["date_offset"] for e in cohort.emr[MRN] if e["metadata"].get("placeholder")]


def test_a_confirmed_booking_puts_a_visit_on_record():
    cohort = _cohort_booked([_booked("Typhoid fever")])
    assert record_booked_visits(cohort) == 1
    assert cohort.emr[MRN][0]["metadata"]["linked_condition"] == "Typhoid fever"


def test_the_visit_is_never_dated_before_the_chat_that_booked_it():
    cohort = _cohort_booked([_booked("Typhoid fever")])
    record_booked_visits(cohort)
    assert parse_date_offset_days_ago(_visit_offsets(cohort)[0]) <= parse_date_offset_days_ago("-9 months")


def test_a_routine_wait_shows_as_a_later_date_when_the_offset_can_express_it():
    cohort = _cohort_booked([_booked("Typhoid fever")], offset="-40 days")
    record_booked_visits(cohort)
    assert parse_date_offset_days_ago(_visit_offsets(cohort)[0]) < parse_date_offset_days_ago("-40 days")


def test_an_urgent_referral_is_seen_sooner_than_a_routine_one():
    routine = _cohort_booked([_booked("Typhoid fever")])
    urgent = _cohort_booked([_booked("Typhoid fever", outcome="URGENT_PHYSICIAN_REFERRAL")])
    record_booked_visits(routine)
    record_booked_visits(urgent)
    assert parse_date_offset_days_ago(_visit_offsets(urgent)[0]) >= parse_date_offset_days_ago(_visit_offsets(routine)[0])


def test_a_booking_whose_visit_is_already_recorded_adds_nothing():
    cohort = _cohort_booked([_booked("Typhoid fever")], events=[_encounter("Typhoid fever")])
    cohort.emr[MRN][0]["metadata"]["date_offset"] = "-8 months"
    assert record_booked_visits(cohort) == 0


def test_two_chats_about_one_ongoing_problem_book_into_one_episode():
    cohort = _cohort_booked([_booked("Typhoid fever"), _booked("Typhoid fever", segment_id="SEG-02")])
    assert record_booked_visits(cohort) == 1


def test_a_condition_that_cannot_recur_is_never_recorded_twice():
    cohort = _cohort_booked([_booked("Measles")], events=[_encounter("Measles")])
    cohort.emr[MRN][0]["metadata"]["date_offset"] = "-6 years"
    assert record_booked_visits(cohort) == 0


def test_a_recurring_condition_can_be_recorded_again_years_later():
    # A urinary tract infection recurs; a typhoid does not, which is what the test above checks.
    cohort = _cohort_booked([_booked("Urinary Tract Infection")],
                            events=[_encounter("Urinary Tract Infection")])
    cohort.emr[MRN][0]["metadata"]["date_offset"] = "-6 years"
    assert record_booked_visits(cohort) == 1


def test_a_condition_with_no_authored_template_is_left_unrecorded():
    cohort = _cohort_booked([_booked(_unauthored_condition())])
    assert record_booked_visits(cohort) == 0


def test_a_recent_chat_has_not_had_its_appointment_yet():
    cohort = _cohort_booked([_booked("Typhoid fever")], offset="-2 weeks")
    assert record_booked_visits(cohort) == 0


def test_a_referral_the_patient_never_booked_records_nothing():
    unbooked = {**_segment("Typhoid fever"), "booking_confirmed": False}
    assert record_booked_visits(_cohort_booked([unbooked])) == 0


def test_the_schema_cap_on_encounters_is_respected():
    full = [_encounter("Cholera", event_index=n) for n in range(1, 26)]
    cohort = _cohort_booked([_booked("Typhoid fever")], events=full)
    assert record_booked_visits(cohort) == 0
