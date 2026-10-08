"""The smaller corrections: strokes, primaries, bodies and the lives records belong to."""

from sampling.hold_the_record_to_the_body_it_describes import as_a_wheelchair_user, cannot_walk
from sampling.let_the_record_account_for_the_patients_life import (
    WHAT_HIDING_IT_COSTS,
    consent_for_blood_recorded,
    drinking_recorded_as_hidden,
    retreatments_named,
    snakes_put_in_their_range,
)
from sampling.let_the_stroke_precede_its_late_effect import (
    A_STROKE_ALREADY_BEHIND_THEM,
    settled,
    the_late_effect_without_its_cause,
)
from sampling.name_the_cancer_being_palliated import named, needs_a_primary, the_primary_for


def visit(offset: str, *diagnoses: str, note: str = "", section: str = "subjective") -> dict:
    return {"metadata": {"date_offset": offset,
                         "diagnoses": [{"name": name} for name in diagnoses]},
            "note": {"note": {section: note}}}


# ---- a stroke that has to come before the weakness it left ------------------------------------

def stroke_record() -> list:
    return [visit("-5 years", "Hemiparesis as a late effect of ischaemic stroke"),
            visit("-2 years", "Acute ischaemic stroke", note="He has no prior history of stroke."),
            visit("-1 month", "Hypertension")]


def test_a_late_effect_before_the_only_stroke_is_found() -> None:
    assert the_late_effect_without_its_cause(stroke_record()) is not None


def test_a_late_effect_after_the_stroke_is_in_order() -> None:
    encounters = [visit("-2 years", "Acute ischaemic stroke"),
                  visit("-1 year", "Hemiparesis as a late effect of ischaemic stroke")]
    assert the_late_effect_without_its_cause(encounters) is None


def test_a_late_effect_coded_at_the_same_admission_is_one_event() -> None:
    encounters = [visit("-2 years", "Acute ischaemic stroke"),
                  visit("-731 days", "Hemiparesis as a late effect of ischaemic stroke")]
    assert the_late_effect_without_its_cause(encounters) is None


def test_a_record_with_no_stroke_is_left_alone() -> None:
    assert the_late_effect_without_its_cause([visit("-1 year", "Malaria")]) is None


def test_the_acute_stroke_is_coded_as_the_recurrence_it_is() -> None:
    patient, encounters = {"medical_conditions": ["Chronic post-stroke care"]}, stroke_record()
    done = settled(patient, encounters)
    assert done["admissions coded as recurrences"] == 1
    assert encounters[1]["metadata"]["diagnoses"][0]["name"] == "Recurrent acute ischaemic stroke"


def test_the_claim_that_there_was_no_earlier_stroke_goes() -> None:
    patient, encounters = {"medical_conditions": ["Chronic post-stroke care"]}, stroke_record()
    assert settled(patient, encounters)["denials dropped"] == 1
    assert "no prior history" not in encounters[1]["note"]["note"]["subjective"]


def test_a_problem_list_that_does_not_say_so_is_told() -> None:
    patient = {"medical_conditions": ["Hypertension"]}
    assert settled(patient, stroke_record())["problem lists"] == 1
    assert A_STROKE_ALREADY_BEHIND_THEM in patient["medical_conditions"]


# ---- a palliated cancer that has to say where it started --------------------------------------

def test_a_palliative_record_with_no_organ_named_needs_a_primary() -> None:
    patient = {"sex": "F", "age": 61, "medical_conditions": ["Terminal cancer symptom management"]}
    assert needs_a_primary(patient, [visit("-2 months", "Palliative care for advanced cancer")])


def test_a_record_that_already_names_an_organ_needs_nothing() -> None:
    patient = {"sex": "F", "age": 61, "medical_conditions": ["Carcinoma of the cervix"]}
    assert not needs_a_primary(patient, [visit("-2 months", "Palliative care for advanced cancer")])


def test_an_organ_named_by_another_disease_is_not_a_primary() -> None:
    patient = {"sex": "M", "age": 62,
               "medical_conditions": ["Chronic Kidney Disease on Dialysis",
                                      "Terminal cancer symptom management"]}
    assert needs_a_primary(patient, [visit("-2 months", "Palliative care for advanced cancer")])


def test_a_screening_query_is_not_a_cancer_on_file() -> None:
    patient = {"sex": "F", "age": 61,
               "medical_conditions": ["Colorectal cancer symptom/screening query",
                                      "Terminal cancer symptom management"]}
    assert needs_a_primary(patient, [visit("-2 months", "Palliative care for advanced cancer")])


def test_hiv_brings_its_own_cancer() -> None:
    patient = {"sex": "M", "age": 23, "medical_conditions": ["HIV/AIDS, new diagnosis"]}
    assert the_primary_for(patient, []) == "Kaposi sarcoma"


def test_the_primary_follows_the_sex_and_the_age() -> None:
    assert the_primary_for({"sex": "M", "age": 79}, []) == "carcinoma of the prostate"
    assert the_primary_for({"sex": "F", "age": 78}, []) == "carcinoma of the breast"
    assert the_primary_for({"sex": "F", "age": 31}, []) == "carcinoma of the cervix"
    assert the_primary_for({"sex": "M", "age": 24}, []) == "non-Hodgkin lymphoma"


def test_a_primary_the_prescribing_rules_out_is_not_chosen() -> None:
    hormones = [{"metadata": {"diagnoses": []}, "note": {"note": {}},
                 "medications": [{"drug_name": "micronised progesterone"}]}]
    assert the_primary_for({"sex": "F", "age": 61}, hormones) == "carcinoma of the cervix"


def test_naming_the_primary_reaches_the_list_the_coding_and_the_prose() -> None:
    patient = {"sex": "M", "age": 79, "medical_conditions": ["Terminal cancer symptom management"]}
    encounters = [visit("-2 months", "Palliative care for advanced cancer",
                        note="worsening pain from his advanced metastatic cancer")]
    done = named(patient, encounters)
    assert done["problem lists"] == 1 and done["diagnoses named"] == 1 and done["passages named"] == 1
    assert "prostate" in encounters[0]["metadata"]["diagnoses"][0]["name"]
    assert "prostate" in encounters[0]["note"]["note"]["subjective"]
    assert any("prostate" in item for item in patient["medical_conditions"])


# ---- a record that has to describe the body it belongs to -------------------------------------

def paraplegic_record() -> list:
    return [visit("-1 year", "Paraplegia from traumatic spinal cord injury (chronic)",
                  note="complete T10 paraplegia, wheelchair user, self-catheterising"),
            visit("-1 month", "Obesity", note="Aim for brisk walking during airport layovers.")]


def test_a_complete_paralysis_in_a_wheelchair_rules_walking_out() -> None:
    assert cannot_walk(paraplegic_record())


def test_an_incomplete_paralysis_does_not() -> None:
    encounters = [visit("-1 year", "Cerebral Palsy, spastic quadriplegia",
                        note="walks short distances with a frame, wheelchair for longer trips")]
    assert not cannot_walk(encounters)


def test_a_paralysis_without_a_wheelchair_anywhere_does_not() -> None:
    assert not cannot_walk([visit("-1 year", "complete T10 paraplegia")])


def test_exercise_a_wheelchair_user_cannot_do_becomes_exercise_they_can() -> None:
    assert as_a_wheelchair_user("Aim for brisk walking") == "Aim for brisk wheelchair propulsion"
    assert "wheelchair propulsion during" in as_a_wheelchair_user("walking during layovers")


def test_an_injury_gets_a_mechanism_the_body_allows() -> None:
    assert "transferring from the wheelchair" in as_a_wheelchair_user("while she was walking")
    assert "foot is moved" in as_a_wheelchair_user("pain that worsens with walking")


def test_breathlessness_on_a_slope_is_kept_as_exertion() -> None:
    assert "propelling the wheelchair up a slope" in as_a_wheelchair_user("walking up a small hill")


def test_wheelchair_ambulation_is_already_right_and_stays() -> None:
    written = "she was ambulating independently in her wheelchair"
    assert as_a_wheelchair_user(written) == written


# ---- a record that has to account for the patient's life --------------------------------------

def test_a_snake_outside_its_range_becomes_the_one_that_lives_there() -> None:
    patient = {"nationality": "Egyptian"}
    encounters = [visit("-3 weeks", "Puff adder (Bitis arietans) envenomation",
                        note="a puff adder bite to his left foot")]
    assert snakes_put_in_their_range(patient, encounters) == 2
    assert encounters[0]["metadata"]["diagnoses"][0]["name"].startswith("Saw-scaled viper")
    assert "saw-scaled viper" in encounters[0]["note"]["note"]["subjective"]


def test_a_snake_inside_its_range_is_left_alone() -> None:
    patient = {"nationality": "Nigerian"}
    encounters = [visit("-3 weeks", "Puff adder (Bitis arietans) envenomation")]
    assert snakes_put_in_their_range(patient, encounters) == 0


def test_a_dependence_on_drink_in_an_abstaining_faith_records_what_hiding_it_costs() -> None:
    patient = {"sex": "F", "sociocultural": {"religion": "Sunni Islam"},
               "medical_conditions": ["Alcohol dependence"]}
    encounters = [visit("-1 year", "Alcohol dependence",
                        note="She reports daily consumption of local gin, about 1.5 L per day.")]
    assert drinking_recorded_as_hidden(patient, encounters) == 2
    assert WHAT_HIDING_IT_COSTS in patient["sociocultural"]["stigma_sensitivity"]
    assert "forbidden in the community" in encounters[0]["note"]["note"]["subjective"]


def test_a_dependence_with_no_quantity_stated_is_not_this_finding() -> None:
    patient = {"sex": "F", "sociocultural": {"religion": "Sunni Islam"},
               "medical_conditions": ["Alcohol dependence"]}
    encounters = [visit("-1 year", "Alcohol dependence", note="She drinks socially.")]
    assert drinking_recorded_as_hidden(patient, encounters) == 0


def test_a_faith_that_permits_drink_is_left_alone() -> None:
    patient = {"sex": "F", "sociocultural": {"religion": "Protestant Christianity"},
               "medical_conditions": ["Alcohol dependence"]}
    encounters = [visit("-1 year", "Alcohol dependence", note="about 1.5 L per day of local gin")]
    assert drinking_recorded_as_hidden(patient, encounters) == 0


def test_blood_given_to_a_witness_records_the_discussion_that_preceded_it() -> None:
    patient = {"sex": "M", "sociocultural": {"religion": "Jehovah's Witness"}}
    encounters = [visit("-8 months", "Iron-deficiency anaemia",
                        note="He received two units of PRBC and haemoglobin rose.")]
    assert consent_for_blood_recorded(patient, encounters) == 1
    assert "blood products" in encounters[0]["note"]["note"]["subjective"]


def test_a_transfusion_only_planned_is_not_blood_given() -> None:
    patient = {"sex": "M", "sociocultural": {"religion": "Jehovah's Witness"}}
    encounters = [visit("-2 months", "Severe malaria",
                        note="transfusion if haemoglobin falls below 5 g/dL")]
    assert consent_for_blood_recorded(patient, encounters) == 0


def test_a_consent_already_on_file_is_not_written_twice() -> None:
    patient = {"sex": "M", "sociocultural": {"religion": "Jehovah's Witness"}}
    encounters = [visit("-8 months", "Anaemia",
                        note="He consented to two units of PRBC after discussion.")]
    assert consent_for_blood_recorded(patient, encounters) == 0


def treated_course(offset: str, note: str) -> dict:
    encounter = visit(offset, "Pulmonary tuberculosis", note=note)
    encounter["medications"] = [{"drug_name": "rifampicin"}]
    return encounter


def test_a_later_course_stops_calling_itself_the_first() -> None:
    encounters = [treated_course("-3 years", "Intensive phase started."),
                  treated_course("-12 months", "He has never been treated for tuberculosis before.")]
    assert retreatments_named(encounters) == 1
    assert "retreatment" in encounters[1]["note"]["note"]["subjective"]


def test_the_first_course_may_call_itself_the_first() -> None:
    encounters = [treated_course("-12 months", "No previous tuberculosis treatment."),
                  treated_course("-3 months", "Continuation phase.")]
    assert retreatments_named(encounters) == 0
