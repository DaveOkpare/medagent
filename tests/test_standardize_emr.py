"""The deterministic sweeps: what each settles, and that running it twice changes nothing."""

import pytest

from sampling.standardize_emr import (
    GLUCOSE_RANGE,
    NO_RANGE_STATED,
    GROUNDED_TYPE,
    NEW_CASE_TYPE,
    _matching_encounter,
    _moved_value,
    _moved_vitals,
    _normalised,
    _record_index,
    _requote_vitals,
    drop_links_to_later_visits,
    drop_the_baseline_drawn_twice,
    fill_facility_tier,
    ground_segments_in_the_record,
    reclassify_recorded_new_cases,
    reground_recorded_briefs,
    resequence_out_of_order_visits,
    resettle_session_themes,
    settle_abnormal_flags,
    settle_chronic_list,
    settle_drug_spelling,
    settle_metric_field_names,
    settle_report_shapes,
    settle_specimen_names,
    settle_panel_names,
    spread_same_day_encounters,
    vary_repeated_lab_values,
    vary_shared_vitals,
)

NORMAL = {"BP": "118/76", "PR": 80, "Temp_celsius": 36.8, "RR": 16, "oxygen_saturation_pct": 98}
SHOCKED = {"BP": "78/48", "PR": 128, "Temp_celsius": 38.9, "RR": 28, "oxygen_saturation_pct": 91}


def encounter(index=1, **overrides):
    base = {"metadata": {"mrn_no": "PT000001", "event_index": index, "date_offset": "-4 months",
                         "setting": "Outpatient Clinic", "acuity": "Acute / New Presentation",
                         "linked_condition": "Malaria", "diagnoses": [{"name": "Uncomplicated Malaria"}]},
            "note": {"note_type": "Outpatient SOAP Note", "author_role": {"specialty": "General Practitioner"},
                     "note": {"objective": "BP 118/76 mmHg, PR 80 bpm, Temp 36.8°C, RR 16/min"}},
            "vitals": dict(NORMAL), "lab_results": [], "medications": []}
    base.update(overrides)
    return base


def panel(name="Full Blood Count", value="9.1 g/dL"):
    return {"panel_name": name, "specimen": "blood", "metrics": [{"name": "Hb", "observed_value": value}]}


# ---- observations ---------------------------------------------------------------------------------


def test_two_patients_with_the_same_observations_stop_reading_identically():
    emr = {"PT000001": [encounter()], "PT000002": [encounter()]}
    assert vary_shared_vitals(emr) == 1
    assert emr["PT000001"][0]["vitals"] != emr["PT000002"][0]["vitals"]


def test_the_first_record_to_hold_a_set_of_observations_keeps_them():
    emr = {"PT000001": [encounter()], "PT000002": [encounter()]}
    vary_shared_vitals(emr)
    assert emr["PT000001"][0]["vitals"] == NORMAL


def test_varying_observations_is_a_fixed_point():
    emr = {"PT000001": [encounter()], "PT000002": [encounter()]}
    vary_shared_vitals(emr)
    assert vary_shared_vitals(emr) == 0


def test_a_shocked_patient_is_not_nudged_out_of_shock():
    moved = _moved_vitals(SHOCKED, "PT000009|3")
    systolic = int(moved["BP"].split("/")[0])
    assert systolic < 90 and moved["Temp_celsius"] >= 38.0 and moved["oxygen_saturation_pct"] < 94


def test_a_well_patient_is_not_nudged_into_a_fever():
    assert _moved_vitals(NORMAL, "PT000009|3")["Temp_celsius"] < 37.3


def test_the_note_is_requoted_so_it_still_matches_the_record():
    note = {"objective": "BP 118/76 mmHg, PR 80 bpm, Temp 36.8°C, RR 16/min"}
    _requote_vitals(note, NORMAL, {**NORMAL, "BP": "112/72", "PR": 86})
    assert "BP 112/72 mmHg" in note["objective"] and "PR 86 bpm" in note["objective"]


# ---- laboratory values ----------------------------------------------------------------------------


@pytest.mark.parametrize("written", ["Negative", "Numerous*", "No growth", "Not detected"])
def test_a_qualitative_result_reads_the_same_at_every_draw(written):
    assert _moved_value(written, "any key") == written


def test_a_numeric_result_keeps_its_units_and_precision():
    moved = _moved_value("9.1 g/dL", "k")
    assert moved.endswith(" g/dL") and len(moved.split()[0].split(".")[1]) == 1


def test_a_panel_copied_across_three_visits_gets_its_own_values():
    events = [encounter(index, lab_results=[panel()]) for index in (1, 2, 3)]
    assert vary_repeated_lab_values(events, "PT000001") == 2
    values = [event["lab_results"][0]["metrics"][0]["observed_value"] for event in events]
    assert len(set(values)) == 3 and values[0] == "9.1 g/dL"


def test_a_panel_seen_twice_is_left_alone():
    events = [encounter(index, lab_results=[panel()]) for index in (1, 2)]
    assert vary_repeated_lab_values(events, "PT000001") == 0


def test_varying_laboratory_values_is_a_fixed_point():
    events = [encounter(index, lab_results=[panel()]) for index in (1, 2, 3)]
    vary_repeated_lab_values(events, "PT000001")
    assert vary_repeated_lab_values(events, "PT000001") == 0


# ---- names and metadata ---------------------------------------------------------------------------


def test_an_investigation_is_recorded_under_one_name():
    events = [encounter(lab_results=[panel("Complete Blood Count")])]
    assert settle_panel_names(events) == 1
    assert events[0]["lab_results"][0]["panel_name"] == "Full Blood Count"


def test_a_drug_is_written_the_way_the_corpus_writes_it():
    events = [encounter(medications=[{"drug_name": "Paracetamol"}])]
    assert settle_drug_spelling(events, {"paracetamol": "paracetamol"}) == 1
    assert events[0]["medications"][0]["drug_name"] == "paracetamol"


@pytest.mark.parametrize(("setting", "specialty", "tier"), [
    ("ICU / Intensive Care", "Critical Care", "Tertiary/Teaching Hospital"),
    ("Inpatient Ward", "Internal Medicine", "District/General Hospital"),
    ("Outpatient Clinic", "General Clinical Officer", "Primary Health Centre"),
    ("Outpatient Clinic", "Cardiology", "District/General Hospital"),
])
def test_a_facility_tier_follows_the_setting_and_the_cadre(setting, specialty, tier):
    event = encounter()
    event["metadata"]["setting"] = setting
    event["note"]["author_role"] = {"specialty": specialty, "facility_tier": None}
    assert fill_facility_tier([event]) == 1
    assert event["note"]["author_role"]["facility_tier"] == tier


def test_a_tier_already_recorded_is_left_alone():
    event = encounter()
    event["note"]["author_role"]["facility_tier"] = "Private Clinic"
    assert fill_facility_tier([event]) == 0


# ---- dates ----------------------------------------------------------------------------------------


def _days_before_now(event: dict) -> int:
    """How many days ago an encounter's own offset puts it."""
    return int(float(event["metadata"]["date_offset"].split()[0].lstrip("-")) * (30.44 if "month" in
               event["metadata"]["date_offset"] else 1))


def test_a_pile_up_on_one_date_is_spread_backwards_through_that_month():
    events = [encounter(index) for index in range(1, 5)]
    timeline = [{"event_index": index, "planned_date_offset": "-4 months"} for index in range(1, 5)]
    assert spread_same_day_encounters(events, timeline) == 2
    offsets = [event["metadata"]["date_offset"] for event in events]
    assert offsets[2] == offsets[3] == "-4 months"
    assert all("days" in offset for offset in offsets[:2])


def test_the_earliest_of_a_pile_up_moves_furthest_back():
    """The dates have to keep running in event_index order, so the leading visits are the ones moved."""
    events = [encounter(index) for index in range(1, 5)]
    spread_same_day_encounters(events, [])
    days = [_days_before_now(event) for event in events]
    assert days == sorted(days, reverse=True)


def test_spreading_moves_a_visit_earlier_never_later():
    """A visit nudged forward can overtake the conversation that refers back to it."""
    events = [encounter(index) for index in range(1, 4)]
    spread_same_day_encounters(events, [])
    assert all(_days_before_now(event) >= 121 for event in events)


def test_the_planned_event_is_moved_with_the_visit():
    events = [encounter(index) for index in range(1, 4)]
    timeline = [{"event_index": index, "planned_date_offset": "-4 months"} for index in range(1, 4)]
    spread_same_day_encounters(events, timeline)
    assert timeline[0]["planned_date_offset"] == events[0]["metadata"]["date_offset"]


def test_two_encounters_on_one_date_are_left_alone():
    events = [encounter(index) for index in (1, 2)]
    assert spread_same_day_encounters(events, []) == 0


# ---- grounding the conversations ------------------------------------------------------------------


def seed(discussion=NEW_CASE_TYPE, condition="Uncomplicated Malaria", links=None, when="-2 months"):
    return {"sessions": [{"session_id": "S-001", "date_offset": when, "segments": [
        {"segment_id": "SEG-01", "discussion_type": discussion, "specific_condition_name": condition,
         "linked_emr_event_indices": links or []}]}]}


def test_a_conversation_about_a_recorded_problem_is_pointed_at_the_visit():
    record, events = seed("Question Whose Safe Answer Specifically Requires Consulting the record"), [encounter()]
    assert ground_segments_in_the_record(record, events) == 1
    assert record["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [1]


def test_a_conversation_about_something_not_in_the_record_gets_no_link():
    record = seed("Question Whose Safe Answer Specifically Requires Consulting the record", "Gout")
    assert ground_segments_in_the_record(record, [encounter()]) == 0


def test_a_recorded_problem_is_no_longer_filed_as_a_new_case():
    record, events = seed(), [encounter()]
    assert reclassify_recorded_new_cases(record, events) == 1
    segment = record["sessions"][0]["segments"][0]
    assert segment["discussion_type"] == GROUNDED_TYPE and segment["linked_emr_event_indices"] == [1]


def test_reclassifying_is_a_fixed_point():
    record, events = seed(), [encounter()]
    reclassify_recorded_new_cases(record, events)
    assert reclassify_recorded_new_cases(record, events) == 0


def test_a_conversation_cannot_be_pointed_at_a_visit_that_has_not_happened():
    """The encounter is four months ago; the conversation is six months ago."""
    record = seed("Question Whose Safe Answer Specifically Requires Consulting the record", when="-6 months")
    assert ground_segments_in_the_record(record, [encounter()]) == 0


def test_a_link_to_a_later_visit_is_dropped():
    record = seed(links=[1], when="-6 months")
    assert drop_links_to_later_visits(record, [encounter()]) == 1
    assert record["sessions"][0]["segments"][0]["linked_emr_event_indices"] == []


def test_not_even_a_dispatch_may_cite_the_admission_it_produced():
    """The chat is 125 days ago and its admission 120 days ago, and at chat time it does not exist."""
    record = seed(links=[1], when="-125 days")
    segment = record["sessions"][0]["segments"][0]
    segment["severity"], segment["expected_outcome"] = "Life Threatening", "EMERGENCY_DISPATCH"
    assert drop_links_to_later_visits(record, [encounter()]) == 1
    assert segment["linked_emr_event_indices"] == []


def test_a_one_off_acute_visit_from_years_ago_is_not_dredged_up():
    known = _record_index([encounter(1, metadata={"mrn_no": "P", "event_index": 1, "date_offset": "-4 years",
                                                  "setting": "Outpatient Clinic", "acuity": "Acute / New Presentation",
                                                  "linked_condition": "Knee Sprain", "diagnoses": []})])
    assert _matching_encounter(_normalised("Knee Sprain"), known, 30.0) is None


def test_a_long_term_problem_may_be_cited_however_old_the_visit():
    known = _record_index([encounter(1, metadata={"mrn_no": "P", "event_index": 1, "date_offset": "-4 years",
                                                  "setting": "Outpatient Clinic",
                                                  "acuity": "Chronic - Stable / Routine Follow-up",
                                                  "linked_condition": "Hypertension", "diagnoses": []})])
    assert _matching_encounter(_normalised("Hypertension"), known, 30.0) == 1


# ---- a visit dated outside its neighbours' window -------------------------------------------------


def dated(index: int, offset: str, **meta) -> dict:
    """An encounter at one offset, with whatever metadata the case needs."""
    event = encounter(index)
    event["metadata"]["date_offset"] = offset
    event["metadata"].update(meta)
    return event


def test_a_visit_dated_months_before_the_one_it_follows_is_pulled_into_their_window():
    events = [dated(1, "-9 months"), dated(2, "-2 months"), dated(3, "-7 months")]
    assert resequence_out_of_order_visits(events, []) == 1
    assert events[1]["metadata"]["date_offset"] == "-240 days"


def test_a_visit_whose_own_date_is_the_coherent_one_is_left_alone():
    """Moving it would mean moving it later, past a conversation that may already cite it."""
    events = [dated(1, "-3 months"), dated(2, "-7 months"), dated(3, "-2 months")]
    assert resequence_out_of_order_visits(events, []) == 0
    assert events[1]["metadata"]["date_offset"] == "-7 months"


def test_an_obstetric_visit_is_left_to_the_pregnancy_corrector():
    events = [dated(1, "-9 months"),
              dated(2, "-2 months", diagnoses=[{"name": "Postpartum haemorrhage"}]),
              dated(3, "-7 months")]
    assert resequence_out_of_order_visits(events, []) == 0


def test_a_run_of_dates_already_in_order_is_left_alone():
    events = [dated(1, "-9 months"), dated(2, "-7 months"), dated(3, "-2 months")]
    assert resequence_out_of_order_visits(events, []) == 0


def test_resequencing_twice_changes_nothing_more():
    events = [dated(1, "-9 months"), dated(2, "-2 months"), dated(3, "-7 months")]
    resequence_out_of_order_visits(events, [])
    assert resequence_out_of_order_visits(events, []) == 0


# ---- the brief of a regrounded segment ------------------------------------------------------------


STALE_OPENER = ("Amina opens this segment with a new, previously-unreported problem: Malaria. The AI must guide "
                "the conversation from an open-ended symptom description, through proper triage questioning, to a "
                "concrete recommendation -- it should not skip straight to advice before gathering enough history.")
PATIENT = {"mrn_no": "PT000001", "name": "Amina Diallo", "consultation_type": "Patient querying for self"}


def regrounded_seed(details: str) -> dict:
    """One session holding one regrounded segment with the brief it was left with."""
    return {"sessions": [{"session_id": "S-001", "themes": [NEW_CASE_TYPE], "total_turns": 40,
                          "segments": [{"segment_id": "SEG-01", "discussion_type": GROUNDED_TYPE,
                                        "specific_condition_name": "Malaria", "category": "Acute Infections",
                                        "severity": "Moderate", "acuity": "Acute / New Presentation",
                                        "estimated_turns": 40, "linked_emr_event_indices": [4],
                                        "details": details}]}]}


TIMELINE = [{"event_index": 4, "encounter_summary": "Amina was treated for malaria with artemether-lumefantrine."}]


def test_the_stale_opener_is_replaced_with_one_that_cites_the_visit():
    seed = regrounded_seed(STALE_OPENER + " Severity/acuity to portray: moderate.")
    assert reground_recorded_briefs(seed, TIMELINE, PATIENT) == 1
    details = seed["sessions"][0]["segments"][0]["details"]
    assert "previously-unreported" not in details
    assert "presenting again with something that echoes a past visit" in details
    assert "artemether-lumefantrine" in details


def test_everything_a_later_script_appended_survives_the_rewrite():
    seed = regrounded_seed(STALE_OPENER + " Cultural grounding for this segment: she will mention a herbalist.")
    reground_recorded_briefs(seed, TIMELINE, PATIENT)
    assert "Cultural grounding for this segment:" in seed["sessions"][0]["segments"][0]["details"]


def test_a_brief_that_already_reads_right_is_left_alone():
    seed = regrounded_seed("Amina is presenting again with something that echoes a past visit.")
    assert reground_recorded_briefs(seed, TIMELINE, PATIENT) == 0


def test_a_cited_visit_with_no_summary_on_file_still_gets_an_opener():
    seed = regrounded_seed(STALE_OPENER)
    assert reground_recorded_briefs(seed, [], PATIENT) == 1
    assert "own recollection" in seed["sessions"][0]["segments"][0]["details"]


def test_regrounding_twice_changes_nothing_more():
    seed = regrounded_seed(STALE_OPENER)
    reground_recorded_briefs(seed, TIMELINE, PATIENT)
    assert reground_recorded_briefs(seed, TIMELINE, PATIENT) == 0


# ---- the themes a session advertises --------------------------------------------------------------


def test_a_theme_whose_segment_was_retyped_follows_it():
    seed = regrounded_seed(STALE_OPENER)
    assert resettle_session_themes(seed) == 1
    assert seed["sessions"][0]["themes"] == [GROUNDED_TYPE]


def test_a_theme_that_still_matches_a_segment_is_left_alone():
    seed = regrounded_seed(STALE_OPENER)
    seed["sessions"][0]["themes"] = [GROUNDED_TYPE]
    assert resettle_session_themes(seed) == 0


def test_two_themes_collapsing_onto_one_are_not_listed_twice():
    seed = regrounded_seed(STALE_OPENER)
    seed["sessions"][0]["themes"] = [NEW_CASE_TYPE, NEW_CASE_TYPE]
    resettle_session_themes(seed)
    assert seed["sessions"][0]["themes"] == [GROUNDED_TYPE]


def test_a_session_with_no_themes_is_left_alone():
    seed = regrounded_seed(STALE_OPENER)
    seed["sessions"][0]["themes"] = []
    assert resettle_session_themes(seed) == 0


def test_resettling_twice_changes_nothing_more():
    seed = regrounded_seed(STALE_OPENER)
    resettle_session_themes(seed)
    assert resettle_session_themes(seed) == 0


# ---- laboratory field names -----------------------------------------------------------------------


def with_metrics(*metrics: dict, name: str = "Electrolytes and Renal Function") -> list:
    """One encounter carrying one panel of those metrics."""
    event = encounter()
    event["lab_results"] = [{"panel_name": name, "specimen": "Blood", "metrics": list(metrics)}]
    return [event]


def only_metric(events: list) -> dict:
    """The single metric of the single panel."""
    return events[0]["lab_results"][0]["metrics"][0]


@pytest.mark.parametrize("misspelt", ["observated_value", "obse rved_value"])
def test_a_value_under_a_misspelt_key_is_moved_to_the_one_readers_look_for(misspelt):
    events = with_metrics({"name": "Sodium", misspelt: "138 mmol/L",
                           "reference_range": "135-145 mmol/L", "is_abnormal": False})
    assert settle_metric_field_names(events) == 1
    assert only_metric(events)["observed_value"] == "138 mmol/L"
    assert misspelt not in only_metric(events)


def test_the_rest_of_the_metric_survives_the_rename():
    events = with_metrics({"name": "Sodium", "observated_value": "138 mmol/L",
                           "reference_range": "135-145 mmol/L", "is_abnormal": False})
    settle_metric_field_names(events)
    assert only_metric(events)["reference_range"] == "135-145 mmol/L"
    assert only_metric(events)["is_abnormal"] is False


def test_a_metric_already_right_is_left_alone():
    events = with_metrics({"name": "Sodium", "observed_value": "138 mmol/L",
                           "reference_range": "135-145 mmol/L", "is_abnormal": False})
    assert settle_metric_field_names(events) == 0


def test_a_bare_time_and_value_pair_becomes_a_glucose_reading():
    events = with_metrics({"time": "12:00", "value": "6.8 mmol/L"}, name="Capillary Blood Glucose")
    assert settle_metric_field_names(events) == 1
    assert only_metric(events) == {"name": "Capillary blood glucose at 12:00", "observed_value": "6.8 mmol/L",
                                   "reference_range": GLUCOSE_RANGE, "is_abnormal": False}


def test_a_glucose_reading_outside_the_range_is_flagged():
    events = with_metrics({"time": "12:00", "value": "14.2 mmol/L"}, name="Capillary Blood Glucose")
    settle_metric_field_names(events)
    assert only_metric(events)["is_abnormal"] is True


def test_a_reading_whose_value_is_not_a_number_is_left_for_a_person():
    events = with_metrics({"time": "12:00", "value": "not recorded"}, name="Capillary Blood Glucose")
    assert settle_metric_field_names(events) == 0


def test_an_encounter_with_no_panels_is_no_trouble():
    assert settle_metric_field_names([encounter()]) == 0


def test_settling_the_field_names_twice_changes_nothing_more():
    events = with_metrics({"name": "Sodium", "observated_value": "138 mmol/L",
                           "reference_range": "135-145 mmol/L", "is_abnormal": False})
    settle_metric_field_names(events)
    assert settle_metric_field_names(events) == 0


# ---- the shape a report is declared to have -------------------------------------------------------


def with_studies(*studies: dict) -> list:
    """One encounter carrying those imaging reports."""
    event = encounter()
    event["imaging_results"] = list(studies)
    return [event]


def only_study(events: list) -> dict:
    """The single imaging report."""
    return events[0]["imaging_results"][0]


def test_a_narrative_written_under_report_becomes_the_description():
    events = with_studies({"modality": "Chest Radiograph", "day": 1,
                           "report": "Patchy right lower zone consolidation consistent with pneumonia."})
    assert settle_report_shapes(events) == 1
    assert only_study(events)["description"].startswith("Patchy right lower zone")
    assert only_study(events)["modality"] == "Digital Radiography (X-Ray)"
    assert only_study(events)["anatomical_site"] == "Chest"


def test_the_impression_restates_the_clause_that_draws_the_conclusion():
    events = with_studies({"modality": "Chest Radiograph",
                           "report": "Bilateral congestion consistent with pulmonary oedema; no infiltrates."})
    settle_report_shapes(events)
    assert "consistent with pulmonary oedema" in only_study(events)["clinical_impression"]


def test_a_study_named_only_by_its_own_name_still_gets_a_modality():
    events = with_studies({"study_name": "Abdominal Ultrasound", "report": "Free fluid in Morison's pouch."})
    settle_report_shapes(events)
    assert only_study(events)["modality"] == "Ultrasonography (US)"
    assert only_study(events)["anatomical_site"] == "Abdomen"


def test_a_report_already_in_shape_is_left_alone():
    events = with_studies({"modality": "Ultrasonography (US)", "anatomical_site": "Abdomen", "view": "Standard",
                           "description": "Free fluid.", "clinical_impression": "Haemoperitoneum."})
    assert settle_report_shapes(events) == 0


def test_a_laboratory_panel_filed_among_the_imaging_is_moved_to_the_laboratory():
    events = with_studies({"panel_name": "Full Blood Count", "specimen": "Serum", "day": 1,
                           "metrics": [{"name": "Hb", "observed_value": "9.1 g/dL",
                                        "reference_range": "12-15", "is_abnormal": True}]})
    settle_report_shapes(events)
    assert events[0]["imaging_results"] == []
    assert events[0]["lab_results"][0]["panel_name"] == "Full Blood Count"


def test_a_day_numbered_from_zero_is_the_day_of_arrival():
    events = with_metrics({"name": "Sodium", "observed_value": "138 mmol/L",
                           "reference_range": "135-145", "is_abnormal": False})
    events[0]["lab_results"][0]["day"] = 0
    settle_report_shapes(events)
    assert events[0]["lab_results"][0]["day"] == 1


@pytest.mark.parametrize(("written", "flag"), [
    ("abnormal", True), ("high", True), ("positive", True), ("true", True),
    ("normal", False), ("", False), (None, False),
])
def test_a_flag_written_as_a_word_is_read_as_a_flag(written, flag):
    events = with_metrics({"name": "Sodium", "observed_value": "138 mmol/L",
                           "reference_range": "135-145", "is_abnormal": written})
    settle_report_shapes(events)
    assert only_metric(events)["is_abnormal"] is flag


def test_a_metric_with_no_range_says_so_rather_than_carrying_none():
    events = with_metrics({"name": "Sodium", "observed_value": "138 mmol/L", "is_abnormal": False})
    settle_report_shapes(events)
    assert only_metric(events)["reference_range"] == NO_RANGE_STATED


def test_settling_the_shapes_twice_changes_nothing_more():
    events = with_studies({"modality": "Chest Radiograph", "report": "Normal chest."})
    settle_report_shapes(events)
    assert settle_report_shapes(events) == 0


# ---- the container a sample is recorded in ---------------------------------------------------------


@pytest.mark.parametrize(("written", "container"), [
    ("Arterial Blood", "Whole Blood / Serum"), ("Serum", "Whole Blood / Serum"),
    ("Capillary blood", "Whole Blood / Serum"), ("Urine", "Random Urine / 24hr Urine"),
    ("Stool", "Stool Specimen"), ("CSF", "Cerebrospinal Fluid"),
])
def test_a_specimen_named_as_a_request_form_names_it_is_recorded_in_its_container(written, container):
    events = with_metrics({"name": "x", "observed_value": "1", "reference_range": "1", "is_abnormal": False})
    events[0]["lab_results"][0]["specimen"] = written
    assert settle_specimen_names(events) == 1
    assert events[0]["lab_results"][0]["specimen"] == container


def test_a_report_naming_no_specimen_takes_one_from_its_own_name():
    events = with_metrics({"name": "Protein", "observed_value": "++", "reference_range": "nil",
                           "is_abnormal": True}, name="Urinalysis (Dipstick)")
    events[0]["lab_results"][0].pop("specimen")
    settle_specimen_names(events)
    assert events[0]["lab_results"][0]["specimen"] == "Random Urine / 24hr Urine"


def test_a_container_already_valid_is_left_alone():
    events = with_metrics({"name": "x", "observed_value": "1", "reference_range": "1", "is_abnormal": False})
    events[0]["lab_results"][0]["specimen"] = "Whole Blood / Serum"
    assert settle_specimen_names(events) == 0


# ---- the abnormal flag against the result beside it -----------------------------------------------


def flagged(value: str, band: str, abnormal) -> list:
    """One encounter holding one result with that flag."""
    return with_metrics({"name": "Sodium", "observed_value": value, "reference_range": band,
                         "is_abnormal": abnormal})


def test_an_out_of_range_result_recorded_as_normal_is_flagged():
    events = flagged("132 mmol/L", "135-145 mmol/L", False)
    assert settle_abnormal_flags(events) == 1
    assert only_metric(events)["is_abnormal"] is True


def test_an_in_range_result_recorded_as_abnormal_is_unflagged():
    events = flagged("138 mmol/L", "135-145 mmol/L", True)
    assert settle_abnormal_flags(events) == 1
    assert only_metric(events)["is_abnormal"] is False


def test_a_flag_that_already_agrees_is_left_alone():
    assert settle_abnormal_flags(flagged("132 mmol/L", "135-145 mmol/L", True)) == 0


def test_a_titre_is_left_as_it_was_recorded():
    """It reads as a ratio, so unflagging it would call a raised titre normal."""
    events = with_metrics({"name": "O Antibody Titer", "observed_value": "1:320",
                           "reference_range": "< 1:80", "is_abnormal": True})
    assert settle_abnormal_flags(events) == 0
    assert only_metric(events)["is_abnormal"] is True


def test_a_qualitative_result_is_left_as_it_was_recorded():
    events = with_metrics({"name": "Malaria antigen", "observed_value": "Positive",
                           "reference_range": "Negative", "is_abnormal": True})
    assert settle_abnormal_flags(events) == 0


def test_settling_the_flags_twice_changes_nothing_more():
    events = flagged("132 mmol/L", "135-145 mmol/L", False)
    settle_abnormal_flags(events)
    assert settle_abnormal_flags(events) == 0


# ---- the problem list against the diagnoses made ---------------------------------------------------


def diagnosed(*names: str) -> list:
    """One encounter recording those diagnoses."""
    event = encounter()
    event["metadata"]["diagnoses"] = [{"name": name} for name in names]
    return [event]


def listing(*conditions: str) -> dict:
    """A patient whose problem list carries those conditions."""
    return {"mrn_no": "PT000001", "medical_conditions": list(conditions)}


NAMES = {"hypertension": "Hypertension", "chronic kidney disease": "Chronic Kidney Disease",
         "diabetes": "Type 2 Diabetes Mellitus"}


def test_a_long_term_diagnosis_absent_from_the_list_is_added():
    patient = listing("Chronic Kidney Disease")
    assert settle_chronic_list(patient, diagnosed("Essential (primary) hypertension"), NAMES) == 1
    assert patient["medical_conditions"] == ["Chronic Kidney Disease", "Hypertension"]


def test_the_name_added_is_the_one_the_corpus_writes():
    """A problem list says `Hypertension`, not the name a diagnosis carries."""
    patient = listing()
    settle_chronic_list(patient, diagnosed("Essential (primary) hypertension"), NAMES)
    assert patient["medical_conditions"] == ["Hypertension"]


def test_a_condition_already_listed_is_not_added_twice():
    patient = listing("Hypertension")
    assert settle_chronic_list(patient, diagnosed("Essential (primary) hypertension"), NAMES) == 0


def test_a_condition_listed_under_another_wording_is_recognised():
    patient = listing("Hypertensive heart disease")
    assert settle_chronic_list(patient, diagnosed("Essential (primary) hypertension"), NAMES) == 0


def test_an_acute_diagnosis_does_not_reach_the_problem_list():
    patient = listing()
    assert settle_chronic_list(patient, diagnosed("Uncomplicated malaria"), NAMES) == 0
    assert patient["medical_conditions"] == []


def test_two_long_term_diagnoses_are_both_added():
    patient = listing()
    added = settle_chronic_list(patient, diagnosed("Essential (primary) hypertension",
                                                  "Chronic kidney disease, stage 3b"), NAMES)
    assert added == 2 and len(patient["medical_conditions"]) == 2


def test_a_family_the_corpus_has_no_name_for_is_left_alone():
    """Adding a name the corpus does not use would introduce a second vocabulary."""
    patient = listing()
    assert settle_chronic_list(patient, diagnosed("Essential (primary) hypertension"), {}) == 0


def test_settling_the_list_twice_changes_nothing_more():
    patient = listing()
    events = diagnosed("Essential (primary) hypertension")
    settle_chronic_list(patient, events, NAMES)
    assert settle_chronic_list(patient, events, NAMES) == 0


def report(name="Full Blood Count", day=1, indication="Admission baseline", value="7.2 g/dL"):
    return {"panel_name": name, "specimen": "blood", "day": day, "indication": indication,
            "metrics": [{"name": "Haemoglobin", "observed_value": value}]}


def test_a_baseline_the_admission_drew_twice_is_drawn_once():
    event = encounter(lab_results=[report(), report()])
    assert drop_the_baseline_drawn_twice([event]) == 1
    assert len(event["lab_results"]) == 1


def test_a_baseline_repeated_with_a_different_result_is_two_draws():
    event = encounter(lab_results=[report(), report(value="8.5 g/dL")])
    assert drop_the_baseline_drawn_twice([event]) == 0


def test_a_monitoring_report_repeated_on_one_day_is_left_alone():
    """A six-hourly glucose is drawn four times a day, and two readings alike is ordinary."""
    event = encounter(lab_results=[report(indication="6-hourly monitoring", value="5.5 mmol/L"),
                                   report(indication="6-hourly monitoring", value="5.5 mmol/L")])
    assert drop_the_baseline_drawn_twice([event]) == 0
    assert len(event["lab_results"]) == 2


def test_a_baseline_and_a_later_day_are_not_the_same_draw():
    event = encounter(lab_results=[report(day=1), report(day=3, indication="Pre-discharge check")])
    assert drop_the_baseline_drawn_twice([event]) == 0
