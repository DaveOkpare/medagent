"""Refining an encounter into a full record: what the seeds say, and what the merge refuses."""

import pytest

from data.emr_refinement_seeds import (
    MONITORING_PROTOCOLS,
    cadre_habit,
    canonical_panel,
    monitoring_for,
    observation_times,
    stay_nights,
)
from jobs.common.doubleword_batch_client import parsed_object, reply_text
from jobs.emr_refinement.build_batch_input import already_refined, is_admission, request_for
from jobs.emr_refinement.parse_batch_output import _merged, _metric_values, _vitals_out_of_range, rejection

WARD, ICU, THEATRE = "Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room"


def rounds(pairs):
    return [{"day": day, "clock_time": f"{6 * index:02d}:00",
             "vitals": {"BP": "110/70", "PR": 88, "RR": 18, "Temp_celsius": 37.0, "oxygen_saturation_pct": 97}}
            for day, count in pairs for index in range(count)]


def admission(note=None, labs=None, imaging=None):
    return {"metadata": {"mrn_no": "PT000001", "event_index": 4, "setting": WARD, "severity": "Severe",
                         "linked_condition": "Sepsis", "diagnoses": [{"name": "Sepsis"}]},
            "note": {"note_type": "Inpatient Note", "author_role": {"specialty": "Internal Medicine"},
                     "note": note or {"reason": "admitted for sepsis", "daily_notes": "day one"}},
            "vitals": {"BP": "90/60", "PR": 120}, "lab_results": labs or [], "imaging_results": imaging or [],
            "medications": []}


def metric(name, value, *, abnormal=False, reference="see laboratory"):
    """One laboratory metric, complete enough to be one."""
    return {"name": name, "observed_value": value, "reference_range": reference, "is_abnormal": abnormal}


def refinement(**overrides):
    base = {"note": {"reason": "admitted for sepsis, expanded in full here", "daily_notes": "day one, then day two, at length"},
            "length_of_stay_days": 2, "observation_chart": rounds([(1, 4), (2, 4)]),
            "fluid_balance": [{"day": 1}, {"day": 2}], "lab_results": [], "imaging_results": []}
    return {**base, **overrides}


# ---- what the ward would have done ----------------------------------------------------------------


def test_the_sicker_the_patient_the_more_often_they_are_looked_at():
    assert len(observation_times(ICU, "Life Threatening")) > len(observation_times(WARD, "Moderate"))


def test_an_unmapped_setting_still_gets_a_cadence():
    assert observation_times("Outpatient Clinic", "Mild")


@pytest.mark.parametrize(("condition", "nights"), [
    ("Anaphylaxis", (1, 1)), ("Hypoglycaemia", (1, 1)), ("Diabetic ketoacidosis", (2, 4)),
])
def test_a_condition_that_resolves_overnight_does_not_keep_an_icu_bed_for_a_week(condition, nights):
    assert stay_nights(ICU, "Life Threatening", condition) == nights


def test_sepsis_in_intensive_care_is_a_long_stay():
    fewest, most = stay_nights(ICU, "Life Threatening", "Sepsis with septic shock")
    assert fewest >= 3 and most >= 7


@pytest.mark.parametrize(("problem", "protocol"), [
    ("Diabetic ketoacidosis", "diabetic ketoacidosis"),
    ("Severe dehydration from cholera", "dehydration and diarrhoeal disease"),
    ("Chronic heart failure decompensation", "cardiac decompensation"),
    ("Severe burns 30% TBSA", "burns"),
])
def test_an_admission_gets_the_monitoring_its_problem_calls_for(problem, protocol):
    found, serial = monitoring_for(problem)
    assert found.name == protocol and serial


def test_an_unmapped_problem_still_gets_repeat_bloods():
    found, serial = monitoring_for("Something no protocol names")
    assert found is None and len(serial) >= 2


def test_every_protocol_names_what_the_team_watched():
    assert all(protocol.watch for protocol in MONITORING_PROTOCOLS)


def test_a_nurses_note_and_a_physicians_note_are_described_differently():
    assert cadre_habit("General/Staff Nurse") != cadre_habit("Internal Medicine")


@pytest.mark.parametrize(("written", "kept"), [
    ("Complete Blood Count", "Full Blood Count"), ("Full Blood Count", "Full Blood Count"),
    ("Basic Metabolic Panel", "Electrolytes and Renal Function"), ("Serum Ferritin", "Serum Ferritin"),
])
def test_one_investigation_keeps_one_name(written, kept):
    assert canonical_panel(written) == kept


# ---- which encounters this stage has work on ------------------------------------------------------


@pytest.mark.parametrize(("setting", "expected"), [
    (WARD, True), (ICU, True), (THEATRE, True), ("Outpatient Clinic", False), ("Emergency Department", False),
])
def test_a_stay_in_a_bed_is_told_apart_from_a_visit(setting, expected):
    event = admission()
    event["metadata"]["setting"] = setting
    event["note"]["note_type"] = "Outpatient SOAP Note (Fresh/Outpatient visits)"
    assert is_admission(event) is expected


def test_a_request_carries_the_encounter_and_keeps_its_index():
    event = admission()
    built = request_for({"mrn_no": "PT000001", "name": "A B", "age": 40, "sex": "F"}, event, [event], {})
    assert built["custom_id"] == "PT000001:4"
    prompt = built["messages"][1]["content"]
    assert "Sepsis" in prompt and "observation_chart" in prompt


# ---- what the merge refuses -----------------------------------------------------------------------


def test_a_sound_refinement_is_accepted():
    assert rejection(refinement(), admission()) is None


def test_a_refinement_with_no_chart_is_refused():
    assert rejection(refinement(observation_chart=[]), admission()) == "no observation chart"


def test_a_chart_that_stops_before_the_stay_does_is_refused():
    assert rejection(refinement(length_of_stay_days=5), admission()).startswith("chart covers days")


def test_a_stay_of_one_night_may_be_charted_over_two_days():
    """Admitted on day one, discharged on day two: the second day is the discharge round."""
    assert rejection(refinement(length_of_stay_days=1, observation_chart=rounds([(1, 4), (2, 2)]),
                                fluid_balance=[{"day": 1}, {"day": 2}]), admission()) is None


def test_fluid_charted_for_a_day_the_stay_never_had_is_refused():
    assert rejection(refinement(fluid_balance=[{"day": 9}]), admission()).startswith("fluid balance charted")


def test_a_note_much_shorter_than_the_one_it_refines_is_refused():
    event = admission(note={"reason": "x" * 400, "daily_notes": "y" * 400})
    assert rejection(refinement(), event) == "note is much shorter than the one it refines"


def test_a_note_a_few_per_cent_shorter_has_been_tightened_not_gutted():
    """A refinement that comes back at 96% of the length is the same note, edited."""
    event = admission(note={"reason": "x" * 100, "daily_notes": "y" * 100})
    assert rejection(refinement(note={"reason": "a" * 96, "daily_notes": "b" * 96}), event) is None


def test_extra_keys_are_over_delivery_not_a_refusal():
    """A signature or a follow-up heading is the model giving more, not a field gone missing."""
    tidy = refinement()
    assert rejection({**tidy, "note": {**tidy["note"], "signature": "Dr A"}}, admission()) is None


def test_a_missing_required_field_is_still_refused():
    tidy = refinement()
    assert rejection({**tidy, "note": {"reason": tidy["note"]["reason"]}}, admission()) == "note fields differ"


def test_renaming_a_note_field_is_refused():
    assert rejection(refinement(note={"reason": "a", "progress": "b"}), admission()) == "note fields differ"


def test_a_recorded_result_may_be_carried_as_one_draw_of_a_series():
    """A serial panel holds the same metric once per draw; the established value must be among them."""
    labs = [{"panel_name": "Complete Blood Count", "metrics": [metric("Hb", "9.1 g/dL")]}]
    series = [{"panel_name": "Full Blood Count", "day": 1, "metrics": [metric("Hb", "9.1 g/dL")]},
              {"panel_name": "Full Blood Count", "day": 3, "metrics": [metric("Hb", "10.4 g/dL")]}]
    assert rejection(refinement(lab_results=series), admission(labs=labs)) is None


def test_changing_a_recorded_result_is_refused():
    labs = [{"panel_name": "Full Blood Count", "metrics": [{"name": "Hb", "observed_value": "9.1 g/dL"}]}]
    series = [{"panel_name": "Full Blood Count", "day": 1, "metrics": [{"name": "Hb", "observed_value": "11.0 g/dL"}]}]
    assert rejection(refinement(lab_results=series), admission(labs=labs)) == \
        "changed or dropped the recorded result for Hb"


def test_dropping_an_imaging_study_is_refused():
    event = admission(imaging=[{"modality": "xray", "anatomical_site": "Chest"}])
    assert rejection(refinement(), event) == "dropped an imaging study"


@pytest.mark.parametrize(("vitals", "wrong"), [
    ({"PR": 400}, True), ({"RR": 0}, True), ({"Temp_celsius": 50.0}, True),
    ({"oxygen_saturation_pct": 97}, False), ({"PR": 120, "RR": 28}, False), ({}, False),
])
def test_observations_no_patient_could_have_are_caught(vitals, wrong):
    assert bool(_vitals_out_of_range(vitals)) is wrong


def test_a_series_collects_every_value_for_one_metric():
    series = [{"panel_name": "Full Blood Count", "metrics": [{"name": "Hb", "observed_value": "9.1"}]},
              {"panel_name": "Full Blood Count", "metrics": [{"name": "Hb", "observed_value": "10.4"}]}]
    assert _metric_values(series)["hb"] == {"9.1", "10.4"}


# ---- reading the batch's reply ---------------------------------------------------------------------


def test_a_reply_that_ran_out_of_tokens_while_thinking_reads_as_empty():
    assert reply_text({"response": {"body": {"choices": [{"message": {"reasoning_content": "..."}}]}}}) == ""


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here:\n{"a": 1}\n'])
def test_json_is_found_however_it_is_wrapped(text):
    assert parsed_object(text) == {"a": 1}


# ---- knowing what has already been refined ---------------------------------------------------------


def test_a_visit_says_so_itself_when_it_carries_no_panels_to_show_it():
    """An outpatient visit with no laboratory results has nothing else that would mark it refined."""
    assert already_refined({"metadata": {"setting": "Outpatient Clinic"}, "lab_results": [], "is_refined": True})


def test_a_visit_with_no_panels_and_no_marker_still_needs_work():
    assert not already_refined({"metadata": {"setting": "Outpatient Clinic"}, "lab_results": []})


def test_a_panel_carrying_the_day_it_was_taken_marks_a_visit_refined():
    assert already_refined({"metadata": {"setting": "Outpatient Clinic"},
                            "lab_results": [{"panel_name": "Full Blood Count", "day": 1}]})


def test_a_reply_whose_metric_lost_its_value_field_is_refused():
    """A misspelt key leaves the result in the reply and invisible to everything that reads one."""
    event = admission(labs=[{"panel_name": "Full Blood Count", "specimen": "Blood",
                             "metrics": [{"name": "Hemoglobin", "observed_value": "9.1 g/dL",
                                          "reference_range": "12-15 g/dL", "is_abnormal": True}]}])
    refined = refinement()
    refined["lab_results"] = [{"panel_name": "Full Blood Count", "day": 1,
                               "metrics": [{"name": "Hemoglobin", "observated_value": "9.1 g/dL"}]}]
    assert rejection(refined, event) is not None


def test_the_british_spelling_of_a_panel_is_not_a_changed_result():
    """Rule 6 tells the model to keep British clinical spelling, so it will write Haemoglobin A1c."""
    labs = [{"panel_name": "Hemoglobin A1c", "metrics": [metric("HbA1c", "7.2 %")]}]
    series = [{"panel_name": "Haemoglobin A1c", "metrics": [metric("HbA1c", "7.2 %")]}]
    assert rejection(refinement(lab_results=series), admission(labs=labs)) is None


def test_a_non_breaking_hyphen_inside_a_value_is_not_a_changed_result():
    labs = [{"panel_name": "Blood Culture", "metrics": [metric("Growth at 48 hours", "Gram-negative bacilli")]}]
    series = [{"panel_name": "Blood Culture",
               "metrics": [metric("Growth at 48 hours", "Gram‑negative bacilli")]}]
    assert rejection(refinement(lab_results=series), admission(labs=labs)) is None


def test_a_result_dropped_altogether_is_still_refused():
    labs = [{"panel_name": "Full Blood Count", "metrics": [metric("Hb", "9.1 g/dL")]}]
    assert rejection(refinement(lab_results=[]), admission(labs=labs)) is not None


def test_a_single_metric_report_is_keyed_by_its_panel_when_the_metric_is_unnamed():
    panels = [{"panel_name": "Malaria Rapid Diagnostic Test", "metrics": [{"observed_value": "Positive"}]}]
    assert _metric_values(panels) == {"malaria rapid diagnostic test": {"positive"}}


# ---- the shape of what gets stored -----------------------------------------------------------------


def test_a_specimen_named_the_way_a_request_form_names_it_is_recorded_in_its_container():
    """The schema offers five containers; a note says arterial blood, or serum, or nothing at all."""
    series = [{"panel_name": "Arterial Blood Gas", "specimen": "Arterial Blood",
               "metrics": [metric("pH", "7.31")]}]
    event = admission()
    assert rejection(refinement(lab_results=series), event) is None
    _merged(refinement(lab_results=series), event)
    assert event["lab_results"][0]["specimen"] == "Whole Blood / Serum"


def test_a_metric_missing_its_reference_range_is_refused():
    series = [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum",
               "metrics": [{"name": "Hb", "observed_value": "9.1 g/dL"}]}]
    assert "lab_results would not validate" in str(rejection(refinement(lab_results=series), admission()))


def test_an_observation_round_with_no_clock_time_is_refused():
    chart = [{"day": day, "vitals": {"BP": "110/70", "PR": 88, "RR": 18, "Temp_celsius": 37.0,
                                     "oxygen_saturation_pct": 97}} for day in (1, 1, 2, 2)]
    assert "observation_chart would not validate" in str(
        rejection(refinement(observation_chart=chart), admission()))


def test_a_fault_that_predates_the_refinement_does_not_refuse_it():
    """A sound refinement should not be turned away for a field it never touched."""
    event = admission()
    event["metadata"].pop("setting")
    assert rejection(refinement(), event) is None
