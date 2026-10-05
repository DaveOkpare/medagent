"""Finding the visits that record an illness the patient has already had as though it were new."""

from jobs.repeat_episode_rewrite.build_batch_input import THE_BRIEF, earlier_episodes
from jobs.repeat_episode_rewrite.parse_batch_output import (
    A_DECOMPENSATION,
    NOTE_SECTIONS,
    THE_ACUITY_AFTER,
    _as_stored,
    rejection,
)
from sampling.list_the_repeated_first_episodes import (
    FAMILIES,
    NAMED_IN_A_NOTE,
    THE_EPISODE_RUNS_DAYS,
    THE_HONEST_REPAIR,
    acknowledges_the_earlier_episode,
    repeats_in,
    visits_of,
)

A_FIRST_COURSE = "She denies any previous treatment for tuberculosis. Start the intensive phase today."
A_LOOK_BACK = "She completed a full course of tuberculosis treatment two years ago and is back with a cough."


def visit(index: int, offset: str, diagnosis: str, prose: str = A_FIRST_COURSE,
          acuity: str = "Acute / New Presentation") -> dict:
    """One stored encounter, complete enough to validate against the record's own schema."""
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "setting": "Outpatient Clinic", "severity": "Moderate", "acuity": acuity,
                         "is_condition_related": True, "linked_condition": diagnosis,
                         "diagnoses": [{"name": diagnosis, "icd10_code": "A15.0"}]},
            "vitals": {"BP": "120/76", "PR": 88, "Temp_celsius": 37.2, "RR": 18,
                       "oxygen_saturation_pct": 97, "weight_kg": 60.0, "muac_cm": None,
                       "head_cm": None, "height_cm": 170.0},
            "lab_results": [], "imaging_results": [],
            "medications": [{"drug_name": "rifampicin", "dosage": 600.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": "once daily", "duration": "2 months",
                             "adherence_status_verified": True}],
            "note": {"note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
                     "author_role": {"name": "Dr. A", "sex": "F",
                                     "specialty": "General Practitioner / Family Medicine",
                                     "facility_tier": "Primary Health Centre"},
                     "note": {"subjective": prose, "objective": "Thin.", "assessment": "TB.",
                              "plan": "Treat."}}}


def rewrite(**changed) -> dict:
    written = {"diagnoses": [{"name": "Pulmonary tuberculosis, relapse", "icd10_code": "A15.0"}],
               "note": {section: "A sentence long enough to be a real note section, and then some."
                        for section in NOTE_SECTIONS},
               "medications": [{"drug_name": "rifampicin", "dosage": 600.0, "dosage_unit": "mg",
                                "route": "oral", "frequency": "once daily", "duration": "2 months",
                                "adherence_status_verified": True}]}
    written.update(changed)
    return written


# ---- which visits belong to one illness ----------------------------------------------------------


def test_the_illness_s_visits_come_back_oldest_first():
    record = [visit(2, "-2 years", "Pulmonary tuberculosis"), visit(1, "-4 years", "Pulmonary tuberculosis")]
    assert [item["metadata"]["event_index"] for item in visits_of(record, "tuberculosis")] == [1, 2]


def test_another_illness_is_not_counted_as_this_one():
    record = [visit(1, "-2 years", "Pulmonary tuberculosis"), visit(2, "-1 year", "Malaria")]
    assert len(visits_of(record, "tuberculosis")) == 1


def test_a_record_without_the_illness_gives_nothing():
    assert visits_of([visit(1, "-2 years", "Malaria")], "tuberculosis") == []


def test_every_illness_has_a_name_a_note_uses_and_a_repair():
    assert set(FAMILIES) == set(NAMED_IN_A_NOTE) == set(THE_EPISODE_RUNS_DAYS) == set(THE_HONEST_REPAIR)


def test_every_repair_has_a_brief_to_write_from():
    assert set(THE_HONEST_REPAIR.values()) | {"same_course_review"} <= set(THE_BRIEF)


# ---- whether the note looks back ------------------------------------------------------------------


def test_a_note_that_names_the_earlier_course_looks_back():
    assert acknowledges_the_earlier_episode(visit(2, "-1 year", "TB", A_LOOK_BACK), "tuberculosis")


def test_a_note_that_denies_the_earlier_course_does_not():
    assert not acknowledges_the_earlier_episode(visit(2, "-1 year", "TB"), "tuberculosis")


def test_looking_back_at_something_else_does_not_count():
    prose = "She has a previous caesarean scar. Sputum is positive for tuberculosis today."
    assert not acknowledges_the_earlier_episode(visit(2, "-1 year", "TB", prose), "tuberculosis")


def test_naming_the_illness_without_looking_back_does_not_count():
    assert not acknowledges_the_earlier_episode(
        visit(2, "-1 year", "TB", "Sputum is positive for tuberculosis."), "tuberculosis")


# ---- which visits need rewriting ------------------------------------------------------------------


def test_the_first_visit_is_left_alone():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis"), visit(2, "-1 year", "Pulmonary tuberculosis")]
    assert [row["event_index"] for row in repeats_in(record, "tuberculosis")] == [2]


def test_a_later_visit_that_already_looks_back_is_left_alone():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis"),
              visit(2, "-1 year", "Pulmonary tuberculosis", A_LOOK_BACK)]
    assert list(repeats_in(record, "tuberculosis")) == []


def test_a_visit_inside_the_running_course_is_a_review():
    record = [visit(1, "-12 months", "Pulmonary tuberculosis"), visit(2, "-10 months", "Pulmonary tuberculosis")]
    assert next(iter(repeats_in(record, "tuberculosis")))["repair"] == "same_course_review"


def test_a_visit_after_the_course_has_run_is_the_illness_again():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis"), visit(2, "-1 year", "Pulmonary tuberculosis")]
    assert next(iter(repeats_in(record, "tuberculosis")))["repair"] == "relapse"


def test_a_visit_on_the_last_day_of_the_course_is_still_a_review():
    record = [visit(1, "-480 days", "Pulmonary tuberculosis"), visit(2, "-240 days", "Pulmonary tuberculosis")]
    assert next(iter(repeats_in(record, "tuberculosis")))["repair"] == "same_course_review"


def test_a_second_dog_bite_within_the_prophylaxis_course_is_a_review():
    record = [visit(1, "-8 weeks", "Category III dog bite requiring rabies post-exposure prophylaxis"),
              visit(2, "-6 weeks", "Category III dog bite requiring rabies post-exposure prophylaxis")]
    assert next(iter(repeats_in(record, "animal bite")))["repair"] == "same_course_review"


def test_each_illness_keeps_its_own_count_of_visits():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis"), visit(2, "-1 year", "Pulmonary tuberculosis")]
    assert next(iter(repeats_in(record, "tuberculosis")))["visits_in_all"] == 2


# ---- what the earlier episodes tell the rewrite ---------------------------------------------------


def test_the_summary_stops_at_the_visit_being_rewritten():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis"), visit(2, "-1 year", "Pulmonary tuberculosis")]
    summary = earlier_episodes(record, "tuberculosis", event_index=2)
    assert "-4 years" in summary and "-1 year" not in summary


def test_the_summary_names_what_was_given():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis"), visit(2, "-1 year", "Pulmonary tuberculosis")]
    assert "rifampicin" in earlier_episodes(record, "tuberculosis", event_index=2)


def test_a_first_visit_has_no_earlier_episode_to_report():
    record = [visit(1, "-4 years", "Pulmonary tuberculosis")]
    assert earlier_episodes(record, "tuberculosis", event_index=1) == "- none recorded"


# ---- which rewrites may be stored ------------------------------------------------------------------


def test_a_rewrite_that_looks_back_is_accepted():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    stored["note"]["note"]["subjective"] = A_LOOK_BACK
    assert rejection(rewrite(note=stored["note"]["note"]), stored, "tuberculosis") is None


def test_a_rewrite_still_silent_about_the_earlier_episode_is_refused():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    assert "earlier episode" in rejection(rewrite(), stored, "tuberculosis")


def test_a_note_section_too_short_to_be_one_is_refused():
    written = rewrite(note={**rewrite()["note"], "plan": "Treat."})
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    assert "too short" in rejection(written, stored, "tuberculosis")


def test_a_rewrite_without_a_diagnosis_is_refused():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    assert "no diagnosis" in rejection(rewrite(diagnoses=[]), stored, "tuberculosis")


def test_a_calendar_date_written_into_the_note_is_refused():
    written = rewrite(note={**rewrite()["note"], "subjective": "She was treated on 12 March 2024, a full course."})
    stored = _as_stored(written, visit(2, "-1 year", "TB"), "relapse")
    assert "calendar date" in rejection(written, stored, "tuberculosis")


# ---- what storing a rewrite changes ----------------------------------------------------------------


def test_the_measurements_are_carried_through_untouched():
    original = visit(2, "-1 year", "TB")
    stored = _as_stored(rewrite(), original, "relapse")
    assert stored["vitals"] == original["vitals"] and stored["lab_results"] == original["lab_results"]


def test_a_review_stops_being_a_new_presentation():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "same_course_review")
    assert stored["metadata"]["acuity"] == THE_ACUITY_AFTER["same_course_review"]


def test_a_relapse_is_still_an_acute_presentation():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    assert stored["metadata"]["acuity"] == "Acute / New Presentation"


def test_the_rewritten_diagnosis_replaces_the_old_one():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    assert stored["metadata"]["diagnoses"][0]["name"] == "Pulmonary tuberculosis, relapse"


def test_a_rewrite_that_prescribes_nothing_keeps_what_was_prescribed():
    original = visit(2, "-1 year", "TB")
    stored = _as_stored(rewrite(medications=[]), original, "relapse")
    assert stored["medications"] == original["medications"]


def test_the_note_s_author_and_kind_survive_the_rewrite():
    stored = _as_stored(rewrite(), visit(2, "-1 year", "TB"), "relapse")
    assert stored["note"]["author_role"]["name"] == "Dr. A" and stored["note"]["note_type"]


# ---- the ways a note says there was an earlier episode ---------------------------------------------
# Each of these phrasings was written by the rewriting stage and wrongly refused, so each is pinned.

def looks_back(prose: str, family: str = "tuberculosis") -> bool:
    return acknowledges_the_earlier_episode(visit(2, "-1 year", "TB", prose), family)


def test_a_course_counted_in_months_ago_looks_back():
    assert looks_back("She completed a six months ago course for tuberculosis and returns now.")


def test_a_course_counted_in_weeks_into_looks_back():
    assert looks_back("The patient is approximately nine weeks into anti-tuberculosis therapy.")


def test_a_day_of_a_course_counted_as_an_ordinal_looks_back():
    assert looks_back("Meningococcal meningitis, now in the fifth day of a seven-day course.",
                      "meningitis")


def test_a_course_counted_from_its_start_looks_back():
    assert looks_back("Improvement after 1 month of standard four-drug therapy.")


def test_tubercular_is_the_illness_as_much_as_tuberculosis():
    assert looks_back("He returns 5 months after his anti-tubercular therapy was initiated 11 months ago.")


def test_a_follow_up_of_the_illness_looks_back():
    assert looks_back("James presents for follow-up of cholera diagnosed eight months ago.", "cholera")


def test_continuing_rather_than_starting_looks_back_even_while_denying_something_else():
    assert looks_back("This is continuation of the previously diagnosed tuberculosis, not a new episode.")


def test_an_episode_since_an_admission_looks_back():
    assert looks_back("Jean reports that since his admission for cholera his condition improved.", "cholera")


# ---- and the ways it does not ----------------------------------------------------------------------


def test_a_first_episode_arranging_a_follow_up_is_still_a_first_episode():
    assert not looks_back("Start the intensive phase. A follow-up appointment is scheduled in two weeks.")


def test_a_first_episode_denying_prior_treatment_is_still_a_first_episode():
    assert not looks_back("She denies any previous treatment for tuberculosis. Start the regimen.")


def test_a_first_episode_denying_a_prior_contact_is_still_a_first_episode():
    assert not looks_back("Sputum is positive. She reports no prior contact with a tuberculosis case.")


def test_denying_an_unrelated_symptom_does_not_hide_a_real_look_back():
    assert looks_back("She completed tuberculosis treatment two years ago. She denies fever today.")


# ---- what a visit becomes once its note says what it really is -------------------------------------

def stored_acuity(repair: str, severity: str) -> str:
    encounter = visit(2, "-1 year", "TB")
    encounter["metadata"]["severity"] = severity
    return _as_stored(rewrite(), encounter, repair)["metadata"]["acuity"]


def test_a_quiet_review_during_a_course_is_a_routine_follow_up():
    assert stored_acuity("same_course_review", "Mild") == "Chronic - Stable / Routine Follow-up"


def test_a_life_threatening_visit_during_a_course_is_not_routine():
    """A thyroid storm still raging on day three is a decompensation, not a routine follow-up."""
    assert stored_acuity("same_course_review", "Life Threatening") == A_DECOMPENSATION


def test_a_severe_visit_during_a_course_is_not_routine_either():
    assert stored_acuity("same_course_review", "Severe") == A_DECOMPENSATION


def test_a_relapse_keeps_the_acuity_it_has_whatever_its_severity():
    assert stored_acuity("relapse", "Life Threatening") == "Acute / New Presentation"


def test_a_rewrite_the_record_s_schema_cannot_hold_is_refused():
    """A frequency outside the schema's vocabulary is not an order the record can store."""
    written = rewrite(note={**rewrite()["note"], "subjective": A_LOOK_BACK},
                      medications=[{"drug_name": "oral rehydration salts", "dosage": 75,
                                    "dosage_unit": "mL/kg", "route": "oral",
                                    "frequency": "over 4 hours then after each stool",
                                    "duration": "until it stops", "adherence_status_verified": True}])
    encounter = visit(2, "-1 year", "TB")
    refused = rejection(written, _as_stored(written, encounter, "relapse"), "tuberculosis")
    assert refused is not None and "medications.frequency" in refused


def test_a_route_written_as_a_chart_writes_it_is_stored_as_the_schema_writes_it():
    written = rewrite(medications=[{"drug_name": "ceftriaxone", "dosage": 2.0, "dosage_unit": "g",
                                    "route": "IV", "frequency": "once daily", "duration": "5 days",
                                    "adherence_status_verified": True}])
    stored = _as_stored(written, visit(2, "-1 year", "TB"), "relapse")
    assert stored["medications"][0]["route"] == "intravenous"
