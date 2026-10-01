"""Making the visit after a catastrophe know that it happened."""

from collections import Counter

from sampling.carry_grave_events_forward import carry_forward, gap_in_words, without_an_earlier_attempt


def _patient() -> dict:
    return {"mrn_no": "PT1", "name": "Dikeledi Mofokeng", "age": 77, "sex": "F",
            "nationality": "South African", "consultation_type": "Patient querying for self",
            "medical_conditions": ["Hypertension"], "sociocultural": {}}


def _event(index: int, when: str, condition: str, severity: str, setting: str,
           note: dict, diagnosis: str = "") -> dict:
    return {"metadata": {"event_index": index, "date_offset": when, "linked_condition": condition,
                         "severity": severity, "setting": setting, "acuity": "Acute / New Presentation",
                         "diagnoses": [{"name": diagnosis or condition, "icd10_code": ""}]},
            "vitals": {}, "note": {"author_role": {"name": "Dr A", "specialty": "GP"}, "note": note},
            "medications": [], "lab_results": []}


def test_a_day_is_given_in_days_and_a_season_in_months():
    assert gap_in_words(3) == "3 days ago"
    assert gap_in_words(21) == "3 weeks ago"
    assert gap_in_words(95) == "3 months ago"


def test_one_of_a_unit_is_written_singular():
    assert gap_in_words(1) == "1 day ago"
    assert gap_in_words(7.4) == "7 days ago"


def test_a_gap_that_rounds_to_nothing_is_still_a_day():
    """The pass only ever carries forward to a later visit, so the gap is never none."""
    assert gap_in_words(0.4) == "1 day ago"


def test_the_next_visit_learns_about_the_intensive_care_stay():
    events = [_event(1, "-3 weeks", "Severe Burns (>20% total body surface area)", "Life Threatening",
                     "ICU / Intensive Care", {"discharge_condition": "Alert, grafts healing"}),
              _event(2, "-14 days", "Hypertension", "Stable", "Outpatient Clinic",
                     {"subjective": "She reports feeling well."})]
    assert carry_forward(_patient(), events, Counter()) == 1
    written = events[1]["note"]["note"]["subjective"]
    # The admission was 21 days ago and this visit is 14 days ago, so from here it was a week back.
    assert written.startswith("7 days ago Dikeledi was in intensive care with Severe Burns")
    assert "discharged alert, grafts healing" in written
    assert "She reports feeling well." in written


def test_the_diagnosis_is_named_rather_than_the_file_heading():
    events = [_event(1, "-90 days", "Chest pain - cardiac vs non-cardiac evaluation", "Life Threatening",
                     "Emergency Department", {"subjective": "Crushing chest pain."},
                     diagnosis="Non-ST elevation myocardial infarction"),
              _event(2, "-60 days", "Cirrhosis", "Stable", "Outpatient Clinic",
                     {"subjective": "Feeling well."})]
    carry_forward(_patient(), events, Counter())
    assert "Non-ST elevation myocardial infarction" in events[1]["note"]["note"]["subjective"]


def test_a_visit_that_already_mentions_it_is_left_alone():
    events = [_event(1, "-3 weeks", "Severe Burns (>20% total body surface area)", "Life Threatening",
                     "ICU / Intensive Care", {"discharge_condition": "Alert"}),
              _event(2, "-14 days", "Hypertension", "Stable", "Outpatient Clinic",
                     {"subjective": "Reviewed after her recent burns admission."})]
    assert carry_forward(_patient(), events, Counter()) == 0


def test_running_twice_does_not_say_it_twice():
    events = [_event(1, "-3 weeks", "Acute abdominal pain triage", "Life Threatening",
                     "Emergency Department", {"subjective": "Severe pain."}),
              _event(2, "-14 days", "Hypertension", "Stable", "Outpatient Clinic",
                     {"subjective": "Feeling well."})]
    carry_forward(_patient(), events, Counter())
    once = events[1]["note"]["note"]["subjective"]
    carry_forward(_patient(), events, Counter())
    assert events[1]["note"]["note"]["subjective"] == once


def test_a_catastrophe_with_no_visit_after_it_is_left_alone():
    events = [_event(1, "-3 weeks", "Cardiac Arrest", "Life Threatening", "Emergency Department",
                     {"subjective": "Found pulseless."})]
    assert carry_forward(_patient(), events, Counter()) == 0


def test_a_visit_more_than_three_months_later_is_not_the_one_that_follows():
    events = [_event(1, "-2 years", "Cardiac Arrest", "Life Threatening", "Emergency Department",
                     {"subjective": "Found pulseless."}),
              _event(2, "-2 months", "Hypertension", "Stable", "Outpatient Clinic",
                     {"subjective": "Feeling well."})]
    assert carry_forward(_patient(), events, Counter()) == 0


def test_the_interval_is_measured_from_the_visit_rather_than_from_today():
    """A note from a year ago describing an admission a month before it says a month, not a year."""
    events = [_event(1, "-13 months", "Septic shock", "Life Threatening", "ICU / Intensive Care",
                     {"discharge_condition": "Stable"}),
              _event(2, "-12 months", "Hypertension", "Stable", "Outpatient Clinic",
                     {"subjective": "Feeling well."})]
    carry_forward(_patient(), events, Counter())
    assert events[1]["note"]["note"]["subjective"].startswith("4 weeks ago Dikeledi was in intensive care")


def test_a_visit_behind_two_catastrophes_acknowledges_both():
    """Two life-threatening visits on one day share the consultation that follows them."""
    events = [_event(1, "-40 days", "Septic shock", "Life Threatening", "ICU / Intensive Care",
                     {"discharge_condition": "Stable"}),
              _event(2, "-40 days", "Ventricular fibrillation", "Life Threatening", "Emergency Department",
                     {"discharge_condition": "Stable"}),
              _event(3, "-20 days", "Hypertension", "Stable", "Outpatient Clinic",
                     {"subjective": "Feeling well."})]
    carry_forward(_patient(), events, Counter())
    written = events[2]["note"]["note"]["subjective"]
    assert "Septic shock" in written and "Ventricular fibrillation" in written
    assert written.count("background to this consultation") == 2


def test_a_sentence_an_earlier_run_left_is_restated_rather_than_joined():
    """The first runs measured from today, so a note carrying one must lose it, not gain a second."""
    stale = ("13 months ago Dikeledi was in intensive care with Septic shock, and that admission is the "
             "background to this consultation. Feeling well.")
    events = [_event(1, "-13 months", "Septic shock", "Life Threatening", "ICU / Intensive Care",
                     {"discharge_condition": "Stable"}),
              _event(2, "-12 months", "Hypertension", "Stable", "Outpatient Clinic", {"subjective": stale})]
    carry_forward(_patient(), events, Counter())
    written = events[1]["note"]["note"]["subjective"]
    assert written.count("background to this consultation") == 1
    assert written.startswith("4 weeks ago") and written.endswith("Feeling well.")


def test_a_note_that_says_it_in_its_own_words_loses_the_sentence_standing_in_for_them():
    stale = ("13 months ago Dikeledi was in intensive care with Septic shock, and that admission is the "
             "background to this consultation. Reviewed after her septic shock admission.")
    events = [_event(1, "-13 months", "Septic shock", "Life Threatening", "ICU / Intensive Care",
                     {"discharge_condition": "Stable"}),
              _event(2, "-12 months", "Hypertension", "Stable", "Outpatient Clinic", {"subjective": stale})]
    carry_forward(_patient(), events, Counter())
    assert events[1]["note"]["note"]["subjective"] == "Reviewed after her septic shock admission."


def test_a_field_carrying_no_such_sentence_is_returned_untouched():
    written = "She reports feeling well and has no new symptoms."
    assert without_an_earlier_attempt(written) == written
