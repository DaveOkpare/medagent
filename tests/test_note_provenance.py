"""Taking the generator's clock and arithmetic out of a note, and giving the patient the right age."""

import pytest

from sampling.fix_note_provenance import (
    age_at_visit,
    correct_notes,
    correct_planned_timeline,
    settled_age,
    with_age_on_the_day,
    without_generator_dating,
)

NBH = "‑"  # the non-breaking hyphen the corpus writes dates and ages with


# ---- the generator's own dating --------------------------------------------------------------------


@pytest.mark.parametrize(("written", "settled"), [
    ("Day 0 (2026-09-27):\n1. Arrived from home.", "Day 0:\n1. Arrived from home."),
    ("Day 0 ( -20 months from index encounter): routine review.", "Day 0: routine review."),
    ("Attended the clinic on 2026-07-15 for review.", "Attended the clinic for review."),
    ("Vitals (2026-07-15): BP 130/84 mmHg.", "Vitals: BP 130/84 mmHg."),
    ("Date of visit: 2026-09-29. Alert and oriented.", "Alert and oriented."),
    ("Review in six weeks (2026-09-30) to reassess.", "Review in six weeks to reassess."),
    ("Follow-up in 10-14 days (2025-05-22 to 2025-05-26).", "Follow-up in 10-14 days."),
    ("Booked for 3 days (date: 2024-10-02) for a second dose.", "Booked for 3 days for a second dose."),
    ("Next appointment scheduled for 2026-10-27.", "Next appointment scheduled."),
])
def test_a_calendar_date_is_taken_out_and_the_sentence_closed_up(written, settled):
    assert without_generator_dating(written) == settled


def test_a_date_opening_a_diary_line_goes_with_its_dash():
    assert without_generator_dating("2026-07-26 – Cough worse overnight.") == "Cough worse overnight."


def test_a_date_written_with_typographic_hyphens_is_still_found():
    """The corpus writes hyphens typographically, and the checks read a folded copy."""
    written = f"Reviewed on 2026{NBH}03{NBH}15. She was well."
    assert "2026" not in without_generator_dating(written)


def test_a_note_carrying_no_dating_is_left_exactly_as_it_is():
    """Tidying every note would report the corpus's ordinary double spaces as dating removed."""
    written = "She reports  a cough and  no fever ."
    assert without_generator_dating(written) == written


def test_a_clinical_number_that_looks_nothing_like_a_date_survives():
    written = "Creatinine 162 umol/L, platelets 350 x10^9/L, BP 130/84."
    assert without_generator_dating(written) == written


# ---- the age the patient was on the day -----------------------------------------------------------


def test_an_age_from_the_wrong_end_of_the_record_is_restated():
    assert with_age_on_the_day("A 64-year-old male presents.", 61.0) == "A 61-year-old male presents."


def test_the_hyphen_style_of_the_note_is_kept():
    written = f"This is a 57{NBH}year{NBH}old woman with hypertension."
    assert with_age_on_the_day(written, 53.2) == f"This is a 53{NBH}year{NBH}old woman with hypertension."


def test_an_age_within_rounding_of_the_right_one_is_left_alone():
    assert with_age_on_the_day("A 47-year-old woman attends.", 46.4) == "A 47-year-old woman attends."


def test_another_person_s_age_is_not_touched():
    """`her 12-year-old son` is not the patient's age, and the pattern requires the patient's own words."""
    written = "She attends with her 12-year-old son, who is well."
    assert with_age_on_the_day(written, 40.0) == written


@pytest.mark.parametrize("written", [
    "Rachelle Dossou, a 64-year-old retired seamstress, presents for review.",
    "Isata Kamara, 55-year-old female, presents to the outpatient clinic.",
    "A 64-year-old with known hypertension attends.",
    "Gabriel (64-year-old male) attended with his son.",
])
def test_the_patient_is_found_however_the_note_introduces_them(written):
    """The occupation is not enumerated, so the article and the noun are both optional."""
    assert "61-year-old" in with_age_on_the_day(written, 61.0)


def test_a_relative_named_without_a_possessive_is_describing_the_patient():
    """`a 20-year-old breastfeeding mother` is the patient herself, not her mother."""
    written = "Kyomuhendo Ssekandi, a 20-year-old breastfeeding mother, reports tiredness."
    assert with_age_on_the_day(written, 16.0) == (
        "Kyomuhendo Ssekandi, a 16-year-old breastfeeding mother, reports tiredness.")


def test_a_relative_mentioned_later_in_the_sentence_does_not_claim_the_age():
    written = "Patient Yeshi Alemu, 39-year-old female, arrives with husband after a fall."
    assert with_age_on_the_day(written, 36.4) == (
        "Patient Yeshi Alemu, 36-year-old female, arrives with husband after a fall.")


def test_an_age_introduced_by_a_possessive_relative_is_theirs():
    written = "Her daughter, a 12-year-old girl, was also seen."
    assert with_age_on_the_day(written, 40.0) == written


def test_an_age_threshold_in_advice_is_not_an_age():
    """`honey for cough if >1 year old` is guidance, and it is written without hyphens."""
    written = "Supportive care: warm fluids, honey for cough (if >1 year old)."
    assert with_age_on_the_day(written, 57.0) == written


def test_a_span_of_years_that_is_not_a_person_is_left_alone():
    written = "Compared with his baseline 8-year-old dermatology review, control has worsened."
    assert with_age_on_the_day(written, 57.0) == written


def test_a_note_stating_no_age_is_left_alone():
    assert with_age_on_the_day("She reports three days of cough.", 40.0) == "She reports three days of cough."


# ---- the age the record gives on the day ----------------------------------------------------------


@pytest.mark.parametrize(("offset", "age"), [("-4 years", 36.0), ("-6 months", 39.5), ("-2 weeks", 40.0)])
def test_the_age_is_counted_back_from_the_offset(offset, age):
    event = {"metadata": {"date_offset": offset}}
    assert age_at_visit(event, {"age": 40.0}) == pytest.approx(age, abs=0.1)


# ---- correcting a whole record --------------------------------------------------------------------


def encounter(offset: str, text: str) -> dict:
    """One encounter whose subjective says that."""
    return {"metadata": {"event_index": 1, "date_offset": offset}, "note": {"note": {"subjective": text}}}


def test_a_record_has_both_its_dating_and_its_age_corrected():
    events = [encounter("-4 years", "Date of visit: 2026-09-29. A 40-year-old woman attends.")]
    counts = correct_notes(events, {"age": 40.0})
    assert sum(counts.values()) == 2
    assert events[0]["note"]["note"]["subjective"] == "A 36-year-old woman attends."


def test_an_infant_s_age_in_years_is_left_to_a_reader():
    """Below two the record's age is months, and the prose says it differently."""
    events = [encounter("-2 weeks", "A 40-year-old woman attends.")]
    correct_notes(events, {"age": 1.0})
    assert "40-year-old" in events[0]["note"]["note"]["subjective"]


def test_correcting_twice_changes_nothing_more():
    events = [encounter("-4 years", "Day 0 (2026-09-27): a 40-year-old woman attends.")]
    correct_notes(events, {"age": 40.0})
    assert sum(correct_notes(events, {"age": 40.0}).values()) == 0


# ---- an infant's age, which the record counts in months -------------------------------------------


def test_an_infant_s_age_is_restated_in_months():
    """Below two the record's age is months, and restating it in years is a note nobody writes."""
    assert settled_age("an 18-month-old boy presents with fever", 0.25) == (
        "a 3-month-old boy presents with fever")


def test_the_article_agrees_with_the_number_that_replaces_it():
    assert settled_age("a 3-month-old girl presents", 1.5) == "an 18-month-old girl presents"
    assert settled_age("A 64-year-old woman attends", 80.0) == "An 80-year-old woman attends"
    assert settled_age("an 80-year-old man attends", 64.0) == "a 64-year-old man attends"


def test_an_article_that_is_not_a_or_an_is_left_as_it_is():
    assert settled_age("this 64-year-old woman attends", 80.0) == "this 80-year-old woman attends"


def test_another_person_s_age_in_months_is_not_touched():
    written = "Seen with her 18-month-old brother, who is well."
    assert settled_age(written, 0.25) == written


def test_a_date_written_day_first_with_slashes_is_still_dating():
    """The generator writes both `2026-09-27` and `07/09/2026`, and both contradict the offset."""
    assert without_generator_dating("07/09/2026 – Mrs Wambui attends for review.") == (
        "Mrs Wambui attends for review.")


def test_a_planned_visit_loses_its_dating_too():
    """A conversation's brief quotes the planned summary, so the leak travels with it."""
    patient = {"age": 40.0, "expected_event_timeline": [
        {"event_index": 1, "planned_date_offset": "-4 years",
         "encounter_summary": "07/09/2026 – A 40-year-old woman attended for review."}]}
    counts = correct_planned_timeline(patient)
    assert sum(counts.values()) == 2
    assert patient["expected_event_timeline"][0]["encounter_summary"] == (
        "A 36-year-old woman attended for review.")


def test_an_age_written_the_way_a_clerking_writes_it_is_still_an_age():
    assert settled_age("Seen today: 79 y/o female with chest pain", 71.0) == (
        "Seen today: 71 y/o female with chest pain")
    assert settled_age("45 yrs old man attends", 38.0) == "38 yrs old man attends"


def test_a_number_before_an_unrelated_word_is_not_an_age():
    written = "Review in 2 yo cohort data"
    assert settled_age(written, 57.0) == written
