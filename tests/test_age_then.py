"""Making a note state the age the patient was on the day it was written."""

from sampling.let_the_note_state_the_age_then import (
    ages_settled,
    as_the_record_writes_it,
    restated,
    the_age_at,
)

HYPHEN = "‑"


def visit(offset: str, subjective: str) -> dict:
    return {"metadata": {"date_offset": offset, "diagnoses": []},
            "note": {"note": {"subjective": subjective}}}


def test_the_age_at_a_visit_counts_back_from_today() -> None:
    assert the_age_at(12.0, 730.5) == 10.0


def test_a_newborn_is_counted_in_days() -> None:
    assert as_the_record_writes_it(5 / 365.25, HYPHEN) == f"5{HYPHEN}day{HYPHEN}old"


def test_a_baby_is_counted_in_weeks() -> None:
    assert as_the_record_writes_it(35 / 365.25, HYPHEN) == f"5{HYPHEN}week{HYPHEN}old"


def test_an_infant_is_counted_in_months() -> None:
    assert as_the_record_writes_it(0.68, HYPHEN) == f"8{HYPHEN}month{HYPHEN}old"


def test_a_toddler_is_counted_in_months_until_two() -> None:
    assert as_the_record_writes_it(1.18, HYPHEN) == f"14{HYPHEN}month{HYPHEN}old"


def test_a_whole_year_is_counted_in_years() -> None:
    assert as_the_record_writes_it(1.0, HYPHEN) == f"1{HYPHEN}year{HYPHEN}old"


def test_a_child_and_an_adult_are_counted_in_years() -> None:
    assert as_the_record_writes_it(2.18, HYPHEN) == f"2{HYPHEN}year{HYPHEN}old"
    assert as_the_record_writes_it(47.4, HYPHEN) == f"47{HYPHEN}year{HYPHEN}old"


def test_an_unhyphenated_age_takes_its_plural() -> None:
    assert as_the_record_writes_it(0.133, " ") == "7 weeks old"
    assert as_the_record_writes_it(1.0, " ") == "1 year old"


def test_the_separator_the_passage_used_is_kept() -> None:
    settled = restated(f"a 1.58{HYPHEN}year{HYPHEN}old boy", 0.10)
    assert settled == f"a 5{HYPHEN}week{HYPHEN}old boy"


def test_the_article_follows_the_number_it_now_precedes() -> None:
    assert restated(f"a 12{HYPHEN}year{HYPHEN}old boy", 8.0) == f"an 8{HYPHEN}year{HYPHEN}old boy"
    assert restated(f"an 8{HYPHEN}year{HYPHEN}old boy", 12.0) == f"a 12{HYPHEN}year{HYPHEN}old boy"


def test_an_article_already_wrong_is_put_right_even_with_the_age_untouched() -> None:
    assert restated(f"an 75{HYPHEN}year{HYPHEN}old woman", 75.0) == f"a 75{HYPHEN}year{HYPHEN}old woman"


def test_a_compound_age_is_read_as_one_age() -> None:
    written = f"a 1{HYPHEN}year{HYPHEN}2{HYPHEN}month{HYPHEN}old male"
    assert restated(written, 0.37) == f"a 4{HYPHEN}month{HYPHEN}old male"


def test_a_relatives_age_is_left_alone() -> None:
    written = f"she fed her 3{HYPHEN}month{HYPHEN}old infant"
    assert restated(written, 29.0) == written
    other = f"her 91{HYPHEN}year{HYPHEN}old mother attended"
    assert restated(other, 54.0) == other


def test_a_threshold_is_not_an_age() -> None:
    written = "honey for cough (if >1 year old)"
    assert restated(written, 0.5) == written


def test_a_thing_that_is_not_a_person_is_left_alone() -> None:
    written = f"compared with his baseline 8{HYPHEN}year{HYPHEN}old dermatology review"
    assert restated(written, 83.0) == written


def test_a_proxy_bringing_the_patient_does_not_make_it_the_proxys_age() -> None:
    written = f"The mother brings Sizwe, a 1.58{HYPHEN}year{HYPHEN}old boy, because"
    assert "5" in restated(written, 0.10)


def test_an_age_within_a_year_and_a_half_is_rounding_and_stays() -> None:
    written = f"a 47{HYPHEN}year{HYPHEN}old woman"
    assert restated(written, 46.0) == written


def test_a_share_of_the_age_is_not_the_slack() -> None:
    """A fifth of eighty is sixteen years, which is a different patient, not a rounding."""
    assert restated(f"an 86{HYPHEN}year{HYPHEN}old woman", 82.0) == f"an 82{HYPHEN}year{HYPHEN}old woman"


def test_a_toddler_gets_a_quarter_of_slack_because_a_clinic_rounds_to_the_year() -> None:
    written = f"a 2{HYPHEN}year{HYPHEN}old boy"
    assert restated(written, 1.8) == written
    assert restated(written, 1.1) != written


def test_a_baby_gets_a_fortnight_of_slack_rather_than_a_year() -> None:
    written = f"a 5{HYPHEN}week{HYPHEN}old infant"
    assert restated(written, 5 / 365.25) != written
    assert restated(written, 40 / 365.25) == written


def test_a_record_is_settled_visit_by_visit() -> None:
    patient = {"age": 8.0}
    encounters = [visit("-1095 days", f"an 8{HYPHEN}year{HYPHEN}old male presents"),
                  visit("-10 days", f"an 8{HYPHEN}year{HYPHEN}old male presents")]
    assert ages_settled(patient, encounters) == 1
    assert "5" in encounters[0]["note"]["note"]["subjective"]
    assert "8" in encounters[1]["note"]["note"]["subjective"]


def test_a_patient_with_no_age_on_file_is_left_alone() -> None:
    assert ages_settled({}, [visit("-1 year", f"a 6{HYPHEN}year{HYPHEN}old male")]) == 0


def test_a_visit_with_no_date_is_left_alone() -> None:
    encounters = [{"metadata": {"date_offset": ""}, "note": {"note": {"subjective": "6 year old"}}}]
    assert ages_settled({"age": 6.0}, encounters) == 0


# ---- an age written in the abbreviated form -------------------------------------------------------


def test_an_age_written_as_an_abbreviation_is_corrected_too() -> None:
    """The pattern for prose wants the word "old" after the unit, so "19 y/o" escaped it and a
    patient put at nineteen when she was fourteen went uncorrected through every run."""
    assert restated("Patient (Eric Nsengiyumva, 19 y/o) presents", 14.8) \
        == "Patient (Eric Nsengiyumva, 15 y/o) presents"


def test_every_shape_of_the_abbreviation_is_read() -> None:
    assert restated("a 70 y/o man", 68.4) == "a 68 y/o man"
    assert restated("a 70 y.o. man", 68.4) == "a 68 y.o. man"
    assert restated("a 70 yo man", 68.4) == "a 68 yo man"
    assert restated("a 70 yrs old man", 68.4) == "a 68 yrs old man"
    assert restated("70 years of age", 68.4) == "68 years of age"


def test_an_abbreviation_that_already_agrees_is_untouched() -> None:
    assert restated("a 68 y/o man", 68.4) == "a 68 y/o man"


def test_a_threshold_written_as_an_abbreviation_is_not_the_patient_s_age() -> None:
    """"A mammogram when she reaches 35 years of age" says nothing about how old she is now."""
    written = "a mammogram will be arranged only when she reaches 35 years of age"
    assert restated(written, 21.1) == written


def test_a_patient_too_young_for_the_abbreviation_is_written_out_in_full() -> None:
    """There is no saying a four-month-old in years, so the long form takes over."""
    assert "month" in restated("the 3 y/o", 0.33)


def test_a_year_is_the_most_a_note_may_be_out_by() -> None:
    """A year and a half was the viewer's figure and left eighteen notes a year or more out."""
    assert restated(f"a 50{HYPHEN}year{HYPHEN}old trader", 48.6) \
        == f"a 49{HYPHEN}year{HYPHEN}old trader"


def test_a_note_rounding_within_the_year_is_left_alone() -> None:
    written = f"a 49{HYPHEN}year{HYPHEN}old trader"
    assert restated(written, 48.6) == written
