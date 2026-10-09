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
