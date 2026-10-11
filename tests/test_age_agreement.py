"""Making a record state one age for its patient, in one way."""

from typing import Any, Dict

import pytest

from sampling.let_the_record_agree_on_the_patients_age import (
    as_a_record_writes_it,
    disagrees_with_its_header,
    settled,
    the_age_a_proxy_gives,
    with_the_proxy_agreeing,
)


def patient(age: Any, proxy: str = "") -> Dict[str, Any]:
    return {"mrn_no": "PT1", "age": age, "proxy_details": proxy}


# ---- how an age is written ------------------------------------------------------------------------


@pytest.mark.parametrize("stored, written", [(66.0, 66), (66, 66), (0.0, 0), (94.0, 94)])
def test_a_whole_age_is_written_as_a_whole_number(stored: Any, written: int) -> None:
    """One cohort wrote `66` and the other `66.0`, which tells the two apart by punctuation."""
    assert as_a_record_writes_it(stored) == written
    assert isinstance(as_a_record_writes_it(stored), int)


@pytest.mark.parametrize("stored", [0.02, 0.08, 1.58, 7.5])
def test_a_genuine_decimal_is_left_as_it_is(stored: float) -> None:
    """An age of 0.08 years is a month-old baby and there is no other way to say it."""
    assert as_a_record_writes_it(stored) == stored
    assert isinstance(as_a_record_writes_it(stored), float)


def test_something_that_is_not_an_age_at_all_is_left_alone() -> None:
    assert as_a_record_writes_it(None) is None
    assert as_a_record_writes_it("sixty-six") == "sixty-six"
    assert as_a_record_writes_it(True) is True


def test_a_record_already_written_properly_is_not_counted_as_corrected() -> None:
    held = patient(66)
    assert settled(held)["ages written as whole numbers"] == 0


def test_a_decimal_whole_age_is_counted_and_rewritten() -> None:
    held = patient(66.0)
    assert settled(held)["ages written as whole numbers"] == 1
    assert held["age"] == 66


# ---- the age a proxy gives ------------------------------------------------------------------------


def test_the_age_a_proxy_states_is_read_from_its_line() -> None:
    assert the_age_a_proxy_gives(
        patient(16, "Mother presenting concerns for her 12-year-old son")) == 12


def test_a_proxy_line_giving_no_age_states_none() -> None:
    assert the_age_a_proxy_gives(patient(16, "Mother presenting concerns for her son")) is None


def test_a_proxy_line_a_year_out_is_not_a_disagreement() -> None:
    """A proxy rounds, and sixteen beside sixteen and a half is not a record arguing with itself."""
    assert not disagrees_with_its_header(
        patient(16.5, "Mother presenting concerns for her 16-year-old son"))


def test_a_proxy_line_further_out_is_a_disagreement() -> None:
    assert disagrees_with_its_header(
        patient(16, "Mother presenting concerns for her 12-year-old son"))


def test_the_header_is_what_the_proxy_line_is_put_to() -> None:
    """The header is what a dose, a centile and whether a screen applies are all worked out from."""
    held = patient(16, "Mother presenting concerns for her 12-year-old son")
    assert with_the_proxy_agreeing(held) == "Mother presenting concerns for her 16-year-old son"


def test_the_rest_of_a_proxy_line_survives_the_correction() -> None:
    held = patient(74, "Son presenting on behalf of his 77-year-old father, who is managing "
                       "multiple serious liver and metabolic conditions")
    settled(held)
    assert held["proxy_details"].startswith("Son presenting on behalf of his 74-year-old father,")
    assert held["proxy_details"].endswith("liver and metabolic conditions")


def test_a_record_with_no_proxy_line_is_left_alone() -> None:
    held = patient(66.0)
    assert settled(held)["proxy lines put to the header"] == 0


def test_an_age_that_is_not_a_number_disagrees_with_nothing() -> None:
    assert not disagrees_with_its_header(
        patient(None, "Mother presenting concerns for her 12-year-old son"))
