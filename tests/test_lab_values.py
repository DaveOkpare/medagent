"""Reading a laboratory result and the range beside it, including the ones that cannot be read."""

import pytest

from data.lab_values import outside_range, reading


# ---- the number in a written result ---------------------------------------------------------------


@pytest.mark.parametrize(("written", "value"), [
    ("13.5 g/dL", 13.5), ("138 mmol/L", 138.0), ("4,800 cells/uL", 4800.0),
    ("-2.5 mEq/L", -2.5), ("<5 cells/uL", 5.0), ("7.5 %", 7.5),
])
def test_the_number_is_read_whatever_surrounds_it(written, value):
    assert reading(written) == value


@pytest.mark.parametrize("written", ["Positive", "", None, "Nil", "no growth"])
def test_a_qualitative_result_holds_no_number(written):
    assert reading(written) is None


# ---- judging a result against its range -----------------------------------------------------------


@pytest.mark.parametrize(("value", "band"), [
    ("13 g/dL", "13.5-17.5 g/dL"), ("132 mmol/L", "135-145 mmol/L"), ("3.2 mmol/L", "3.5-5.0 mmol/L"),
    ("7.5 %", "≤6.5 %"), ("4,800 cells/uL", "<5 cells/uL"), ("60 mL/min", ">90 mL/min"),
])
def test_a_result_past_its_limits_is_abnormal(value, band):
    assert outside_range(value, band) is True


@pytest.mark.parametrize(("value", "band"), [
    ("138 mmol/L", "135-145 mmol/L"), ("130 U/L", "44-147 U/L"), ("55 U/L", "7-56 U/L"),
    ("4.2 %", "<6.5 %"), ("210 cells/mm3", "<250 cells/mm3"), ("120 mL/min", ">90 mL/min"),
])
def test_a_result_within_its_limits_is_normal(value, band):
    assert outside_range(value, band) is False


@pytest.mark.parametrize(("value", "band"), [
    ("13.5 g/dL", "13.5-17.5 g/dL"), ("17.5 g/dL", "13.5-17.5 g/dL"), ("6.5 %", "≤6.5 %"),
])
def test_a_result_exactly_at_its_limit_is_normal(value, band):
    """A range includes its own endpoints, and `at most 6.5` includes 6.5."""
    assert outside_range(value, band) is False


@pytest.mark.parametrize(("value", "band"), [
    ("1:320", "< 1:80"), ("2.5 x10^5 IU/mL", "<2,000 IU/mL"), ("Positive", "Negative"),
    ("13.5 g/dL", "see laboratory"), ("Growth at 48 hours", "No growth"), ("", "13.5-17.5"),
])
def test_a_result_that_does_not_compare_as_a_number_is_not_judged(value, band):
    """A titre is a ratio and a viral load is an exponent; guessing would call a raised titre normal."""
    assert outside_range(value, band) is None


def test_a_range_written_with_an_en_dash_is_still_a_range():
    assert outside_range("132 mmol/L", "135–145 mmol/L") is True


def test_a_range_written_in_words_between_the_numbers_is_still_a_range():
    assert outside_range("132 mmol/L", "135 to 145 mmol/L") is True


# ---- a result and its range on the same scale ---------------------------------------------------

def test_a_count_against_a_range_on_the_same_exponent_is_judged():
    assert outside_range("5.8 x10^12/L", "4.5-5.5 x10^12/L") is True


def test_a_count_inside_a_range_on_the_same_exponent_is_normal():
    assert outside_range("4.7 x10^12/L", "4.7-6.1 x10^12/L") is False


def test_a_superscript_exponent_reads_the_same_as_a_caret_one():
    assert outside_range("11.7 x10⁹/L", "4.0-11.0 x10⁹/L") is True


def test_two_different_exponents_are_not_compared():
    assert outside_range("2.5 x10^5", "2000") is None


def test_a_titre_is_never_compared():
    assert outside_range("1:320", "1:80") is None


def test_a_multiplication_sign_is_read_as_the_same_scale_as_an_x():
    assert outside_range("14\u202f\u00d710\u2079/L", "4.0-11.0 x10\u2079/L") is True
    assert outside_range("8.0 \u00d710^9/L", "4.0-11.0 x10^9/L") is False
