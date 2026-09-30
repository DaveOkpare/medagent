"""Folding clinical text to what every way of writing it has in common."""

import pytest

from data.clinical_text import as_name, as_value, folded, spellings_of


# ---- folding a value ------------------------------------------------------------------------------


def test_a_decimal_point_survives_the_fold():
    """A recorded value is text too, and `9.1` is not `9 1`."""
    assert folded("9.1 g/dL") == "9.1 g/dl"


def test_a_typographic_hyphen_folds_to_a_plain_one():
    assert folded("Gram‑negative bacilli") == "gram-negative bacilli"


def test_a_narrow_space_folds_to_a_plain_one():
    assert folded("20 weeks") == "20 weeks"


@pytest.mark.parametrize(("british", "american"), [
    ("Haemoglobin", "hemoglobin"), ("oedema", "edema"), ("anaemia", "anemia"),
])
def test_british_clinical_spelling_folds_to_american(british, american):
    assert folded(british) == american


def test_nothing_folds_to_nothing():
    assert folded(None) == "" and folded("") == ""


# ---- folding a name -------------------------------------------------------------------------------


def test_punctuation_is_stripped_from_a_name():
    assert as_name("Gamma-Glutamyl Transferase (GGT)") == "gamma glutamyl transferase ggt"


def test_a_name_and_its_american_spelling_fold_together():
    assert as_name("Mean Cell Haemoglobin") == as_name("Mean Cell Hemoglobin")


# ---- the ways one name can be written -------------------------------------------------------------


def test_a_name_with_its_abbreviation_reads_as_all_three():
    assert spellings_of("Free Thyroxine (Free T4)") == {
        "free thyroxine free t4", "free thyroxine", "free t4"}


def test_a_name_with_no_brackets_reads_as_itself():
    assert spellings_of("Sodium") == {"sodium"}


def test_a_name_with_the_abbreviation_in_the_middle_still_reads_whole():
    assert "low density lipoprotein cholesterol" in spellings_of("Low-density lipoprotein (LDL) cholesterol")


def test_an_empty_name_means_nothing():
    assert spellings_of("") == frozenset()


# ---- digits set as subscripts and superscripts -----------------------------------------------------


@pytest.mark.parametrize(("written", "plain"), [
    ("pCO₂", "pco2"), ("HCO₃⁻", "hco3"), ("SaO₂", "sao2"),
    ("x10⁹/L", "x109 l"), ("PaO₂", "pao2"),
])
def test_a_digit_set_as_a_subscript_reads_as_a_digit(written, plain):
    """A blood gas writes pCO2 with the two set low; dropping it reads the report as empty."""
    assert as_name(written) == plain


def test_a_superscript_minus_folds_to_a_hyphen():
    assert folded("HCO₃⁻") == "hco3-"


# ---- a measurement behind a heading ----------------------------------------------------------------


@pytest.mark.parametrize("written", ["Electrolytes – Sodium", "Serum: Sodium", "Chemistry - Sodium"])
def test_a_measurement_behind_a_heading_is_still_that_measurement(written):
    assert "sodium" in spellings_of(written)


def test_a_name_that_merely_contains_a_hyphen_is_not_split():
    """`Gamma-Glutamyl Transferase` is one name, not a heading and a measurement."""
    assert "gamma glutamyl transferase" in spellings_of("Gamma-Glutamyl Transferase")


# ---- comparing one result against another ----------------------------------------------------------


@pytest.mark.parametrize(("one", "other"), [
    ("32%", "32 %"), ("48 x10^9/L", "48 ×10⁹/L"), ("48 x10⁹/L", "48x10^9/l"),
    ("9.1 g/dL", "9.1  g/dL"), ("Gram-negative bacilli", "Gram‑negative bacilli"),
])
def test_two_writings_of_one_result_compare_equal(one, other):
    """A report refused for spacing or for how it writes a power of ten is refused for nothing."""
    assert as_value(one) == as_value(other)


@pytest.mark.parametrize(("one", "other"), [
    ("32 %", "23 %"), ("48 x10^9/L", "4.8 x10^9/L"), ("Positive", "Negative"),
])
def test_two_different_results_do_not(one, other):
    assert as_value(one) != as_value(other)
