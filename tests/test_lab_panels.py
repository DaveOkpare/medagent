"""What a panel reports, which recorded name is which parameter, and the arithmetic between them."""

import pytest

from data.lab_panels import (
    PANEL_PARAMETERS,
    RELATIONSHIPS,
    in_canonical_unit,
    missing_from,
    parameter_named,
)

FULL_BLOOD_COUNT = "Full Blood Count"


def held(**values: float) -> dict:
    """A panel's parameters and their values, as the relationships read them."""
    return values


# ---- naming ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("written", "parameter"), [
    ("Hb", "Haemoglobin"), ("Hemoglobin", "Haemoglobin"), ("HGB", "Haemoglobin"),
    ("WBC", "White Blood Cell Count"), ("White cells", "White Blood Cell Count"),
    ("PCV", "Haematocrit"), ("Platelets", "Platelet Count"), ("MCV", "Mean Cell Volume"),
])
def test_a_parameter_is_recognised_however_it_is_written(written, parameter):
    assert parameter_named(written, FULL_BLOOD_COUNT) == parameter


@pytest.mark.parametrize(("written", "parameter"), [
    ("Blood Urea Nitrogen (BUN)", "Urea"), ("eGFR", "Estimated Glomerular Filtration Rate"),
    ("Serum creatinine", "Creatinine"), ("HCO3", "Bicarbonate"),
])
def test_the_renal_panel_names_are_recognised_too(written, parameter):
    assert parameter_named(written, "Electrolytes and Renal Function") == parameter


def test_a_name_belonging_to_no_parameter_of_this_panel_is_none():
    assert parameter_named("Malaria antigen", FULL_BLOOD_COUNT) is None


def test_a_parameter_of_another_panel_is_not_this_panels():
    assert parameter_named("Sodium", FULL_BLOOD_COUNT) is None


# ---- completeness ---------------------------------------------------------------------------------


def test_a_panel_of_three_values_is_missing_the_rest():
    absent = missing_from(("Hemoglobin", "WBC", "Platelets"), FULL_BLOOD_COUNT)
    assert "Haematocrit" in absent and "Neutrophils" in absent
    assert len(absent) == len(PANEL_PARAMETERS[FULL_BLOOD_COUNT]) - 3


def test_a_complete_panel_is_missing_nothing():
    assert missing_from(PANEL_PARAMETERS[FULL_BLOOD_COUNT], FULL_BLOOD_COUNT) == ()


def test_a_test_that_measures_one_thing_is_complete_with_it():
    """A C-reactive protein is not incomplete for reporting only a C-reactive protein."""
    assert missing_from(("C-reactive protein",), "C-Reactive Protein") == ()


def test_an_empty_panel_is_missing_everything():
    assert len(missing_from((), FULL_BLOOD_COUNT)) == len(PANEL_PARAMETERS[FULL_BLOOD_COUNT])


# ---- the arithmetic between a panel's own numbers --------------------------------------------------


def relationship(panel: str, says_contains: str):
    """The one relationship of a panel whose description contains that phrase."""
    return next(item for item in RELATIONSHIPS[panel] if says_contains in item.says)


def test_a_differential_in_per_cents_that_adds_to_a_hundred_holds():
    rule = relationship(FULL_BLOOD_COUNT, "adds to the whole")
    assert rule.holds(62.0, 28.0, 6.0, 3.0, 1.0, 7.0) is True


def test_a_differential_that_adds_to_neither_a_hundred_nor_the_white_count_does_not():
    rule = relationship(FULL_BLOOD_COUNT, "adds to the whole")
    assert rule.holds(40.0, 20.0, 6.0, 3.0, 1.0, 7.0) is False


def test_a_differential_a_point_or_two_out_is_rounding():
    rule = relationship(FULL_BLOOD_COUNT, "adds to the whole")
    assert rule.holds(62.0, 28.0, 6.0, 3.0, 3.0, 7.0) is True


def test_a_differential_in_absolute_counts_adds_to_the_white_cell_count():
    """A report gives the differential either way, and absolute counts do not add to a hundred."""
    rule = relationship(FULL_BLOOD_COUNT, "adds to the whole")
    assert rule.holds(3.8, 13.1, 0.7, 0.4, 0.2, 18.2) is True


def test_absolute_counts_that_do_not_add_to_the_white_cell_count_do_not_hold():
    rule = relationship(FULL_BLOOD_COUNT, "adds to the whole")
    assert rule.holds(3.8, 2.0, 0.7, 0.4, 0.2, 18.2) is False


# ---- the unit a relationship is written in ---------------------------------------------------------


@pytest.mark.parametrize(("value", "written", "canonical"), [
    (124.0, "124 g/L", 12.4), (12.4, "12.4 g/dL", 12.4), (124.0, "124", 12.4), (12.4, "12.4", 12.4),
])
def test_a_haemoglobin_is_read_in_grams_per_decilitre(value, written, canonical):
    assert in_canonical_unit("Haemoglobin", value, written) == pytest.approx(canonical)


@pytest.mark.parametrize(("value", "written", "canonical"), [
    (0.37, "0.37 L/L", 37.0), (37.0, "37 %", 37.0), (0.37, "0.37", 37.0),
])
def test_a_haematocrit_is_read_as_a_percentage(value, written, canonical):
    assert in_canonical_unit("Haematocrit", value, written) == pytest.approx(canonical)


def test_a_parameter_with_one_unit_is_left_as_it_is():
    assert in_canonical_unit("Mean Cell Volume", 90.0, "90 fL") == 90.0


def test_a_haematocrit_three_times_the_haemoglobin_holds():
    rule = relationship(FULL_BLOOD_COUNT, "three times the haemoglobin")
    assert rule.holds(36.0, 12.0) is True


def test_a_haematocrit_unrelated_to_the_haemoglobin_does_not():
    rule = relationship(FULL_BLOOD_COUNT, "three times the haemoglobin")
    assert rule.holds(55.0, 12.0) is False


def test_the_mean_cell_volume_is_the_haematocrit_over_the_red_cell_count():
    rule = relationship(FULL_BLOOD_COUNT, "mean cell volume")
    assert rule.holds(90.0, 36.0, 4.0) is True
    assert rule.holds(60.0, 36.0, 4.0) is False


def test_the_non_hdl_cholesterol_is_the_total_less_the_hdl():
    rule = relationship("Fasting Lipid Profile", "non-HDL")
    assert rule.holds(4.0, 5.2, 1.2) is True
    assert rule.holds(2.0, 5.2, 1.2) is False


def test_a_unit_restated_in_brackets_does_not_convert_the_value():
    """`37 % (0.37 L/L)` is one result written twice; reading the unit from the restatement gives 3700."""
    assert in_canonical_unit("Haematocrit", 37.0, "37 % (0.37 L/L)") == 37.0
    assert in_canonical_unit("Haemoglobin", 12.0, "12 g/dL (120 g/L)") == 12.0
