"""The results a report's own numbers determine, and the ones no arithmetic gives."""

import pytest

from data.derived_results import derivable, filtration_rate


def by_name(results):
    """The derived results, keyed by parameter."""
    return {held["name"]: held for held in results}


# ---- the red cell indices --------------------------------------------------------------------------


FULL_COUNT = {"Haemoglobin": 12.4, "Haematocrit": 37.0, "Red Blood Cell Count": 5.0}


def test_the_indices_are_the_ratios_of_the_values_above_them():
    derived = by_name(derivable("Full Blood Count", FULL_COUNT, {}))
    assert derived["Mean Cell Volume"]["observed_value"] == "74 fL"
    assert derived["Mean Cell Haemoglobin"]["observed_value"] == "24.8 pg"
    assert derived["Mean Cell Haemoglobin Concentration"]["observed_value"] == "33.5 g/dL"


def test_a_derived_result_is_flagged_against_its_own_range():
    """A mean cell volume of 74 is below 80-100, and says so like every measured result beside it."""
    derived = by_name(derivable("Full Blood Count", FULL_COUNT, {}))
    assert derived["Mean Cell Volume"]["is_abnormal"] is True
    assert derived["Mean Cell Haemoglobin Concentration"]["is_abnormal"] is False


def test_an_index_already_reported_is_not_derived_again():
    held = {**FULL_COUNT, "Mean Cell Volume": 90.0}
    assert "Mean Cell Volume" not in by_name(derivable("Full Blood Count", held, {}))


def test_an_index_whose_inputs_are_absent_is_not_guessed():
    """A mean cell volume needs a haematocrit and a red cell count; neither is derivable from nothing."""
    assert by_name(derivable("Full Blood Count", {"Haemoglobin": 12.4}, {})) == {}


def test_a_report_carrying_nothing_derives_nothing():
    assert list(derivable("Full Blood Count", {}, {})) == []


def test_an_independent_measurement_is_never_derived():
    """No arithmetic gives a red cell distribution width, so filling one would be choosing a number."""
    assert "Red Cell Distribution Width" not in by_name(derivable("Full Blood Count", FULL_COUNT, {}))


# ---- the blood gas ---------------------------------------------------------------------------------


def test_the_bicarbonate_follows_from_the_ph_and_the_carbon_dioxide():
    derived = by_name(derivable("Arterial Blood Gas",
                                {"pH": 7.4, "Partial Pressure of Carbon Dioxide": 40.0}, {}))
    assert derived["Bicarbonate"]["observed_value"] == "24.0 mmol/L"
    assert derived["Bicarbonate"]["is_abnormal"] is False


def test_a_metabolic_acidosis_derives_a_low_bicarbonate_and_a_negative_base_excess():
    derived = by_name(derivable("Arterial Blood Gas",
                                {"pH": 7.25, "Partial Pressure of Carbon Dioxide": 30.0}, {}))
    assert float(derived["Bicarbonate"]["observed_value"].split()[0]) < 18
    assert float(derived["Base Excess"]["observed_value"].split()[0]) < -5
    assert derived["Bicarbonate"]["is_abnormal"] is True


def test_a_blood_gas_with_no_carbon_dioxide_derives_nothing():
    assert list(derivable("Arterial Blood Gas", {"pH": 7.4}, {})) == []


# ---- the filtration rate ---------------------------------------------------------------------------


def test_a_normal_creatinine_in_a_young_adult_gives_a_normal_rate():
    assert filtration_rate(90.0, 30, "M") > 90


def test_a_creatinine_of_three_hundred_gives_the_rate_of_advanced_kidney_disease():
    assert 15 < filtration_rate(300.0, 60, "M") < 30


def test_the_equation_is_sex_specific():
    assert filtration_rate(80.0, 60, "F") != filtration_rate(80.0, 60, "M")


def test_the_rate_falls_as_the_creatinine_rises():
    assert filtration_rate(200.0, 50, "F") < filtration_rate(100.0, 50, "F")


def test_the_rate_falls_with_age_at_the_same_creatinine():
    assert filtration_rate(90.0, 70, "M") < filtration_rate(90.0, 30, "M")


@pytest.mark.parametrize(("creatinine", "age", "sex"), [(0.0, 60, "M"), (90.0, 0, "M"), (90.0, 60, "")])
def test_a_rate_that_cannot_be_read_is_not_invented(creatinine, age, sex):
    assert filtration_rate(creatinine, age, sex) is None


def test_the_renal_panel_derives_the_rate_from_its_own_creatinine():
    derived = by_name(derivable("Electrolytes and Renal Function", {"Creatinine": 300.0},
                                {"age": 60, "sex": "M"}))
    assert derived["Estimated Glomerular Filtration Rate"]["is_abnormal"] is True


def test_a_panel_with_no_creatinine_derives_no_rate():
    assert list(derivable("Electrolytes and Renal Function", {"Sodium": 138.0},
                          {"age": 60, "sex": "M"})) == []


def test_a_chloride_is_never_derived():
    """It is what the analyser read, and there is no equation for it."""
    derived = by_name(derivable("Electrolytes and Renal Function",
                                {"Creatinine": 90.0, "Sodium": 138.0}, {"age": 40, "sex": "F"}))
    assert "Chloride" not in derived and "Bicarbonate" not in derived


# ---- the lipid profile -----------------------------------------------------------------------------


def test_the_non_hdl_cholesterol_is_the_total_less_the_hdl():
    derived = by_name(derivable("Fasting Lipid Profile",
                                {"Total Cholesterol": 5.2, "High-Density Lipoprotein Cholesterol": 1.2}, {}))
    assert derived["Non-HDL Cholesterol"]["observed_value"] == "4.0 mmol/L"


def test_a_panel_this_module_knows_nothing_about_derives_nothing():
    assert list(derivable("Malaria Rapid Diagnostic Test", {"Anything": 1.0}, {})) == []


def test_a_blood_gas_takes_the_saturation_the_observations_recorded():
    from data.derived_results import measured_elsewhere
    found = list(measured_elsewhere("Arterial Blood Gas", {"pH": 7.3}, {"oxygen_saturation_pct": 94}))
    assert found[0]["name"] == "Oxygen Saturation"
    assert found[0]["observed_value"].startswith("94")
    assert found[0]["is_abnormal"] is True


def test_a_gas_that_already_reports_the_saturation_is_left_alone():
    from data.derived_results import measured_elsewhere
    held = {"pH": 7.3, "Oxygen Saturation": 97.0}
    assert list(measured_elsewhere("Arterial Blood Gas", held, {"oxygen_saturation_pct": 94})) == []


def test_a_panel_that_does_not_report_a_saturation_is_left_alone():
    from data.derived_results import measured_elsewhere
    assert list(measured_elsewhere("Full Blood Count", {}, {"oxygen_saturation_pct": 94})) == []


def test_an_encounter_with_no_recorded_saturation_fills_nothing():
    from data.derived_results import measured_elsewhere
    assert list(measured_elsewhere("Arterial Blood Gas", {"pH": 7.3}, {})) == []
