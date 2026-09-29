"""The audit that asks whether a visit's numbers hold together and say what the visit says."""

from sampling.audit_clinical_correlation import (
    broken_relationships,
    contradicted_expectations,
    disagreeing_flags,
    incomplete_panels,
)

COMPLETE_FBC = (
    ("Haemoglobin", "12.0 g/dL", "12-15 g/dL"), ("Haematocrit", "36 %", "36-46 %"),
    ("Red Blood Cell Count", "4.0 x10^12/L", "3.8-4.8 x10^12/L"),
    ("Mean Cell Volume", "90 fL", "80-100 fL"), ("Mean Cell Haemoglobin", "30 pg", "27-32 pg"),
    ("Mean Cell Haemoglobin Concentration", "33 g/dL", "32-36 g/dL"),
    ("Red Cell Distribution Width", "13 %", "11.5-14.5 %"),
    ("White Blood Cell Count", "7.0 x10^9/L", "4.0-11.0 x10^9/L"),
    ("Neutrophils", "62 %", "40-75 %"), ("Lymphocytes", "28 %", "20-45 %"),
    ("Monocytes", "6 %", "2-10 %"), ("Eosinophils", "3 %", "1-6 %"),
    ("Basophils", "1 %", "0-2 %"), ("Platelet Count", "250 x10^9/L", "150-400 x10^9/L"),
)


def metric(name, value, band, abnormal=False):
    """One recorded result."""
    return {"name": name, "observed_value": value, "reference_range": band, "is_abnormal": abnormal}


def encounter(*metrics, panel="Full Blood Count", diagnosis="Malaria", acuity="Acute / New Presentation"):
    """One encounter carrying one panel of those results."""
    return {"metadata": {"mrn_no": "PT000001", "event_index": 1, "acuity": acuity,
                         "linked_condition": diagnosis, "diagnoses": [{"name": diagnosis}]},
            "vitals": {"BP": "118/76", "PR": 80},
            "lab_results": [{"panel_name": panel, "specimen": "Whole Blood / Serum", "metrics": list(metrics)}]}


def complete_count(**changes):
    """A complete full blood count, with any parameter overridden."""
    return [metric(name, changes.get(name, value), band) for name, value, band in COMPLETE_FBC]


# ---- completeness ---------------------------------------------------------------------------------


def test_a_complete_panel_raises_nothing():
    assert list(incomplete_panels(encounter(*complete_count()))) == []


def test_a_three_value_full_blood_count_is_reported_as_incomplete():
    event = encounter(metric("Hb", "12.0 g/dL", "12-15 g/dL"),
                      metric("WBC", "7.0 x10^9/L", "4.0-11.0 x10^9/L"),
                      metric("Platelets", "250 x10^9/L", "150-400 x10^9/L"))
    panel, absent = next(iter(incomplete_panels(event)))
    assert panel == "Full Blood Count"
    assert "Haematocrit" in absent and "Neutrophils" in absent


def test_a_panel_recorded_under_another_name_is_still_checked():
    """`settle_panel_names` settles the spelling, so the audit reads the canonical name."""
    event = encounter(metric("Hb", "12.0 g/dL", "12-15 g/dL"), panel="Complete Blood Count")
    assert next(iter(incomplete_panels(event)))[0] == "Full Blood Count"


# ---- the arithmetic between a panel's own numbers --------------------------------------------------


def test_numbers_that_agree_with_each_other_raise_nothing():
    assert list(broken_relationships(encounter(*complete_count()))) == []


def test_a_differential_that_does_not_add_up_is_caught():
    event = encounter(*complete_count(Neutrophils="20 %"))
    assert any("adds to the whole" in says for _, says in broken_relationships(event))


def test_a_haemoglobin_recorded_in_grams_per_litre_is_not_a_broken_haematocrit():
    """The rule compares a haematocrit with a haemoglobin in g/dL; the corpus records both units."""
    event = encounter(*complete_count(Haemoglobin="120 g/L", Haematocrit="36 %"))
    assert not any("three times the haemoglobin" in says for _, says in broken_relationships(event))


def test_a_haematocrit_unrelated_to_the_haemoglobin_is_caught():
    event = encounter(*complete_count(Haematocrit="55 %"))
    assert any("three times the haemoglobin" in says for _, says in broken_relationships(event))


def test_a_relationship_whose_parameters_are_absent_is_not_judged():
    """Half a panel cannot break an arithmetic fact it does not carry the numbers for."""
    event = encounter(metric("Hb", "12.0 g/dL", "12-15 g/dL"))
    assert list(broken_relationships(event)) == []


# ---- the abnormal flag ----------------------------------------------------------------------------


def test_a_flag_that_agrees_with_its_range_raises_nothing():
    assert list(disagreeing_flags(encounter(*complete_count()))) == []


def test_a_flag_contradicting_its_range_is_caught():
    event = encounter(metric("Haemoglobin", "12.0 g/dL", "12-15 g/dL", abnormal=True))
    assert list(disagreeing_flags(event))


# ---- the diagnosis against its own numbers ---------------------------------------------------------


def test_an_anaemia_with_a_low_haemoglobin_raises_nothing():
    event = encounter(metric("Haemoglobin", "8.1 g/dL", "12-15 g/dL", abnormal=True),
                      diagnosis="Iron deficiency anaemia")
    assert list(contradicted_expectations(event)) == []


def test_an_anaemia_with_a_normal_haemoglobin_is_caught():
    event = encounter(metric("Haemoglobin", "14.0 g/dL", "12-15 g/dL"), diagnosis="Iron deficiency anaemia")
    assert any("low haemoglobin" in says for says in contradicted_expectations(event))


def test_a_haemoglobin_in_grams_per_litre_is_read_in_its_own_unit():
    """The corpus records haemoglobin both ways; a threshold means nothing without the unit."""
    event = encounter(metric("Haemoglobin", "81 g/L", "120-150 g/L", abnormal=True),
                      diagnosis="Iron deficiency anaemia")
    assert list(contradicted_expectations(event)) == []


def test_a_treated_condition_at_a_routine_visit_is_not_judged():
    """A treated hypothyroid patient has a normal thyroid result, and that is the point of treating them."""
    event = encounter(metric("Haemoglobin", "14.0 g/dL", "12-15 g/dL"),
                      diagnosis="Iron deficiency anaemia", acuity="Chronic - Stable / Routine")
    assert list(contradicted_expectations(event)) == []


def test_a_diagnosis_whose_measurement_was_never_taken_is_not_judged():
    event = encounter(metric("Sodium", "138 mmol/L", "135-145 mmol/L"),
                      panel="Electrolytes and Renal Function", diagnosis="Iron deficiency anaemia")
    assert list(contradicted_expectations(event)) == []
