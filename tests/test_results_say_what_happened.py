"""Correcting results that contradict what the record states plainly elsewhere."""

from typing import Any, Dict, List

from sampling.make_the_result_say_what_happened import (
    IT_DID_NOT_REVERT,
    WHAT_ANTHRAX_LOOKS_LIKE,
    antibodies_that_did_not_revert,
    gases_brought_into_agreement,
    stains_of_the_wrong_organism,
)


def visit(diagnosis: str, note: str = "Reviewed.", drugs: List[str] = (),
          metrics: List[Dict[str, Any]] = ()) -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "date_offset": "-1 month",
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"assessment": note}},
            "medications": [{"drug_name": drug} for drug in drugs],
            "lab_results": [{"panel_name": "Results", "metrics": list(metrics)}]}


def antibody(value: str = "Non-reactive") -> Dict[str, Any]:
    return {"name": "HIV-1/2 antibody", "observed_value": value}


def value_of(encounter: Dict[str, Any], at: int = 0) -> str:
    return str(encounter["lab_results"][0]["metrics"][at]["observed_value"])


# ---- the antibody that made the diagnosis --------------------------------------------------------


def test_an_antibody_is_corrected_for_a_patient_on_treatment() -> None:
    encounters = [visit("HIV infection", drugs=["efavirenz"], metrics=[antibody()])]
    assert antibodies_that_did_not_revert(encounters) == 1
    assert value_of(encounters[0]) == IT_DID_NOT_REVERT


def test_a_screened_patient_who_is_not_on_treatment_keeps_their_result() -> None:
    """Most notes that mention HIV offer a test or record a negative one."""
    encounters = [visit("Malaria", note="HIV test offered and declined.", metrics=[antibody()])]
    assert antibodies_that_did_not_revert(encounters) == 0
    assert value_of(encounters[0]) == "Non-reactive"


def test_lamivudine_alone_is_not_evidence_of_hiv_treatment() -> None:
    """Lamivudine treats hepatitis B too, so on its own it proves nothing."""
    encounters = [visit("Chronic hepatitis B", drugs=["lamivudine"], metrics=[antibody()])]
    assert antibodies_that_did_not_revert(encounters) == 0


def test_lamivudine_beside_a_diagnosis_of_hiv_is_the_treatment_for_it() -> None:
    encounters = [visit("HIV infection, on treatment", drugs=["tenofovir/lamivudine"],
                        metrics=[antibody()])]
    assert antibodies_that_did_not_revert(encounters) == 1


def test_an_antibody_already_reactive_is_left_alone() -> None:
    encounters = [visit("HIV infection", drugs=["efavirenz"], metrics=[antibody("Reactive")])]
    assert antibodies_that_did_not_revert(encounters) == 0


def test_a_viral_load_is_not_an_antibody() -> None:
    encounters = [visit("HIV infection", drugs=["efavirenz"],
                        metrics=[{"name": "HIV-1 viral load", "observed_value": "<50 copies/mL"}])]
    assert antibodies_that_did_not_revert(encounters) == 0


# ---- the organism and its stain ------------------------------------------------------------------


def test_an_anthrax_culture_shows_the_gram_positive_rod_it_is() -> None:
    encounters = [visit("Cutaneous anthrax",
                        metrics=[{"name": "Blood culture", "observed_value": "Gram-negative bacilli"}])]
    assert stains_of_the_wrong_organism(encounters) == 1
    assert value_of(encounters[0]) == WHAT_ANTHRAX_LOOKS_LIKE


def test_the_stain_written_into_the_note_is_corrected_too() -> None:
    encounters = [visit("Inhalational anthrax", note="Culture shows Gram-negative bacilli.")]
    assert stains_of_the_wrong_organism(encounters) == 1
    assert "Gram-positive" in encounters[0]["note"]["note"]["assessment"]


def test_the_diagnosis_may_be_made_at_another_visit() -> None:
    encounters = [visit("Cutaneous anthrax"),
                  visit("Follow-up", metrics=[{"name": "Blood culture",
                                               "observed_value": "Gram-negative bacilli"}])]
    assert stains_of_the_wrong_organism(encounters) == 1


def test_another_organism_keeps_its_stain() -> None:
    encounters = [visit("Bacterial meningitis",
                        metrics=[{"name": "CSF Gram stain", "observed_value": "Gram-negative diplococci"}])]
    assert stains_of_the_wrong_organism(encounters) == 0


# ---- the three numbers a blood gas ties together -------------------------------------------------


def gas(ph: str, co2: str, bicarbonate: str) -> Dict[str, Any]:
    return visit("Sepsis", metrics=[{"name": "pH", "observed_value": ph},
                                    {"name": "pCO2", "observed_value": co2},
                                    {"name": "Bicarbonate", "observed_value": bicarbonate}])


def test_a_gas_whose_numbers_agree_is_left_alone() -> None:
    assert gases_brought_into_agreement([gas("7.45", "33 mmHg", "24 mmol/L")]) == 0


def test_a_ph_no_living_patient_has_follows_the_other_two() -> None:
    encounters = [gas("6.71", "40 mmHg", "24 mmol/L")]
    assert gases_brought_into_agreement(encounters) == 1
    assert 7.0 < float(value_of(encounters[0], 0)) < 7.6


def test_a_survivable_ph_keeps_its_value_and_the_bicarbonate_follows() -> None:
    encounters = [gas("7.20", "40 mmHg", "40 mmol/L")]
    assert gases_brought_into_agreement(encounters) == 1
    assert value_of(encounters[0], 0) == "7.20"
    assert float(value_of(encounters[0], 2).split()[0]) < 40.0


def test_a_urine_ph_is_not_a_blood_gas() -> None:
    encounters = [visit("Urinary tract infection",
                        metrics=[{"name": "pH (urine)", "observed_value": "6.0"},
                                 {"name": "Bicarbonate", "observed_value": "24 mmol/L"}])]
    assert gases_brought_into_agreement(encounters) == 0


def test_a_panel_without_a_carbon_dioxide_is_not_a_blood_gas() -> None:
    encounters = [visit("Diarrhoea", metrics=[{"name": "pH", "observed_value": "6.0"},
                                              {"name": "Bicarbonate", "observed_value": "10 mmol/L"}])]
    assert gases_brought_into_agreement(encounters) == 0


def test_an_empty_record_corrects_nothing() -> None:
    assert antibodies_that_did_not_revert([]) == 0
    assert stains_of_the_wrong_organism([]) == 0
    assert gases_brought_into_agreement([]) == 0
