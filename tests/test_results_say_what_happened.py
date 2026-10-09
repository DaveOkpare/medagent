"""Correcting results that contradict what the record states plainly elsewhere."""

from typing import Any, Dict, List

from sampling.make_the_result_say_what_happened import (
    IT_DID_NOT_REVERT,
    WHAT_ANTHRAX_LOOKS_LIKE,
    antibodies_that_did_not_revert,
    gases_brought_into_agreement,
    haemoglobins_that_followed_the_bleed,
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


def test_a_panel_without_a_carbon_dioxide_is_given_the_one_its_pair_implies() -> None:
    """No analyser prints a pH and a bicarbonate and no tension, and the gap hid bad bicarbonates."""
    encounters = [visit("Diarrhoea", metrics=[{"name": "pH", "observed_value": "7.20"},
                                              {"name": "Bicarbonate", "observed_value": "15 mmol/L"}])]
    assert gases_brought_into_agreement(encounters) == 1
    added = encounters[0]["lab_results"][0]["metrics"][-1]
    assert added["name"] == "pCO2"
    assert 10.0 <= float(added["observed_value"].split()[0]) <= 130.0


def test_a_supplied_tension_is_one_a_patient_breathes_at() -> None:
    encounters = [visit("Diarrhoea", metrics=[{"name": "pH", "observed_value": "6.0"},
                                              {"name": "Bicarbonate", "observed_value": "10 mmol/L"}])]
    gases_brought_into_agreement(encounters)
    added = encounters[0]["lab_results"][0]["metrics"][-1]
    assert 10.0 <= float(added["observed_value"].split()[0]) <= 130.0


def test_a_tension_in_kilopascals_goes_into_the_equation_as_millimetres() -> None:
    """Reading 7.4 kPa as 7.4 mmHg is what made a hundred bicarbonates read 1.6 mmol/L."""
    agreeing = [gas("7.05", "7.4 kPa", "15 mmol/L")]
    assert gases_brought_into_agreement(agreeing) == 0
    disagreeing = [gas("7.05", "7.4 kPa", "2 mmol/L")]
    assert gases_brought_into_agreement(disagreeing) == 1
    assert float(value_of(disagreeing[0], 2).split()[0]) > 5.0


def test_a_bicarbonate_no_living_patient_has_is_brought_back() -> None:
    encounters = [gas("7.05", "55 mmHg", "1.6 mmol/L")]
    assert gases_brought_into_agreement(encounters) == 1
    assert float(value_of(encounters[0], 2).split()[0]) >= 5.0


def test_an_empty_record_corrects_nothing() -> None:
    assert antibodies_that_did_not_revert([]) == 0
    assert stains_of_the_wrong_organism([]) == 0
    assert gases_brought_into_agreement([]) == 0


# ---- a bleed arriving with a normal blood count --------------------------------------------------


def bleeding(diagnosis: str, haemoglobin: float) -> Dict[str, Any]:
    return visit(diagnosis, metrics=[{"name": "Haemoglobin",
                                      "observed_value": f"{haemoglobin:g} g/dL"}])


def test_a_bleed_arriving_with_a_normal_count_is_given_the_count_it_implies() -> None:
    encounters = [bleeding("Massive Gastrointestinal Hemorrhage", 11.0)]
    assert haemoglobins_that_followed_the_bleed(encounters) == 1
    assert float(value_of(encounters[0]).split()[0]) < 8.0


def test_a_bleed_the_record_does_not_call_massive_leaves_them_anaemic_not_exsanguinated() -> None:
    encounters = [bleeding("Bleeding peptic ulcer", 12.4)]
    haemoglobins_that_followed_the_bleed(encounters)
    assert 8.0 < float(value_of(encounters[0]).split()[0]) < 11.0


def test_a_bleed_already_arriving_anaemic_is_left_alone() -> None:
    encounters = [bleeding("Massive Gastrointestinal Hemorrhage", 6.1)]
    assert haemoglobins_that_followed_the_bleed(encounters) == 0
    assert value_of(encounters[0]) == "6.1 g/dL"


def test_a_bleed_inside_the_skull_does_not_move_the_count() -> None:
    """The skull holds too little blood to change a haemoglobin."""
    encounters = [bleeding("Subarachnoid haemorrhage", 13.2)]
    assert haemoglobins_that_followed_the_bleed(encounters) == 0


def test_a_diagnosis_that_denies_a_bleed_is_not_a_bleed() -> None:
    encounters = [bleeding("Diverticular disease without haemorrhage", 13.0)]
    assert haemoglobins_that_followed_the_bleed(encounters) == 0


def test_a_visit_with_no_bleed_is_left_alone() -> None:
    assert haemoglobins_that_followed_the_bleed([bleeding("Routine review", 13.0)]) == 0
