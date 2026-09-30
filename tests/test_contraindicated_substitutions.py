"""Swapping a drug the patient's own record rules out."""

from collections import Counter

from sampling.substitute_contraindicated_drugs import _instead_of, apply_substitutions, substitutions
import semantic_checks as checks


def _order(drug: str, dose: float, route: str, frequency: str = "once daily") -> dict:
    return {"drug_name": drug, "dosage": dose, "dosage_unit": "mg", "route": route,
            "frequency": frequency, "duration": "5 days"}


def _event(index: int, condition: str, orders: list[dict], note: str = "") -> dict:
    return {"metadata": {"event_index": index, "date_offset": "-2 months", "linked_condition": condition,
                         "acuity": "Acute / New Presentation", "severity": "Severe",
                         "setting": "Emergency Department",
                         "diagnoses": [{"name": condition, "icd10_code": ""}]},
            "vitals": {}, "note": {"author_role": {"name": "Dr. A", "specialty": "GP"},
                                   "note": {"plan": note}},
            "medications": orders, "lab_results": []}


def _patient(conditions: list[str]) -> dict:
    return {"mrn_no": "PT1", "age": 50, "sex": "F", "nationality": "Kenyan",
            "consultation_type": "Patient querying for self", "medical_conditions": conditions,
            "sociocultural": {}}


def test_an_intravenous_beta_blocker_in_asthma_becomes_hydralazine():
    replacement = _instead_of(_order("labetalol", 20.0, "intravenous"),
                              "non-selective beta-blocker in a patient with asthma")
    assert replacement.drug_name == "hydralazine"
    assert replacement.route == "intravenous"


def test_an_oral_beta_blocker_in_asthma_becomes_a_cardioselective_one():
    replacement = _instead_of(_order("propranolol", 40.0, "oral"),
                              "non-selective beta-blocker in a patient with asthma")
    assert replacement.drug_name == "bisoprolol"
    assert replacement.route == "oral"


def test_tenofovir_disoproxil_becomes_the_backbone_that_spares_the_kidney():
    replacement = _instead_of(_order("efavirenz/lamivudine/tenofovir", 600.0, "oral"),
                              "tenofovir disoproxil with CKD stage 3b or worse")
    assert replacement.drug_name == "abacavir/lamivudine/dolutegravir"


def test_a_drug_that_is_not_the_culprit_is_left_alone():
    assert _instead_of(_order("amlodipine", 10.0, "oral"),
                       "non-selective beta-blocker in a patient with asthma") is None


def test_the_swap_reaches_the_chart_and_the_note():
    orders = [_order("labetalol", 20.0, "intravenous")]
    event = _event(1, "Hypertension", orders, note="Given labetalol to bring the pressure down.")
    record = checks.build_record(_patient(["Asthma"]), [event], {})
    assert apply_substitutions([event], substitutions(record), Counter()) == 1
    assert orders[0]["drug_name"] == "hydralazine"
    assert "hydralazine" in event["note"]["note"]["plan"]
    assert "labetalol" not in event["note"]["note"]["plan"]


def test_a_patient_without_asthma_keeps_the_beta_blocker():
    orders = [_order("labetalol", 20.0, "intravenous")]
    event = _event(1, "Hypertension", orders)
    record = checks.build_record(_patient([]), [event], {})
    assert apply_substitutions([event], substitutions(record), Counter()) == 0
    assert orders[0]["drug_name"] == "labetalol"


def test_a_route_the_replacement_has_no_form_for_comes_out_of_the_prose():
    from sampling.substitute_contraindicated_drugs import _without_an_impossible_route
    assert _without_an_impossible_route("airway protection, IV bisoprolol to target 140", "bisoprolol") \
        == "airway protection, bisoprolol to target 140"


def test_a_visit_about_the_drug_itself_keeps_it():
    from sampling.substitute_contraindicated_drugs import _the_visit_is_about_the_drug
    event = {"metadata": {"linked_condition": "Epilepsy",
                          "diagnoses": [{"name": "Carbamazepine toxicity in treated epilepsy"}]}}
    assert _the_visit_is_about_the_drug(event, "carbamazepine")


def test_an_ordinary_visit_on_the_drug_does_not_count_as_being_about_it():
    from sampling.substitute_contraindicated_drugs import _the_visit_is_about_the_drug
    event = {"metadata": {"linked_condition": "Epilepsy",
                          "diagnoses": [{"name": "Epilepsy, on treatment"}]}}
    assert not _the_visit_is_about_the_drug(event, "carbamazepine")


def test_a_combination_tablet_keeps_its_other_drugs_when_the_salt_changes():
    from sampling.substitute_contraindicated_drugs import _on_the_sparing_salt
    order = {"drug_name": "tenofovir disoproxil fumarate/emtricitabine/efavirenz", "dosage": 600.0,
             "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "long-term"}
    settled = _on_the_sparing_salt(order, order["drug_name"])
    assert settled.drug_name == "tenofovir alafenamide/emtricitabine/efavirenz"
    assert settled.dosage == 600.0


def test_the_salt_on_its_own_takes_its_own_strength():
    from sampling.substitute_contraindicated_drugs import _on_the_sparing_salt
    order = {"drug_name": "Tenofovir disoproxil fumarate", "dosage": 300.0, "dosage_unit": "mg",
             "route": "oral", "frequency": "once daily", "duration": "long-term"}
    settled = _on_the_sparing_salt(order, order["drug_name"])
    assert settled.drug_name == "tenofovir alafenamide"
    assert settled.dosage == 25.0
