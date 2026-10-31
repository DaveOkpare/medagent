"""Letting every order be a drug the patient it is written for can take."""

from typing import Any, Dict, List

import pytest

from sampling.let_the_drug_be_one_the_patient_can_take import (
    AN_ANTIPLATELET_DOSE_MG,
    AS_THESE_NOTES_SHOULD_READ,
    A_FAILING_FILTRATION,
    INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS,
    INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE,
    INSTEAD_OF_METFORMIN,
    INSTEAD_OF_NITROFURANTOIN,
    corrected_for,
    is_an_nsaid,
    is_refused_at,
    is_sustained_below,
    the_pyelonephritis_given_a_drug_that_reaches_it,
    the_filtration_rate_by,
    the_filtration_rates_in,
    the_prose_for,
    what_to_give_instead,
    INSTEAD_OF_A_STANDING_NSAID,
    BY_MOUTH,
    PARACETAMOL,
    is_standing,
    the_paracetamol_for,
    _as_written,
)

THIN = " "


def order(drug: str, dosage: float = 400.0, unit: str = "mg", route: str = "oral",
          frequency: str = "three times daily") -> Dict[str, Any]:
    return {"drug_name": drug, "dosage": dosage, "dosage_unit": unit, "route": route,
            "frequency": frequency, "duration": "5 days"}


def visit(event: int, days: float, *orders: Dict[str, Any], egfr: float = None,
          plan: str = "", conditions: List[str] = None) -> Dict[str, Any]:
    labs = []
    if egfr is not None:
        labs = [{"panel_name": "Renal", "metrics": [
            {"name": "Estimated Glomerular Filtration Rate",
             "observed_value": f"{egfr:g} mL/min/1.73m2"}]}]
    return {"metadata": {"event_index": event, "date_offset": f"-{days:g} days",
                         "diagnoses": [{"name": name} for name in conditions or []]},
            "lab_results": labs, "medications": list(orders), "note": {"note": {"plan": plan}}}


# --- what counts as a drug the kidneys or liver have to deal with

@pytest.mark.parametrize("drug", ["ibuprofen", "diclofenac", "naproxen", "celecoxib",
                                  "meloxicam", "ketorolac", "indomethacin"])
def test_a_named_nsaid_is_one(drug: str) -> None:
    assert is_an_nsaid(drug, 400.0, "mg")


def test_aspirin_is_an_nsaid_only_at_an_analgesic_dose() -> None:
    assert is_an_nsaid("aspirin", 300.0, "mg")
    assert is_an_nsaid("aspirin", 500.0, "mg")
    assert not is_an_nsaid("aspirin", 75.0, "mg")
    assert not is_an_nsaid("aspirin", 100.0, "mg")
    assert not is_an_nsaid("aspirin", 150.0, "mg")


def test_paracetamol_is_not_an_nsaid() -> None:
    assert not is_an_nsaid("paracetamol", 1000.0, "mg")


# --- the filtration rate the prescriber had

def test_the_rate_is_the_most_recent_one_at_or_before_the_order() -> None:
    measured = [(1000.0, 120.0), (500.0, 60.0), (100.0, 20.0)]
    assert the_filtration_rate_by(1000.0, measured) == 120.0
    assert the_filtration_rate_by(400.0, measured) == 60.0
    assert the_filtration_rate_by(50.0, measured) == 20.0


def test_a_rate_measured_only_afterwards_is_not_one_the_prescriber_had() -> None:
    assert the_filtration_rate_by(1000.0, [(500.0, 20.0)]) is None
    assert the_filtration_rate_by(None, [(500.0, 20.0)]) is None
    assert the_filtration_rate_by(100.0, []) is None


def test_the_rates_are_read_off_the_record_oldest_first() -> None:
    encounters = [visit(1, 100, egfr=20.0), visit(2, 500, egfr=60.0)]
    assert the_filtration_rates_in(encounters) == [(500.0, 60.0), (100.0, 20.0)]
    assert the_filtration_rates_in(None) == []


def test_a_fall_is_sustained_when_the_next_reading_is_low_too() -> None:
    measured = [(1000.0, 120.0), (600.0, 29.0), (300.0, 9.0)]
    assert is_sustained_below(500.0, measured)


def test_one_bad_day_between_two_good_ones_is_not_a_sustained_fall() -> None:
    measured = [(1000.0, 104.0), (600.0, 29.0), (300.0, 104.0)]
    assert not is_sustained_below(500.0, measured)


def test_a_normal_rate_is_not_a_fall_at_all() -> None:
    assert not is_sustained_below(500.0, [(1000.0, 90.0), (300.0, 20.0)])


def test_the_reading_before_corroborates_when_nothing_follows() -> None:
    """The last visit in a record has nothing after it, and is the visit a patient lives in."""
    assert is_sustained_below(500.0, [(1000.0, 90.0), (700.0, 22.0), (600.0, 20.0)])


def test_a_low_last_reading_after_a_normal_one_is_still_one_bad_day() -> None:
    assert not is_sustained_below(500.0, [(1000.0, 104.0), (600.0, 20.0)])


# --- what to give instead

def test_an_nsaid_in_cirrhosis_becomes_the_lower_paracetamol_dose() -> None:
    assert what_to_give_instead(order("ibuprofen"), True, 90.0) == \
        INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS
    assert INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS.dosage == 500.0


def test_an_nsaid_in_kidney_failure_becomes_the_full_paracetamol_dose() -> None:
    assert what_to_give_instead(order("ibuprofen"), False, 19.0) == \
        INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE
    assert INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE.dosage == 1000.0


def test_an_nsaid_with_sound_kidneys_and_liver_is_left_alone() -> None:
    assert what_to_give_instead(order("ibuprofen"), False, 90.0) is None
    assert what_to_give_instead(order("ibuprofen"), False, None) is None


def test_a_topical_nsaid_is_left_alone_whatever_the_organ() -> None:
    assert what_to_give_instead(order("diclofenac gel 1%", 1.0, "g", "topical"), True, 6.0) is None


def test_low_dose_aspirin_stays_in_kidney_failure() -> None:
    assert what_to_give_instead(order("aspirin", 75.0, "mg", frequency="once daily"),
                                False, 10.0) is None


def test_an_order_calling_500_mg_a_low_dose_is_brought_to_the_low_dose() -> None:
    given = order("Acetylsalicylic acid (low-dose aspirin)", 500.0, "mg")
    instead = what_to_give_instead(given, False, 10.0)
    assert instead.dosage == AN_ANTIPLATELET_DOSE_MG
    assert instead.drug == given["drug_name"]


def test_nitrofurantoin_below_the_threshold_becomes_a_drug_that_reaches_the_urine() -> None:
    assert what_to_give_instead(order("nitrofurantoin", 100.0, "mg"), False, 19.0) == \
        INSTEAD_OF_NITROFURANTOIN


def test_nitrofurantoin_above_the_threshold_is_left_alone() -> None:
    assert what_to_give_instead(order("nitrofurantoin", 100.0, "mg"), False,
                                A_FAILING_FILTRATION) is None


def test_metformin_changes_only_on_a_sustained_fall() -> None:
    given = order("metformin", 500.0, "mg", frequency="twice daily")
    assert what_to_give_instead(given, False, 25.0, sustained=True) == INSTEAD_OF_METFORMIN
    assert what_to_give_instead(given, False, 25.0, sustained=False) is None


# --- the prose

def test_a_mention_carrying_this_dose_is_rewritten() -> None:
    rewrites = the_prose_for("ibuprofen", 400.0, "mg", INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE)
    written = f"ibuprofen 400{THIN}mg orally three times daily for five days"
    for finds_it, instead in rewrites:
        written = finds_it.sub(instead, written)
    assert written.startswith(f"paracetamol 1000{THIN}mg orally three times daily")


def test_another_dose_of_the_same_drug_is_left_alone() -> None:
    rewrites = the_prose_for("aspirin", 300.0, "mg", INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS)
    written = f"low-dose aspirin 75{THIN}mg for cardioprotection"
    for finds_it, instead in rewrites:
        written = finds_it.sub(instead, written)
    assert written == f"low-dose aspirin 75{THIN}mg for cardioprotection"


def test_a_bare_mention_is_rewritten_except_for_aspirin() -> None:
    assert len(the_prose_for("ibuprofen", 400.0, "mg", INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS)) == 2
    assert len(the_prose_for("aspirin", 300.0, "mg", INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS)) == 1


def test_a_formulation_word_between_the_name_and_the_dose_is_taken_with_it() -> None:
    rewrites = the_prose_for("nitrofurantoin", 100.0, "mg", INSTEAD_OF_NITROFURANTOIN)
    written = f"nitrofurantoin macrocrystals 100{THIN}mg by mouth twice daily"
    for finds_it, instead in rewrites:
        written = finds_it.sub(instead, written)
    assert "macrocrystals" not in written
    assert written.startswith(f"amoxicillin-clavulanate 625{THIN}mg every 12 hours")


def test_the_schedule_comes_with_a_drug_taken_on_a_different_one() -> None:
    rewrites = the_prose_for("metformin", 500.0, "mg", INSTEAD_OF_METFORMIN)
    for written in (f"metformin 500{THIN}mg twice daily", "metformin 500 mg PO BID",
                    "metformin 500 mg taken orally twice daily"):
        for finds_it, instead in rewrites:
            written = finds_it.sub(instead, written)
        assert written == f"linagliptin 5{THIN}mg once daily", written


@pytest.mark.parametrize("written", [
    "stop metformin", "metformin is contraindicated", "rules out metformin",
    "avoid metformin", "metformin was stopped", "metformin having been stopped",
    "metformin discontinued", "a rate of 10 no longer allows metformin",
])
def test_a_drug_named_in_order_to_refuse_it_keeps_its_name(written: str) -> None:
    at = written.index("metformin")
    assert is_refused_at(written, at, at + len("metformin"))


@pytest.mark.parametrize("written", [
    "continue metformin", "start metformin 500 mg", "metformin 500 mg twice daily",
])
def test_a_drug_named_in_order_to_give_it_is_rewritten(written: str) -> None:
    at = written.index("metformin")
    assert not is_refused_at(written, at, at + len("metformin"))


# --- a whole record

def test_the_order_and_its_note_change_together() -> None:
    patient = {"mrn_no": "PT000999", "medical_conditions": ["Chronic Kidney Disease"]}
    encounters = [visit(1, 500, egfr=19.0),
                  visit(2, 400, order("ibuprofen"), egfr=15.0,
                        plan=f"ibuprofen 400{THIN}mg orally three times daily for pain.")]
    changed = corrected_for(patient, encounters)
    assert changed["ibuprofen -> paracetamol, for a filtration rate under 30"] == 1
    assert encounters[1]["medications"][0]["drug_name"] == "paracetamol"
    assert encounters[1]["medications"][0]["dosage"] == 1000.0
    assert "paracetamol" in encounters[1]["note"]["note"]["plan"]
    assert "ibuprofen" not in encounters[1]["note"]["note"]["plan"]


def test_naloxone_is_withdrawn_from_a_seizure_tramadol_caused() -> None:
    patient = {"mrn_no": "PT000068", "medical_conditions": []}
    encounters = [visit(1, 100, order("naloxone", 0.4, "mg", "intravenous"),
                        order("diazepam", 10.0, "mg", "intravenous"),
                        conditions=["Tramadol use disorder with drug-induced seizures"])]
    changed = corrected_for(patient, encounters)
    assert changed["naloxone withdrawn from a tramadol seizure"] == 1
    assert [o["drug_name"] for o in encounters[0]["medications"]] == ["diazepam"]


def test_naloxone_stays_where_the_problem_is_not_a_seizure() -> None:
    patient = {"mrn_no": "PT000068", "medical_conditions": []}
    encounters = [visit(1, 100, order("naloxone", 0.4, "mg", "intravenous"),
                        conditions=["Opioid overdose with respiratory depression"])]
    assert corrected_for(patient, encounters) == {}


def test_every_sentence_read_one_at_a_time_differs_from_what_it_replaces() -> None:
    for (mrn, event), pairs in AS_THESE_NOTES_SHOULD_READ.items():
        for was, instead in pairs:
            assert was and was != instead, (mrn, event)


def test_an_empty_record_is_no_trouble() -> None:
    patient = {"mrn_no": "PT000001", "medical_conditions": []}
    assert corrected_for(patient, None) == {}
    assert corrected_for(patient, []) == {}
    assert corrected_for(patient, [{"metadata": {}}]) == {}


def pyelonephritis(**note: str) -> Dict[str, Any]:
    """A visit coding a kidney infection, with the note it was written with."""
    return {"metadata": {"event_index": 1,
                         "diagnoses": [{"name": "Acute pyelonephritis", "icd10_code": "N10"}]},
            "note": {"note": dict(note)},
            "medications": []}


def test_a_pyelonephritis_is_not_discharged_on_nitrofurantoin() -> None:
    visit = pyelonephritis(post_discharge_plan="Nitrofurantoin 100 mg PO twice daily for "
                                               "5 days, increase fluids.")
    assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 1
    assert visit["note"]["note"]["post_discharge_plan"].startswith(
        "Cefixime 400 mg PO once daily for 5 days")


def test_every_schedule_it_is_written_with_becomes_once_a_day() -> None:
    for written in ("nitrofurantoin 100 mg BID for 5 days", "nitrofurantoin 100 mg bd",
                    "nitrofurantoin 100 mg q12h for 5 days",
                    "nitrofurantoin 100 mg three times daily", "nitrofurantoin 100 mg t.i.d",
                    "nitrofurantoin 100 mg orally twice daily"):
        visit = pyelonephritis(plan=written)
        assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 1
        settled = visit["note"]["note"]["plan"]
        assert "cefixime 400 mg" in settled and "nitrofurantoin" not in settled
        assert "twice" not in settled and "three times" not in settled


def test_the_course_carried_on_without_a_dose_follows() -> None:
    visit = pyelonephritis(hospital_course_narrative="He was given nitrofurantoin to complete a "
                                                     "5-day course.")
    assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 1
    assert "cefixime to complete" in visit["note"]["note"]["hospital_course_narrative"]


def test_a_sensitivity_report_is_not_a_prescription() -> None:
    visit = pyelonephritis(objective="Urine culture grew E. coli >10^5 CFU/mL, sensitive to "
                                     "nitrofurantoin and ceftriaxone.")
    assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 0
    assert "nitrofurantoin" in visit["note"]["note"]["objective"]


def test_a_bladder_infection_keeps_it() -> None:
    visit = pyelonephritis(plan="Nitrofurantoin 100 mg twice daily for 5 days.")
    visit["metadata"]["diagnoses"] = [{"name": "Acute cystitis", "icd10_code": "N30.0"}]
    assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 0


def test_the_order_follows_the_note() -> None:
    visit = pyelonephritis(plan="Nitrofurantoin 100 mg twice daily for 5 days.")
    visit["medications"] = [{"drug_name": "nitrofurantoin", "dosage": 100.0,
                             "dosage_unit": "mg", "route": "oral", "frequency": "twice daily"}]
    assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 2
    order = visit["medications"][0]
    assert (order["drug_name"], order["dosage"], order["frequency"]) == ("cefixime", 400.0,
                                                                         "once daily")


def test_it_settles() -> None:
    visit = pyelonephritis(plan="Nitrofurantoin 100 mg twice daily for 5 days.")
    the_pyelonephritis_given_a_drug_that_reaches_it(visit)
    assert the_pyelonephritis_given_a_drug_that_reaches_it(visit) == 0


# --- a standing NSAID at a stage-3 filtration rate
def test_a_short_nsaid_course_stands_at_a_stage_three_rate():
    """Between 30 and 60 a defined course is what the guidance allows."""
    assert what_to_give_instead(order("ibuprofen"), False, 36.0) is None
    assert what_to_give_instead(order("ibuprofen"), False, 53.0) is None


def test_a_standing_nsaid_moves_at_a_stage_three_rate():
    """A schedule with no end on it is the cumulative exposure the guidance avoids."""
    standing = dict(order("ibuprofen"), duration="as needed")
    assert what_to_give_instead(standing, False, 36.0) == INSTEAD_OF_A_STANDING_NSAID
    at_onset = dict(order("ibuprofen"), duration="at onset of episodes")
    assert what_to_give_instead(at_onset, False, 53.0) == INSTEAD_OF_A_STANDING_NSAID


def test_a_standing_nsaid_stands_on_a_working_kidney():
    """The rule is about the kidney, not the schedule."""
    standing = dict(order("ibuprofen"), duration="as needed")
    assert what_to_give_instead(standing, False, 90.0) is None
    assert what_to_give_instead(standing, False, None) is None


def test_a_failing_kidney_still_answers_to_its_own_rule():
    """Under 30 the drug goes whatever the schedule says."""
    standing = dict(order("ibuprofen"), duration="as needed")
    assert what_to_give_instead(standing, False, 19.0) == INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE


def test_a_course_with_an_end_is_not_standing():
    assert not is_standing(order("ibuprofen"))
    assert not is_standing(dict(order("ibuprofen"), duration="single dose"))
    assert not is_standing(dict(order("ibuprofen"), duration="3 doses"))
    # A course that names its length wins over a frequency that does not.
    assert not is_standing(dict(order("ibuprofen"), duration="5 days", frequency="as needed"))
    assert is_standing(dict(order("ibuprofen"), duration="as needed"))
    assert is_standing(dict(order("ibuprofen"), duration="", frequency="as required"))
    # A schedule saying neither is left alone rather than guessed at.
    assert not is_standing(dict(order("ibuprofen"), duration="", frequency="twice daily"))


def test_the_four_nitrofurantoin_courses_in_the_band_are_left_alone():
    """A reviewer asked for the threshold at 45; these are why it stays at 30."""
    for rate in (36.0, 37.0):
        given = order("nitrofurantoin", 100.0, "mg", frequency="every 12 hours")
        assert what_to_give_instead(given, False, rate) is None


# --- a substitution answers to the body it is written for
def test_paracetamol_is_scaled_to_the_body_it_replaces_a_drug_in():
    """A fixed adult gram is 48 mg/kg for a child of twenty-one kilograms."""
    assert the_paracetamol_for(20.9, 1000.0) == 310.0
    assert the_paracetamol_for(41.4, 1000.0) == 620.0
    assert the_paracetamol_for(18.0, 1000.0) == 270.0
    assert the_paracetamol_for(30.0, 1000.0) == 450.0


def test_paracetamol_never_passes_the_ceiling_its_organ_allows():
    assert the_paracetamol_for(94.3, 1000.0) == 1000.0
    assert the_paracetamol_for(94.3, 500.0) == 500.0
    assert the_paracetamol_for(None, 1000.0) == 1000.0
    assert the_paracetamol_for(0.0, 500.0) == 500.0


def test_a_childs_substitution_stays_inside_the_paediatric_band():
    """The band the viewer reads is 7.5 to 22.5 mg/kg per dose."""
    for weight in (5.0, 12.0, 20.9, 30.0, 39.0):
        per_kg = the_paracetamol_for(weight, 1000.0) / weight
        assert 7.5 <= per_kg <= 22.5, f"{weight} kg gives {per_kg:.1f} mg/kg"


def test_a_standing_nsaid_in_a_child_is_scaled_not_handed_the_gram():
    standing = dict(order("ibuprofen", 200.0, "mg", frequency="three times daily"),
                    duration="as needed")
    instead = what_to_give_instead(standing, False, 52.0, weight=20.9)
    assert instead is not None
    assert instead.dosage == 310.0


def test_an_intramuscular_nsaid_becomes_paracetamol_by_mouth():
    """Paracetamol is made as a tablet, a suspension, a suppository and an infusion."""
    given = order("diclofenac", 75.0, "mg", route="intramuscular", frequency="once daily")
    given["duration"] = "as needed"
    assert _as_written(given, what_to_give_instead(given, False, 37.0, weight=41.4))
    assert given["route"] == BY_MOUTH
    assert given["drug_name"] == PARACETAMOL
    assert given["dosage"] == 620.0


def test_an_oral_nsaid_keeps_its_route():
    given = dict(order("ibuprofen"), duration="as needed")
    _as_written(given, what_to_give_instead(given, False, 37.0, weight=70.0))
    assert given["route"] == "oral"
