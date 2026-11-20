"""A medication highlight states the schedule its own order runs on.

Covers `let_a_highlight_state_the_schedule_its_order_runs_on`: 965 highlights across 518 records
charting a single dose, a loading dose or an infusion as a drug taken every twenty-four hours.
"""

import pathlib

import pytest

from data.corpus_files import read
from sampling.let_a_highlight_state_the_schedule_its_order_runs_on import (
    HIGHLIGHTS_STATING_A_SCHEDULE_THEIR_ORDER_DENIES,
    MEDICATION_HIGHLIGHTS,
    OF_THOSE_THE_DOSE_AND_UNIT_TOO,
    OF_THOSE_THE_FULLER_DRUG_NAME_TOO,
    OF_THOSE_THE_SCHEDULE_ALONE,
    PILOT_EXTRACT,
    one_schedule_is_the_other,
    plainly,
    the_highlights_settled,
    the_order_a_highlight_denies,
    the_schedule_a_highlight_states,
    the_timeline_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
A_SINGLE_DOSE = {"drug_name": "praziquantel", "dosage": 2400.0, "dosage_unit": "mg",
                 "route": "oral", "frequency": "once only", "duration": "single dose"}
AN_INFUSION = {"drug_name": "octreotide", "dosage": 50.0, "dosage_unit": "mcg/hour",
               "route": "intravenous", "frequency": "continuous infusion",
               "duration": "infusion for 5 days"}
A_LOADING_DOSE = {"drug_name": "levetiracetam", "dosage": 1500.0, "dosage_unit": "mg",
                  "route": "intravenous", "frequency": "once only", "duration": "loading dose"}
A_MAINTENANCE_ORDER = {"drug_name": "levetiracetam", "dosage": 500.0, "dosage_unit": "mg",
                       "route": "oral", "frequency": "twice daily", "duration": "long-term"}
A_PRN_ANALGESIC = {"drug_name": "paracetamol", "dosage": 500.0, "dosage_unit": "mg",
                   "route": "oral", "frequency": "every 6 hours", "duration": "as needed"}


def an_entry(*highlights):
    """One plan item carrying the given medication highlights."""
    return {"event_index": 1, "key_highlights": {"medication_highlights": list(highlights)}}


def the_timelines():
    """Every cohort's patients paired with their charts, and the pilot extract's own copies."""
    for cohort, (patient_file, chart_file) in COHORT_FILES.items():
        patients = read(DATA_DIR / patient_file)
        charts = read(DATA_DIR / chart_file)
        for patient in patients:
            yield cohort, patient, charts.get(patient["mrn_no"]) or []
    for session in read(DATA_DIR / PILOT_EXTRACT):
        yield "pilot", session.get("patient") or {}, session.get("emr_timeline") or []


def test_a_builder_shaped_highlight_states_its_schedule():
    assert the_schedule_a_highlight_states("praziquantel 2400 mg every 24 hours") == "every 24 hours"


def test_a_highlight_naming_a_class_states_no_schedule():
    assert the_schedule_a_highlight_states("Analgesic (e.g. paracetamol) as needed") == ""


def test_a_dose_with_no_schedule_states_none():
    assert the_schedule_a_highlight_states("Activated charcoal 50 g orally") == ""


def test_a_narrow_space_between_dose_and_unit_is_read():
    assert the_schedule_a_highlight_states("paracetamol 500 mg every 24 hours") == "every 24 hours"


def test_plainly_single_spaces_a_highlight():
    assert plainly("paracetamol  500 mg  every 24 hours") == "paracetamol 500 mg every 24 hours"


@pytest.mark.parametrize("said, ordered", [("every 24 hours", "once daily"),
                                           ("four times daily", "every 6 hours"),
                                           ("three times daily", "every 8 hours"),
                                           ("twice daily", "every 12 hours")])
def test_two_names_for_one_schedule_are_not_a_contradiction(said, ordered):
    assert one_schedule_is_the_other(said, ordered)


@pytest.mark.parametrize("said, ordered", [("every 24 hours", "once only"),
                                           ("every 24 hours", "continuous infusion"),
                                           ("every 24 hours", "on scheduled days"),
                                           ("every 8 hours", "once only")])
def test_a_repeating_schedule_is_not_a_single_dose(said, ordered):
    assert not one_schedule_is_the_other(said, ordered)


def test_a_daily_schedule_denies_a_single_dose_order():
    denied = the_order_a_highlight_denies("praziquantel 2400 mg every 24 hours", [A_SINGLE_DOSE])
    assert denied is A_SINGLE_DOSE


def test_a_highlight_stating_its_order_denies_nothing():
    assert the_order_a_highlight_denies("praziquantel 2400 mg once only", [A_SINGLE_DOSE]) is None


def test_a_highlight_elaborating_its_order_denies_nothing():
    highlight = "Paracetamol 500 mg oral every 6 hours as needed for pain"
    assert the_order_a_highlight_denies(highlight, [A_PRN_ANALGESIC]) is None


def test_a_highlight_quoting_no_order_of_the_visit_denies_nothing():
    assert the_order_a_highlight_denies("metformin 1000 mg twice daily", [A_SINGLE_DOSE]) is None


def test_a_highlight_denies_nothing_where_the_visit_holds_no_orders():
    assert the_order_a_highlight_denies("praziquantel 2400 mg every 24 hours", []) is None


def test_a_loading_dose_and_its_maintenance_order_are_told_apart_by_dose():
    orders = [A_LOADING_DOSE, A_MAINTENANCE_ORDER]
    assert the_order_a_highlight_denies("levetiracetam 1500 mg once only", orders) is None
    assert the_order_a_highlight_denies("levetiracetam 500 mg twice daily", orders) is None


def test_a_rate_order_takes_its_dose_and_unit_with_the_schedule():
    entry = an_entry("octreotide 50 mcg every 24 hours")
    assert the_highlights_settled(entry, [AN_INFUSION]) == 1
    assert entry["key_highlights"]["medication_highlights"] == [
        "octreotide 50 mcg/hour continuous infusion"]


def test_a_class_highlight_keeps_its_place_beside_a_rewritten_one():
    entry = an_entry("IV crystalloid fluid resuscitation per protocol",
                     "praziquantel 2400 mg every 24 hours")
    assert the_highlights_settled(entry, [A_SINGLE_DOSE]) == 1
    assert entry["key_highlights"]["medication_highlights"] == [
        "IV crystalloid fluid resuscitation per protocol", "praziquantel 2400 mg once only"]


def test_a_settled_entry_changes_nothing_on_a_second_run():
    entry = an_entry("praziquantel 2400 mg every 24 hours")
    assert the_highlights_settled(entry, [A_SINGLE_DOSE]) == 1
    assert the_highlights_settled(entry, [A_SINGLE_DOSE]) == 0


def test_an_entry_with_no_medication_highlights_is_left_alone():
    assert the_highlights_settled({"event_index": 1, "key_highlights": {}}, [A_SINGLE_DOSE]) == 0


def test_a_plan_item_is_matched_to_its_visit_by_event_index_not_position():
    patient = {"expected_event_timeline": [an_entry("praziquantel 2400 mg every 24 hours")]}
    patient["expected_event_timeline"][0]["event_index"] = 7
    encounters = [{"metadata": {"event_index": 3}, "medications": [AN_INFUSION]},
                  {"metadata": {"event_index": 7}, "medications": [A_SINGLE_DOSE]}]
    assert the_timeline_settled(patient, encounters) == 1
    assert patient["expected_event_timeline"][0]["key_highlights"]["medication_highlights"] == [
        "praziquantel 2400 mg once only"]


def test_a_plan_item_with_no_visit_of_its_own_is_left_alone():
    patient = {"expected_event_timeline": [an_entry("praziquantel 2400 mg every 24 hours")]}
    assert the_timeline_settled(patient, []) == 0


def test_the_splits_the_docstring_counted_sum_to_the_class():
    assert OF_THOSE_THE_SCHEDULE_ALONE + OF_THOSE_THE_DOSE_AND_UNIT_TOO + (
        OF_THOSE_THE_FULLER_DRUG_NAME_TOO) == HIGHLIGHTS_STATING_A_SCHEDULE_THEIR_ORDER_DENIES


# Six highlights have been withdrawn since this census was taken, each by a pass that found the
# visit no longer orders what it named: `let_a_visit_agree_with_the_record_around_it` took the
# metformin of a visit whose record is not diabetic; `let_the_aldosterone_antagonist_answer_to_the_
# kidney` took the spironolactone of PT000020's visit 10 and PT000495's visit 26 once it read the
# filtration rate those two visits spell out in words; and
# `let_the_order_respect_the_pregnancy_it_is_written_in` took PT000479's atorvastatin at
# twenty-one and twenty-nine weeks and EV000126's hydroxyurea eleven weeks into a pregnancy. Each
# pass's earlier withdrawals predate the census and are already counted in it, so this is a figure
# rather than a sum over any roster. Three more went with
# `let_a_neuropathy_be_the_one_the_record_registers`, which took PT000465's metformin off visits
# seven, eight and nine once the diabetes those visits treated was read out of a record whose
# problem list registers the non-diabetic neuropathy and whose other five glucoses are normal.
WITHDRAWN_SINCE_THE_CENSUS = 9
# And a hundred and thirteen arrived with `let_a_severe_dehydration_be_resuscitated`, which gave
# each of the hundred and five diarrhoeal admissions its severity grades as grave two orders where
# it had one flat volume or none.
# Two more again: the same pass later gave the two cholera visits ordering no antibiotic at all
# the single dose cholera takes, so each of them carries one highlight more.
ADDED_BY_THE_CHOLERA_RESUSCITATION = 115
# And twenty-one more with `let_a_burn_be_resuscitated_by_its_own_formula`, which gave each of the
# twenty-one major burns the formula's two phases where it had one flat volume, so each of them
# carries one highlight more than it did.
ADDED_BY_THE_BURN_RESUSCITATION = 21
# And seventy-six more with `let_a_hyperosmolar_state_be_rehydrated`, which gave each of the
# hyperosmolar and diabetic ketoacidotic admissions the hour's litre and the hourly continuation
# its own notes discuss, where it had one litre written to run over a day. Fifty-three timelines
# read those orders back, and they divide by what they already held: thirty quoted the single
# order by name and now quote two, while twenty-three named no fluid order at all -- their lists
# carry only the class phrases "Intravenous isotonic fluids" and "Electrolyte replacement
# (particularly potassium) as indicated" -- so both new orders are additions there. 304 of the
# corpus's 6,673 timelines holding highlights already mix a class phrase with a named dose, so
# those twenty-three join a pattern the corpus keeps rather than starting one.
ADDED_BY_THE_HYPEROSMOLAR_REHYDRATION = 30 + 2 * 23
# And nine went when `let_a_visit_the_record_cannot_place_be_dropped` took out the ten day
# visits dated inside a stay that no day was free for; nine of the ten had an order to
# quote.
TAKEN_BY_THE_VISITS_THAT_COULD_NOT_BE_PLACED = 9
# And six went when `let_one_analgesic_be_ordered_once` dropped the duplicate order each of them
# quoted; every one of those visits already carried a highlight for the regimen that stands.
TAKEN_BY_THE_DUPLICATE_ANALGESICS = 6
# And four went when `let_an_antiretroviral_answer_to_the_illness_it_treats` withdrew the abacavir
# and the dolutegravir that two hepatitis B records ordered; the lamivudine highlight beside each
# of them stands.
TAKEN_BY_THE_WITHDRAWN_ANTIRETROVIRALS = 4
# And five went when `let_an_order_answer_to_the_gestation_its_note_states` held the tamoxifen of
# PT000371 and the hydroxyurea of EV000046 for the pregnancy each of their notes states, taking the
# order and the highlight that quoted it (1 + 4). Its two swaps replaced a highlight one for one.
TAKEN_BY_THE_ORDERS_HELD_FOR_A_PREGNANCY = 5


def test_the_corpus_holds_the_highlights_the_docstring_counted():
    counted = sum(len((entry.get("key_highlights") or {}).get("medication_highlights") or ())
                  for cohort, patient, _ in the_timelines() if cohort != "pilot"
                  for entry in patient.get("expected_event_timeline") or ())
    assert counted == (MEDICATION_HIGHLIGHTS - WITHDRAWN_SINCE_THE_CENSUS
                       + ADDED_BY_THE_CHOLERA_RESUSCITATION
                       + ADDED_BY_THE_BURN_RESUSCITATION
                       + ADDED_BY_THE_HYPEROSMOLAR_REHYDRATION
                       - TAKEN_BY_THE_VISITS_THAT_COULD_NOT_BE_PLACED
                       - TAKEN_BY_THE_DUPLICATE_ANALGESICS
                       - TAKEN_BY_THE_WITHDRAWN_ANTIRETROVIRALS
                       - TAKEN_BY_THE_ORDERS_HELD_FOR_A_PREGNANCY)


def test_no_medication_highlight_denies_the_order_it_quotes():
    denied = [(patient.get("mrn_no"), entry.get("event_index"), highlight)
              for _, patient, encounters in the_timelines()
              for entry in patient.get("expected_event_timeline") or ()
              for encounter in encounters
              if (encounter.get("metadata") or {}).get("event_index") == entry.get("event_index")
              for highlight in ((entry.get("key_highlights") or {}).get("medication_highlights") or ())
              if the_order_a_highlight_denies(str(highlight), encounter.get("medications") or [])]
    assert denied == []


@pytest.mark.parametrize("drug", ["praziquantel", "albendazole", "tetanus-diphtheria toxoid",
                                  "tenecteplase", "human tetanus immunoglobulin"])
def test_no_highlight_charts_a_single_dose_drug_as_a_daily_one(drug):
    daily = [(patient.get("mrn_no"), highlight)
             for _, patient, _ in the_timelines()
             for entry in patient.get("expected_event_timeline") or ()
             for highlight in ((entry.get("key_highlights") or {}).get("medication_highlights") or ())
             if plainly(str(highlight)).lower().startswith(drug)
             and plainly(str(highlight)).lower().endswith(("every 24 hours", "once daily"))]
    assert daily == []


def test_a_highlight_naming_its_drug_more_briefly_than_the_order_is_matched_to_it():
    order = {"drug_name": "tetanus-diphtheria toxoid vaccine", "dosage": 0.5, "dosage_unit": "mL",
             "route": "intramuscular", "frequency": "once only", "duration": "single dose"}
    entry = an_entry("tetanus-diphtheria toxoid 0.5 mL every 24 hours")
    assert the_highlights_settled(entry, [order]) == 1
    assert entry["key_highlights"]["medication_highlights"] == [
        "tetanus-diphtheria toxoid vaccine 0.5 mL once only"]
