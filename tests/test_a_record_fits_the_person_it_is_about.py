"""A record describes its own patient, and a urinary infection gets a drug that reaches it.

Covers the faults `let_the_record_fit_the_person_it_is_about` corrects: a header stating a
condition the patient's age or sex rules out, a toddler's occupation reading newborn, a note
written for a child in an adult's chart, a nebulised dose taken from the drug beside it, and
nitrofurantoin chosen to treat a febrile or admitted urinary infection it cannot reach.

The antibiotic rule is the one that needed guarding most. A first attempt rewrote every mention of
the drug and so turned "sensitive to nitrofurantoin and ceftriaxone" into one drug named twice,
inverted "nitrofurantoin does not reach the kidney", and rewrote the oral step-downs that follow a
parenteral course -- for a drug that has no oral form to step down to.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_record_fit_the_person_it_is_about import (
    AS_THE_ANTIBIOTIC_IS_CHOSEN, AS_THE_CEFTRIAXONE_READS, NITROFURANTOIN,
    THE_BLOCKS_THAT_QUOTE_THE_ORDER, THE_CEFTRIAXONE_A_CLINIC_GIVES,
    THE_CEFTRIAXONE_AN_ADMISSION_GIVES, _the_prescriptions_renamed, it_treats_more_than_cystitis,
    the_ceftriaxone_for)

AN_OCCUPATION_ONLY_A_NEWBORN_HAS = "None (newborn)"
A_NEWBORN_IS_UNDER = 1
THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("patients", "patient_eval")}


def _the_rostered_encounters():
    """Every encounter the pass names as having chosen the wrong antibiotic.

    Returns:
        The patient's number and the encounter, for each row of the roster.
    """
    for chart in THE_CHARTS.values():
        for mrn, encounters in chart.items():
            for encounter in encounters:
                if encounter["metadata"]["event_index"] in AS_THE_ANTIBIOTIC_IS_CHOSEN.get(mrn, ()):
                    yield mrn, encounter


def test_a_culture_sensitivity_list_is_not_a_prescription():
    """Rewriting one keeps the organism's other sensitivity and names one drug twice."""
    held = "Urine culture grew E. coli sensitive to nitrofurantoin and ceftriaxone."
    assert _the_prescriptions_renamed(held, THE_CEFTRIAXONE_AN_ADMISSION_GIVES) == held


def test_a_refusal_after_the_drug_is_not_a_prescription():
    """The clause carrying the refusal can follow the mention rather than precede it."""
    held = "A fluoroquinolone is avoided, and nitrofurantoin does not reach the kidney at this rate."
    assert _the_prescriptions_renamed(held, THE_CEFTRIAXONE_AN_ADMISSION_GIVES) == held


def test_an_oral_step_down_is_not_rewritten():
    """Ceftriaxone has no oral form, so a step-down to an oral agent is correct as written."""
    for held in ("IV ceftriaxone completed, switched to oral nitrofurantoin.",
                 "Discharged home on oral nitrofurantoin for 5 days.",
                 "Antibiotic narrowed to oral nitrofurantoin.",
                 "Preparing oral nitrofurantoin step-down.",
                 "De-escalation to oral nitrofurantoin on Day 4."):
        assert _the_prescriptions_renamed(held, THE_CEFTRIAXONE_AN_ADMISSION_GIVES) == held


def test_a_dosed_mention_takes_the_whole_order_and_a_bare_one_only_the_name():
    """"Nitrofurantoin course" must not become a dose with a course after it."""
    dosed = _the_prescriptions_renamed("Nitrofurantoin 100 mg PO BID commenced.",
                                       THE_CEFTRIAXONE_AN_ADMISSION_GIVES)
    assert dosed == f"{AS_THE_CEFTRIAXONE_READS['intravenous']} commenced."
    bare = _the_prescriptions_renamed("Completed 5-day Nitrofurantoin course.",
                                      THE_CEFTRIAXONE_AN_ADMISSION_GIVES)
    assert bare == "Completed 5-day ceftriaxone course."


def test_an_oral_marker_on_the_prescription_takes_the_new_route():
    """A nursing note that called the wrong drug oral must not call its replacement oral."""
    written = _the_prescriptions_renamed("Continued PO Nitrofurantoin, oral intake 300 ml.",
                                         THE_CEFTRIAXONE_AN_ADMISSION_GIVES)
    assert written == "Continued IV ceftriaxone, oral intake 300 ml."


def test_a_clinic_is_not_given_a_five_day_infusion():
    """An outpatient gets the daily intramuscular injection, an admission the intravenous dose."""
    clinic = {"note": {"note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)"}}
    admitted = {"note": {"note_type": "Inpatient Note"}}
    assert the_ceftriaxone_for(clinic) == THE_CEFTRIAXONE_A_CLINIC_GIVES
    assert the_ceftriaxone_for(admitted) == THE_CEFTRIAXONE_AN_ADMISSION_GIVES


def test_the_replacement_is_dosed_in_grams():
    """The orders it overwrites carry milligrams, so a bare 2.0 would have read as 2 mg."""
    for giving in (THE_CEFTRIAXONE_A_CLINIC_GIVES, THE_CEFTRIAXONE_AN_ADMISSION_GIVES):
        assert giving["dosage_unit"] == "g"


def test_no_rostered_visit_still_orders_the_antibiotic_it_cannot_use():
    """The correction reached the order, not only the prose."""
    for mrn, encounter in _the_rostered_encounters():
        for order in encounter.get("medications") or ():
            assert not NITROFURANTOIN.search(str(order.get("drug_name"))), mrn


def test_no_rostered_visit_quotes_the_antibiotic_anywhere():
    """The same prescription is quoted in the note, the nursing chart and a lab indication."""
    for mrn, encounter in _the_rostered_encounters():
        texts = [value for value in ((encounter.get("note") or {}).get("note") or {}).values()
                 if isinstance(value, str)]
        for block, field in THE_BLOCKS_THAT_QUOTE_THE_ORDER:
            texts += [entry.get(field) for entry in encounter.get(block) or ()
                      if isinstance(entry.get(field), str)]
        for text in texts:
            assert not NITROFURANTOIN.search(text), f"{mrn}: {text[:80]}"


def test_a_rostered_visit_is_past_what_the_bladder_holds():
    """The roster is only correct while each visit is still febrile or an admission."""
    for mrn, encounter in _the_rostered_encounters():
        assert it_treats_more_than_cystitis(encounter), mrn


def test_a_rostered_visit_is_not_still_called_uncomplicated():
    """Swapping the drug alone would leave ceftriaxone treating an uncomplicated cystitis."""
    stale = re.compile(r"uncomplicated|\(cystitis\)", re.I)
    for mrn, encounter in _the_rostered_encounters():
        assessment = ((encounter.get("note") or {}).get("note") or {}).get("assessment")
        if isinstance(assessment, str):
            assert not stale.search(assessment), f"{mrn}: {assessment[:90]}"


def test_no_rostered_replacement_doubles_a_route_or_a_frequency():
    """The pattern must swallow the dose, route and frequency it replaces, not leave one behind."""
    doubled = re.compile(r"ceftriaxone[^.;\n]{0,45}?once daily\s+(?:bid|bd|tds|TID|q12h|PO)\b",
                         re.I)
    for mrn, encounter in _the_rostered_encounters():
        for text in ((encounter.get("note") or {}).get("note") or {}).values():
            if isinstance(text, str):
                assert not doubled.search(text), mrn


def test_no_occupation_calls_a_walking_child_a_newborn():
    """Four toddlers and pre-schoolers carried a newborn's occupation."""
    for roster in THE_ROSTERS.values():
        for patient in roster:
            if patient.get("occupation") != AN_OCCUPATION_ONLY_A_NEWBORN_HAS:
                continue
            assert patient.get("age", 0) < A_NEWBORN_IS_UNDER, patient["mrn_no"]
