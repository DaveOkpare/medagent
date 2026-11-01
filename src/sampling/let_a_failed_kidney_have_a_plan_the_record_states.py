"""Let a kidney that has failed have a plan the record actually states.

Twenty-eight records hold a filtration rate under fifteen for more than a year. Sixteen of them
say what is being done about it: they are on haemodialysis, they have a fistula or a catheter, a
Kt/V is measured, renal replacement therapy is being planned, or the care is explicitly
palliative. Twelve say nothing at all.

Reading those twelve turned up something sharper than a missing sentence. **Eleven of them hold no
visit whose own reason is the kidney at all.** There is no nephrology attendance, no kidney clinic
review, no visit whose linked condition is renal. Across those records the stage 5 failure appears
only ever as a comorbidity line on a consultation about something else -- a hypertension review, a
polypharmacy review, a dermatitis, a pneumonia, a cerebral malaria, an appendicitis. The twelfth,
PT000175, holds one: an acute pyelonephritis, which is an infection of the kidney rather than a
review of the failure.

Adding the visits those records lack would mean inventing eleven consultations, with the plan
entries, the counts and the conversations that hang off them. What a clinic actually does instead
is the thing these records already half do: it carries the kidney as a comorbidity and says, on
the line where it carries it, what the decision about it is. So each of the eleven gains that one
line, on the most recent visit that already codes the failure, written from that patient's own
circumstances rather than from a template:

  PT000146   81, uninsured, subsistence, lives with his son's family -- no funded place, unit too far
  PT000175   61, uninsured, post-stroke, assessed and declined
  EV000063   70, insured, subsistence farmer -- referred, on the waiting list
  EV000060   84, insured, lives alone, ischaemic heart disease -- not a candidate
  EV000099   55, uninsured, head of household, a workshop he will not sell
  EV000215   64, insured, offered a place after the hypoglycaemic admission and chose against it
  EV000035   51, insured, shopkeeper -- referred for access, waiting
  EV000160   89, uninsured, lives alone, chronic obstructive pulmonary disease -- not in his interest
  EV000154   28, uninsured, head of household -- family raising the cost
  EV000018   77, insured, retired civil servant -- assessed and declined
  EV000148   45, insured, fish trader -- referred for access, and it is what rules out her NSAID

The twelfth is not this fault. PT000389's creatinine runs normal for four years, rises to 558 in a
septic shock, recovers to normal eight months later, and then falls to a filtration rate of 8 at
her last two visits, four months and three weeks ago. With a systemic lupus erythematosus that is
a lupus nephritis, and the record names it nowhere: her problem list holds the lupus, the
thyroiditis and the diabetes and no kidney disease at all, and the visit where the rate first
reads 8 codes the lupus as "stable". The illness is put on the list. The staging is left alone,
because ninety-nine days is not yet chronic.

What the measurement refuted. Four of the original twenty-eight looked unanswered and are not:
two carry "Chronic Kidney Disease on Dialysis" on their own problem lists, one plans renal
replacement therapy at the visit in question, and one writes that the hyperkalaemia and acidosis
"warrant urgent renal replacement therapy". Two more hold only two readings under fifteen, years
apart, in acute illnesses -- a severe malaria and a critical jaundice -- which is an injury twice
rather than a settled failure.

Usage:
    python src/sampling/let_a_failed_kidney_have_a_plan_the_record_states.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

A_FAILED_KIDNEY = 15.0
# How long a failure has to have run to be a settled level rather than an injury twice.
A_SETTLED_FAILURE_RUNS_FOR_DAYS = 365
READINGS_A_SETTLED_FAILURE_NEEDS = 3
A_WORKING_KIDNEY = 60.0
A_FILTRATION_RATE = re.compile(r"glomerular filtration|eGFR", re.IGNORECASE)
AS_A_FIGURE_IS_WRITTEN = re.compile(r"(\d+(?:\.\d+)?)")
IT_IS_A_CHRONIC_KIDNEY_DISEASE = re.compile(r"chronic kidney disease", re.IGNORECASE)
# What a record says when it has already answered the question, in any of the ways it answers it.
IT_SAYS_WHAT_IS_BEING_DONE = re.compile(
    r"on (?:haemo|hemo)?dialysis|on dialysis|dialysis (?:catheter|access|session|adequacy|unit"
    r"|programme|schedule)|\bKt/V\b|renal replacement therapy planning|for (?:haemo|hemo)?dialysis"
    r"|dialysed|dialyzed|arteriovenous fistula|peritoneal dialysis"
    r"|warrant urgent renal replacement|transplant|conservative (?:kidney |renal )?(?:management"
    r"|care|pathway)|manage\w* conservativ|not a (?:dialysis|transplant) candidate"
    r"|dialysis (?:is )?(?:not available|unavailable|declined|not funded|out of reach"
    r"|not accessible)|no dialysis (?:programme|program|access)|declined dialysis"
    r"|referred for dialysis|dialysis[^.]{0,60}waiting list|waiting list[^.]{0,60}dialysis"
    r"|palliat", re.IGNORECASE)


class AsTheDecisionReads(NamedTuple):
    """The decision one record never recorded about the kidney it says has failed."""

    cohort: str
    mrn: str
    at: int
    after: str
    decision: str


AS_THE_DECISION_READS: Tuple[AsTheDecisionReads, ...] = (
    AsTheDecisionReads(
        "main", "PT000146", 27, "4. Obesity – unchanged.",
        " 5. Stage 5 kidney failure – managed conservatively. No maintenance dialysis place "
        "is funded for him and the nearest unit is further than his son's family can take him "
        "three times a week, so the plan stays blood-pressure control, avoiding anything "
        "nephrotoxic, and treating what troubles him."),
    AsTheDecisionReads(
        "main", "PT000175", 20,
        "Ongoing monitoring demonstrated steady haemodynamic recovery and no further organ "
        "dysfunction.",
        " His stage 5 kidney failure is managed conservatively: he was assessed for a dialysis "
        "place after the hypertensive emergency and decided against it, and the plan remains "
        "blood-pressure control, fluid balance and dosing every drug to his clearance."),
    AsTheDecisionReads(
        "eval", "EV000063", 16,
        "2. Hypertension, Type 2 diabetes mellitus, dyslipidaemia and obesity – "
        "well‑controlled on existing regimen, no acute decompensation noted.",
        " 3. Stage 5 kidney failure – she has been referred for a dialysis place and is on "
        "the waiting list; until one comes she is managed conservatively, with potassium and "
        "fluid balance checked at every review."),
    AsTheDecisionReads(
        "eval", "EV000060", 22,
        "no red‑flag features suggestive of unstable angina or myocardial infarction.",
        " At eighty-four, living alone and with ischaemic heart disease, he was judged not to be a "
        "candidate for a chronic dialysis programme, and his stage 5 kidney failure is managed "
        "conservatively."),
    AsTheDecisionReads(
        "eval", "EV000099", 25,
        "3. Medication adherence – patient is running low on tamsulosin and is concerned "
        "about cost.",
        " 4. Stage 5 kidney failure – he cannot meet the cost of maintenance dialysis and "
        "will not sell the workshop to raise it, so the kidney is managed conservatively: fluid "
        "and potassium control, and every drug dosed to the clearance."),
    AsTheDecisionReads(
        "eval", "EV000215", 20,
        "Overall cardiovascular risk remains high due to diabetes, dyslipidaemia and obesity.",
        " Her stage 5 kidney failure is managed conservatively; she was offered a dialysis place "
        "after the hypoglycaemic admission and chose against it, and the regimen is kept to the "
        "drugs her clearance allows."),
    AsTheDecisionReads(
        "eval", "EV000035", 7,
        "reinforce lifestyle modifications and adherence to prescribed regimen.",
        " Her stage 5 kidney failure is now the limiting problem: she has been referred for "
        "dialysis access and is on the waiting list, and until it is created she is managed "
        "conservatively with strict blood-pressure and fluid control."),
    AsTheDecisionReads(
        "eval", "EV000160", 25,
        "his co‑morbid depression and vitiligo do not alter the acute plan.",
        " His stage 5 kidney failure is managed conservatively: at eighty-nine, living alone and "
        "with chronic obstructive pulmonary disease, a dialysis programme was judged not to be in "
        "his interest, and the plan is symptom control and renally adjusted dosing."),
    AsTheDecisionReads(
        "eval", "EV000154", 20,
        "only if blood pressure fails to improve with optimisation of lifestyle and addition of a "
        "second antihypertensive agent.",
        " Her stage 5 kidney failure is the problem behind the blood pressure. She has been "
        "referred for dialysis access; no scheme she belongs to meets the cost and the family is "
        "raising it, so for now the kidney is managed conservatively."),
    AsTheDecisionReads(
        "eval", "EV000018", 20,
        "The condition is currently stable and there is no evidence of systemic toxicity at this "
        "time.",
        " His stage 5 diabetic nephropathy is managed conservatively: at seventy-seven he was "
        "assessed for a dialysis place and declined it, and the plan is blood-pressure and fluid "
        "control with every drug dosed to his clearance."),
    AsTheDecisionReads(
        "eval", "EV000148", 25,
        "serum potassium (if <3.3 mmol/L) and capillary glucose (to avoid rapid decline).",
        " Her stage 5 kidney failure is managed conservatively for now: she has been referred for "
        "dialysis access and is on the waiting list. It is also what rules out a non-steroidal "
        "for her ulcer pain and what governs every dose she is given."),
)

# The record whose kidney failed with nothing named for it. The lupus is on her list, the
# thyroiditis is, the diabetes is, and the nephritis that took her filtration rate to 8 is not.
WHOSE_NEPHRITIS_IS_UNNAMED = "PT000389"
THE_NEPHRITIS_THE_LIST_OWES = "Lupus nephritis"
AS_THE_LUPUS_IS_STABLE: Tuple[Tuple[int, str, str], ...] = (
    (24, "Systemic Lupus Erythematosus, stable",
     "Systemic lupus erythematosus with lupus nephritis, newly in severe renal impairment"),
)


def the_rates_in(encounter: Dict[str, Any]) -> List[float]:
    """Every filtration rate one visit's panels report."""
    return [float(found.group(1))
            for panel in encounter.get("lab_results") or ()
            for metric in panel.get("metrics") or ()
            if A_FILTRATION_RATE.search(str(metric.get("name") or ""))
            for found in [AS_A_FIGURE_IS_WRITTEN.search(str(metric.get("observed_value") or ""))]
            if found]


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def it_holds_a_settled_failure(encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether a record's kidney has been failing long enough to need a plan.

    Three readings and a year apart, with no working kidney measured between the first and the
    last, so an injury twice is not read as one failure.

    Args:
        encounters: The patient's visits.

    Returns:
        Whether the failure is settled.
    """
    measured = [(_when(one), rate) for one in encounters for rate in the_rates_in(one)]
    failing = sorted([one for one in measured if one[1] < A_FAILED_KIDNEY],
                     key=lambda row: -row[0])
    if len(failing) < READINGS_A_SETTLED_FAILURE_NEEDS:
        return False
    if failing[0][0] - failing[-1][0] < A_SETTLED_FAILURE_RUNS_FOR_DAYS:
        return False
    return not any(rate >= A_WORKING_KIDNEY and failing[-1][0] <= when <= failing[0][0]
                   for when, rate in measured)


def the_records_that_say_nothing_about_it(
        patients: Sequence[Dict[str, Any]], emr: Dict[str, Any]) -> List[str]:
    """Every record with a settled kidney failure and no word about what is being done.

    Args:
        patients: The cohort.
        emr: Their visits, keyed by record number.

    Returns:
        The record numbers.
    """
    silent = []
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        if not it_holds_a_settled_failure(encounters):
            continue
        said = (json.dumps(encounters, ensure_ascii=False)
                + json.dumps(patient, ensure_ascii=False))
        if not IT_SAYS_WHAT_IS_BEING_DONE.search(said):
            silent.append(str(patient["mrn_no"]))
    return silent


def the_visits_whose_reason_is_the_kidney(encounters: Sequence[Dict[str, Any]]) -> List[int]:
    """Every visit of a record whose own reason is the kidney rather than something else.

    A comorbidity code is not a reason: a hypertension review that lists the failure alongside is
    a hypertension review. This reads the condition the visit says it is linked to.

    Args:
        encounters: The patient's visits.

    Returns:
        The event numbers.
    """
    return [one["metadata"]["event_index"] for one in encounters
            if re.search(r"kidney|renal|nephro",
                         str((one.get("metadata") or {}).get("linked_condition") or ""),
                         re.IGNORECASE)]


def the_decision_recorded(encounters: Sequence[Dict[str, Any]],
                          row: AsTheDecisionReads) -> Optional[bool]:
    """Write the decision about the kidney onto the visit that carries it, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        row: The visit, the sentence to write after, and the decision.

    Returns:
        `True` where it was written, `None` where it already reads that way, `False` where the
        visit does not hold the sentence it was to follow.
    """
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    body = ((visit or {}).get("note") or {}).get("note") or {}
    written = str(body.get("assessment") or "")
    if row.decision.strip() in written:
        return None
    if written.count(row.after) != 1:
        return False
    body["assessment"] = written.replace(row.after, row.after + row.decision)
    return True


def the_nephritis_named(patient: Dict[str, Any],
                        encounters: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Name the nephritis that took one record's kidney, on its list and at its visit, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many entries and diagnoses changed.
    """
    counted = {"listed": 0, "coded": 0}
    listed = patient.setdefault("medical_conditions", [])
    if THE_NEPHRITIS_THE_LIST_OWES not in listed:
        listed.append(THE_NEPHRITIS_THE_LIST_OWES)
        counted["listed"] += 1
    for at, was, instead in AS_THE_LUPUS_IS_STABLE:
        visit = next((one for one in encounters
                      if (one.get("metadata") or {}).get("event_index") == at), None)
        for diagnosis in ((visit or {}).get("metadata") or {}).get("diagnoses") or ():
            if str(diagnosis.get("name")) == was:
                diagnosis["name"] = instead
                counted["coded"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's failed kidneys against what their records say about them."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    held = {str(patient["mrn_no"]): patient for patient in patients}
    counted: Dict[str, int] = {}
    for row in AS_THE_DECISION_READS:
        if row.cohort != cohort or row.mrn not in held:
            continue
        settled = the_decision_recorded(emr.get(row.mrn) or [], row)
        if settled is None:
            continue
        key = ("a decision the record never recorded" if settled else "DECISIONS NOT FOUND")
        counted[key] = counted.get(key, 0) + 1
    if WHOSE_NEPHRITIS_IS_UNNAMED in held:
        named = the_nephritis_named(held[WHOSE_NEPHRITIS_IS_UNNAMED],
                                   emr.get(WHOSE_NEPHRITIS_IS_UNNAMED) or [])
        if sum(named.values()):
            counted["an illness that took a kidney and was never named"] = sum(named.values())
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a failed kidney have a plan the record states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
