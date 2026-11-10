"""
Takes the drugs a failing kidney cannot clear, and five others, out of the records that order them.

Seventy-eight times across both cohorts a patient whose record states stage 4 or stage 5 chronic
kidney disease is ordered a drug that kidney cannot take:

    An NSAID **taken into the body**. Thirty-two records order ibuprofen or diclofenac for a back
    or a joint. A prostaglandin-dependent kidney at a filtration of twenty loses what is left of
    it to one course, which is why every guideline says paracetamol instead. The route decides it:
    almost none of a topical gel reaches the organ, so `diclofenac gel 1 %, topical` is the one
    anti-inflammatory these records can have and the row names the routes it applies to rather
    than matching on the drug's name alone.

    Metformin. Twenty-four records continue it below a filtration of thirty, where it accumulates
    and the lactic acidosis it is famous for actually happens. These patients go onto insulin,
    which is what a renal clinic in this setting uses, at the dose a starting insulin is given.

    Nitrofurantoin. Fifteen records treat a cystitis with it. It works only by being concentrated
    in the urine, and a kidney at this stage cannot concentrate it, so the patient gets the side
    effects and not the cure. Cefixime at a reduced dose does the job.

    Alendronate. Four records treat osteoporosis with it below the filtration it is licensed to.
    Denosumab needs no renal adjustment and is the drug these patients should be on.

Five more, read one at a time:

    A woman with systolic heart failure given an intravenous diltiazem bolus and infusion for a
    fast atrial fibrillation. Diltiazem is a negative inotrope and is contraindicated in exactly
    this situation; digoxin is the drug for a fast ventricular response in a failing heart.

    A man with sickle cell disease and stage 4 kidney disease given dapsone for multibacillary
    leprosy. Dapsone haemolyses, which in HbSS is dangerous, and it is renally cleared. The
    recognised alternative regimen is rifampicin with clofazimine, and his record now holds a
    complete one rather than the single drug it listed.

    A glaucoma visit whose only order is oral bisoprolol. The eye needs a drop, and his asthma
    rules out the beta-blocker drop, so latanoprost at night is the one he can have; the
    bisoprolol belongs to his angina and stays with it.

    A twenty-one-month-old given 10 mg of zinc, which is the dose for an infant under six months,
    and a nineteen-month-old given 100,000 IU of vitamin A, which is the dose for six to eleven
    months. Both doses are doubled to the band the child is actually in.

    A two-year-old given 200 mg of albendazole, the dose for one to two years, four months after
    her second birthday.

Usage:
    python src/sampling/let_the_prescription_suit_the_body_it_is_for.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_drug_be_one_the_patient_can_take import SYSTEMIC
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

_GAP = r"[\s  ]*"
_HYPHEN = r"[‐-―-]"

# A kidney is read as failing when the record stages it at four or five, which does not recover, or
# when a filtration rate is below the figure at which these drugs stop being safe. A rate below it
# is read at the visit that recorded it and not across the whole record, because a rate can fall in
# an acute injury and come back: PT000211's dips to 26 and 29 during two emergency admissions and
# stands at 65, 107 and 115 at the clinic visits that prescribe metformin, which is holding the
# drug through the injury and resuming it after, not prescribing it to a failing kidney.
A_FAILING_KIDNEY = re.compile(rf"chronic kidney disease[^.;)]{{0,40}}stage{_GAP}[45]|"
                              rf"stage{_GAP}[45][^.;)]{{0,30}}(?:chronic kidney|CKD)|"
                              rf"kidney failure|end{_HYPHEN}stage renal|CKD{_GAP}[45]\b", re.I)
A_RATE = re.compile(r"(?:eGFR|Estimated Glomerular Filtration Rate|Estimated GFR)[^0-9]{0,30}(\d+)")
THE_DRUGS_STOP_BEING_SAFE_BELOW = 30


def it_names_a_kidney_disease(said: str) -> bool:
    """Whether a passage names chronic kidney disease at all."""
    return bool(re.search(r"chronic kidney disease|\bCKD\b", said, re.I))


def the_kidney_is_staged_as_failing(patient: Dict[str, Any],
                                    encounters: List[Dict[str, Any]]) -> bool:
    """Whether one record stages a kidney at four or five, which it does not recover from.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        Whether it does.
    """
    said = json.dumps(encounters, ensure_ascii=False) + json.dumps(patient, ensure_ascii=False)
    return it_names_a_kidney_disease(said) and bool(A_FAILING_KIDNEY.search(said))


def the_kidney_is_failing_at(encounter: Dict[str, Any]) -> bool:
    """Whether one visit's own readings put the kidney below where these drugs are safe.

    Args:
        encounter: One visit.

    Returns:
        Whether they do.
    """
    said = json.dumps(encounter, ensure_ascii=False)
    if not it_names_a_kidney_disease(said):
        return False
    if A_FAILING_KIDNEY.search(said):
        return True
    rates = [int(found) for found in A_RATE.findall(said)]
    return bool(rates) and min(rates) < THE_DRUGS_STOP_BEING_SAFE_BELOW


def the_kidney_is_failing(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> bool:
    """Whether a record stages a kidney low enough for these drugs to be wrong anywhere in it.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        Whether the stage says so, or any one visit's own readings do.
    """
    return (the_kidney_is_staged_as_failing(patient, encounters)
            or any(the_kidney_is_failing_at(encounter) for encounter in encounters))


# A topical anti-inflammatory is the one a failing kidney can have -- almost none of a gel reaches
# the organ, which is why every osteoarthritis guideline puts it ahead of the tablet -- so a row
# naming `SYSTEMIC` must not be written over `diclofenac gel 1 %, topical`. The routes themselves
# are the ones `let_the_drug_be_one_the_patient_can_take` already names.

# What each drug a failing kidney cannot take becomes, the sentence that says why, and the routes
# by which it is a danger at all. `None` means every route.
AS_THE_KIDNEY_ALLOWS: Tuple[Tuple[str, Dict[str, Any], str, Optional[re.Pattern[str]]], ...] = (
    (r"alendron|risedron|ibandron",
     # The schedule is six-monthly, which the frequency enum has no word for, so the order is
     # written as the single dose it is with the repeat in its duration.
     {"drug_name": "denosumab", "dosage": 60.0, "dosage_unit": "mg", "route": "subcutaneous",
      "frequency": "once only", "duration": "repeat in 6 months",
      "adherence_status_verified": True},
     " A bisphosphonate is not given at this level of kidney function, so denosumab 60 mg "
     "subcutaneously every six months is used instead, with calcium and vitamin D cover and a "
     "check of the corrected calcium before each dose.",
     None),
    (r"\bibuprofen|diclofenac|naproxen|indometh|ketorolac|celecoxib|meloxicam",
     {"drug_name": "paracetamol", "dosage": 1000.0, "dosage_unit": "mg", "route": "oral",
      "frequency": "three times daily", "duration": "as needed",
      "adherence_status_verified": True},
     " No oral anti-inflammatory is given: at this level of kidney function one course can take "
     "away what filtration is left, so the systemic analgesia is paracetamol, with a topical "
     "anti-inflammatory for the joint itself, and the family is told which over-the-counter "
     "medicines to avoid.",
     SYSTEMIC),
    (r"\bmetformin\b",
     {"drug_name": "insulin glargine", "dosage": 8.0, "dosage_unit": "units",
      "route": "subcutaneous", "frequency": "once daily", "duration": "indefinite",
      "adherence_status_verified": True},
     " Metformin is stopped because it accumulates below a filtration of thirty, and the glucose "
     "is handed to a basal insulin started at a low dose and titrated against fasting readings.",
     None),
    (r"\bnitrofurantoin\b",
     {"drug_name": "cefixime", "dosage": 200.0, "dosage_unit": "mg", "route": "oral",
      "frequency": "once daily", "duration": "7 days", "adherence_status_verified": True},
     " Nitrofurantoin works only by being concentrated in the urine, which this kidney cannot do, "
     "so a reduced-dose oral cephalosporin is used instead.",
     None),
)

# The five read one at a time, by patient and visit.
AS_THE_ONE_RECORD_ALLOWS: Dict[Tuple[str, int], Tuple[str, Optional[Dict[str, Any]],
                                                       Tuple[Tuple[str, str], ...], str]] = {
    # A negative inotrope for a fast atrial fibrillation in a failing heart.
    ("PT000056", 27): (
        r"diltiazem",
        {"drug_name": "digoxin", "dosage": 500.0, "dosage_unit": "mcg", "route": "intravenous",
         "frequency": "once only", "duration": "loading dose",
         "adherence_status_verified": True},
        ((rf"diltiazem 0?\.?\d*{_GAP}mg(?:/h| per hour)?", "digoxin"),
         (rf"\bdiltiazem\b", "digoxin")),
        " Diltiazem is not used: she has systolic heart failure and a calcium-channel blocker "
        "would take away the contractility she is depending on. Rate control is digoxin 500 mcg "
        "intravenously now, a further 250 mcg at six hours if the rate is still above 110, and "
        "her usual bisoprolol resumed once she is out of pulmonary oedema."),
    # Dapsone in sickle cell disease and a stage 4 kidney.
    ("PT000467", 19): (
        r"dapsone",
        {"drug_name": "clofazimine", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
         "frequency": "once daily", "duration": "12 months",
         "adherence_status_verified": True},
        ((rf"dapsone 100{_GAP}mg(?: once daily)?",
          "clofazimine 50 mg daily with rifampicin 600 mg monthly"),
         (rf"\bdapsone\b", "clofazimine")),
        " Dapsone is left out of the multi-drug regimen: it haemolyses, which in HbSS disease is "
        "dangerous, and it is renally cleared at a filtration this low. He therefore takes the "
        "recognised alternative, rifampicin 600 mg monthly with clofazimine 50 mg daily and "
        "300 mg monthly, for twelve months, with prednisolone for the type 1 reaction."),
    # A glaucoma visit whose only order is a systemic beta-blocker, in a man with asthma.
    ("EV000071", 17): (
        r"bisoprolol",
        {"drug_name": "latanoprost 0.005% ophthalmic solution", "dosage": 0.005,
         "dosage_unit": "%", "route": "ophthalmic", "frequency": "once daily",
         "duration": "indefinite", "adherence_status_verified": True},
        ((rf"bisoprolol 5{_GAP}mg(?: once daily)?",
          "latanoprost 0.005 % one drop to each eye at night"),),
        " The pressure is treated with a prostaglandin drop, not a beta-blocker: a topical "
        "beta-blocker is absorbed systemically and his asthma rules it out. The oral bisoprolol he "
        "takes is for his angina and is unchanged."),
}

# The dose bands a child's age puts them in, read one at a time.
AS_THE_AGE_BAND_ALLOWS: Dict[Tuple[str, int], Tuple[str, float, str, str]] = {
    ("PT000337", 2): (r"zinc", 20.0, rf"zinc sulfate 10{_GAP}mg", "zinc sulfate 20 mg"),
    ("PT000160", 7): (r"vitamin a|retinol", 200000.0,
                      rf"vitamin A \(retinol\) 100{_GAP},?000{_GAP}IU",
                      "vitamin A (retinol) 200,000 IU"),
    ("EV000049", 3): (r"albendazole", 400.0, rf"albendazole 200{_GAP}mg", "albendazole 400 mg"),
}
AS_THE_BAND_IS_EXPLAINED = {
    ("PT000337", 2): " Zinc is given at 20 mg daily, the dose for a child over six months; the "
                     "10 mg band is for infants younger than that.",
    ("PT000160", 7): " Vitamin A is given at 200,000 IU, the dose from the first birthday "
                     "onwards; 100,000 IU is the six-to-eleven-month dose.",
    ("EV000049", 3): " Albendazole is given at 400 mg, the dose from the second birthday "
                     "onwards.",
}


def the_order_replaced(encounter: Dict[str, Any], names: str,
                       instead: Optional[Dict[str, Any]],
                       routes: Optional[re.Pattern[str]] = None) -> int:
    """Replace every order of one drug in a visit with the one that is safe, in place.

    Args:
        encounter: The visit, corrected in place.
        names: A pattern matching the drug to remove.
        instead: The order to put in its place, or `None` to remove without replacing.
        routes: The routes by which the drug is a danger, or `None` for every route. An order
            taking another route is left standing, because the contraindication is not about it.

    Returns:
        How many orders were replaced.
    """
    orders = encounter.get("medications") or []
    standing = [position for position, order in enumerate(orders)
                if re.search(names, str(order.get("drug_name")), re.I)
                and (routes is None or routes.search(str(order.get("route") or "")))]
    if not standing:
        return 0
    already = {str(order.get("drug_name")) for order in orders}
    for position in reversed(standing):
        orders.pop(position)
    if instead and str(instead["drug_name"]) not in already:
        orders.insert(standing[0], dict(instead))
    return len(standing)


def the_reason_added(encounter: Dict[str, Any], said: str) -> int:
    """Add the sentence that says why the drug was changed, in place.

    Args:
        encounter: The visit, corrected in place.
        said: The sentence.

    Returns:
        1 if it was added, 0 if it already stood.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    field = next((name for name in ("plan", "assessment", "reason", "daily_notes")
                  if note.get(name)), None)
    if field is None or said.strip() in str(note[field]):
        return 0
    note[field] = str(note[field]).rstrip() + said
    return 1


def the_prose_settled(encounter: Dict[str, Any], readings: Tuple[Tuple[str, str], ...]) -> int:
    """Put every line naming the old drug onto the new one, in place.

    Args:
        encounter: The visit, corrected in place.
        readings: Pattern and replacement pairs, longest first.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for pattern, instead in readings:
            corrected = re.sub(pattern, instead, corrected, flags=re.I)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_kidney_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Take the drugs a failing kidney cannot clear out of one record, in place.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many orders were replaced.
    """
    staged = the_kidney_is_staged_as_failing(patient, encounters)
    if not staged and not any(the_kidney_is_failing_at(one) for one in encounters):
        return 0
    replaced = 0
    for encounter in encounters:
        if not staged and not the_kidney_is_failing_at(encounter):
            continue
        for names, instead, said, routes in AS_THE_KIDNEY_ALLOWS:
            how_many = the_order_replaced(encounter, names, instead, routes)
            if how_many:
                the_prose_settled(encounter, ((names, str(instead["drug_name"])),))
                the_reason_added(encounter, said)
                replaced += how_many
    return replaced


def the_one_record_settled(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Settle the five drugs read one at a time, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        How many orders were replaced.
    """
    replaced = 0
    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        reads = AS_THE_ONE_RECORD_ALLOWS.get((mrn, index))
        if reads:
            names, instead, readings, said = reads
            how_many = the_order_replaced(encounter, names, instead)
            if how_many:
                the_prose_settled(encounter, readings)
                the_reason_added(encounter, said)
                replaced += how_many
        band = AS_THE_AGE_BAND_ALLOWS.get((mrn, index))
        if band:
            names, dose, was, now = band
            for order in encounter.get("medications") or []:
                if re.search(names, str(order.get("drug_name")), re.I) \
                        and order.get("dosage") != dose:
                    order["dosage"] = dose
                    replaced += 1
            if the_prose_settled(encounter, ((was, now),)):
                the_reason_added(encounter, AS_THE_BAND_IS_EXPLAINED[(mrn, index)])
    return replaced


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make one cohort's prescriptions suit the bodies they are for."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted = {"an order a failing kidney cannot clear": 0,
               "an order read one at a time": 0}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        counted["an order a failing kidney cannot clear"] += the_kidney_settled(patient,
                                                                               encounters)
        counted["an order read one at a time"] += the_one_record_settled(patient["mrn_no"],
                                                                        encounters)
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let the prescription suit the body it is for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
