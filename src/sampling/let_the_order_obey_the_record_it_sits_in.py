"""Take out the orders a patient's own record forbids.

Twelve orders give a drug the chart, at the moment of the order, says must not be given. Each is
read against a number or a condition the record already holds, and each already has a named
alternative.

Four give ciprofloxacin for an acute pyelonephritis to a patient with epilepsy. A fluoroquinolone
lowers the seizure threshold, which is the one thing these four patients cannot afford, and two of
them are at a filtration rate of eighteen and of stage five, where the dose would have to be halved
even if the drug were allowed. They get cefixime, at four hundred milligrams where the kidney is
sound and two hundred where it is not. A fifth gives ciprofloxacin for a dysentery to a
thirteen-year-old on treatment for epilepsy; hers becomes azithromycin, the alternative the WHO
lists for shigellosis, at ten milligrams per kilogram of the weight her own visit recorded.

Two give an oral anti-inflammatory to a patient on an anticoagulant, one of them also in heart
failure. Both become paracetamol, which is the analgesic both situations allow.

One initiates glibenclamide at a filtration rate of twelve, in a patient already on twenty-two
units of insulin. Glibenclamide is cleared by the kidney, and at that filtration it causes
hypoglycaemia that lasts for days; the insulin is titrated instead.

Two give a second oral beta-blocker indefinitely beside the first: bisoprolol beside the propranolol
a cirrhotic patient takes for his varices, where the propranolol already controls his angina, and
metoprolol succinate beside the carvedilol a patient in heart failure takes, where carvedilol is
the agent heart failure wants. The second one goes in each.

And two continue micronised progesterone in a woman with metastatic carcinoma of the cervix whose
own plan, in the same note, reads "hormone replacement is not offered, because her cancer is
metastatic and she is anticoagulated". The prose had already been put right and the orders had not.

One record is corrected the other way round. PT000342's hyperosmolar crisis is assessed as
"precipitated by missed insulin doses", and he has never been prescribed insulin: his regimen is
metformin, and the only insulin in his chart is the infusion that treated the crisis.

What was checked and left. Ciprofloxacin ear drops stay in five records with epilepsy, because
almost none of a drop reaches the blood. Gliclazide stays at a filtration rate of twenty-nine,
because it is the one sulfonylurea a failing kidney tolerates and the guidance is caution rather
than prohibition. Ten pairs of proton-pump inhibitor orders stay, because an eighty-milligram bolus
followed by an eight-milligram-an-hour infusion is one regimen written as two lines and is what an
upper gastrointestinal bleed is treated with; so do an intravenous metoprolol dose beside a
standing oral one, and a propranolol bolus beside its infusion. And twenty-three orders pairing
aspirin with enoxaparin or heparin stay, because on an acute coronary pathway that pairing is the
treatment and not an interaction.

`let_the_drug_be_one_the_patient_can_take` and `let_the_prescription_suit_the_body_it_is_for`
already hold the filtration and cirrhosis rules; this pass adds the ones they do not read -- a
seizure threshold, an anticoagulant, a second drug of the same class, and an order its own plan
refuses.

Usage:
    python src/sampling/let_the_order_obey_the_record_it_sits_in.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# An order the record forbids, and what it becomes, as (record, visit, drug, replacement). A
# replacement of `None` withdraws the order without putting anything in its place, which is the
# answer where the drug was a second of its class, a hormone the plan had already refused, or an
# agent the patient's own insulin makes unnecessary.
AN_ORDER_THE_RECORD_FORBIDS: Tuple[Tuple[str, int, str, Optional[Dict[str, Any]]], ...] = (
    ("PT000006", 18, "ciprofloxacin",
     {"drug_name": "cefixime", "dosage": 400.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "10 days"}),
    ("PT000066", 6, "ciprofloxacin",
     {"drug_name": "cefixime", "dosage": 400.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "10 days"}),
    ("PT000073", 20, "ciprofloxacin",
     {"drug_name": "cefixime", "dosage": 200.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "10 days"}),
    ("PT000175", 23, "ciprofloxacin",
     {"drug_name": "cefixime", "dosage": 200.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "10 days"}),
    ("EV000021", 5, "ciprofloxacin",
     {"drug_name": "azithromycin", "dosage": 340.0, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "3 days"}),
    ("PT000453", 21, "ibuprofen",
     {"drug_name": "paracetamol", "dosage": 1000.0, "dosage_unit": "mg", "route": "oral", "frequency": "four times daily", "duration": "5 days"}),
    ("PT000274", 6, "ibuprofen",
     {"drug_name": "paracetamol", "dosage": 1000.0, "dosage_unit": "mg", "route": "oral", "frequency": "four times daily", "duration": "5 days"}),
    ("PT000005", 17, "glibenclamide",
     None),
    ("PT000043", 16, "bisoprolol",
     None),
    ("PT000124", 2, "metoprolol succinate",
     None),
    ("PT000197", 18, "micronised progesterone",
     None),
    ("PT000197", 20, "micronised progesterone",
     None),
)
# The sentence that ordered it, and the sentence that says what is given instead and why, as
# (record, visit, note field, written, instead).
AS_THE_PLAN_SHOULD_READ: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000006", 18, "plan",
     "Pharmacotherapy: continue ciprofloxacin 500\u202fmg PO twice daily to complete a 7\u2011day course (sensitive organism),",
     "Pharmacotherapy: cefixime 400\u202fmg PO once daily for a 10\u2011day course, since a fluoroquinolone lowers her seizure threshold,"),
    ("PT000006", 18, "subjective",
     "She reports that she has been taking the prescribed ciprofloxacin and paracetamol as instructed",
     "She reports that she has been taking the prescribed antibiotic and paracetamol as instructed"),
    ("PT000066", 6, "plan",
     "Pharmacological therapy: ciprofloxacin 500\u202fmg oral twice daily for 7\u202fdays (adjust according to culture sensitivity)",
     "Pharmacological therapy: cefixime 400\u202fmg oral once daily for 10\u202fdays (adjust according to culture sensitivity; a fluoroquinolone is avoided because of his epilepsy)"),
    ("PT000073", 20, "plan",
     "- Ciprofloxacin 500\u202fmg orally twice daily for 7\u202fdays (adjusted according to urine culture susceptibility; currently sensitive to nitrofurantoin and ceftriaxone, but ciprofloxacin chosen per local guideline pending culture).",
     "- Cefixime 200\u202fmg orally once daily for 10\u202fdays, the dose halved for a filtration rate of 18; a fluoroquinolone is avoided because of her epilepsy, and nitrofurantoin does not reach the kidney at this filtration."),
    ("PT000175", 23, "plan",
     "Ciprofloxacin 500\u202fmg oral twice daily for 7\u202fdays (adjust if culture sensitivities change).",
     "Cefixime 200\u202fmg oral once daily for 10\u202fdays, at the reduced dose his filtration allows and avoiding the fluoroquinolone his epilepsy forbids (adjust if culture sensitivities change)."),
    ("EV000021", 5, "plan",
     "She will receive ciprofloxacin 500\u202fmg by mouth twice daily for three days",
     "She will receive azithromycin 340\u202fmg by mouth once daily for three days, a fluoroquinolone being avoided because of her epilepsy,"),
    ("PT000453", 21, "plan",
     "- Ibuprofen 400\u202fmg oral three times daily for 5\u202fdays, taken with food; advise to avoid if gastric discomfort occurs.",
     "- Paracetamol 1000\u202fmg oral four times daily for 5\u202fdays; an anti\u2011inflammatory is withheld because he is anticoagulated and in heart failure."),
    ("PT000274", 6, "plan",
     "Pharmacotherapy: Ibuprofen 400 mg oral three times daily for 5 days, taken with food; advise to monitor for gastrointestinal discomfort.",
     "Pharmacotherapy: Paracetamol 1000 mg oral four times daily for 5 days; an anti-inflammatory is withheld because he takes rivaroxaban."),
    ("PT000005", 17, "plan",
     "Initiate glibenclamide 5\u202fmg oral once daily as a cost\u2011effective insulin\u2011sparing agent (per national diabetes protocol).",
     "No sulfonylurea is added: glibenclamide is cleared by the kidney and at a filtration rate of 12 it causes prolonged hypoglycaemia, so the insulin is titrated instead."),
    ("PT000043", 16, "plan",
     "Begin bisoprolol 5\u202fmg orally once daily for angina symptom control and secondary cardiovascular protection.",
     "The propranolol he already takes for portal hypertension also controls the angina, so no second beta\u2011blocker is added."),
    ("PT000124", 2, "plan",
     ", metoprolol succinate 25\u202fmg PO daily.",
     "."),
    ("PT000197", 20, "plan",
     "Continue micronised progesterone 200\u202fmg orally once daily for 12\u202fdays each cycle.",
     "No hormone is continued: her cancer is metastatic and she is anticoagulated, so the venlafaxine carries the vasomotor symptoms alone."),
    ("PT000342", 10, "assessment",
     "precipitated by missed insulin doses and relative volume depletion",
     "precipitated by missed metformin doses and relative volume depletion"),
)


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def the_visit_of(encounters: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """One visit of a record, by its event index.

    Args:
        encounters: The patient's visits.
        event_index: The index to find.

    Returns:
        The encounter, or an empty dict where the record holds no such visit.
    """
    for encounter in encounters:
        if encounter["metadata"].get("event_index") == event_index:
            return encounter
    return {}


def the_order_replaced(encounter: Dict[str, Any], drug: str,
                       instead: Optional[Dict[str, Any]]) -> bool:
    """Withdraw one order from a visit, putting the named alternative in its place.

    The replacement keeps whatever the original order recorded beyond the fields named for it, so
    an adherence flag or an indication is not lost with the drug.

    Args:
        encounter: The visit, corrected in place.
        drug: The drug to withdraw, matched case-insensitively.
        instead: The replacement order, or `None` to withdraw without replacing.

    Returns:
        Whether the order list changed.
    """
    orders = encounter.get("medications")
    if not orders:
        return False
    kept = []
    changed = False
    for order in orders:
        if drug.lower() not in str(order.get("drug_name") or "").lower():
            kept.append(order)
            continue
        changed = True
        if instead is not None:
            kept.append({**order, **instead})
    if changed:
        encounter["medications"] = kept
    return changed


def the_orders_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Withdraw or replace every order the record forbids.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for mrn, event_index, drug, instead in AN_ORDER_THE_RECORD_FORBIDS:
        encounter = the_visit_of(emr.get(mrn) or [], event_index)
        if not encounter or not the_order_replaced(encounter, drug, instead):
            continue
        tally[f"an order the record forbids, {'replaced' if instead else 'withdrawn'}"] += 1
        changed += 1
    return changed


def the_plans_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Rewrite each plan sentence that ordered a drug the record forbids.

    Args:
        emr: One cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in AS_THE_PLAN_SHOULD_READ:
        note = the_note_of(the_visit_of(emr.get(mrn) or [], event_index))
        held = note.get(field)
        if not isinstance(held, str) or written not in held:
            continue
        note[field] = held.replace(written, instead)
        tally["a plan ordering a drug the record forbids"] += 1
        changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = the_orders_settled(emr, tally) + the_plans_settled(emr, tally)
    if changed and not dry_run:
        write(emr_path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
