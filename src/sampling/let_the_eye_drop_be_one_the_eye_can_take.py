"""
Takes the beta-blocker out of a glaucoma record that belongs to a man with asthma.

PT000111 has primary open-angle glaucoma and asthma, and nine of his encounters order bisoprolol
5 mg by mouth, long-term, on visits whose linked condition is the glaucoma. He has no cardiac
diagnosis anywhere in his record, and one of the notes prescribes "bisoprolol ophthalmic solution
5 mg %, one drop each eye twice daily" -- a preparation that does not exist. What was meant is
timolol, the beta-blocker eye drop used for glaucoma, and somewhere between the intention and the
record it became an oral cardiac drug.

Timolol is not the answer either, and six other lines of the same record reach for it: "Add timolol
0.5 % ophthalmic twice daily", "pharmacy notified of timolol addition", "Continue monitoring
systemic vitals given timolol use; consider ECG if bradycardia develops". A topical beta-blocker is
absorbed systemically and is contraindicated in asthma, which is why his own notes read oddly when
they warn his wife to report wheezing from the drops. The drug that belongs here is dorzolamide, a carbonic anhydrase inhibitor
and the standard third agent when a beta-blocker cannot be used -- he already has latanoprost and
brimonidine, the other two.

So every beta-blocker leaves this record, topical and systemic alike, the triple-drop regimen his
assessment plans reads latanoprost, dorzolamide and brimonidine, and the lines that monitor him for
the systemic effects of a drug he should never have been given say what they are actually for.

Usage:
    python src/sampling/let_the_eye_drop_be_one_the_eye_can_take.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json")}
WHOSE_RECORD = "PT000111"

A_BETA_BLOCKER = "bisoprolol"
A_BETA_BLOCKER_DROP = "timolol"
# A narrow no-break space and a non-breaking hyphen run through these notes, so every pattern
# that crosses one has to allow for both.
_GAP = r"[\s  ]*"
_HYPHEN = r"[‐-―-]"
THE_DROP_THE_EYE_CAN_TAKE = "dorzolamide 2 % ophthalmic solution"

# Ordered longest first, so a short pattern cannot eat the context a long one needs.
AS_IT_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    (rf"Systemic beta{_HYPHEN}blocker therapy \({A_BETA_BLOCKER}\) is already in use;"
     rf"{_GAP}cardiac status will be monitored\.",
     "A beta-blocker, topical or systemic, is avoided because of his asthma."),
    (rf"potential systemic effects of beta{_HYPHEN}blocker drops{_GAP}\(bradycardia,{_GAP}"
     rf"bronchospasm\)",
     "the local effects of the drop (stinging and a bitter taste)"),
    (rf"\({A_BETA_BLOCKER} oral 5{_GAP}mg daily\)", "(his eye drops)"),
    (rf"{A_BETA_BLOCKER} ophthalmic solution 5{_GAP}mg{_GAP}%", THE_DROP_THE_EYE_CAN_TAKE),
    (rf"beta{_HYPHEN}blocker \({A_BETA_BLOCKER}\) use", "eye drop use"),
    (rf"Maintain {A_BETA_BLOCKER} 5{_GAP}mg oral once daily \(systemic medication unchanged\)",
     f"Maintain {THE_DROP_THE_EYE_CAN_TAKE} twice daily"),
    (rf"{A_BETA_BLOCKER} 5{_GAP}mg (?:PO|oral(?:ly)?) once daily",
     f"{THE_DROP_THE_EYE_CAN_TAKE} twice daily"),
    (rf"\(latanoprost, timolol, brimonidine\)", "(latanoprost, dorzolamide, brimonidine)"),
    (rf" given concurrent oral {A_BETA_BLOCKER}", ""),
    (rf" due to age and {A_BETA_BLOCKER} therapy", " due to age"),
    # The drop that was meant, which his chest cannot take either.
    (rf"[Cc]ontinue monitoring systemic vitals given {A_BETA_BLOCKER_DROP} use;{_GAP}"
     rf"consider ECG if bradycardia develops\.",
     "Continue monitoring intra-ocular pressure at each visit."),
    (rf"pharmacy notified of {A_BETA_BLOCKER_DROP} addition",
     "pharmacy notified of the dorzolamide addition"),
    (rf"{A_BETA_BLOCKER_DROP} maleate 0\.5{_GAP}% ophthalmic solution", THE_DROP_THE_EYE_CAN_TAKE),
    (rf"{A_BETA_BLOCKER_DROP} 0\.5{_GAP}% (?:ophthalmic|eye drops)", THE_DROP_THE_EYE_CAN_TAKE),
    (rf"{A_BETA_BLOCKER_DROP}", "dorzolamide"),
)
# The order the nine encounters should carry instead, in the shape his other drops are written in.
AS_IT_SHOULD_BE_ORDERED = {"drug_name": "Dorzolamide 2% ophthalmic solution", "dosage": 2.0,
                           "dosage_unit": "%", "route": "ophthalmic", "frequency": "twice daily",
                           "duration": "indefinite", "adherence_status_verified": True}


def the_orders_settled(encounters: List[Dict[str, Any]]) -> int:
    """Replace every oral beta-blocker order with the drop that was meant.

    Args:
        encounters: The patient's visits, corrected in place.

    Returns:
        How many orders were replaced.
    """
    replaced = 0
    for encounter in encounters:
        orders = encounter.get("medications") or []
        for position, order in enumerate(orders):
            if A_BETA_BLOCKER in str(order.get("drug_name") or "").lower():
                orders[position] = dict(AS_IT_SHOULD_BE_ORDERED)
                replaced += 1
    return replaced


def the_prose_settled(held: Any) -> int:
    """Put every line that names the beta-blocker to the drop that was meant.

    Args:
        held: Any part of the record, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = written
        for pattern, instead in AS_IT_SHOULD_READ:
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the beta-blocker out of the one record that should never have had it."""
    emr_file, seed_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    encounters = emr.get(WHOSE_RECORD) or []
    counted = {"an oral beta-blocker replaced by the drop that was meant":
               the_orders_settled(encounters)}
    said = sum(the_prose_settled(held) for held in (encounters, seeds.get(WHOSE_RECORD) or {}))
    if said:
        counted["a line naming it that now names the drop"] = said
    left = sum(1 for held in (encounters, seeds.get(WHOSE_RECORD) or {})
               for _c, _k, text in every_string_about_the_patient(held)
               if A_BETA_BLOCKER in text.lower() or A_BETA_BLOCKER_DROP in text.lower())
    if left:
        counted[f"still naming {A_BETA_BLOCKER}"] = left
    if not dry_run and (counted.get("an oral beta-blocker replaced by the drop that was meant")
                        or said):
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seed_file, seeds)
    return {name: how_many for name, how_many in counted.items() if how_many}


def main() -> None:
    """Let the eye drop be one the eye, and the chest, can take."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
