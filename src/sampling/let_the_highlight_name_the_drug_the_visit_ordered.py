"""
Makes each visit's medication highlights name the drugs that visit actually ordered.

Two hundred and two highlights across a hundred and forty-two patients name a drug with a dose --
"metformin 1000 mg twice daily", "gentamicin 400 mg once daily", "ibuprofen 400.0mg" -- that the
visit's own medication list does not hold. Every one is the residue of a drug the record forbade
and an earlier pass withdrew: the metformin replaced by insulin glargine where the kidney could no
longer clear it, the adult gentamicin that was a child's regimen, the ibuprofen taken out of a
chart with a gastrointestinal bleed, the carbamazepine that was undermining an anticoagulant, the
ciprofloxacin a resistance pattern ruled out. The order moved and the highlight beside it did not,
so the planned timeline still recommends what the chart refused.

A highlight of that shape is not a judgement about anything: `emr_encounter_builder` writes it as
`"{drug_name} {dosage:g} {dosage_unit} {frequency}"`, one line per order, and the medication list
is the authoritative copy. So where any dose-bearing highlight names a drug the visit does not
hold, all of them are written again from the orders, in that same format.

Highlights that name no dose are left exactly as they are -- "Analgesic (e.g. paracetamol) for
pain", "IV crystalloid fluid resuscitation per protocol", "Iron and folic acid supplementation".
They name a class or a plan rather than one exact drug, which is a different kind of statement and
one the orders cannot contradict. Five of the affected visits carry both kinds, and their prose
keeps its place ahead of the rebuilt lines; five hold no orders at all, and there the dose-bearing
highlights simply go, because there is nothing for them to name.

Usage:
    python src/sampling/let_the_highlight_name_the_drug_the_visit_ordered.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# A highlight naming one exact drug and the dose it was given at, which is the shape the builder
# writes and the only shape an order list can contradict. A drug's own name may carry a capital, a
# full stop or a strength -- "Ringer's lactate", "sodium chloride 0.9%" -- and a unit may end in a
# character no word boundary follows, so requiring neither is what makes those two recognisable.
# The unit list stays narrow on purpose: adding a rate unit reads "High-flow nasal oxygen 40 L/min
# FiO2 0.6" and "Supplemental oxygen 2 L/min via nasal cannula" as drugs the visit never ordered,
# and this pass would drop them.
A_HIGHLIGHT_NAMES_ONE_DRUG = re.compile(
    r"^(?P<drug>[A-Za-z0-9'%./\u2011 ()-]{3,70}?)\s(?P<dose>\d+(?:\.\d+)?)\s?"
    r"(?P<unit>mg|mcg|g|mL|ml|%|units?|IU|tablets?)(?!\w)", re.I)


def the_drug_a_highlight_names(highlight: str) -> str:
    """The first word of the drug a dose-bearing highlight names, or the empty string.

    Args:
        highlight: The highlight as the timeline holds it.

    Returns:
        The word to look for in the visit's orders, or "" where the highlight names no dose.
    """
    found = A_HIGHLIGHT_NAMES_ONE_DRUG.match(highlight)
    if found is None:
        return ""
    named = found.group("drug").strip().split()
    return named[0] if named else ""


def the_order_as_a_highlight(order: Dict[str, Any]) -> str:
    """One order written the way `emr_encounter_builder` writes it into a highlight.

    Args:
        order: The prescription.

    Returns:
        The highlight line.
    """
    dose = order.get("dosage")
    doses = f"{float(dose):g}" if isinstance(dose, (int, float)) else str(dose or "")
    parts = [str(order.get("drug_name") or ""), doses, str(order.get("dosage_unit") or ""),
             str(order.get("frequency") or "")]
    return " ".join(part for part in parts if part)


def the_highlights_rebuilt(highlights: Sequence[str], orders: Sequence[Dict[str, Any]]) -> List[str]:
    """One visit's medication highlights, naming the drugs it ordered.

    Args:
        highlights: The highlights as the timeline holds them.
        orders: The visit's prescriptions.

    Returns:
        The highlights that name no dose, in their own order, followed by one line per order.
    """
    kept = [one for one in highlights if not the_drug_a_highlight_names(str(one))]
    return kept + [the_order_as_a_highlight(order) for order in orders]


def it_names_what_the_visit_refused(highlights: Sequence[str],
                                   orders: Sequence[Dict[str, Any]]) -> bool:
    """Whether any highlight names a drug this visit does not hold.

    Args:
        highlights: The highlights as the timeline holds them.
        orders: The visit's prescriptions.

    Returns:
        Whether the two disagree.
    """
    ordered = " ".join(str(order.get("drug_name") or "") for order in orders).lower()
    return any(named and named.lower() not in ordered
               for named in (the_drug_a_highlight_names(str(one)) for one in highlights))


def the_timeline_settled(patient: Dict[str, Any], encounters: Any) -> int:
    """Bring one patient's medication highlights to their visits' orders, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, read for what each one ordered.

    Returns:
        How many visits changed.
    """
    by_index = {encounter["metadata"]["event_index"]: encounter for encounter in encounters or ()}
    changed = 0
    for entry in patient.get("expected_event_timeline") or []:
        encounter = by_index.get(entry.get("event_index"))
        highlights = (entry.get("key_highlights") or {}).get("medication_highlights")
        if encounter is None or not highlights:
            continue
        orders = encounter.get("medications") or []
        if not it_names_what_the_visit_refused(highlights, orders):
            continue
        entry["key_highlights"]["medication_highlights"] = the_highlights_rebuilt(highlights, orders)
        changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's medication highlights."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed = sum(the_timeline_settled(patient, emr.get(patient["mrn_no"])) for patient in patients)
    if changed and not dry_run:
        write(DATA_DIR / patients_file, patients)
    return {"a visit's highlights brought to the drugs it ordered": changed} if changed else {}


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
