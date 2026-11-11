"""Name the drug an order is for, and give it a route the drug comes in.

Two orders in the corpus cannot be dispensed as written, and in both the record already holds the
answer.

**A class where the drug should be.** PT000051 carries `erythropoietin-stimulating agent 1.0 mg,
oral, once daily` on thirteen of her twenty-seven visits. Nothing about that row is a
prescription: an erythropoietin-stimulating agent is a *class*, no member of it is swallowed --
they are all injected, because the molecule is a protein a stomach would digest -- and none is
dosed in milligrams, epoetin being measured in international units. The corpus names the member
everywhere else: `epoetin alfa 4000 IU, subcutaneous, once weekly` stands twenty-six times across
other records, and that is the row this one becomes. Her prose and her ten medication highlights
restate the class, so they follow.

The same visits plan an `ACE inhibitor 500 mg PO daily`. No ACE inhibitor reaches 500 mg --
lisinopril and enalapril stop at 40, captopril at 150 -- and the arbiter is in the same visit: her
order list holds `lisinopril 10.0 mg`, and her own visit 9 writes "the ACE inhibitor (lisinopril
10 mg PO daily)" in full. So the prose takes the order's drug and the order's dose.

**A route the drug has no form for.** PT000054's visit 25 starts `lactulose 30 mL, intravenous,
every 6 hours` for hepatic encephalopathy. Lactulose is a sugar given by mouth or as an enema and
has no intravenous preparation anywhere; it works by acidifying the colon, which an infusion
cannot reach. The corpus holds eighty-two oral lactulose orders and this one, so the route becomes
oral -- the drug and the indication are right, and oral lactulose titrated to two or three soft
stools a day is the standard treatment the plan already describes.

What is left alone. PT000037 and PT000104 each plan an "ACE inhibitor 5 mg" in a discharge summary
and neither orders one at that visit: five milligrams is a real starting dose for lisinopril or
enalapril, and naming the class in a plan that hands over to another clinician is ordinary
writing rather than a prescription. Every `insulin glargine`, `insulin lispro` and `insulin
aspart` is a drug and not a class, which is why a sweep for class names has to read the whole name
rather than its first word.

Usage:
    python src/sampling/let_an_order_name_a_drug_a_pharmacy_can_dispense.py [--dry-run]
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

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The corpus writes a narrow no-break space between a figure and its unit and a non-breaking
# hyphen inside a compound name, so a pattern over either has to allow both spellings.
A_GAP = r"[\s  ]*"
A_HYPHEN = r"[\s‑‐-]*"

# The class as an order names it, and the drug the rest of the corpus names.
THE_CLASS_ORDERED = "erythropoietin-stimulating agent"
AS_THE_DRUG_IS_ORDERED = {"drug_name": "epoetin alfa", "dosage": 4000.0, "dosage_unit": "IU",
                          "route": "subcutaneous", "frequency": "once weekly",
                          "duration": "indefinite", "adherence_status_verified": True}
# The route lactulose has no preparation for, and the one it comes in.
THE_DRUG_WITH_NO_INFUSION = "lactulose"
A_ROUTE_IT_HAS_NO_FORM_FOR = "intravenous"
AS_THE_ROUTE_READS = "oral"

# What each class reads as in the prose, longest first so a dosed mention is taken before a bare
# one. The replacement states the drug, the amount and the route the order now carries.
AS_THE_PROSE_NAMES_THE_DRUG: Tuple[Tuple[str, str], ...] = (
    (r"erythropoietin" + A_HYPHEN + r"stimulating agent" + A_GAP
     + r"1" + A_GAP + r"mg" + A_GAP + r"(?:PO|orally)" + A_GAP + r"(?:once" + A_GAP + r")?daily",
     "epoetin alfa 4000 IU subcutaneously once weekly"),
    (r"erythropoietin" + A_HYPHEN + r"stimulating agent" + A_GAP
     + r"1" + A_GAP + r"mg" + A_GAP + r"(?:once" + A_GAP + r")?daily",
     "epoetin alfa 4000 IU subcutaneously once weekly"),
    (r"erythropoietin" + A_HYPHEN + r"stimulating agent" + A_GAP + r"1" + A_GAP + r"mg",
     "epoetin alfa 4000 IU subcutaneously"),
    (r"erythropoietin" + A_HYPHEN + r"stimulating agent", "epoetin alfa"),
    (r"ACE" + A_HYPHEN + r"inhibitor" + A_GAP + r"500" + A_GAP + r"mg", "lisinopril 10 mg"),
    (r"\bIV lactulose", "oral lactulose"),
    # The class took an article the drug does not: "therapy with an ACE inhibitor and an
    # erythropoietin-stimulating agent" becomes "...and epoetin alfa", not "an epoetin alfa".
    (r"\ban epoetin alfa\b", "epoetin alfa"),
    (r"\ban lisinopril\b", "lisinopril"),
)
# The highlight that names the class, and the drug it should quote.
AS_THE_HIGHLIGHT_NAMES_THE_DRUG: Tuple[Tuple[str, str], ...] = (
    ("Continue erythropoietin-stimulating agent supplementation and an ACE inhibitor if on "
     "established regimen",
     "Continue epoetin alfa and lisinopril if on established regimen"),
    ("IV lactulose", "oral lactulose"),
)

# Every name this pass reports a rewrite under. A cohort is written out only when one of these
# counted, so a repair added outside this tuple would be made and then thrown away.
AS_A_REWRITE_IS_REPORTED = ("an order brought onto the drug its class names",
                            "an order given a route the drug comes in",
                            "a passage naming a class where a drug belongs",
                            "a highlight naming a class where a drug belongs")
# The repairs that live in the profiles rather than the chart, and so gate that file's write.
AS_A_PROFILE_IS_REWRITTEN = (AS_A_REWRITE_IS_REPORTED[3],)

# The record whose class-named order becomes the drug, and the one whose route becomes oral.
IT_NAMES_A_CLASS = "PT000051"
IT_NAMES_A_ROUTE_THE_DRUG_LACKS = "PT000054"


def the_order_named(encounter: Dict[str, Any]) -> int:
    """Bring a class-named order onto the drug the rest of the corpus names, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were rewritten.
    """
    rewritten = 0
    for order in encounter.get("medications") or ():
        if THE_CLASS_ORDERED in str(order.get("drug_name") or "").lower():
            order.clear()
            order.update(AS_THE_DRUG_IS_ORDERED)
            rewritten += 1
    return rewritten


def the_route_corrected(encounter: Dict[str, Any]) -> int:
    """Give an order the route its drug actually comes in, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were rewritten.
    """
    rewritten = 0
    for order in encounter.get("medications") or ():
        if (THE_DRUG_WITH_NO_INFUSION in str(order.get("drug_name") or "").lower()
                and str(order.get("route") or "").lower() == A_ROUTE_IT_HAS_NO_FORM_FOR):
            order["route"] = AS_THE_ROUTE_READS
            rewritten += 1
    return rewritten


def as_the_prose_names_the_drug(written: str) -> str:
    """One passage with every class name replaced by the drug its own order holds.

    Args:
        written: The passage.

    Returns:
        The passage, unchanged where it names no class.
    """
    for pattern, instead in AS_THE_PROSE_NAMES_THE_DRUG:
        written = re.sub(pattern, instead, written, flags=re.I)
    return written


def every_passage_of(encounter: Dict[str, Any]) -> List[Tuple[Any, Any]]:
    """Every string a visit's note holds, as the container and key that hold it.

    Args:
        encounter: The visit.

    Returns:
        One pair per string, so a caller can write a correction back in place.
    """
    found: List[Tuple[Any, Any]] = []

    def walk(held: Any, key: Any, within: Any) -> None:
        if isinstance(held, str):
            found.append((within, key))
        elif isinstance(held, dict):
            for inner, value in held.items():
                walk(value, inner, held)
        elif isinstance(held, list):
            for position, value in enumerate(held):
                walk(value, position, held)

    walk((encounter.get("note") or {}).get("note") or {}, "note", encounter.get("note") or {})
    return found


def the_prose_named(encounter: Dict[str, Any]) -> int:
    """Put every passage of one visit onto the drug its orders name, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for container, key in every_passage_of(encounter):
        written = container[key]
        corrected = as_the_prose_names_the_drug(written)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_highlights_named(patient: Dict[str, Any]) -> int:
    """Put every medication highlight of one record onto the drug it means, in place.

    Args:
        patient: The profile, corrected in place.

    Returns:
        How many highlights changed.
    """
    changed = 0
    for planned in patient.get("expected_event_timeline") or ():
        highlights = (planned.get("key_highlights") or {}).get("medication_highlights")
        for position, line in enumerate(highlights or ()):
            for written, instead in AS_THE_HIGHLIGHT_NAMES_THE_DRUG:
                if str(line) == written:
                    highlights[position] = instead
                    changed += 1
    return changed


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Let one record's orders name a drug a pharmacy can dispense, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    mrn = str(patient.get("mrn_no"))
    if mrn not in (IT_NAMES_A_CLASS, IT_NAMES_A_ROUTE_THE_DRUG_LACKS):
        return counted
    for encounter in encounters:
        count(AS_A_REWRITE_IS_REPORTED[0], the_order_named(encounter))
        count(AS_A_REWRITE_IS_REPORTED[1], the_route_corrected(encounter))
        count(AS_A_REWRITE_IS_REPORTED[2], the_prose_named(encounter))
    count(AS_A_REWRITE_IS_REPORTED[3], the_highlights_named(patient))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's orders name drugs a pharmacy can dispense."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if dry_run:
        return counted
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED[:3]):
        write(DATA_DIR / emr_file, emr)
    if any(counted.get(name) for name in AS_A_PROFILE_IS_REWRITTEN):
        write(DATA_DIR / patients_file, patients)
    return counted


def main() -> None:
    """Name the drug an order is for, and give it a route the drug comes in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
