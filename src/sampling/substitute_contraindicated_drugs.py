"""
Swaps a drug the patient's own record rules out for the one that would be given instead.

Four combinations in this corpus are ones no prescriber would write. A non-selective beta-blocker in a
patient with asthma can close the airway it is not meant to touch. Tenofovir disoproxil in chronic
kidney disease of stage 3b or worse is the drug that takes the remaining function away. An aromatic
anti-epileptic given to somebody who has already had Stevens-Johnson syndrome invites it back. And
metformin in decompensated liver disease or end-stage kidney disease is the classic lactic acidosis.
All of them appear in visits written for an emergency, where the history sat outside the request.

The substitute is the drug the same visit would actually have used: hydralazine where the beta-blocker
was given intravenously to bring a pressure down, a cardioselective beta-blocker where it was an oral
maintenance order, abacavir with dolutegravir where the antiretroviral backbone has to leave the kidney
alone, levetiracetam where the anti-epileptic cannot have a benzene ring in it, and insulin where the
liver and the kidney rule out an oral agent. The note's own prose is rewritten with the order, so the
plan names the drug the chart holds.

Detection is the viewer's own rule rather than a second copy of it: what the checks flag is what this
corrects.

Usage:
    python src/sampling/substitute_contraindicated_drugs.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import clinical_rules as rules
import semantic_checks as checks

from sampling.paediatric_prescribing import Order, rewritten_plan
from schema.EMR import DosageUnit, Frequency

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

INTRAVENOUS = "intravenous"
ORAL = "oral"
# Brought a pressure down in the moment, where a beta-blocker cannot be used: hydralazine is what a
# district hospital reaches for, at the dose and schedule the withdrawn order was written on.
INSTEAD_OF_A_BETA_BLOCKER_BY_VEIN = ("hydralazine", 10.0)
# An oral beta-blocker still has a place in asthma, provided it only touches the heart.
INSTEAD_OF_A_BETA_BLOCKER_BY_MOUTH = ("bisoprolol", 5.0)
# The backbone that leaves the kidney alone, in place of tenofovir disoproxil.
INSTEAD_OF_TENOFOVIR = ("abacavir/lamivudine/dolutegravir", 600.0)
# The anti-epileptic with no benzene ring, which is why it does not cross-react after Stevens-Johnson.
INSTEAD_OF_AN_AROMATIC_ANTIEPILEPTIC = ("levetiracetam", 500.0)
# Glucose control where an oral agent cannot be used at all.
INSTEAD_OF_METFORMIN = ("insulin isophane", 10.0)
TWICE_DAILY = Frequency.TWICE_DAILY.value


def substitutions(record: checks.PatientRecord) -> Dict[int, Dict[str, Order]]:
    """The drug each visit of one patient should have been given, by event index.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        Event index to {drug name as ordered: the order that replaces it}.
    """
    wanted: Dict[int, Dict[str, Order]] = {}
    for finding in checks.check_drug_interactions(record, checks.CohortContext()):
        encounter = next((visit for visit in record.encounters if visit.node in finding.nodes), None)
        if encounter is None:
            continue
        for order in encounter.medications:
            replacement = _instead_of(order, finding.message)
            if replacement is not None:
                wanted.setdefault(encounter.index, {})[str(order.get("drug_name"))] = replacement
    return wanted


def _instead_of(order: Dict[str, Any], problem: str) -> Optional[Order]:
    """The order that replaces one contraindicated order, or `None` when it is not the culprit.

    Args:
        order: One medication order as recorded.
        problem: What the viewer said was wrong with the visit.

    Returns:
        The replacement order.
    """
    named = str(order.get("drug_name") or "")
    if "beta-blocker" in problem and rules.NON_SELECTIVE_BETA_BLOCKERS.search(named):
        by_vein = str(order.get("route") or "").lower() != ORAL
        drug, dose = INSTEAD_OF_A_BETA_BLOCKER_BY_VEIN if by_vein else INSTEAD_OF_A_BETA_BLOCKER_BY_MOUTH
        return _like(order, drug, dose, INTRAVENOUS if by_vein else ORAL)
    if "tenofovir" in problem and rules.TENOFOVIR_DISOPROXIL.search(named):
        drug, dose = INSTEAD_OF_TENOFOVIR
        return _like(order, drug, dose, ORAL, frequency=Frequency.ONCE_DAILY.value)
    if "aromatic antiepileptic" in problem and rules.AROMATIC_ANTIEPILEPTICS.search(named):
        drug, dose = INSTEAD_OF_AN_AROMATIC_ANTIEPILEPTIC
        return _like(order, drug, dose, ORAL, frequency=TWICE_DAILY)
    if "metformin" in problem and rules.METFORMIN.search(named):
        drug, dose = INSTEAD_OF_METFORMIN
        return _like(order, drug, dose, "subcutaneous", frequency=TWICE_DAILY)
    return None


def _like(order: Dict[str, Any], drug: str, dose: float, route: str,
          frequency: Optional[str] = None) -> Order:
    """The replacement written on the schedule the withdrawn order was written on."""
    return Order(drug_name=drug, dosage=dose, dosage_unit=DosageUnit.MG.value, route=route,
                 frequency=frequency or str(order.get("frequency") or Frequency.ONCE_DAILY.value),
                 duration=str(order.get("duration") or ""))


def apply_substitutions(events: List[Dict[str, Any]], wanted: Dict[int, Dict[str, Order]],
                        tally: Counter) -> int:
    """Swap every contraindicated order of one patient, in the chart and in the note.

    Args:
        events: The patient's encounters, corrected in place.
        wanted: Event index to {drug name as ordered: the order that replaces it}.
        tally: Counter of what was swapped, updated in place.

    Returns:
        How many orders were swapped.
    """
    changed = 0
    for event in events:
        replacements = wanted.get(event["metadata"]["event_index"])
        if not replacements:
            continue
        for order in event.get("medications") or []:
            replacement = replacements.get(str(order.get("drug_name")))
            if replacement is None:
                continue
            withdrawn = Order(str(order.get("drug_name")), float(order.get("dosage") or 0),
                              str(order.get("dosage_unit") or ""), str(order.get("route") or ""),
                              str(order.get("frequency") or ""), str(order.get("duration") or ""))
            order.update({"drug_name": replacement.drug_name, "dosage": replacement.dosage,
                          "dosage_unit": replacement.dosage_unit, "route": replacement.route,
                          "frequency": replacement.frequency, "duration": replacement.duration})
            _rewrite_the_plan(event, withdrawn, replacement)
            tally[f"{withdrawn.drug_name} replaced by {replacement.drug_name}"] += 1
            changed += 1
    return changed


def _rewrite_the_plan(event: Dict[str, Any], withdrawn: Order, replacement: Order) -> None:
    """Rewrite every sentence of the note that names the withdrawn drug."""
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if isinstance(written, str):
            note[field] = rewritten_plan(written, withdrawn, replacement)


def substitute_cohort(cohort: str, dry_run: bool) -> Counter:
    """Swap every contraindicated order in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was swapped.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        record = checks.build_record(patient, events, {})
        apply_substitutions(events, substitutions(record), tally)
    if not dry_run:
        (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    """Swaps the drugs the patients' own records rule out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORT_FILES, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    names = tuple(COHORT_FILES) if arguments.cohort == "both" else (arguments.cohort,)
    for name in names:
        tally = substitute_cohort(name, arguments.dry_run)
        print(f"{name}: {sum(tally.values())} orders swapped")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
