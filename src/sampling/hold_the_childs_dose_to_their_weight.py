"""
Brings a child's prescription back to the dose their own weight allows.

Six prescriptions across six children are adult doses written into a paediatric record. A 7-year-old
weighing 20.2 kg is given vancomycin 1200 mg every six hours, which is 237 mg/kg/day against a usual
60; a two-month-old of 4.6 kg is given amoxicillin 250 mg twice daily; a 12-year-old of 43 kg gets
metronidazole 800 mg three times daily. Three more children of 17 to 21 kg are on the adult
single-tablet antiretroviral, which is a fixed dose licensed from 30 kg and cannot be halved.

A weight-based dose is arithmetic, so each one is recomputed from the weight the record already
holds and rounded down to a figure a ward can actually measure. The fixed-dose tablet has a
paediatric form -- the dispersible abacavir/lamivudine/dolutegravir, dosed by weight band -- and
that is what replaces it, in the prescription and in the prose that repeats it.

Usage:
    python src/sampling/hold_the_childs_dose_to_their_weight.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

A_CHILD_IS_UNDER = 16.0
A_DOSE_IN_MILLIGRAMS = re.compile(r"^mg$", re.I)

class PerKilogram(NamedTuple):
    """What a child takes of one drug, in milligrams per kilogram per dose.

    The usual figure is what a corrected prescription is computed from; the ceiling is what makes
    one wrong in the first place.
    """

    usual: float
    ceiling: float


THE_DOSE_A_CHILD_TAKES: Dict[str, PerKilogram] = {
    "vancomycin": PerKilogram(15.0, 20.0),
    "gentamicin": PerKilogram(7.0, 8.0),
    "amikacin": PerKilogram(15.0, 18.0),
    "paracetamol": PerKilogram(15.0, 20.0),
    "ibuprofen": PerKilogram(10.0, 12.0),
    "amoxicillin": PerKilogram(25.0, 35.0),
    "ceftriaxone": PerKilogram(80.0, 110.0),
    "metronidazole": PerKilogram(7.5, 12.0),
    "azithromycin": PerKilogram(10.0, 15.0),
    "furosemide": PerKilogram(1.0, 3.0),
    "morphine": PerKilogram(0.2, 0.3),
    "prednisolone": PerKilogram(1.0, 2.5),
}
# A prescription is only wrong when it is clear of the ceiling, because a ward rounds to the tablet
# it has and a dose a little over the book is not a mistake.
A_CEILING_IS_CLEARED_BY = 1.4
# The figures a ward can measure: milligrams below a hundred go in fives, and above it in
# twenty-fives, which is what every syringe and scored tablet in the formulary allows.
A_SMALL_DOSE_STEPS_BY = 5.0
A_LARGE_DOSE_STEPS_BY = 25.0
A_DOSE_IS_SMALL_UNDER = 100.0

# The adult single-tablet regimen, which is a fixed dose and so cannot be given to a small child.
AN_ADULT_FIXED_DOSE_TABLET = re.compile(
    r"\b(?:tenofovir/lamivudine/dolutegravir|TLD|efavirenz/lamivudine(?:/tenofovir)?|"
    r"dolutegravir/lamivudine|abacavir/lamivudine/dolutegravir)\b(?![^.]{0,20}dispersible)", re.I)
AN_ADULT_TABLET_IS_LICENSED_FROM_KG = 30.0
# The paediatric form of the same three drugs, and how many of its tablets each weight band takes.
A_PAEDIATRIC_TABLET = "abacavir/lamivudine/dolutegravir 60/30/5 mg dispersible"
THE_TABLETS_EACH_BAND_TAKES: Tuple[Tuple[float, float], ...] = (
    (6.0, 2.0), (10.0, 3.0), (14.0, 4.0), (20.0, 5.0), (AN_ADULT_TABLET_IS_LICENSED_FROM_KG, 6.0),
)
A_TABLET = "tablet"


def _medications_of(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What one visit prescribed."""
    return encounter.get("medications") or []


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which repeat the prescription in prose."""
    return (encounter.get("note") or {}).get("note") or {}


def the_dose_for(drug: str) -> Optional[PerKilogram]:
    """What a child takes of one drug, per kilogram per dose, or `None` for a drug not dosed so."""
    bare = drug.strip().lower()
    return next((dose for name, dose in THE_DOSE_A_CHILD_TAKES.items() if bare.startswith(name)), None)


def as_a_ward_can_measure(milligrams: float) -> float:
    """One dose rounded down to a figure a syringe or a scored tablet can deliver."""
    step = A_SMALL_DOSE_STEPS_BY if milligrams < A_DOSE_IS_SMALL_UNDER else A_LARGE_DOSE_STEPS_BY
    return max(step, step * int(milligrams / step))


def the_tablets_at(weight: float) -> float:
    """How many paediatric dispersible tablets a child of this weight takes each day."""
    return next((tablets for upper, tablets in THE_TABLETS_EACH_BAND_TAKES if weight < upper),
                THE_TABLETS_EACH_BAND_TAKES[-1][1])


def _is_over_the_ceiling(order: Dict[str, Any], weight: float) -> Optional[float]:
    """The dose this child should have been given, where the one prescribed is clear of the ceiling."""
    dose = the_dose_for(str(order.get("drug_name") or ""))
    given = order.get("dosage")
    if dose is None or not isinstance(given, (int, float)):
        return None
    if not A_DOSE_IN_MILLIGRAMS.match(str(order.get("dosage_unit") or "")):
        return None
    usual, ceiling = dose
    if float(given) <= ceiling * weight * A_CEILING_IS_CLEARED_BY:
        return None
    return as_a_ward_can_measure(usual * weight)


def _dose_restated(encounter: Dict[str, Any], drug: str, was: float, now: float) -> int:
    """Say in the prose what the prescription now says, in place.

    The space between the figure and its unit is whatever the note's typography used, which in this
    corpus is often a narrow no-break space rather than an ordinary one.

    Args:
        encounter: The visit whose prose repeats the prescription.
        drug: The drug as the prescription names it.
        was: The dose in milligrams the prose still gives.
        now: The dose it should give.

    Returns:
        How many passages were restated.
    """
    written_as = re.compile(rf"({re.escape(drug)}\s+){was:g}(\s*)mg", re.I)
    rewritten = 0
    for section, written in _notes_of(encounter).items():
        if not isinstance(written, str):
            continue
        settled = written_as.sub(lambda found: f"{found.group(1)}{now:g}{found.group(2)}mg", written)
        if settled != written:
            _notes_of(encounter)[section] = settled
            rewritten += 1
    return rewritten


def doses_held(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Bring every prescription back to the dose this child's weight allows, in place.

    Args:
        patient: The child, read for their age and weight.
        encounters: Their visits.

    Returns:
        What was changed, by kind.
    """
    age, weight = patient.get("age"), patient.get("weight_kg")
    if not isinstance(age, (int, float)) or not isinstance(weight, (int, float)):
        return {}
    if not 0 < float(age) < A_CHILD_IS_UNDER or float(weight) <= 0:
        return {}
    done = {"doses recomputed": 0, "adult tablets replaced": 0, "passages restated": 0}
    for encounter in encounters:
        for order in _medications_of(encounter):
            wanted = _is_over_the_ceiling(order, float(weight))
            if wanted is not None:
                done["passages restated"] += _dose_restated(
                    encounter, str(order["drug_name"]), float(order["dosage"]), wanted)
                order["dosage"] = wanted
                done["doses recomputed"] += 1
            elif _is_an_adult_tablet_in_a_small_child(order, float(weight)):
                done["passages restated"] += _as_the_paediatric_tablet(encounter, order, float(weight))
                done["adult tablets replaced"] += 1
    return done


def _is_an_adult_tablet_in_a_small_child(order: Dict[str, Any], weight: float) -> bool:
    """Whether a prescription is the adult fixed-dose tablet in a child too light for it."""
    return bool(AN_ADULT_FIXED_DOSE_TABLET.search(str(order.get("drug_name") or ""))
                and weight < AN_ADULT_TABLET_IS_LICENSED_FROM_KG)


def _as_the_paediatric_tablet(encounter: Dict[str, Any], order: Dict[str, Any], weight: float) -> int:
    """Put the paediatric dispersible tablet in place of the adult one, in place.

    Args:
        encounter: The visit the prescription belongs to.
        order: The prescription.
        weight: What the child weighs.

    Returns:
        How many passages of prose were restated.
    """
    order["drug_name"] = A_PAEDIATRIC_TABLET
    order["dosage"] = the_tablets_at(weight)
    order["dosage_unit"] = A_TABLET
    rewritten = 0
    for section, written in _notes_of(encounter).items():
        if not isinstance(written, str):
            continue
        settled = AN_ADULT_FIXED_DOSE_TABLET.sub(A_PAEDIATRIC_TABLET, written)
        if settled != written:
            _notes_of(encounter)[section] = settled
            rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Hold one cohort's paediatric prescriptions to the children's own weights."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally = {"children": 0, "doses recomputed": 0, "adult tablets replaced": 0, "passages restated": 0}
    for patient in patients:
        done = doses_held(patient, emr.get(patient["mrn_no"]) or [])
        if not done or not any(done.values()):
            continue
        tally["children"] += 1
        for key, count in done.items():
            tally[key] += count
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Let every child's dose follow the weight their own record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
