"""Give a major burn the fluid its own note's formula asks for.

Twenty-three visits code a burn at Severe or Life Threatening with a stated burnt area, and
**every one of them names the Parkland formula in its own note or in the duration field of the
order itself** -- "Parkland formula for 24 hours" on eleven, "per Parkland formula" on eight. The
orders contradict it. Parkland is 4 mL per kilogram per per-cent of body surface over 24 hours,
half in the first eight; PT000205 weighs 96 kg with 30 % burnt, so it asks for 11,520 mL, and the
record orders a litre every eight hours. EV000011 is ordered 500 mL as needed against 5,952.

Twenty-one of the twenty-three fall below **2 mL/kg/%TBSA**, the modified Brooke coefficient that
the American Burn Association treats as the lower of the two acceptable limits, and four fall below
one. Those twenty-one are rewritten to the formula their own record cites. The two already inside
the range are left: PT000585 is at 3.0 and EV000016 at 2.6, and a figure within the accepted band
is a clinical choice rather than an error.

The record settles the target in more than the formula's name. One narrative states the arithmetic
outright -- "Ringer's lactate was commenced at 4 mL kg per %TBSA over 24 h (approximately 9,200
mL)" -- beside an order for three litres, so only the order was ever out of step.

What this leaves. Days two onward of the fluid chart are a taper the formula does not govern, and
the sentences narrating them -- "iv fluids weaned to 1 L/24 h", "fluid balance +820 mL" -- keep
their own figures. Only the first day follows the order, which is the day Parkland is about.

A paediatric burn takes maintenance fluid on top of the formula, which this pass does not compute:
for the two patients under sixteen the Parkland volume is a floor rather than the whole
prescription, and writing it is a strict improvement on what is there.

Usage:
    python src/sampling/let_a_burn_be_resuscitated_by_its_own_formula.py [--dry-run]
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
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

A_BURN = "burn"
GRAVELY_BURNT = ("Severe", "Life Threatening")
A_CRYSTALLOID = ("ringer", "saline", "hartmann", "plasma-lyte")
# Parkland: 4 mL per kilogram per per-cent of body surface over 24 hours, half in the first eight.
PARKLAND = 4.0
THE_FIRST_EIGHT_HOURS = 0.5
# The modified Brooke coefficient, the lower of the two limits the ABA treats as acceptable. A
# record already at or above it has made a clinical choice, not an error.
A_COEFFICIENT_WORTH_LEAVING = 2.0
# How many doses of each schedule reach the patient in a day, for reading what is ordered now.
A_DAY_HOLDS = {"every 8 hours": 3.0, "every 6 hours": 4.0, "every 4 hours": 6.0,
               "three times daily": 3.0, "four times daily": 4.0, "twice daily": 2.0}
A_SINGLE_RUN = 1.0
A_TBSA_STATED = re.compile(r"(\d{1,2}(?:\.\d)?)\s*%\s*(?:total body surface|TBSA)", re.I)
# Parkland governs the first twenty-four hours, so only the chart's first day follows the order.
# Days two onward are a taper the formula says nothing about, and they are left as they are.
THE_FIRST_DAY = 1
# What a fluid balance is: everything in, less everything out. A blank column is nought, which is
# how 1,834 of the corpus's rows compute theirs.
AS_A_BALANCE_IS_MADE = ("oral_intake_ml", "intravenous_intake_ml", "urine_output_ml",
                        "other_losses_ml")
AS_A_VOLUME_IS_WRITTEN = "mL"
THE_FORMULA_NAMED = "Parkland formula"


class APhase(NamedTuple):
    """One half of a Parkland resuscitation: how much fluid, over which window."""

    millilitres: float
    window: str

    @property
    def duration(self) -> str:
        """The window as the order's own duration field states it."""
        return f"{self.window} ({THE_FORMULA_NAMED})"


def the_burnt_area(encounter: Dict[str, Any]) -> Optional[float]:
    """The per-cent of body surface a visit records as burnt.

    Args:
        encounter: The visit, read for its diagnoses and its note.

    Returns:
        That per-cent, or `None` where the visit states none.
    """
    said = " | ".join(str(one.get("name")) for one in encounter["metadata"].get("diagnoses") or ())
    said += " " + " ".join(str(one) for one in
                           ((encounter.get("note") or {}).get("note") or {}).values()
                           if isinstance(one, str))
    found = A_TBSA_STATED.search(said)
    return float(found.group(1)) if found else None


def it_is_a_major_burn(encounter: Dict[str, Any]) -> bool:
    """Whether a visit is a burn grave enough to need formula-led resuscitation.

    Args:
        encounter: The visit.

    Returns:
        Whether it is.
    """
    named = " | ".join(str(one.get("name"))
                       for one in encounter["metadata"].get("diagnoses") or ()).lower()
    return A_BURN in named and encounter["metadata"].get("severity") in GRAVELY_BURNT


def the_crystalloid_orders(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every intravenous crystalloid a visit orders by volume.

    Args:
        encounter: The visit.

    Returns:
        Those orders.
    """
    return [one for one in encounter.get("medications") or ()
            if any(word in str(one.get("drug_name", "")).lower() for word in A_CRYSTALLOID)
            and str(one.get("dosage_unit")) == AS_A_VOLUME_IS_WRITTEN]


def the_volume_ordered(encounter: Dict[str, Any]) -> float:
    """How much crystalloid a visit's orders deliver in a day.

    Args:
        encounter: The visit.

    Returns:
        That volume in millilitres.
    """
    return sum((one.get("dosage") or 0.0)
               * A_DAY_HOLDS.get(str(one.get("frequency")), A_SINGLE_RUN)
               for one in the_crystalloid_orders(encounter))


def the_formula_asks_for(weight_kg: float, burnt: float) -> float:
    """The millilitres Parkland prescribes over the first 24 hours.

    Args:
        weight_kg: The patient's weight.
        burnt: The per-cent of body surface burnt.

    Returns:
        That volume in millilitres.
    """
    return PARKLAND * weight_kg * burnt


def the_phases_of(volume: float) -> Tuple[APhase, APhase]:
    """Parkland's two halves, the first over eight hours and the second over sixteen.

    Args:
        volume: The millilitres the formula prescribes over 24 hours.

    Returns:
        The two phases.
    """
    half = round(volume * THE_FIRST_EIGHT_HOURS)
    return (APhase(half, "over the first 8 hours"),
            APhase(volume - half, "over the next 16 hours"))


def as_an_order_reads(name: str, phase: APhase) -> Dict[str, Any]:
    """One phase written as the corpus writes a medication order.

    Args:
        name: The crystalloid's name, taken from the order being replaced.
        phase: The volume and the window it runs over.

    Returns:
        The order.
    """
    return {"drug_name": name, "dosage": float(round(phase.millilitres)),
            "dosage_unit": AS_A_VOLUME_IS_WRITTEN, "route": "intravenous",
            "frequency": "continuous infusion", "duration": phase.duration,
            "adherence_status_verified": True}


def the_resuscitation_set(encounter: Dict[str, Any], weight_kg: float, burnt: float) -> int:
    """Write the formula's two phases in place of the crystalloid orders, in place.

    Args:
        encounter: The visit, corrected in place.
        weight_kg: The patient's weight.
        burnt: The per-cent of body surface burnt.

    Returns:
        How many orders were written, or nought where the visit is already inside the band.
    """
    standing = the_crystalloid_orders(encounter)
    if not standing:
        return 0
    name = str(standing[0].get("drug_name"))
    wanted = the_formula_asks_for(weight_kg, burnt)
    orders = encounter["medications"]
    for one in standing:
        orders.remove(one)
    written = [as_an_order_reads(name, phase) for phase in the_phases_of(wanted)]
    orders.extend(written)
    return len(written)


def it_is_already_in_the_band(encounter: Dict[str, Any], weight_kg: float, burnt: float) -> bool:
    """Whether what a visit already orders sits inside the accepted coefficient range.

    Args:
        encounter: The visit.
        weight_kg: The patient's weight.
        burnt: The per-cent of body surface burnt.

    Returns:
        Whether it does, in which case the figure is a clinical choice and stays.
    """
    if not weight_kg or not burnt:
        return True
    return the_volume_ordered(encounter) / (weight_kg * burnt) >= A_COEFFICIENT_WORTH_LEAVING


def the_first_days_balance_recomputed(encounter: Dict[str, Any], volume: float) -> int:
    """Give the chart's first day the fluid the order now runs, and recompute its balance, in place.

    The balance is arithmetic on the four columns beside it, so it is recomputed rather than
    adjusted: raising the intravenous column and leaving the losses alone is what the figures say.
    A strongly positive first day is what a major burn's resuscitation looks like, and the corpus's
    own rows say so -- "Resuscitation phase, fluid excess expected."

    Args:
        encounter: The visit, whose chart is corrected in place.
        volume: The millilitres the formula prescribes over the first 24 hours.

    Returns:
        How many rows moved.
    """
    for row in encounter.get("fluid_balance") or ():
        if row.get("day") != THE_FIRST_DAY:
            continue
        if row.get("intravenous_intake_ml") == round(volume):
            return 0
        row["intravenous_intake_ml"] = round(volume)
        held = [row.get(column) or 0 for column in AS_A_BALANCE_IS_MADE]
        row["balance_ml"] = held[0] + held[1] - held[2] - held[3]
        return 1
    return 0


def the_prose_restated(encounter: Dict[str, Any], was: float, phases: Tuple[APhase, APhase]) -> int:
    """Rewrite each sentence quoting the volume that has been replaced, in place.

    Args:
        encounter: The visit, whose note is corrected in place.
        was: The volume the old order carried, as the prose quotes it.
        phases: The two phases now ordered.

    Returns:
        How many passages were rewritten.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    said = re.compile(rf"{was:g}\s*m[Ll]\s*(?:\w+\s+){{0,2}}?"
                      rf"(?:q\s*8\s*h|every\s*8\s*hours)", re.I)
    instead = (f"{phases[0].millilitres:g} mL over the first 8 hours then "
               f"{phases[1].millilitres:g} mL over the next 16 hours")
    moved = 0
    for field, value in tuple(note.items()):
        if not isinstance(value, str):
            continue
        written, took = said.subn(instead, value)
        if took:
            note[field] = written
            moved += took
    return moved


def the_window_of(order: Dict[str, Any]) -> str:
    """The window an order runs over, without the formula's name after it.

    Args:
        order: The medication order.

    Returns:
        That window, or the empty string where the duration names none.
    """
    said = str(order.get("duration") or "")
    return said.split(f" ({THE_FORMULA_NAMED})")[0] if THE_FORMULA_NAMED in said else ""


def the_highlights_rebuilt(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Read a visit's crystalloid orders back into its timeline highlights, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounter: The visit, read but not changed.

    Returns:
        Whether the highlights moved.
    """
    index = encounter["metadata"].get("event_index")
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != index:
            continue
        said = entry.setdefault("key_highlights", {}).setdefault("medication_highlights", [])
        kept = [one for one in said
                if not any(word in one.lower() for word in A_CRYSTALLOID)]
        # The two phases carry the same volume, so the window is what tells them apart. A highlight
        # elaborating its order denies nothing, which is what lets the window sit after the
        # schedule the order runs on.
        wanted = kept + [f"{one['drug_name']} {int(one['dosage'])} {one['dosage_unit']}"
                         f" {one['frequency']} {the_window_of(one)}".rstrip()
                         for one in the_crystalloid_orders(encounter)]
        if said == wanted:
            return False
        entry["key_highlights"]["medication_highlights"] = wanted
        return True
    return False


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Resuscitate one patient's major burns by the formula their record names, in place.

    Args:
        patient: The patient, whose timeline follows the orders.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for encounter in encounters:
        if not it_is_a_major_burn(encounter):
            continue
        burnt = the_burnt_area(encounter)
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        if not burnt or not weight:
            count("a major burn stating no area or weight, left alone", 1)
            continue
        if it_is_already_in_the_band(encounter, weight, burnt):
            count("a burn already inside the accepted band, left alone", 1)
            continue
        standing = the_crystalloid_orders(encounter)
        was = (standing[0].get("dosage") or 0.0) if standing else 0.0
        phases = the_phases_of(the_formula_asks_for(weight, burnt))
        count("an order written to the formula the record names",
              the_resuscitation_set(encounter, weight, burnt))
        count("a passage restating the volume", the_prose_restated(encounter, was, phases))
        count("a first day of the chart following the order",
              the_first_days_balance_recomputed(encounter, the_formula_asks_for(weight, burnt)))
        count("a timeline highlight reading the orders back",
              int(the_highlights_rebuilt(patient, encounter)))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Resuscitate one cohort's major burns."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted.get("an order written to the formula the record names") and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return counted


def main() -> None:
    """Give every major burn the fluid its own formula asks for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
