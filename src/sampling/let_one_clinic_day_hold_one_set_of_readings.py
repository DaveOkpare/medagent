"""Make the three notes written on one clinic day agree about that day.

PT000099 attended once fourteen days before the corpus's present and came away with three
problem-focused notes: hypertension, type 2 diabetes and dyslipidaemia. Each was written as though it
were the only visit, so the day holds three blood pressures (158/92, 138/84 and 119/76), three random
glucoses (6.0, 13.8 and 5.5 mmol/L), three fasting lipid profiles that disagree about HDL by more
than a millimole, and three antihypertensive regimens, one of which is the regimen the hypertension
note decided to start that morning.

The three notes are dated to consecutive days, not to one, since three single-problem clinics on one
calendar day is less of a record than three on neighbouring ones. So each review keeps a blood pressure
of its own (the same uncontrolled pressure, read on three days), while the temperature, the weight, the
glucose, the lipid profile and the regimen are one set. The lipid profile is the one the HDL floor of
`let_a_panel_agree_with_its_own_arithmetic` left, which is what a re-run must not undo.

One attendance has one set of readings and one regimen. The hypertension note is taken as the
authority on the blood pressure, because it records two readings and acts on them; the diabetes note
on the glucose, because it ordered the HbA1c beside it; and the lipid profile is the one the
hypertension note's panel holds. The three notes then quote those figures and nothing else.

Usage:
    python src/sampling/let_one_clinic_day_hold_one_set_of_readings.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import corpus_files
from data.corpus_files import read
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"

# The one clinic day, and the visits written about it.
THE_PATIENT = "PT000099"
THE_SAME_ATTENDANCE: Tuple[int, ...] = (3, 4, 5)

# What that attendance measured. The hypertension note recorded the pressure twice and acted on it;
# the diabetes note ordered the HbA1c that the glucose belongs beside.
AS_THE_DAY_MEASURED: Dict[str, Any] = {"PR": 78, "Temp_celsius": 36.8, "RR": 16,
                                       "oxygen_saturation_pct": 98, "weight_kg": 77.0,
                                       "height_cm": 157.1}
# Each review's own reading of a pressure that is uncontrolled at all three.
AS_EACH_REVIEW_MEASURED_THE_PRESSURE: Dict[int, str] = {3: "158/92", 4: "156/94", 5: "152/90"}
A_RANDOM_GLUCOSE = "13.8 mmol/L"
AS_THE_LIPIDS_RAN: Dict[str, str] = {
    "total cholesterol": "6.3 mmol/L",
    "low-density lipoprotein cholesterol": "3.8 mmol/L",
    "ldl cholesterol": "3.8 mmol/L",
    "high-density lipoprotein cholesterol": "1.0 mmol/L",
    "hdl cholesterol": "1.0 mmol/L",
    "triglycerides": "3.6 mmol/L",
    "non-hdl cholesterol": "5.3 mmol/L",
}

# The regimen she left on, which is what the hypertension note started that morning.
AS_SHE_IS_PRESCRIBED: Dict[str, float] = {"amlodipine": 10.0, "hydrochlorothiazide": 25.0,
                                          "atorvastatin": 20.0, "metformin": 1000.0}

# The sentences that only made sense while each note thought it was the day's only visit.
AS_THE_NOTES_SHOULD_READ: Dict[int, Tuple[Tuple[str, str, str], ...]] = {
    3: (("plan", "1. Add hydrochlorothiazide 25 mg oral once daily to current amlodipine 10 mg daily.",
         "1. Increase amlodipine to 10 mg oral once daily and add hydrochlorothiazide 25 mg oral "
         "once daily."),),
    4: (("objective", "Vitals within normal limits for her age: BP 138/84 mmHg",
         "BP 158/92 mmHg, raised and addressed at today's hypertension review"),
        ("assessment", "Hypertension appears controlled on current regimen.",
         "Hypertension is uncontrolled at 158/92 mmHg and her antihypertensive therapy has been "
         "intensified at today's hypertension review."),
        ("assessment", "Dyslipidaemia persists despite statin therapy.",
         "Dyslipidaemia persists on atorvastatin 20 mg daily, with a total cholesterol of "
         "6.3 mmol/L and triglycerides of 3.6 mmol/L today."),
        ("objective", "SpO2 97% on room air", "SpO2 98% on room air"),
        ("objective", "LDL 5.2 mmol/L, HDL 1.7 mmol/L, triglycerides 5.2 mmol/L",
         "LDL 3.8 mmol/L, HDL 1.0 mmol/L, triglycerides 3.6 mmol/L"),
        ("plan", "2. Continue atorvastatin 40 mg PO daily.", "2. Continue atorvastatin 20 mg PO daily."),
        ("plan", "3. Continue amlodipine 5 mg PO daily and hydrochlorothiazide 12.5 mg PO daily.",
         "3. Antihypertensive therapy as revised at today's hypertension review: amlodipine 10 mg "
         "PO daily with hydrochlorothiazide 25 mg PO daily.")),
    5: (("objective", "Temp 36.9 \u00b0C", "Temp 36.8 \u00b0C"),
        ("assessment", "persistent elevation of total cholesterol (6.5 mmol/L), LDL (4.5 mmol/L), "
         "low HDL (1.6 mmol/L) and triglycerides (4.0 mmol/L) despite current atorvastatin 20 mg "
         "daily.",
         "persistent elevation of total cholesterol (6.3 mmol/L), LDL (4.3 mmol/L), low HDL "
         "(0.5 mmol/L) and triglycerides (3.6 mmol/L) despite current atorvastatin 20 mg daily."),
        ("assessment", "3. Type 2 diabetes mellitus – random glucose 4.0 mmol/L within target; "
         "glycaemic control appears stable.",
         "3. Type 2 diabetes mellitus – random glucose 13.8 mmol/L and HbA1c 8.7 % at today's "
         "diabetes review, both above target; metformin continues and the regimen is being "
         "reassessed there."),
        ("plan", "a. Maintain current antihypertensive therapy (not changed at this visit).",
         "a. Antihypertensive therapy as revised at today's hypertension review; no further change "
         "here.")),
}


def the_readings_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's observations on the day's own readings, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many observations changed.
    """
    vitals = encounter.get("vitals") or {}
    readings = {**AS_THE_DAY_MEASURED,
                "BP": AS_EACH_REVIEW_MEASURED_THE_PRESSURE[encounter["metadata"]["event_index"]]}
    changed = 0
    for field, reading in readings.items():
        if field in vitals and vitals[field] != reading:
            vitals[field] = reading
            changed += 1
    return changed


def the_panels_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's lipid profile and random glucose on the day's own results, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many metrics changed.
    """
    changed = 0
    for panel in encounter.get("lab_results") or ():
        named = str(panel.get("panel_name") or "").lower()
        for metric in panel.get("metrics") or ():
            observed = AS_THE_LIPIDS_RAN.get(str(metric.get("name") or "").lower()) if "lipid" in named \
                else A_RANDOM_GLUCOSE if "random blood glucose" in named else None
            if observed and metric.get("observed_value") != observed:
                metric["observed_value"] = observed
                metric["is_abnormal"] = True
                changed += 1
    return changed


def the_orders_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's doses on the regimen she left the day with, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for order in encounter.get("medications") or ():
        dose = AS_SHE_IS_PRESCRIBED.get(str(order.get("drug_name") or "").lower())
        if dose is not None and order.get("dosage") != dose:
            order["dosage"] = dose
            changed += 1
    return changed


def the_prose_settled(encounter: Dict[str, Any], readings: Sequence[Tuple[str, str, str]]) -> int:
    """Rewrite the sentences that only held while the note stood alone, in place.

    Args:
        encounter: The visit, corrected in place.
        readings: Field, passage and replacement, in the order to apply them.

    Returns:
        How many fields changed.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, was, instead in readings:
        written = body.get(field)
        if not isinstance(written, str):
            continue
        settled = the_passage_settled(written, was, instead)
        if settled != written:
            body[field] = settled
            changed += 1
    return changed


def the_attendance_settled(dry_run: bool) -> Dict[str, int]:
    """Make the three notes of one clinic day agree about it.

    Args:
        dry_run: Report what would change without writing.

    Returns:
        A count of what moved, by what moved.
    """
    path = DATA_DIR / "emr.json"
    emr = read(path)
    moved = {"an observation brought to the day's reading": 0,
             "a lab metric brought to the day's result": 0,
             "a dose brought to the day's regimen": 0,
             "a sentence rewritten for the day it is on": 0}
    for encounter in emr.get(THE_PATIENT) or ():
        event = encounter["metadata"]["event_index"]
        if event not in THE_SAME_ATTENDANCE:
            continue
        moved["an observation brought to the day's reading"] += the_readings_settled(encounter)
        moved["a lab metric brought to the day's result"] += the_panels_settled(encounter)
        moved["a dose brought to the day's regimen"] += the_orders_settled(encounter)
        moved["a sentence rewritten for the day it is on"] += the_prose_settled(
            encounter, AS_THE_NOTES_SHOULD_READ.get(event) or ())
    counted = {reason: how_many for reason, how_many in moved.items() if how_many}
    if counted and not dry_run:
        corpus_files.write(path, emr)
    return counted


def main() -> None:
    """Let one clinic day hold one set of readings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    args = parser.parse_args()
    print(json.dumps(the_attendance_settled(args.dry_run), indent=1))


if __name__ == "__main__":
    main()
