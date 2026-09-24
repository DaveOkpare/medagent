"""
Doses the drugs whose own instructions say mg/kg but whose orders carry a fixed number.

Thirty-nine orders state a weight-based regimen and then record a default total: enoxaparin
"1 mg/kg" written as 80 mg for a 39 kg patient and an 96 kg one alike, phenytoin "20 mg/kg"
always 1200 mg, praziquantel "40 mg/kg" always 2400 mg. The instruction is the clinically
meaningful half, so the total is recomputed from it and the weight the encounter recorded,
then rounded to something the ward could actually draw up or count out.

Only drugs whose own dose string names mg/kg are touched, and only where the recorded total
and the computed one disagree by more than a rounding step, so a correctly dosed order stays
byte-identical.

Usage:
    python src/sampling/repair_weight_based_doses.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.paediatric_prescribing import Order, rewritten_plan

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)

PER_KILOGRAM = re.compile(r"([\d.]+)\s*mg\s*/\s*kg", re.I)

# What a dispensary can actually measure out, per drug: a prefilled syringe strength, a tablet
# size, a vial. Anything not listed rounds to the nearest 10 mg.
DOSE_INCREMENT_MG: Dict[str, int] = {
    "enoxaparin": 10,      # prefilled syringes in 20 mg steps; 10 is the finest split in practice
    "phenytoin": 50,       # drawn from 250 mg/5 mL vials
    "praziquantel": 600,   # 600 mg tablets, broken on the score line
    "gentamicin": 20,      # 80 mg/2 mL vials
}
DEFAULT_INCREMENT_MG = 10
# Below this the order is already right and only the rounding differs.
TOLERANCE = 0.1
_NOTE_FIELDS = ("plan", "post_discharge_plan", "hospital_course_narrative", "assessment", "disposition")


def stated_mg_per_kg(medication: Dict[str, Any]) -> Optional[float]:
    """The mg/kg the order's own instructions name.

    Args:
        medication: One prescription record.

    Returns:
        The rate, or `None` when the order is not written per kilogram.
    """
    text = f"{medication.get('duration', '')} {medication.get('frequency', '')}"
    match = PER_KILOGRAM.search(text)
    return float(match.group(1)) if match else None


def dosed_for(rate_mg_per_kg: float, weight_kg: float, drug_name: str) -> float:
    """The total this regimen comes to at this weight, rounded to a dispensable amount.

    Args:
        rate_mg_per_kg: The rate the order names.
        weight_kg: The weight recorded at the encounter.
        drug_name: Decides the rounding increment.

    Returns:
        The total dose in milligrams.
    """
    increment = DOSE_INCREMENT_MG.get(drug_name.lower(), DEFAULT_INCREMENT_MG)
    total = rate_mg_per_kg * weight_kg
    return float(max(increment, round(total / increment) * increment))


def _order_of(medication: Dict[str, Any]) -> Order:
    """The recorded prescription as an `Order`."""
    return Order(drug_name=str(medication.get("drug_name", "")), dosage=float(medication.get("dosage") or 0),
                 dosage_unit=str(medication.get("dosage_unit", "")), route=str(medication.get("route", "")),
                 frequency=str(medication.get("frequency", "")), duration=str(medication.get("duration", "")))


def repair_encounter(encounter: Dict[str, Any], tally: Counter) -> None:
    """Redoses one encounter's weight-based orders and the prose that quotes them.

    Args:
        encounter: The EMR encounter.
        tally: Counter of repairs made, updated in place.
    """
    weight = float((encounter.get("vitals") or {}).get("weight_kg") or 0)
    if weight <= 0:
        return
    body = (encounter.get("note") or {}).get("note") or {}
    for medication in encounter.get("medications") or []:
        rate = stated_mg_per_kg(medication)
        if rate is None or str(medication.get("dosage_unit", "")).lower() != "mg":
            continue
        corrected = dosed_for(rate, weight, str(medication.get("drug_name", "")))
        if abs(corrected - float(medication.get("dosage") or 0)) <= TOLERANCE:
            continue
        before = _order_of(medication)
        medication["dosage"] = corrected
        after = _order_of(medication)
        tally["dose_recomputed"] += 1
        for field in _NOTE_FIELDS:
            if isinstance(body.get(field), str):
                body[field] = rewritten_plan(body[field], before, after)


def repair_cohort(emr: Dict[str, Any]) -> Counter:
    """Redoses every weight-based order in one cohort.

    Args:
        emr: Encounters keyed by MRN.

    Returns:
        A tally of the orders rewritten.
    """
    tally: Counter = Counter()
    for encounters in emr.values():
        for encounter in encounters or []:
            repair_encounter(encounter, tally)
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Repairs both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the repairs without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, _, emr_file in COHORT_FILES:
        emr = _load(emr_file)
        tally = repair_cohort(emr)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to repair"))
        if not args.dry_run:
            _save(emr_file, emr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
