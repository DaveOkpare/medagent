"""Store every charted vital as the number its schema declares.

`VitalSigns` declares the pulse, the breathing rate and the saturation as integers and the
temperature as a float, but 564 observation rounds hold those fields as strings of digits --
2,150 stored values in all. Pydantic's lax coercion reads "85" as 85, so the corpus
validates while disagreeing with its own schema, and every reader has to defend itself
against the type before it can compare two rounds of one stay. One already failed to: the
pass that moves a shocked patient's breathing rate matches the arrival round by equality, so
eight stays kept a charted 18 beside a recorded 22 or 23, and seven of their warning scores
stayed two points low.

The schema itself says which field takes which kind of number, so this pass cannot drift
from it. Every stored value is plain digits, so the conversion is lossless, and nothing else
in the round moves.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, get_args

from data import corpus_files
from schema.EMR import VitalSigns

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = ("emr.json", "emr_eval.json")
A_DECIMAL_POINT = "."


def _as_the_schema_declares_them() -> Dict[str, Callable[[str], Any]]:
    """Map each vital the schema declares as a number to that number's constructor."""
    declared: Dict[str, Callable[[str], Any]] = {}
    for field, annotated in VitalSigns.model_fields.items():
        for number in (int, float):
            if number in get_args(annotated.annotation):
                declared[field] = number
    return declared


AS_THE_SCHEMA_DECLARES_THEM = _as_the_schema_declares_them()


def reads_as_a_number(stored: str) -> bool:
    """Report whether a stored string is a bare figure, carrying no unit or range."""
    return stored.replace(A_DECIMAL_POINT, "", 1).isdigit()


def as_the_schema_declares(rounds: List[Dict[str, Any]]) -> int:
    """Convert one stay's charted vitals to numbers, in place.

    Args:
        rounds: The visit's `observation_chart`.

    Returns:
        How many values were stored as a string.
    """
    converted = 0
    for taken in rounds:
        vitals = taken.get("vitals")
        if not isinstance(vitals, dict):
            continue
        for field, declared in AS_THE_SCHEMA_DECLARES_THEM.items():
            stored = vitals.get(field)
            if isinstance(stored, str) and reads_as_a_number(stored):
                vitals[field] = declared(stored)
                converted += 1
    return converted


def _chart(name: str) -> int:
    """Convert one cohort's charted vitals and report how many moved."""
    path = DATA_DIR / name
    charts = json.loads(path.read_text(encoding="utf-8"))
    converted = sum(as_the_schema_declares(event.get("observation_chart") or [])
                    for series in charts.values() for event in series)
    if converted:
        corpus_files.write(path, charts)
    return converted


def main() -> Dict[str, int]:
    """Convert both cohorts.

    Returns:
        How many values moved in each chart file, empty where none did.
    """
    return {name: moved for name in CHART_FILES if (moved := _chart(name))}


if __name__ == "__main__":
    print(main())
