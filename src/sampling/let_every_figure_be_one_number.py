"""
Repairs the figures that are two numbers stuck together, and the blood pressures that are a weight.

The corpus holds four hundred and thirty-seven measurements written as "weight 68.5.0 kg",
"59.3.0 kg", "-12.6.6.6 months" and, twenty-eight times, a red-cell count whose unit reads
"x10^12.6.6.6/L". Every one is the same accident: a pass that replaced a figure with a new one
matched the whole number but not the decimal point after it, so "68.0" became "68.5.0" when the
weight moved to 68.5, and the exponent of a unit became a decimal when a number inside it moved.

Each is read back to the one number it was meant to be. A unit keeps its exponent, which is an
integer and never a decimal, and a measurement keeps its first two parts, which are the value the
replacement wrote; the trailing fragments are what is left of the figure it replaced.

Fifteen blood pressures are the same accident caught at a different place: a diastolic of "55"
followed by a replacement's decimals reads "BP 115/55.5 mmHg", and a pressure is measured in whole
millimetres of mercury. The decimals come off and the pressure reads as one again.

The three passes that caused it now bound their replacements on a following decimal point as well
as a following digit, so a figure cannot grow a second one.

Usage:
    python src/sampling/let_every_figure_be_one_number.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CORPUS_FILES = ("patients.json", "patient_eval.json", "emr.json", "emr_eval.json",
                "session_seeds.json", "session_seeds_eval.json")

# A unit's exponent is a whole number: "x10^12/L" is the count, and anything after the twelve is
# the wreckage of a replacement.
AN_EXPONENT = re.compile(r"(x10\^\d+)(?:\.\d+)+")
# A measurement's value is its first two parts; the rest is what is left of the figure replaced.
A_FIGURE = re.compile(r"(?<![\d.])(\d+\.\d+)(?:\.\d+)+")
# A blood pressure is read in whole millimetres of mercury, so a decimal in either half of one is
# the tail of a figure that replaced it.
A_BLOOD_PRESSURE = re.compile(r"(?<![\d.])(\d{2,3})(\.\d+)?([\s\u202f\u00a0]*/[\s\u202f\u00a0]*)"
                              r"(\d{1,3})(\.\d+)?(?=[\s\u202f\u00a0]*mmHg)")


def as_one_number(written: str) -> str:
    """One piece of prose with every doubled figure read back to the number it was.

    Args:
        written: The prose as it stands.

    Returns:
        The corrected prose.
    """
    settled = A_FIGURE.sub(r"\1", AN_EXPONENT.sub(r"\1", written))
    return A_BLOOD_PRESSURE.sub(r"\1\3\4", settled)


def _repaired(held: object) -> int:
    """Repair every string in a corpus file, in place.

    Args:
        held: The file's contents.

    Returns:
        How many strings changed.
    """
    changed = 0
    if isinstance(held, dict):
        for key, value in list(held.items()):
            if isinstance(value, str):
                corrected = as_one_number(value)
                if corrected != value:
                    held[key] = corrected
                    changed += 1
            else:
                changed += _repaired(value)
    elif isinstance(held, list):
        for position, value in enumerate(held):
            if isinstance(value, str):
                corrected = as_one_number(value)
                if corrected != value:
                    held[position] = corrected
                    changed += 1
            else:
                changed += _repaired(value)
    return changed


def _run(dry_run: bool) -> Dict[str, int]:
    """Read every doubled figure in the corpus back to one number."""
    counted: Dict[str, int] = {}
    for name in CORPUS_FILES:
        path = DATA_DIR / name
        held = json.loads(path.read_text(encoding="utf-8"))
        changed = _repaired(held)
        if changed:
            counted[name] = changed
            if not dry_run:
                write(path, held)
    return counted


def main() -> None:
    """Let every figure be one number."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_run(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
