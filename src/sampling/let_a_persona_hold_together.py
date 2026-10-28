"""Settle the three records whose own persona fields contradict each other.

`audit_persona_realism` reads each patient's age against their occupation, their marital status
and the household they live in. Twenty-five records in the two cohorts are flagged, and three of
them are the fault the audit is looking for.

PT000680 is fourteen, a secondary school student, with a marital status of "Not applicable
(child)", and lives in a "Nuclear family, lives with spouse and children". Her own conversations
have a parent speaking for her throughout -- "Yaa's parent is Anxious" -- so the household is the
line that is wrong, and it is written in the corpus's own phrasing for a child who lives at home.

PT000774 is twenty-three and PT001225 twenty-seven, both married, both with a tertiary education,
and both recorded as a "Secondary school student". A tertiary education is not something a
secondary school student has yet, so the occupation is the line that is wrong, and both take the
occupation nine of their own kind already carry. PT000589 is the same contradiction at nineteen,
which the audit's own occupation check cannot see because it only reads an occupation against an
age of twenty or more; read against the education recorded behind it instead, the contradiction
does not need an age at all.

The other twenty-two are the audit reading its own rule too narrowly, and the rule is what moves.
Eighty-three children are recorded as "Single (minor)", which the check faults because it accepts
only "single" or "not applicable" for anyone under fifteen. A single minor is a single minor, and
saying so in three words rather than one is not a fault; the check now reads it.

Five more it flags are left as they are: patients of twenty, twenty-one, twenty-one, twenty-one
and twenty-four recorded as secondary school students, each with a primary, secondary or
vocational education behind them. Finishing secondary school in your twenties is the interrupted
schooling this corpus is drawn from, not an error, and the check's threshold of twenty is a
useful signal with five explained flags left in it.

Usage:
    python src/sampling/let_a_persona_hold_together.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# Where a field lives on a record: at the top, or inside the sociocultural block.
IN_THE_SOCIOCULTURAL_BLOCK = "sociocultural"


class AsThePersonaHoldsTogether(NamedTuple):
    """One record whose fields disagree, and the field that gives way."""

    mrn: str
    field: str
    inside: Optional[str]
    was: str
    instead: str
    because: str


AS_THE_PERSONA_HOLDS_TOGETHER: Dict[str, Tuple[AsThePersonaHoldsTogether, ...]] = {
    "train": (
        AsThePersonaHoldsTogether(
            "PT000680", "household_structure", IN_THE_SOCIOCULTURAL_BLOCK,
            "Nuclear family, lives with spouse and children", "Lives with parents",
            "a fourteen-year-old whose own conversations have a parent speaking for her"),
        AsThePersonaHoldsTogether(
            "PT000589", "occupation", None, "Secondary school student", "University student",
            "a nineteen-year-old with a tertiary education behind him"),
        AsThePersonaHoldsTogether(
            "PT000774", "occupation", None, "Secondary school student", "University student",
            "a married twenty-three-year-old with a tertiary education behind him"),
        AsThePersonaHoldsTogether(
            "PT001225", "occupation", None, "Secondary school student", "University student",
            "a married twenty-seven-year-old with a tertiary education behind her"),
    ),
    "eval": (),
}


def holds_together(patient: Dict[str, Any], row: AsThePersonaHoldsTogether) -> bool:
    """Write one record's own field over the one that contradicts it, in place.

    Args:
        patient: The record, rewritten in place.
        row: The field and the two readings of it.

    Returns:
        Whether the field was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the record holds neither reading.
    """
    holder = patient[row.inside] if row.inside else patient
    written = str(holder.get(row.field) or "")
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} records {row.field} as {written!r}, not {row.was!r}"
        raise ValueError(msg)
    holder[row.field] = row.instead
    return True


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's contradicting personas, counting what each one was.

    Raises:
        ValueError: If a measured record is no longer in the cohort.
    """
    patients = json.loads(path.read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in patients}
    counts: Dict[str, int] = {}
    for row in AS_THE_PERSONA_HOLDS_TOGETHER[cohort]:
        patient = by_record.get(row.mrn)
        if patient is None:
            msg = f"No record {row.mrn}"
            raise ValueError(msg)
        if holds_together(patient, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(path, patients)
    return counts


def main() -> None:
    """Settle the three records whose own persona fields contradict each other."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
