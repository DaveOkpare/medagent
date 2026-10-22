"""
Puts thirty-four fields back into the vocabulary their own schema holds.

Three closed sets in the biodata carry a second name for one of their values, and the schema
validates against the set. Every job that loads a patient through the model stops on the first
record that holds one, which is why `apply_escalation_routes.py` could not be run at all.

Sixty-five records say a patient speaks Zulu and two say isiZulu, the same language under its own
autonym, with six passages of prose following them. Six hundred and five say a patient carries a
"Basic/Feature Phone" and twelve a "Basic Phone (Voice/SMS only)". Three hundred and twenty-seven
describe connectivity as "Very Limited / Data-Constrained" and twenty-one as "Poor" -- all
twenty-one of them also marked data-cost-sensitive and written with "short data-conscious messages",
which is the band they belong to.

The commoner name wins in each, as it did for the forty illnesses the corpus wrote under two names.
None of the second names is wrong in itself -- isiZulu is what the language calls itself -- but a
corpus cannot hold a closed set and two names for one of its values, and the closed set is what
every reader validates against.

Usage:
    python src/sampling/let_every_field_hold_a_value_its_schema_knows.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.patients import Language

DATA_DIR = ROOT / "data"
CORPUS_FILES = ("patients.json", "patient_eval.json", "emr.json", "emr_eval.json",
                "session_seeds.json", "session_seeds_eval.json")

# Each second name, and the one its schema holds. A value whose name appears inside another word is
# not renamed, so each pattern holds the whole phrase and nothing it is part of.
AS_THE_SCHEMA_HOLDS_IT = {
    "isiZulu": Language.ZULU.value,
    "Basic Phone (Voice/SMS only)": "Basic/Feature Phone",
}
# A connectivity named only by how bad it is, and the band the schema puts it in. The twenty-one
# records that say "Poor" are all data-cost-sensitive and all written with short, data-conscious
# messages, which is this band and not the middle one.
A_CONNECTIVITY_NAMED_BY_ITS_QUALITY = {"Poor": "Very Limited / Data-Constrained"}
WHERE_CONNECTIVITY_IS_HELD = ("sociocultural", "digital_access", "connectivity_quality")


def the_value_renamed(held: Any) -> Tuple[Any, int]:
    """Everything written about a patient, with each value under the name its schema holds.

    Args:
        held: A record, or any part of one.

    Returns:
        The part, and how many values changed.
    """
    if isinstance(held, str):
        changed = 0
        for second, named in AS_THE_SCHEMA_HOLDS_IT.items():
            settled, moved = re.subn(rf"(?<![\w-]){re.escape(second)}(?![\w-])", named, held)
            held, changed = settled, changed + moved
        return held, changed
    if isinstance(held, dict):
        changed = 0
        for key, value in held.items():
            held[key], moved = the_value_renamed(value)
            changed += moved
        return held, changed
    if isinstance(held, list):
        changed = 0
        for position, value in enumerate(held):
            held[position], moved = the_value_renamed(value)
            changed += moved
        return held, changed
    return held, 0


def the_connectivity_banded(patient: Dict[str, Any]) -> int:
    """Put one patient's connectivity in the band its schema holds, in place.

    The field is read by name rather than by its text, because "Poor" is a word that belongs in
    plenty of prose and only means a connectivity band in this one place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the band changed, `0` otherwise.
    """
    held = patient
    for key in WHERE_CONNECTIVITY_IS_HELD[:-1]:
        held = held.get(key) if isinstance(held, dict) else None
        if not isinstance(held, dict):
            return 0
    field = WHERE_CONNECTIVITY_IS_HELD[-1]
    banded = A_CONNECTIVITY_NAMED_BY_ITS_QUALITY.get(str(held.get(field)))
    if banded is None:
        return 0
    held[field] = banded
    return 1


def _run(dry_run: bool) -> Dict[str, int]:
    """Give every record the value its own schema holds."""
    counted: Dict[str, int] = {}
    for name in CORPUS_FILES:
        held = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
        held, moved = the_value_renamed(held)
        if isinstance(held, list):
            moved += sum(the_connectivity_banded(patient) for patient in held
                         if isinstance(patient, dict))
        if moved:
            counted[name] = moved
            if not dry_run:
                write(DATA_DIR / name, held)
    return counted


def main() -> None:
    """Let every field hold a value its schema knows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_run(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
