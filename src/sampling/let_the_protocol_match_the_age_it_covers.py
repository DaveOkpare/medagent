"""Stop a note quoting a protocol written for a different age.

IMCI -- the Integrated Management of Childhood Illness -- covers children up to their fifth
birthday. Its danger signs, its respiratory-rate cut-offs and its Plan A/B/C rehydration ladder all
stop there. Twenty notes quote it for a child of six to fifteen, one of them within a sentence that
knows better: "tachypnoea above IMCI cut-off for 5-yr-old" in a six-year-old. The clinical content
is right in every case; it is the authority named beside it that does not reach that far, so the
reference is rewritten and nothing else changes.

Nine adult notes read their observations against paediatric ranges, including a woman of eighty-eight
whose vitals "were within normal paediatric ranges" and a man of seventy-one whose electrolytes
"remained within paediatric reference ranges".

Usage:
    python src/sampling/let_the_protocol_match_the_age_it_covers.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The age IMCI reaches to, and the age at which a paediatric range stops being the right one.
IMCI_REACHES_TO = 5.0
AN_ADULT_IS = 18.0

# How a note names the childhood algorithm, and what it says instead once the patient has outgrown
# it. The clinical criteria stay; only the authority cited changes.
AS_THE_PROTOCOL_IS_CITED: Tuple[Tuple[str, str], ...] = (
    ("IMCI danger signs", "danger signs"),
    ("IMCI signs of", "signs of"),
    ("IMCI very severe febrile disease", "very severe febrile illness"),
    ("IMCI criteria", "WHO criteria"),
    ("IMCI definition", "WHO definition"),
    ("IMCI guideline", "WHO guideline"),
    ("IMCI cut-off for 5-yr-old", "the age-specific cut-off"),
    ("IMCI cut‑off for 5‑yr‑old", "the age-specific cut-off"),
    ("IMCI cut-off", "the age-specific cut-off"),
    ("IMCI threshold for age", "the age-specific threshold"),
    ("IMCI threshold", "the age-specific threshold"),
    # The rehydration ladder is named the same way in two different sentences, so the parenthesis
    # is renamed in place rather than folded into either of them.
    ("(Plan A)", "(the WHO plan for no dehydration)"),
    ("(Plan B)", "(the WHO plan for some dehydration)"),
    ("(Plan C)", "(the WHO plan for severe dehydration)"),
    ("Integrated Management of Childhood Illness", "WHO guidance"),
)

# How a note names a reference range, and the range an adult is read against.
AS_THE_RANGE_IS_NAMED: Tuple[Tuple[str, str], ...] = (
    ("normal paediatric ranges", "normal adult ranges"),
    ("normal paediatric range", "the normal adult range"),
    ("normal paediatric limits", "normal adult limits"),
    ("paediatric reference ranges", "adult reference ranges"),
    ("paediatric reference range", "the adult reference range"),
    ("paediatric normal limits", "normal adult limits"),
    ("normal pediatric ranges", "normal adult ranges"),
    ("normal pediatric range", "the normal adult range"),
    ("pediatric reference ranges", "adult reference ranges"),
)
_GAP = r"[\s  ]+"


def however_it_is_spaced(phrase: str) -> "re.Pattern[str]":
    """One phrase as a pattern that matches it however its spaces are written.

    Args:
        phrase: The phrase, written with ordinary spaces.

    Returns:
        The pattern.
    """
    return re.compile(_GAP.join(re.escape(word) for word in phrase.split()))


def the_citations_settled(encounters: Sequence[Dict[str, Any]],
                          readings: Sequence[Tuple[str, str]]) -> int:
    """Rewrite each citation in one record's notes, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        readings: The phrase as written and what it should say, longest first.

    Returns:
        How many fields changed.
    """
    patterns = [(however_it_is_spaced(was), instead) for was, instead in readings]
    changed = 0
    for encounter in encounters:
        body = (encounter.get("note") or {}).get("note") or {}
        for field, written in list(body.items()):
            if not isinstance(written, str):
                continue
            settled = written
            for was, instead in patterns:
                settled = was.sub(instead, settled)
            if settled != written:
                body[field] = settled
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's protocol citations."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    outgrown = ranges = 0
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        age = float(patient.get("age") or 0)
        if age > IMCI_REACHES_TO:
            outgrown += the_citations_settled(encounters, AS_THE_PROTOCOL_IS_CITED)
        if age >= AN_ADULT_IS:
            ranges += the_citations_settled(encounters, AS_THE_RANGE_IS_NAMED)
    counted = {"a childhood protocol cited past the age it covers": outgrown,
               "an adult read against a paediatric reference range": ranges}
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let the protocol match the age it covers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
