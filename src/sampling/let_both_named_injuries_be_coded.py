"""Let both of the injuries a diagnosis names carry a code.

Twenty-six visits across twenty-three records share one templated diagnosis: "Polytrauma from a
road traffic collision (splenic injury and femoral shaft fracture)", coded S36.0. S36.0 is injury
of the spleen, so the splenic half is coded and the femoral shaft fracture the same sentence names
is not. Twenty of the twenty-six carry that one code and nothing else.

Neither of the two ways this corpus already codes a polytrauma is overruled. Three visits code the
same kind of collision as T07, unspecified multiple injuries -- PT001071, EV000071 and EV000122 --
and the twenty-six use the most severe single injury instead; both are defensible, and the majority
is S36.0. What is not defensible is leaving a named fracture uncoded, so each of the twenty-six
gains the code this corpus gives that fracture in ten other places, S72.3.

The name itself is left alone. Twenty-six records sharing a templated diagnosis is how this corpus
draws a road traffic collision, and the name is what the planned timeline and the graders quote.

Usage:
    python src/sampling/let_both_named_injuries_be_coded.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

# The diagnosis that names two injuries, and the code it carries for the first of them.
AS_THE_POLYTRAUMA_IS_NAMED = ("Polytrauma from a road traffic collision "
                              "(splenic injury and femoral shaft fracture)")
THE_CODE_FOR_THE_SPLEEN = "S36.0"
# What this corpus calls the other injury, in the ten places it codes one on its own.
THE_CODE_FOR_THE_FEMUR = "S72.3"
AS_THE_FRACTURE_IS_NAMED = "Femoral shaft fracture"
VISITS_CODING_A_POLYTRAUMA_AS_MULTIPLE_INJURIES = 3


class WhoseSecondInjuryIsUncoded(NamedTuple):
    """One visit whose diagnosis names a fracture no code on it claims."""

    cohort: str
    mrn: str
    at: int


WHOSE_SECOND_INJURY_IS_UNCODED: Tuple[WhoseSecondInjuryIsUncoded, ...] = (
    WhoseSecondInjuryIsUncoded("main", "PT000042", 7),
    WhoseSecondInjuryIsUncoded("main", "PT000050", 3),
    WhoseSecondInjuryIsUncoded("main", "PT000082", 22),
    WhoseSecondInjuryIsUncoded("main", "PT000171", 9),
    WhoseSecondInjuryIsUncoded("main", "PT000215", 4),
    WhoseSecondInjuryIsUncoded("main", "PT000216", 8),
    WhoseSecondInjuryIsUncoded("main", "PT000263", 10),
    WhoseSecondInjuryIsUncoded("main", "PT000317", 6),
    WhoseSecondInjuryIsUncoded("main", "PT000336", 8),
    WhoseSecondInjuryIsUncoded("main", "PT000353", 7),
    WhoseSecondInjuryIsUncoded("main", "PT000489", 13),
    WhoseSecondInjuryIsUncoded("main", "PT000857", 1),
    WhoseSecondInjuryIsUncoded("main", "PT000893", 1),
    WhoseSecondInjuryIsUncoded("main", "PT000893", 2),
    WhoseSecondInjuryIsUncoded("main", "PT001027", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001076", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001076", 2),
    WhoseSecondInjuryIsUncoded("main", "PT001137", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001251", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001282", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001321", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001360", 1),
    WhoseSecondInjuryIsUncoded("main", "PT001360", 2),
    WhoseSecondInjuryIsUncoded("eval", "EV000176", 3),
    WhoseSecondInjuryIsUncoded("eval", "EV000209", 10),
    WhoseSecondInjuryIsUncoded("eval", "EV000223", 14),
)


def the_second_injury_coded(encounters: Sequence[Dict[str, Any]],
                            row: WhoseSecondInjuryIsUncoded) -> int:
    """Let one visit carry a code for the fracture its own diagnosis names.

    The new code goes in after the one it joins, because the splenic injury is the more severe of
    the two and this corpus lists the leading diagnosis first.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit whose second injury is uncoded.

    Returns:
        1 if the code was added, 0 if it was already there.

    Raises:
        ValueError: If the visit is not there, or does not carry the diagnosis this is about.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        coded = encounter["metadata"].get("diagnoses") or []
        if any(one.get("icd10_code") == THE_CODE_FOR_THE_FEMUR for one in coded):
            return 0
        where = next((i for i, one in enumerate(coded)
                      if one.get("icd10_code") == THE_CODE_FOR_THE_SPLEEN
                      and one.get("name") == AS_THE_POLYTRAUMA_IS_NAMED), None)
        if where is None:
            msg = f"{row.mrn} visit {row.at} does not carry the polytrauma this is about"
            raise ValueError(msg)
        coded.insert(where + 1, {"name": AS_THE_FRACTURE_IS_NAMED,
                                 "icd10_code": THE_CODE_FOR_THE_FEMUR})
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let both named injuries in one cohort carry a code.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    moved = 0
    for row in WHOSE_SECOND_INJURY_IS_UNCODED:
        if row.cohort == cohort and row.mrn in emr:
            moved += the_second_injury_coded(emr[row.mrn], row)
    counted = {"a named fracture given the code its corpus uses": moved} if moved else {}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let both of the injuries a diagnosis names carry a code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
