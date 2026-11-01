"""Let an injury be coded for the injury, not for the thing that caused it.

Seventy coded diagnoses carry a V, W, X or Y code -- an external cause -- as the diagnosis of a
trauma encounter. An earlier reading left the whole seventy alone on the grounds that the convention
is uniform and half-fixing it would leave the corpus coding trauma two ways. That reasoning holds
against a partial fix and not against a complete one, which is what this pass is: every one of the
seventy is read, sixty-six take the code for the injury their own record describes, and the four that
are left are left because their records describe no injury at all.

In ICD-10 a V, W, X or Y code is a supplementary code for how an injury happened. It is never the
code for the injury. The mechanism is not lost by moving off it: each of these diagnoses states the
mechanism in its own name -- "Polytrauma from a road traffic collision", "Category III dog bite",
"Pedestrian injury" -- so the record still says what happened and now also says what was broken.

Where the injury came from, group by group:

* Twenty-six "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)"
  take **S36.0**, injury of spleen, which is the more severe of the two their own name lists.
* Six "Pedestrian injury with tibial shaft fracture and minor head injury" take **S82.2**.
* Five "Motorcycle crash with distal radius fracture and road-rash abrasions" take **S52.5**.
* Nineteen dog bites were read one at a time, because the code is the site and the name does not
  give it. Seventeen notes put the bite on the calf or the lower leg -- "two puncture wounds with
  active bleeding on the left calf" -- and take **S81.8**. Two are bitten in more than one region,
  PT000355's on the leg, face and hand and EV000080's on the leg and face, and take **T01.8**, open
  wounds involving combinations of body regions. PT001234's name says "multiple" and its note puts
  every wound on one lower leg, so it goes with the seventeen.
* Ten falls were read the same way. Seven are a hip: six notes say so and PT000437's says "extensive
  bruising and swelling over the left greater trochanter". They take **S70.0**, contusion of hip.
  Three are a bruised left elbow and take **S50.0**.

The four left are the falls their own notes clear. PT000276's visit 1 records "no obvious weakness,
bruising or open wounds" and its visit 20 "no new bruises"; PT000428's visit 19 finds "no cervical
tenderness, no scalp bruising"; PT000475's visit 20 describes no injury anywhere. There is no injury
in those encounters to code, so W19 is the only thing their records support and it stays. A test
holds them as the residue this pass means to leave.

Usage:
    python src/sampling/let_an_injury_be_coded_for_the_injury.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

AN_EXTERNAL_CAUSE = re.compile(r"^[VWXY]\d")
EXTERNAL_CAUSE_CODES_FOUND = 70
OF_THOSE_RECODED = 66
# The falls whose own notes record no injury, so an external cause is all their records support.
THE_FALLS_WITH_NOTHING_TO_CODE: Tuple[Tuple[str, int], ...] = (
    ("PT000276", 1), ("PT000276", 20), ("PT000428", 19), ("PT000475", 20),
)


class AsTheCodeReads(NamedTuple):
    """One trauma diagnosis coded for its cause, and the injury its record describes."""

    cohort: str
    mrn: str
    at: int
    name: str
    was: str
    instead: str


AS_THE_CODE_READS: Tuple[AsTheCodeReads, ...] = (
    AsTheCodeReads("main", "PT000009", 20, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000022", 14, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000028", 5, "Pedestrian injury with tibial shaft fracture and minor head injury", "V03.1", "S82.2"),
    AsTheCodeReads("main", "PT000042", 7, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000050", 3, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000082", 22, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000082", 24, "Pedestrian injury with tibial shaft fracture and minor head injury", "V03.1", "S82.2"),
    AsTheCodeReads("main", "PT000084", 18, "Motorcycle crash with distal radius fracture and road-rash abrasions", "V29.9", "S52.5"),
    AsTheCodeReads("main", "PT000094", 6, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000130", 9, "Pedestrian injury with tibial shaft fracture and minor head injury", "V03.1", "S82.2"),
    AsTheCodeReads("main", "PT000140", 5, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000171", 9, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000196", 15, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000203", 5, "Pedestrian injury with tibial shaft fracture and minor head injury", "V03.1", "S82.2"),
    AsTheCodeReads("main", "PT000215", 4, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000216", 8, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000263", 10, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000270", 18, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000283", 19, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000317", 6, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000325", 17, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000334", 5, "Minor fall-related injury with contusions of hip and arm", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000334", 16, "Fall from standing height, resulting in bruising, no fracture", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000336", 8, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000346", 2, "Injuries from a fall", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000346", 4, "Injuries from a fall", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000353", 7, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000355", 14, "Severe multiple dog bite injuries, status post treatment", "W54.0", "T01.8"),
    AsTheCodeReads("main", "PT000384", 15, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000407", 18, "Motorcycle crash with distal radius fracture and road-rash abrasions", "V29.9", "S52.5"),
    AsTheCodeReads("main", "PT000417", 8, "Unspecified fall", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000429", 12, "Injuries from a fall", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000437", 20, "Fall-related injury", "W19", "S70.0"),
    AsTheCodeReads("main", "PT000489", 13, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000492", 13, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000026", 3, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000026", 6, "Category III dog bite – post‑exposure prophylaxis completed", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT000857", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000893", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT000893", 2, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001027", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001076", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001076", 2, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001137", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001234", 1, "Severe multiple dog bite injuries requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("main", "PT001251", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001282", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001321", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001360", 1, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("main", "PT001360", 2, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("eval", "EV000001", 8, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("eval", "EV000009", 5, "Motorcycle crash with distal radius fracture and road-rash abrasions", "V29.9", "S52.5"),
    AsTheCodeReads("eval", "EV000015", 6, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("eval", "EV000052", 8, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("eval", "EV000071", 12, "Motorcycle crash with distal radius fracture and road-rash abrasions", "V29.9", "S52.5"),
    AsTheCodeReads("eval", "EV000080", 5, "Severe multiple dog bite injuries requiring rabies post-exposure prophylaxis", "W54.0", "T01.8"),
    AsTheCodeReads("eval", "EV000086", 5, "Injuries from a fall", "W19", "S50.0"),
    AsTheCodeReads("eval", "EV000086", 7, "Injuries from a fall", "W19", "S50.0"),
    AsTheCodeReads("eval", "EV000099", 2, "Category III dog bite requiring rabies post-exposure prophylaxis", "W54.0", "S81.8"),
    AsTheCodeReads("eval", "EV000122", 5, "Pedestrian injury with tibial shaft fracture and minor head injury", "V03.1", "S82.2"),
    AsTheCodeReads("eval", "EV000175", 7, "Pedestrian injury with tibial shaft fracture and minor head injury", "V03.1", "S82.2"),
    AsTheCodeReads("eval", "EV000176", 3, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("eval", "EV000187", 7, "Injuries from a fall", "W19", "S50.0"),
    AsTheCodeReads("eval", "EV000209", 10, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
    AsTheCodeReads("eval", "EV000216", 21, "Motorcycle crash with distal radius fracture and road-rash abrasions", "V29.9", "S52.5"),
    AsTheCodeReads("eval", "EV000223", 14, "Polytrauma from a road traffic collision (splenic injury and femoral shaft fracture)", "V89.2", "S36.0"),
)


def it_is_coded_for_its_cause(diagnosis: Dict[str, Any]) -> bool:
    """Whether a diagnosis carries an external-cause code.

    Args:
        diagnosis: One entry of a visit's `diagnoses`.

    Returns:
        `True` for a V, W, X or Y code.
    """
    return bool(AN_EXTERNAL_CAUSE.match(str(diagnosis.get("icd10_code") or "")))


def the_code_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCodeReads) -> int:
    """Code one trauma diagnosis for the injury its record describes.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The diagnosis, its code as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = next((one for one in encounters
                      if (one.get("metadata") or {}).get("event_index") == row.at), None)
    for diagnosis in (encounter or {}).get("metadata", {}).get("diagnoses") or ():
        if str(diagnosis.get("name") or "") != row.name:
            continue
        if str(diagnosis.get("icd10_code") or "") != row.was:
            return 0
        diagnosis["icd10_code"] = row.instead
        return 1
    return 0


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    _, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}
    for row in AS_THE_CODE_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        counted["an injury coded for its cause"] = counted.get(
            "an injury coded for its cause", 0) + the_code_settled(emr[row.mrn], row)
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let an injury be coded for the injury, not for the thing that caused it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
