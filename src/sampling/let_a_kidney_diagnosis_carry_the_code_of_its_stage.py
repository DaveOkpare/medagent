"""Let a kidney diagnosis carry the code of the stage its own name gives.

ICD-10 codes chronic kidney disease by stage -- N18.1 to N18.5 for stages 1 to 5 -- and keeps N18.6
for end-stage disease that is being dialysed. The corpus names the stage in the diagnosis and codes it
alongside, and 292 of the 302 rows that state a stage agree. Ten rows do not:

- Eight conservatively managed stage 5 and stage 4 diagnoses are coded `N18.6`, the dialysis code, on a
  name that says "managed conservatively without dialysis": PT000034's second and thirty-first visits
  and PT000061's second and twenty-eighth (stage 5, so N18.5), and PT000008's fourth, fifth, sixth and
  eighth (stage 4, so N18.4, which is the stage its own eGFR of 16 and the neighbouring visits give it).
- PT000149's sixteenth visit names stage 3b, eGFR 34, and codes it N18.4. PT000223's ninth names stage 3a,
  eGFR 51, and codes it N18.9, the unspecified code, on a name that specifies. Both are N18.3, the code
  the corpus already gives its other stage 3a and 3b rows.

The name and the figure beside it agree in every one, so the code is what moves, and a note that quotes the
code ("(N18.6)", "(N18.9)") quotes the one it now has. PT000008's linked condition and timeline summary
still say "Stage 5 chronic kidney disease under conservative care", a label shared with the other
visits of that condition and renamed in the chat layer too, and are left.

Usage:
    python src/sampling/let_a_kidney_diagnosis_carry_the_code_of_its_stage.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import (
    correct_each_record, rewritten_in_the_visit_and_its_plan, tallied)

THE_CODE_FOR_DIALYSIS = "N18.6"
THE_CODE_OF_A_KIDNEY_STAGE = "N18.{stage}"
A_STAGE_IN_A_NAME = re.compile(r"stage\s*([1-5])", re.I)
IT_IS_NOT_DIALYSED = re.compile(r"without dialysis|conservative", re.I)
IT_IS_DIALYSED = re.compile(r"dialysis", re.I)


def the_code_a_name_gives(name: str, code: str) -> Optional[str]:
    """The code a kidney diagnosis should carry, where its name states a stage.

    Args:
        name: The diagnosis as named.
        code: The code beside it.

    Returns:
        The code of the stage, or `None` where the name states none, the code is not a kidney
        code, or the code already is the stage's (or is the dialysis code of a dialysed stage).
    """
    stage = A_STAGE_IN_A_NAME.search(name)
    if not code.startswith("N18.") or not stage:
        return None
    wanted = THE_CODE_OF_A_KIDNEY_STAGE.format(stage=stage.group(1))
    dialysed = IT_IS_DIALYSED.search(name) and not IT_IS_NOT_DIALYSED.search(name)
    if code == wanted or (code == THE_CODE_FOR_DIALYSIS and dialysed):
        return None
    return wanted


def the_visit_settled(patient: Dict[str, Any], visit: Dict[str, Any]) -> int:
    """Give each kidney diagnosis of a visit the code of its stage, and its note the same, in place.

    Args:
        patient: The patient, whose timeline follows a quoted code.
        visit: One visit, corrected in place.

    Returns:
        How many diagnoses changed code.
    """
    changed = 0
    for diagnosis in (visit.get("metadata") or {}).get("diagnoses") or []:
        wanted = the_code_a_name_gives(str(diagnosis.get("name")), str(diagnosis.get("icd10_code")))
        if wanted is None:
            continue
        was, diagnosis["icd10_code"] = diagnosis["icd10_code"], wanted
        rewritten_in_the_visit_and_its_plan(patient, visit, lambda passage, was=was, now=wanted: passage.replace(was, now))
        changed += 1
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle the kidney codes of one record.

    Args:
        patient: The patient.
        visits: The patient's visits, corrected in place.

    Returns:
        How many diagnoses changed code.
    """
    return tallied({"kidney diagnoses given the code of their stage":
                    sum(the_visit_settled(patient, visit) for visit in visits)})


def main() -> None:
    """Let a kidney diagnosis carry the code of its stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
