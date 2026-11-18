"""Let a hypertensive emergency carry its own ICD-10 code.

The corpus codes a hypertensive emergency as `I16.1` fifty-two times, `I16.0` ten and `I16.9` twice, and as `I10`, essential
hypertension, three: PT000173 at a visit for an acute kidney injury, PT000901 at an intracerebral
haemorrhage and PT001386 at an ischaemic stroke. The diagnosis is named "Hypertensive emergency" in
all three, so the name is the evidence and the code is the slip; `I10` is the chronic condition the
emergency is a crisis of, and it is not the emergency.

The code moves, and so does the sentence that quotes it: PT000901's assessment reads "Hypertensive
emergency with target systolic <140 mmHg (ICD-10 I10)". Nothing else names the code.

Usage:
    python src/sampling/let_a_hypertensive_emergency_carry_its_own_code.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
A_HYPERTENSIVE_EMERGENCY = "Hypertensive emergency"
ESSENTIAL_HYPERTENSION = "I10"
HYPERTENSIVE_EMERGENCY = "I16.1"
AS_THE_NOTE_QUOTES_IT = (f"{A_HYPERTENSIVE_EMERGENCY} with target systolic <140 mmHg "
                         f"(ICD\u201110 {ESSENTIAL_HYPERTENSION})")
AS_THE_NOTE_NOW_READS = AS_THE_NOTE_QUOTES_IT.replace(ESSENTIAL_HYPERTENSION, HYPERTENSIVE_EMERGENCY)


def the_code_settled(event: Dict[str, Any]) -> int:
    """Code a visit's hypertensive emergencies as one, and the sentence that quotes the code.

    Args:
        event: One visit, corrected in place.

    Returns:
        How many diagnoses and sentences changed.
    """
    changed = 0
    for diagnosis in event["metadata"]["diagnoses"]:
        if (diagnosis["name"] == A_HYPERTENSIVE_EMERGENCY
                and diagnosis["icd10_code"] == ESSENTIAL_HYPERTENSION):
            diagnosis["icd10_code"] = HYPERTENSIVE_EMERGENCY
            changed += 1
    section = event["note"]["note"]
    for name, text in section.items():
        if isinstance(text, str) and AS_THE_NOTE_QUOTES_IT in text:
            section[name] = text.replace(AS_THE_NOTE_QUOTES_IT, AS_THE_NOTE_NOW_READS)
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> int:
    """Code one cohort's hypertensive emergencies."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    changed = sum(the_code_settled(event) for events in charts.values() for event in events)
    if changed and not dry_run:
        write(path, charts)
    return changed


def main() -> None:
    """Let every hypertensive emergency carry the code that means one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES}))


if __name__ == "__main__":
    main()
