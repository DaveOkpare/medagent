"""
Gives each illness one name, where the corpus writes forty of them under two.

Five hundred and forty-one records call it "Urinary Tract Infection" and forty "Urinary tract
infection"; four hundred and sixty-four say "Chronic Kidney Disease" and a hundred "Chronic kidney
disease"; three hundred and nine "HIV/AIDS (on Antiretroviral Therapy)" and seven "HIV/AIDS on
antiretroviral therapy". Nothing reads differently to a person, and a great deal reads differently
to anything that counts: a child with "Urinary Tract Infection" at three and "urinary tract
infection" at four has two illnesses by any tally that groups on the label, the chronic list and the
visit that treats it stop matching, and every rule that asks whether a disease has been seen before
answers no.

The commoner spelling wins, which is the one the rest of the corpus already reads, and a tie goes to
the title-cased form the condition catalogue is written in. The name changes in the problem list,
the planned timeline, the visit metadata and the segment that names the condition it discusses.

The diagnoses a visit records are left alone. "Acute kidney injury" under the heading and "acute
kidney injury, KDIGO stage 2" among the diagnoses are not two spellings of one label; the second is
what the clinician wrote.

Usage:
    python src/sampling/let_each_illness_have_one_name.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# Where a condition is named as a label rather than written as prose.
THE_LABEL_FIELDS = ("linked_condition", "specific_condition_name")


def the_same_illness(name: str) -> str:
    """What two spellings of one illness have in common: its letters and digits, folded.

    Args:
        name: The label as a record writes it.

    Returns:
        The key both spellings share.
    """
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def the_name_each_illness_keeps(cohorts: Sequence[Tuple[Sequence[Dict[str, Any]], Dict[str, Any],
                                                        Dict[str, Any]]]) -> Dict[str, str]:
    """The one spelling each illness keeps, read off how often the corpus uses each.

    Args:
        cohorts: Each cohort's patients, visits and conversations.

    Returns:
        Every spelling that is not the commonest, mapped to the one that is.
    """
    counted: Dict[str, Counter] = defaultdict(Counter)
    for patients, emr, seeds in cohorts:
        for name in _every_label(patients, emr, seeds):
            counted[the_same_illness(name)][name] += 1
    renamed: Dict[str, str] = {}
    for spellings in counted.values():
        if len(spellings) < 2:
            continue
        # Commonest first; a tie goes to the title-cased form, which is how the condition
        # catalogue writes a label.
        keeps = sorted(spellings, key=lambda name: (-spellings[name], not name.istitle(), name))[0]
        for name in spellings:
            if name != keeps:
                renamed[name] = keeps
    return renamed


def _every_label(patients: Sequence[Dict[str, Any]], emr: Dict[str, Any],
                 seeds: Dict[str, Any]) -> List[str]:
    """Every place one cohort names an illness as a label."""
    found: List[str] = []
    for patient in patients:
        found += [held for held in patient.get("medical_conditions") or [] if held]
        found += [str(entry.get("linked_condition")) for entry in
                  patient.get("expected_event_timeline") or [] if entry.get("linked_condition")]
    for encounters in emr.values():
        found += [str(encounter["metadata"].get("linked_condition")) for encounter in encounters
                  if encounter["metadata"].get("linked_condition")]
    for record in seeds.values():
        for session in record.get("sessions") or []:
            found += [str(segment.get("specific_condition_name")) for segment in
                      session.get("segments") or [] if segment.get("specific_condition_name")]
    return found


def the_labels_renamed(held: Any, renamed: Dict[str, str]) -> int:
    """Give every label in one record the name its illness keeps, in place.

    Args:
        held: A record, or any part of one.
        renamed: Every spelling that is not the commonest, mapped to the one that is.

    Returns:
        How many labels changed.
    """
    changed = 0
    if isinstance(held, dict):
        for key, value in held.items():
            if key in THE_LABEL_FIELDS and isinstance(value, str) and value in renamed:
                held[key] = renamed[value]
                changed += 1
            elif key == "medical_conditions" and isinstance(value, list):
                for position, name in enumerate(value):
                    if isinstance(name, str) and name in renamed:
                        value[position] = renamed[name]
                        changed += 1
            else:
                changed += the_labels_renamed(value, renamed)
    elif isinstance(held, list):
        changed += sum(the_labels_renamed(value, renamed) for value in held)
    return changed


def _cohort(cohort: str, renamed: Dict[str, str], dry_run: bool) -> Dict[str, int]:
    """Give one cohort's illnesses one name each."""
    changed = 0
    written = []
    for name in COHORT_FILES[cohort]:
        held = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
        moved = the_labels_renamed(held, renamed)
        changed += moved
        if moved:
            written.append((name, held))
    if changed and not dry_run:
        for name, held in written:
            write(DATA_DIR / name, held)
    return {"a label given the name its illness keeps": changed} if changed else {}


def main() -> None:
    """Let each illness have one name."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    cohorts = [tuple(json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in files)
               for files in COHORT_FILES.values()]
    renamed = the_name_each_illness_keeps(cohorts)
    print(json.dumps({"illnesses written under more than one name": len(set(renamed.values())),
                      **{cohort: _cohort(cohort, renamed, arguments.dry_run)
                         for cohort in COHORT_FILES}}, indent=1))


if __name__ == "__main__":
    main()
