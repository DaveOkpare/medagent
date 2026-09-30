"""
Puts the patient's own name on the summaries and briefs that give somebody else's.

Eight of one patient's visit summaries open "Emmanuel was seen..." -- his name is Juma Salum, and his
notes say so; only the plan behind them, and the two briefs that quote it, carry the other man's name.
Two more summaries misspell the patient's own name closely enough that a reader would not notice and a
check cannot tell it from a stranger's.

Every name used as the subject of a summary becomes the patient's own, and the briefs that quote that
summary follow, so the plan, the record and the conversation all say who the visit was about.

Usage:
    python src/sampling/settle_named_subject.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import clinical_rules as rules
import semantic_checks as checks

from data.clinical_text import folded
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {
    "train": ("patients.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "session_seeds_eval.json"),
}

# A name used as the subject of a summary: the word that opens it, followed by what it did.
SUBJECT = re.compile(r"^\s*([A-Z][a-z]{2,})(?:['’]s)?\s+(?=was|is|were|had|has|presented|attended|"
                     r"arrived|reports|reported|came|returned|brought|remains|remained|continues)")


def wrong_subjects(patient: Dict[str, Any]) -> Dict[str, str]:
    """Every name one patient's summaries use as their subject that is not theirs.

    Args:
        patient: The patient's biodata entry.

    Returns:
        The name as written to the patient's own first name.
    """
    names = checks._name_parts(str(patient.get("name") or ""))
    own = str(patient.get("name") or "").split()
    if not own:
        return {}
    wrong = {}
    for item in patient.get("expected_event_timeline") or []:
        said = SUBJECT.match(str(item.get("encounter_summary") or ""))
        if said and said.group(1) not in rules.NOT_A_NAME and checks._names_someone_else(said.group(1), names):
            wrong[said.group(1)] = own[0]
    return wrong


def settle(patient: Dict[str, Any], seed: Dict[str, Any], tally: Counter) -> int:
    """Put the patient's own name on their summaries, highlights and briefs.

    Args:
        patient: The patient's biodata entry, corrected in place.
        seed: The patient's session seed, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    wrong = wrong_subjects(patient)
    if not wrong:
        return 0
    changed = 0
    for item in patient.get("expected_event_timeline") or []:
        changed += _renamed_in_plan(item, wrong)
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            settled = _renamed(written, wrong)
            if settled != written:
                segment["details"] = settled
                changed += 1
    for said in wrong:
        tally[f"{patient['mrn_no']}: visits written about '{said}'"] += 1
    return changed


def _renamed_in_plan(item: Dict[str, Any], wrong: Dict[str, str]) -> int:
    """Rename the subject in one plan item's summary and highlights."""
    changed = 0
    summary = item.get("encounter_summary")
    if isinstance(summary, str):
        settled = _renamed(summary, wrong)
        changed += settled != summary
        item["encounter_summary"] = settled
    highlights = item.get("key_highlights") or {}
    for field, listed in highlights.items():
        if isinstance(listed, list):
            settled = [_renamed(line, wrong) if isinstance(line, str) else line for line in listed]
            changed += settled != listed
            highlights[field] = settled
    return changed


def _renamed(text: str, wrong: Dict[str, str]) -> str:
    """The same prose with every wrong subject name replaced by the patient's own."""
    for said, own in wrong.items():
        text = re.sub(rf"\b{re.escape(said)}\b", own, text)
    return text


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Put every patient's own name on their summaries in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was corrected.
    """
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        settle(patient, seeds.get(patient["mrn_no"]) or {}, tally)
    if not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Puts the patient's own name on the summaries that give somebody else's."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} names settled")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
