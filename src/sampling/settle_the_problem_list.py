"""
Puts on the problem list the long-term diagnoses the visits actually made.

Eighteen patients have a dementia recorded as the diagnosis of a visit -- "Mixed dementia (Alzheimer's
and vascular)", "Alzheimer's disease dementia" -- and a problem list that never mentions it. Read from
the list alone they are people without dementia whose notes keep describing one, which is how a
reviewer reads it: another patient's history leaking in. Read from the visits, the diagnosis was made
and the summary is simply behind the record.

The visits are the clinical record, so the list follows them. `standardize_emr.settle_chronic_list`
already does this for the families it knows, but it writes one name per family taken from the corpus's
own vocabulary, and a mixed dementia is not Alzheimer's disease. Here the name the visit recorded is
the name that goes on the list.

Nothing in any note changes. A hedged mention -- dementia screening, dementia excluded -- records no
diagnosis and is not read.

Usage:
    python src/sampling/settle_the_problem_list.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The long-term conditions a visit can diagnose that `settle_chronic_list` has no name for, so its
# own table leaves them off the list for ever.
CARRIED_FOR_LIFE = {
    "dementia": r"dementia|alzheimer\w*",
    "multiple sclerosis": r"multiple sclerosis",
    "Parkinson's disease": r"parkinson\w*",
    "epilepsy": r"epileps\w*",
}
WRITTEN_AS = {name: re.compile(rf"\b(?:{source})\b", re.I) for name, source in CARRIED_FOR_LIFE.items()}
# A diagnosis field that names the condition only to say it is not the diagnosis.
HEDGED = re.compile(r"screen|exclude|rule out|differential|no evidence|unlikely|\brisk\b|family history"
                    r"|suspect|query|\?", re.I)
# Only a diagnosis a visit recorded puts a condition on the list. A note saying "in a patient with
# known dementia" and no visit recording it is the template's own background rather than this
# patient's, and adding it to the list leaves a chronic condition no encounter ever shows.


def recorded_diagnoses(events: List[Dict[str, Any]]) -> List[str]:
    """Every diagnosis the patient's visits recorded, as the visits named them."""
    return [str(entry.get("name") or "") for event in events
            for entry in event["metadata"].get("diagnoses") or []]


def name_for(family: re.Pattern[str], recorded: List[str]) -> Optional[str]:
    """What to put on the list for one family: the name the visits used most often.

    Args:
        family: The condition family to look for.
        recorded: Every diagnosis the visits recorded.

    Returns:
        The name, or `None` where no visit recorded that family as a diagnosis.
    """
    named = Counter(name for name in recorded if family.search(name) and not HEDGED.search(name))
    return named.most_common(1)[0][0] if named else None


def settle(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> List[str]:
    """Add to one patient's problem list the long-term diagnoses their visits made.

    Args:
        patient: The patient's biodata entry, corrected in place.
        events: The patient's encounters, read for the diagnoses recorded.

    Returns:
        The names added.
    """
    listed = " ; ".join(str(condition) for condition in patient.get("medical_conditions") or [])
    recorded = recorded_diagnoses(events)
    added = []
    for label in CARRIED_FOR_LIFE:
        family = WRITTEN_AS[label]
        if family.search(listed):
            continue
        name = name_for(family, recorded)
        if not name:
            continue
        patient.setdefault("medical_conditions", []).append(name)
        listed += f" ; {name}"
        added.append(name)
    return added


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Settle every problem list in one cohort against the visits behind it.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of what was added, by condition.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        for name in settle(patient, emr.get(patient["mrn_no"]) or []):
            tally[name] += 1
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
    return tally


def main() -> None:
    """Puts on the problem list the long-term diagnoses the visits actually made."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} conditions put on a problem list")
        for name, count in tally.most_common():
            print(f"  {count:5d}  {name}")


if __name__ == "__main__":
    main()
