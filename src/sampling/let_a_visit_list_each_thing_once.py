"""
Takes the second copy out of a visit that lists the same thing twice.

Ten visits code the same diagnosis twice over. PT000371 does it at five separate visits, each
carrying "Down syndrome (trisomy 21), adult health surveillance" in duplicate; four code "acute
severe (life-threatening) asthma" twice; one codes an acute chest syndrome twice. Three visits
write the identical drug order twice -- the same drug, dose, unit, route, frequency and duration --
which on a real chart would mean the dose given twice.

Nothing else here duplicates. Forty-six visits order the same drug more than once with different
instructions, and every one of those is correct prescribing: a pantoprazole bolus and then its
infusion, labetalol intravenously and then by mouth, furosemide switched from the vein to the
tongue. Three visits code two differently named diagnoses to one ICD rubric, and those are right
too -- thyroid storm and Graves disease really are both E05.0, acute chest syndrome and a
vaso-occlusive crisis really are both D57.0, and enteric fever with perforation and typhoid fever
really are both A01.0, because the WHO classification has one rubric where the clinic has two
names. The names carry what the code cannot, so they stay.

Checked and left alone. A review read fifteen records as diagnosing a lifelong condition for the
first time in adult life -- Down syndrome at fifty-four, cerebral palsy at forty, sickle cell
disease at fifty-three. Every one of the fifteen already carries that condition in the patient's
listed background conditions, and the visit where it first appears in the coding is a surveillance
appointment or a crisis, not a first diagnosis: "Down syndrome (trisomy 21), adult health
surveillance" is what a fifty-four-year-old with Down syndrome attends for. No lifelong condition
appears in any visit of any patient whose own file does not already list it.

Usage:
    python src/sampling/let_a_visit_list_each_thing_once.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
# What makes one drug order the same order as another: everything a chart would carry.
AN_ORDER_IS = ("drug_name", "dosage", "dosage_unit", "route", "frequency", "duration")


def _as_a_diagnosis_key(diagnosis: Dict[str, Any]) -> str:
    """What makes one coded diagnosis the same as another: the name it is written under."""
    return str(diagnosis.get("name") or "").strip().lower()


def _as_an_order_key(order: Dict[str, Any]) -> Tuple[Any, ...]:
    """What makes one drug order the same as another."""
    return tuple(str(order.get(field)).strip().lower() for field in AN_ORDER_IS)


def listed_once(items: Sequence[Dict[str, Any]], key: Any) -> List[Dict[str, Any]]:
    """The same list with later copies of an entry removed, in the order it was written.

    Args:
        items: What the visit lists.
        key: What makes two entries the same entry.

    Returns:
        The list, each entry appearing once.
    """
    kept: List[Dict[str, Any]] = []
    seen = set()
    for item in items or []:
        identity = key(item)
        if identity in seen:
            continue
        seen.add(identity)
        kept.append(item)
    return kept


def deduplicated_for(encounters: Any) -> Counter:
    """Takes the second copy out of each of one patient's visits.

    Args:
        encounters: The patient's visits, changed in place.

    Returns:
        What was removed.
    """
    removed: Counter = Counter()
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        for holder, field, key, label in (
                (metadata, "diagnoses", _as_a_diagnosis_key, "a diagnosis coded twice"),
                (encounter, "medications", _as_an_order_key, "an order written twice")):
            listed = holder.get(field)
            if not listed:
                continue
            once = listed_once(listed, key)
            if len(once) < len(listed):
                removed[label] += len(listed) - len(once)
                holder[field] = once
    return removed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Lets each of one cohort's visits list each thing once.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What was removed.
    """
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    removed: Counter = Counter()
    for encounters in emr.values():
        removed.update(deduplicated_for(encounters))
    if removed and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return dict(removed)


def main() -> None:
    """Let every visit list each diagnosis and each order once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
