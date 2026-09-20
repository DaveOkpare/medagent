"""
Rewrites every encounter note and timeline summary that describes somebody other than the
patient whose record holds it.

Earlier passes renamed patients for nationality fit without rewriting the notes they
already had, leaving charts that open "Fatima Idris, 60-year-old Sudanese woman" on a
Rwandan woman's record, and timeline summaries that narrate a stranger. The clinical
content is sound, so only the identity references move: the name, the stated age, and the
nationality (sampling/identity_drift.py).

Both cohorts share one name vocabulary, because a name that drifted into a training note
belongs to whichever cohort's patient carries it.

Usage:
    python src/sampling/repair_identity_drift.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.identity_drift import (
    CohortNames,
    identity_of,
    note_texts,
    repair_event,
    repair_plan_item,
    repaired_text,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)


def load_json(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def save_json(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def all_note_texts(emrs: Iterable[Dict[str, List[Dict[str, Any]]]]) -> List[str]:
    """Every prose passage in every encounter, which shows which names double as ordinary words."""
    return [text for emr in emrs for events in emr.values() for event in events for _, text in note_texts(event)]


def repair_segment_briefs(record: Dict[str, Any], identity: Any, authored: Any, names: CohortNames) -> int:
    """Repair the identity references in one patient's segment briefs, in place.

    Most of a brief is regenerated from the corrected record, but the addenda other passes
    appended to it are carried over verbatim and quote the summaries as they stood then.

    Args:
        record: The patient's session-seed record.
        identity: Who the record belongs to.
        authored: The name vocabulary and this timeline's clinicians.
        names: The corpus-wide name and nationality vocabularies.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for session in record["sessions"]:
        days_ago = parse_date_offset_days_ago(session["date_offset"]) or 0.0
        for segment in session["segments"]:
            details = segment.get("details") or ""
            repaired = repaired_text(details, identity, authored, identity.age_on(days_ago), names)
            if repaired != details:
                segment["details"] = repaired
                changed += 1
    return changed


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, List[Dict[str, Any]]],
                  seeds: Dict[str, Dict[str, Any]], names: CohortNames) -> Counter:
    """Repair one cohort's notes, timeline summaries and segment briefs in place.

    Args:
        patients: The cohort's patient records.
        emr: The cohort's EMR timelines by MRN.
        seeds: The cohort's session seeds by MRN.
        names: The corpus-wide name and nationality vocabularies.

    Returns:
        Counts of repaired note fields, summaries, briefs and patients.
    """
    counts: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"], [])
        identity = identity_of(patient)
        authored = names.vocabulary.with_clinicians(events)
        fields = sum(repair_event(event, identity, authored, names) for event in events)
        summaries = sum(repair_plan_item(item, identity, authored, names)
                        for item in patient.get("expected_event_timeline") or [])
        record = seeds.get(patient["mrn_no"])
        briefs = repair_segment_briefs(record, identity, authored, names) if record else 0
        counts["note_fields"] += fields
        counts["encounter_summaries"] += summaries
        counts["segment_briefs"] += briefs
        counts["patients"] += bool(fields or summaries or briefs)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    cohorts = [(load_json(patients_file), load_json(emr_file), load_json(seeds_file))
               for _, patients_file, emr_file, seeds_file in COHORT_FILES]
    names = CohortNames.of([patient for patients, _, _ in cohorts for patient in patients],
                           all_note_texts(emr for _, emr, _ in cohorts))
    for (patients, emr, seeds), (name, patients_file, emr_file, seeds_file) in zip(cohorts, COHORT_FILES):
        counts = repair_cohort(patients, emr, seeds, names)
        print(f"{name}: {counts['note_fields']} note fields, {counts['encounter_summaries']} encounter summaries, "
              f"{counts['segment_briefs']} segment briefs repaired across {counts['patients']} patients")
        if not arguments.dry_run:
            save_json(patients_file, patients)
            save_json(emr_file, emr)
            save_json(seeds_file, seeds)


if __name__ == "__main__":
    main()
