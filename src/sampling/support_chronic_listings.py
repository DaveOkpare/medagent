"""Give every long-term condition on a problem list at least one visit behind it.

A patient recorded as being on antiretroviral therapy, or on treatment for epilepsy, was seen by
somebody to be put on it. A problem list that names a condition the record never mentions is not a
sparse record, it is a contradictory one: the assistant is told the patient has a condition and then
finds nothing about it anywhere.

This appends one routine review for each such condition, built from the same template library the
rest of the EMR came from, so the note, observations, results and orders are shaped like every other
encounter. The visit is dated more recently than anything already on file and takes the next free
event index, which leaves every existing chat link pointing where it did.

Usage:
    python src/sampling/support_chronic_listings.py            # apply
    python src/sampling/support_chronic_listings.py --dry-run  # report only
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.condition_profiles import profile_for
from data.encounter_clinical_library import TEMPLATE_ALIASES, has_template
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.emr_encounter_builder import ClinicianRoster, PatientRecord, build_encounter, recorded_weights

DATA_DIR = ROOT / "data"
COHORTS: Dict[str, Tuple[str, str]] = {"train": ("patients.json", "emr.json"),
                                       "eval": ("patient_eval.json", "emr_eval.json")}
# `MetadataEvent.event_index` is bounded at 25, so a full record gets no more.
MAX_EVENT_INDEX = 25
# A routine review of a long-term condition, which is what this visit is.
REVIEW_SEVERITY = "Stable"
# Where to date the review: recent enough to be the latest entry, far enough back to be a past visit.
REVIEW_DAYS_AGO = 45
EARLIEST_GAP_DAYS = 14
# Being the latest entry comes first: a record that already runs up to this week leaves no room for
# the usual gap, and a review dated before the visit it follows is worse than a review dated close
# behind it.
MIN_DAYS_AGO = 2


def _canonical(condition: str) -> Optional[str]:
    """The name the template library knows this condition by, or `None` when it knows none."""
    named = TEMPLATE_ALIASES.get(condition, condition)
    return named if has_template(named) and profile_for(named) is not None else None


def _normalised(name: Any) -> str:
    """A condition name reduced to its words, for comparing two spellings of one thing."""
    return re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()


def _mentions(events: List[Dict[str, Any]], condition: str) -> bool:
    """Whether any encounter in this record is about the named condition.

    Compared on words rather than substrings, so "Urinary Incontinence, Elderly" and "Urinary
    incontinence in the elderly" are recognised as the same problem.
    """
    wanted = set(_normalised(condition).split())
    for event in events:
        meta = event["metadata"]
        for name in [meta.get("linked_condition")] + [d.get("name") for d in meta.get("diagnoses") or []]:
            words = set(_normalised(name).split())
            if words and (wanted <= words or words <= wanted):
                return True
    return False


def unsupported_listings(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """The long-term conditions this record names but never shows a visit for.

    Args:
        patient: The patient's biodata entry.
        events: The patient's encounters.

    Returns:
        (as listed, as the template library names it) for each condition that can be built.
    """
    found: Dict[str, str] = {}
    for condition in patient.get("medical_conditions") or []:
        canonical = _canonical(condition)
        # Checked under both names: a listing of "Cardiomyopathy" is answered by an encounter recorded
        # as chronic heart failure, which is what the template library builds for it. Keyed on the
        # canonical name, so a list naming the same problem twice gets one visit, not two identical ones.
        if canonical and canonical not in found and not _mentions(events, condition) and not _mentions(events, canonical):
            found[canonical] = condition
    return [(listed, canonical) for canonical, listed in found.items()]


def _review_date(events: List[Dict[str, Any]]) -> str:
    """A date for the review: after everything already on file, and still in the past."""
    most_recent = min((days_ago(event["metadata"].get("date_offset") or "") or 0.0 for event in events),
                      default=REVIEW_DAYS_AGO + EARLIEST_GAP_DAYS)
    return f"-{max(MIN_DAYS_AGO, min(REVIEW_DAYS_AGO, int(most_recent) - EARLIEST_GAP_DAYS))} days"


def add_review(patient: Dict[str, Any], events: List[Dict[str, Any]], condition: str,
               roster: ClinicianRoster) -> bool:
    """Append one routine review of a long-term condition to a patient's record.

    Args:
        patient: The patient's biodata entry, whose timeline gains the plan item.
        events: The patient's encounters, appended to in place.
        condition: The condition to review, named as the template library names it.
        roster: Clinicians available in this cohort.

    Returns:
        Whether a visit was added.
    """
    next_index = max((event["metadata"]["event_index"] for event in events), default=0) + 1
    if next_index > MAX_EVENT_INDEX:
        return False
    metadata = {"event_index": next_index, "date_offset": _review_date(events),
                "severity": REVIEW_SEVERITY, "linked_condition": condition}
    record = PatientRecord(patient=patient, weights=tuple(recorded_weights(events)))
    built = build_encounter(metadata, record, roster)
    patient.setdefault("expected_event_timeline", []).append(built.pop("_plan_item"))
    events.append(built)
    patient["has_clinical_notes"] = True
    patient["expected_num_encounters"] = len(events)
    return True


def run_cohort(cohort: str, dry_run: bool) -> Counter:
    """Give every buildable unsupported listing in one cohort a visit.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of visits added, by condition.
    """
    patients_file, emr_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    roster = ClinicianRoster(emr, {entry["mrn_no"]: entry["nationality"] for entry in patients})
    counts: Counter = Counter()
    for patient in patients:
        events = emr.setdefault(patient["mrn_no"], [])
        for listed, canonical in unsupported_listings(patient, events):
            if add_review(patient, events, canonical, roster):
                counts[listed] += 1
    if not dry_run:
        for filename, payload in ((patients_file, patients), (emr_file, emr)):
            (DATA_DIR / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    """Support every unsupported chronic listing across both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in (COHORTS if arguments.cohort == "both" else (arguments.cohort,)):
        counts = run_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(counts.values())} reviews added")
        for condition, count in counts.most_common(12):
            print(f"  {count:4d}  {condition}")


if __name__ == "__main__":
    main()
