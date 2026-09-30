"""Put a patient's visits in the order their dates say they happened.

`event_index` is the join key. Every chat segment points at a visit by it, and the planned timeline is
read in its order, so a record whose dates run backwards against it reads as a story told out of
sequence. The dates are not the wrong part -- they are what the notes themselves describe -- so the
numbering is what moves, and every reference to a visit moves with it.

A visit's content is untouched: the same encounter simply carries a different number, and a
conversation that was about that encounter is still about it.

Everything that cites a visit by number moves with it: the encounters, the planned timeline, the
conversations, the working lists of visits still to write, and the evaluation pilot's own extract of
forty sessions, which embeds a copy of the timeline it was taken from.

Usage:
    python src/sampling/renumber_visits_by_date.py            # apply
    python src/sampling/renumber_visits_by_date.py --dry-run  # report only
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORTS: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}
# How far apart two offsets may read and still mean the same day: '-2 years' and '-24 months' differ
# by hours once converted, and that is not a story told out of sequence.
DATE_SLACK_DAYS = 3
# Lists of visits, keyed by the number the visit carries, which the renumbering has to carry too.
VISIT_LISTS = ("template_built_visits.json", "encounters_to_write.json")
# The evaluation pilot embeds a copy of each patient's timeline, so its copy is renumbered as well.
PILOT_EXTRACT = "eval_pilot_40_sessions.json"


def _index_of(event: Dict[str, Any]) -> int:
    """The visit number this encounter carries."""
    return int(event["metadata"].get("event_index") or 0)


def _days_ago(event: Dict[str, Any]) -> float:
    """How many days before today this encounter happened."""
    return days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0


def _date_groups(events: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """The visits gathered into the days they happened on, oldest day first.

    Offsets within `DATE_SLACK_DAYS` of each other are one day: '-2 years' and '-24 months' differ by
    hours once converted, and a record written in months cannot order two visits a day apart.

    Args:
        events: The patient's encounters.

    Returns:
        One list per day.
    """
    groups: List[List[Dict[str, Any]]] = []
    for event in sorted(events, key=lambda item: -_days_ago(item)):
        if groups and _days_ago(groups[-1][0]) - _days_ago(event) <= DATE_SLACK_DAYS:
            groups[-1].append(event)
        else:
            groups.append([event])
    return groups


def settled_order(events: List[Dict[str, Any]]) -> Dict[int, int]:
    """The number each visit should carry, keyed by the number it carries now.

    Numbered from one by date, oldest first, and by the number already held where two visits fall on
    the same day, so visits genuinely on one day keep the order the record gave them. Numbering from
    one also closes the gap a deleted visit leaves behind.

    Args:
        events: The patient's encounters.

    Returns:
        Old visit number to new visit number.
    """
    place, settled = 0, {}
    for group in _date_groups(events):
        for event in sorted(group, key=_index_of):
            place += 1
            settled[_index_of(event)] = place
    return settled


def _recite_links(seed: Optional[Dict[str, Any]], settled: Dict[int, int]) -> None:
    """Point every conversation at the new number of the visit it was already about.

    Args:
        seed: The patient's session seed, or `None` when they hold no conversations.
        settled: Old visit number to new visit number.
    """
    if not seed:
        return
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            cited = segment.get("linked_emr_event_indices") or []
            segment["linked_emr_event_indices"] = sorted({settled.get(index, index) for index in cited})


def renumber(patient: Dict[str, Any], events: List[Dict[str, Any]], seed: Optional[Dict[str, Any]]) -> int:
    """Renumber one patient's visits by date, carrying every reference with them.

    Args:
        patient: The patient's biodata entry, whose planned timeline is corrected in place.
        events: The patient's encounters, corrected and reordered in place.
        seed: The patient's session seed, or `None` when they hold no conversations.

    Returns:
        How many visits changed number, or zero when the record is already in order.
    """
    timeline = patient.get("expected_event_timeline") or []
    settled = settled_order(events)
    if {item.get("event_index") for item in timeline} - set(settled):
        return 0
    moved = sum(1 for old, new in settled.items() if old != new)
    if not moved:
        return 0
    for event, place in [(event, settled[_index_of(event)]) for event in events]:
        event["metadata"]["event_index"] = place
    events.sort(key=_index_of)
    for item in timeline:
        item["event_index"] = settled[item["event_index"]]
    patient["expected_event_timeline"] = sorted(timeline, key=lambda item: item.get("event_index") or 0)
    _recite_links(seed, settled)
    return moved


def run_cohort(cohort: str, dry_run: bool) -> Counter:
    """Renumber every out-of-sequence record in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Visits renumbered per patient.
    """
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    moved: Counter = Counter()
    settled_by_patient: Dict[str, Dict[int, int]] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        if not events:
            continue
        settled = settled_order(events)
        changed = renumber(patient, events, seeds.get(mrn))
        if changed:
            moved[mrn] += changed
            settled_by_patient[mrn] = settled
    if not dry_run:
        for filename, payload in ((patients_file, patients), (emr_file, emr), (seeds_file, seeds)):
            _write(filename, payload)
        _recite_visit_lists(cohort, settled_by_patient)
        _recite_pilot_extract(settled_by_patient)
    return moved


def _recite_visit_lists(cohort: str, settled_by_patient: Dict[str, Dict[int, int]]) -> None:
    """Point every working list of visits at the numbers those visits now carry.

    Args:
        cohort: `train` or `eval`.
        settled_by_patient: Record number to {old visit number: new visit number}.
    """
    for filename in VISIT_LISTS:
        path = DATA_DIR / filename
        if not path.exists():
            continue
        listed = json.loads(path.read_text(encoding="utf-8"))
        for row in listed.get(cohort) or []:
            settled = settled_by_patient.get(row.get("mrn_no")) or {}
            row["event_index"] = settled.get(row.get("event_index"), row.get("event_index"))
        _write(filename, listed)


def _recite_pilot_extract(settled_by_patient: Dict[str, Dict[int, int]]) -> None:
    """Renumber the pilot's own copy of the timelines it was taken from.

    Args:
        settled_by_patient: Record number to {old visit number: new visit number}.
    """
    path = DATA_DIR / PILOT_EXTRACT
    if not path.exists():
        return
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        settled = settled_by_patient.get(row.get("mrn_no"))
        if not settled:
            continue
        for item in row.get("patient", {}).get("expected_event_timeline") or []:
            item["event_index"] = settled.get(item.get("event_index"), item.get("event_index"))
        row["patient"]["expected_event_timeline"] = sorted(
            row["patient"].get("expected_event_timeline") or [],
            key=lambda item: item.get("event_index") or 0)
        for event in row.get("emr_timeline") or []:
            event["metadata"]["event_index"] = settled.get(event["metadata"].get("event_index"),
                                                           event["metadata"].get("event_index"))
        row["emr_timeline"] = sorted(row.get("emr_timeline") or [],
                                     key=lambda event: event["metadata"].get("event_index") or 0)
        _recite_links(row.get("session") and {"sessions": [row["session"]]}, settled)
    _write(PILOT_EXTRACT, rows)


def _write(filename: str, payload: Any) -> None:
    """Write one data file back."""
    (DATA_DIR / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Renumber the out-of-sequence records in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in (COHORTS if arguments.cohort == "both" else (arguments.cohort,)):
        moved = run_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(moved.values())} visits renumbered across {len(moved)} patients")
        for mrn, count in moved.most_common():
            print(f"  {count:4d}  {mrn}")


if __name__ == "__main__":
    main()
