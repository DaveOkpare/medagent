"""
Points each conversation at the emergency visit written for it.

The planning pass stored 301 new visits but never re-pointed the segments that asked for them: it
addressed each segment as `PT1:S-003:SEG-02` while the viewer addresses it as `PT1:SS-003:SEG-02`, so
no node ever matched and every link was silently skipped. The visits are in the record and the
conversations still cite whatever they cited before.

This repairs that from the list of visits written: each new visit is matched to the severe presentation
nearest it in time whose condition it was written for, and that segment cites it. A visit whose segment
cannot be identified is left alone rather than linked to a guess.

Usage:
    python src/sampling/link_written_visits.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks

from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LISTED = DATA_DIR / "encounters_to_write.json"
COHORT_FILES = {
    "train": ("patients.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "session_seeds_eval.json"),
}
# How far a written visit may sit from the presentation it was written for and still be its visit.
NEAREST_WITHIN_DAYS = 120.0


def link_cohort(cohort: str, dry_run: bool) -> Counter:
    """Point every segment at the visit written for it, in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was linked.
    """
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = {row["mrn_no"]: row for row in _read(patient_file)}
    seeds = _read(seed_file)
    listed = (json.loads(LISTED.read_text(encoding="utf-8")).get(cohort) or []) if LISTED.exists() else []
    tally: Counter = Counter()
    for row in listed:
        patient, seed = patients.get(row["mrn_no"]), seeds.get(row["mrn_no"])
        if patient is None or seed is None:
            continue
        segments = _segments_for(row, patient, seed)
        if not segments:
            tally["a written visit whose presentation could not be identified"] += 1
            continue
        row["segment_nodes"] = [checks.segment_node(row["mrn_no"], *_where(seed, segment))
                                for segment in segments]
        for segment in segments:
            linked = list(segment.get("linked_emr_event_indices") or [])
            if row["event_index"] in linked:
                continue
            segment["linked_emr_event_indices"] = list(dict.fromkeys([row["event_index"]] + linked))
            tally["a conversation pointed at the visit written for it"] += 1
    if not dry_run:
        _write(seed_file, seeds)
        _remember_the_segments(cohort, listed)
    return tally


def _where(seed: Dict[str, Any], segment: Dict[str, Any]) -> tuple:
    """(session id, segment id) for a segment of this patient."""
    for session in seed.get("sessions") or []:
        for candidate in session.get("segments") or []:
            if candidate is segment:
                return session.get("session_id"), candidate.get("segment_id")
    return "", ""


def _remember_the_segments(cohort: str, listed: List[Dict[str, Any]]) -> None:
    """Write the segment each visit was written for back into the list, so planning can skip it."""
    if not LISTED.exists():
        return
    whole = json.loads(LISTED.read_text(encoding="utf-8"))
    whole[cohort] = listed
    LISTED.write_text(json.dumps(whole, indent=2, ensure_ascii=False), encoding="utf-8")


def _segments_for(row: Dict[str, Any], patient: Dict[str, Any],
                  seed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The segments a written visit answers, by the nodes it recorded or by condition and date.

    Args:
        row: One row of the written-visit list.
        patient: The patient's biodata entry, read for when the visit was dated.
        seed: The patient's session-seed entry.

    Returns:
        The segments to point at the visit, empty when none can be identified.
    """
    recorded = row.get("segment_nodes") or ([row["segment_node"]] if row.get("segment_node") else [])
    if recorded:
        found = [_segment_at(seed, row["mrn_no"], str(node)) for node in recorded]
        return [segment for segment in found if segment]
    when = _visit_days(patient, row["event_index"])
    if when is None:
        return []
    candidates = [(abs(days - when), segment) for days, segment in _presentations(seed)
                  if checks.same_condition(row.get("linked_condition") or "",
                                           str(segment.get("specific_condition_name") or ""))
                  and abs(days - when) <= NEAREST_WITHIN_DAYS]
    return [min(candidates, key=lambda pair: pair[0])[1]] if candidates else []


def _segment_at(seed: Dict[str, Any], mrn: str, node: str) -> Optional[Dict[str, Any]]:
    """The segment a node addresses."""
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if checks.segment_node(mrn, session.get("session_id"), segment.get("segment_id")) == node:
                return segment
    return None


def _presentations(seed: Dict[str, Any]):
    """(day, segment) for every severe presentation in a patient's conversations."""
    for session in seed.get("sessions") or []:
        days = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        if days is None:
            continue
        for segment in session.get("segments") or []:
            if str(segment.get("severity")) in checks.EMERGENCY_SEVERITIES:
                yield -abs(days), segment


def _visit_days(patient: Dict[str, Any], event_index: int) -> Optional[float]:
    """When a planned visit happened, on the record's negative-days-ago scale."""
    item = next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == event_index), None)
    if item is None:
        return None
    days = parse_date_offset_days_ago(str(item.get("planned_date_offset") or ""))
    return None if days is None else -abs(days)


def _read(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _write(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Points each conversation at the emergency visit written for it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = link_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} visits")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
