"""Take the second and third primary cancer out of the bodies that never had them.

A handful of records carry a confirmed primary cancer that the patient's own condition list does not
hold: a 36-year-old with colorectal cancer who also has schistosomal bladder carcinoma, a woman with
colorectal cancer who is also six months post-mastectomy on tamoxifen and also has a bladder tumour.
Two or three unrelated primaries in one body, none of them in the list the record is built from, is
the template showing through rather than a plausible life.

A screening or symptom query about a cancer is a different thing and stays: anyone can come in asking
about their prostate. What goes is the encounter that diagnoses and treats a primary the patient does
not have. The albinism records keep their skin cancer, which is the expected course of the condition
they do hold.

The visit is dropped rather than rewritten. Nothing is topically about these cancers, so the three
segments that cite one alongside a visit of their own simply stop citing it.

Usage:
    python src/sampling/let_one_body_carry_one_primary_cancer.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Tuple

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import corpus_files

DATA_DIR = ROOT / "data"

# The visits that diagnose or treat a primary cancer the patient's condition list does not hold.
A_CANCER_THIS_BODY_NEVER_HAD: Dict[str, FrozenSet[int]] = {
    "PT000058": frozenset({12, 17}),
    "PT000075": frozenset({20, 21}),
    "PT000086": frozenset({19, 21}),
    "PT000154": frozenset({14}),
    "PT000289": frozenset({10, 12}),
    "PT000489": frozenset({14}),
    "PT000697": frozenset({2, 3}),
}


def the_visits_kept(encounters: List[Dict[str, Any]], dropped: FrozenSet[int]) -> List[Dict[str, Any]]:
    """The patient's encounters with the named ones removed.

    Args:
        encounters: Every encounter the patient holds.
        dropped: The event indices to take out.

    Returns:
        The encounters that stay, in the order they arrived.
    """
    return [e for e in encounters if e["metadata"]["event_index"] not in dropped]


def the_timeline_kept(patient: Dict[str, Any], dropped: FrozenSet[int]) -> List[Dict[str, Any]]:
    """The patient's planned timeline with the dropped visits taken out.

    Args:
        patient: The biodata record.
        dropped: The event indices to take out.

    Returns:
        The timeline entries that stay.
    """
    planned = patient.get("expected_event_timeline") or []
    return [entry for entry in planned if entry.get("event_index") not in dropped]


def the_citations_kept(seed: Dict[str, Any], dropped: FrozenSet[int]) -> int:
    """Stop every segment citing a visit that no longer exists.

    Args:
        seed: The patient's session seed.
        dropped: The event indices that have gone.

    Returns:
        How many segments changed.
    """
    changed = 0
    for session in seed.get("sessions") or ():
        for segment in session.get("segments") or ():
            cited = segment.get("linked_emr_event_indices") or []
            kept = [index for index in cited if index not in dropped]
            if kept != cited:
                segment["linked_emr_event_indices"] = kept
                changed += 1
    return changed


def the_second_primaries_removed(dry_run: bool) -> Dict[str, int]:
    """Drop every visit filed under a cancer its patient does not hold.

    Args:
        dry_run: Report what would change without writing.

    Returns:
        A count of what moved, by what moved.
    """
    emr_path, patients_path, seeds_path = (DATA_DIR / name for name in
                                           ("emr.json", "patients.json", "session_seeds.json"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))
    moved = {"a visit dropped": 0, "a timeline entry dropped": 0, "a segment stopped citing it": 0}
    for mrn, dropped in A_CANCER_THIS_BODY_NEVER_HAD.items():
        encounters = emr.get(mrn) or []
        kept = the_visits_kept(encounters, dropped)
        moved["a visit dropped"] += len(encounters) - len(kept)
        emr[mrn] = kept
        moved["a segment stopped citing it"] += the_citations_kept(seeds.get(mrn) or {}, dropped)
    for patient in patients:
        dropped = A_CANCER_THIS_BODY_NEVER_HAD.get(patient["mrn_no"])
        if not dropped:
            continue
        timeline = the_timeline_kept(patient, dropped)
        moved["a timeline entry dropped"] += len(patient.get("expected_event_timeline") or []) - len(timeline)
        patient["expected_event_timeline"] = timeline
        patient["expected_num_encounters"] = len(emr.get(patient["mrn_no"]) or [])
    if not dry_run and any(moved.values()):
        corpus_files.write(emr_path, emr)
        corpus_files.write(patients_path, patients)
        corpus_files.write(seeds_path, seeds)
    return {reason: count for reason, count in moved.items() if count}


def main() -> None:
    """Run the pass over the main cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(the_second_primaries_removed(args.dry_run), indent=1))


if __name__ == "__main__":
    main()
