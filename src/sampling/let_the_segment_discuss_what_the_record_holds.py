"""Give a conversation a topic its own record can account for.

A conversation naming an illness nothing in the patient's record holds reads as a chat about
somebody else. The viewer does not catch all of them, because its `same_condition` matches on shared
words: "Severe Traumatic Brain Injury" matches "Severe Dehydration with Hypovolemic Shock" on
"severe" alone, so a head injury in a record with no head in it passes.

The topics here were read by hand. Each is moved to what the visit it cites is actually about, which
keeps the conversation, its date, its grading and its place in the session.

Usage:
    python src/sampling/let_the_segment_discuss_what_the_record_holds.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import build_segment_details

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# Record number, session, segment, the topic as written, and the topic the cited visit supports.
AS_THE_SEGMENT_IS_ABOUT: Tuple[Tuple[str, str, str, str, str], ...] = (
    # A life-threatening head injury in a record whose only critical admission is a cholera
    # dehydration, and which holds no head injury anywhere.
    ("EV000095", "S-002", "SEG-01", "Severe Traumatic Brain Injury",
     "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)"),
)


def the_topics_settled(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]]) -> int:
    """Rename every hand-read topic in one cohort, in place.

    The brief the segment carries quotes its topic, so it is rebuilt from the renamed segment. A
    stand-in speaker goes with it: the proxy was there because the old topic left the patient unable
    to speak, and the corpus has every other conversation about this one reported by the patient.

    Args:
        seeds: The cohort's conversations, corrected in place.
        patients: The cohort's biodata, by record number.

    Returns:
        How many segments changed.
    """
    changed = 0
    for mrn, session_id, segment_id, was, instead in AS_THE_SEGMENT_IS_ABOUT:
        if mrn not in patients:
            continue
        record = seeds.get(mrn) or {}
        sessions = {str(one.get("session_id")): one for one in record.get("sessions") or ()}
        timeline = {entry.get("event_index"): entry
                    for entry in patients[mrn].get("expected_event_timeline") or ()}
        session = sessions.get(session_id)
        if session is None:
            continue
        for segment in session.get("segments") or ():
            if str(segment.get("segment_id")) != segment_id:
                continue
            if segment.get("specific_condition_name") != was:
                continue
            segment["specific_condition_name"] = instead
            segment.pop("speaker", None)
            segment["details"] = build_segment_details(segment, patients[mrn], session, timeline,
                                                       sessions)
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's topics."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    path = DATA_DIR / seeds_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    patients = {patient["mrn_no"]: patient for patient in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    changed = the_topics_settled(seeds, patients)
    if changed and not dry_run:
        write(path, seeds)
    return {"a topic brought to what the cited visit is about": changed} if changed else {}


def main() -> None:
    """Let the segment discuss what the record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
