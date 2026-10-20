"""
Stops a brief putting an admission behind a patient who is still in it.

Three hundred and eighty-three conversations have been moved off the admissions they recap, and
what is left are the sessions that cannot move: a session holding the presentation that sent the
ambulance, or the first account of the illness, has to stay on the day of the admission, and the
other segments of that session travel with it. Sixty-nine of those other segments say "now that
the last admission is behind them" while the admission is the thing happening around them.

Only the tense changes. The conversation is the same one -- the same patient, the same illness, the
same plan being worked out -- and it now says what a family actually says on the ward: not that the
admission is behind them but that it is the reason they are asking.

Run this after the chat-timing pass and before the brief reconciler.

Usage:
    python src/sampling/let_the_tense_match_the_day_the_chat_is_on.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_chat_come_after_the_admission_it_recaps import (
    LANDS_ON_THE_VISIT,
    THEY_WERE_ADMITTED,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

# The clause that puts the visit in the past, however the visit is named.
IT_IS_BEHIND_THEM = re.compile(r"now that the last (admission|clinic visit|hospital stay) is "
                               r"behind them")
WHILE_IT_IS_HAPPENING = r"while that \1 is still going on"


def the_days_admitted(encounters: List[Dict[str, Any]]) -> Dict[int, float]:
    """The day each of one patient's admissions began, as days before today.

    Args:
        encounters: The patient's visits.

    Returns:
        The arrival day, by event index, for inpatient and intensive-care visits only.
    """
    return {encounter["metadata"]["event_index"]: days_ago(encounter["metadata"]["date_offset"])
            for encounter in encounters
            if THEY_WERE_ADMITTED.search(str(encounter["metadata"].get("setting")))
            and days_ago(encounter["metadata"]["date_offset"]) is not None}


def lands_on_an_admission(segment: Dict[str, Any], held: float,
                          admitted: Dict[int, float]) -> bool:
    """Whether a segment's own session is dated on an admission it cites.

    Args:
        segment: The segment.
        held: How many days before today its session is.
        admitted: Arrival days by event index.

    Returns:
        Whether it lands on one.
    """
    return any(index in admitted and abs(held - admitted[index]) <= LANDS_ON_THE_VISIT
               for index in segment.get("linked_emr_event_indices") or [])


def settled(encounters: List[Dict[str, Any]], record: Dict[str, Any]) -> int:
    """Put one record's briefs into the tense the day they are on allows, in place.

    Args:
        encounters: The patient's visits.
        record: Their conversations, corrected in place.

    Returns:
        How many briefs changed.
    """
    admitted = the_days_admitted(encounters)
    if not admitted:
        return 0
    changed = 0
    for session in record.get("sessions") or []:
        held = days_ago(session.get("date_offset") or "")
        if held is None:
            continue
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            if not IT_IS_BEHIND_THEM.search(written):
                continue
            if not lands_on_an_admission(segment, held, admitted):
                continue
            segment["details"] = IT_IS_BEHIND_THEM.sub(WHILE_IT_IS_HAPPENING, written)
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's briefs into the tense the day they are on allows."""
    emr_file, seed_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    changed = sum(settled(emr.get(mrn) or [], record) for mrn, record in seeds.items())
    if changed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"a brief putting an admission behind a patient still in it": changed} if changed else {}


def main() -> None:
    """Let the tense match the day the chat is on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
