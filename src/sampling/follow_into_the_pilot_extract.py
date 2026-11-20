"""Carry an EMR correction into the evaluation pilot's embedded copies.

`eval_pilot_40_sessions.json` holds its own copy of forty held-out patients, each with the visits the
session cites. The copy has drifted from `patient_eval.json` and `emr_eval.json` over time, so a
correction is applied to it the way it was applied to the cohort, one record at a time, rather than
by replacing the copy.

Usage:
    from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract
"""

from pathlib import Path
from typing import Any, Callable, Dict, List

from data.corpus_files import read, write

PILOT_EXTRACT = Path(__file__).resolve().parents[1] / "data" / "eval_pilot_40_sessions.json"

# What a correction does to one record: its patient and the visits the session holds, both in place.
# The count it returns is how many things it changed.
RecordCorrection = Callable[[Dict[str, Any], List[Dict[str, Any]]], int]


def follow_into_the_pilot_extract(correct: RecordCorrection, dry_run: bool) -> int:
    """Apply a per-record correction to every session of the pilot extract.

    Args:
        correct: The correction, given a session's patient and its visits.
        dry_run: When set, report without writing.

    Returns:
        How many things the correction changed across the extract.
    """
    extract = read(PILOT_EXTRACT)
    changed = 0
    for session in extract:
        patient = session.get("patient")
        if patient is None:
            continue
        changed += correct(patient, session.get("emr_timeline") or [])
    if changed and not dry_run:
        write(PILOT_EXTRACT, extract)
    return changed
