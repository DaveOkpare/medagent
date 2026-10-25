"""Say a duration once.

Every encounter template writes its history as a complaint "for {duration}", and the generator
filled the duration with an onset instead on eighty-nine occasions: "rice-water stools, vomiting
and leg cramps for since this morning", "loin pain radiating to the groin for since this morning".
One of the two words is enough, and the onset is the one carrying the information.

The notes beneath these summaries say it properly -- none of them holds the phrase -- so only the
planned summaries and their highlights are touched. The briefs that quote a summary are brought
along by `let_the_recap_quote_the_visit_it_cites`, which owns that copy.

Usage:
    python src/sampling/let_a_duration_be_said_once.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "patients.json", "eval": "patient_eval.json"}
# The forty-session extract the eval pilot is drawn from, which every pass carries its own
# corrections into.
PILOT_EXTRACT = "eval_pilot_40_sessions.json"

# A duration and an onset written one after the other, and the onset alone.
IT_IS_SAID_TWICE = "for since "
IT_IS_SAID_ONCE = "since "


def the_duration_said_once(written: str) -> str:
    """One passage with the doubled duration said once.

    Args:
        written: The passage as the record holds it.

    Returns:
        The passage, with every doubling undone.
    """
    return written.replace(IT_IS_SAID_TWICE, IT_IS_SAID_ONCE)


def the_summaries_settled(patient: Dict[str, Any]) -> int:
    """Say every doubled duration in one record's planned timeline once, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.

    Returns:
        How many summaries and highlights changed.
    """
    changed = 0
    for entry in patient.get("expected_event_timeline") or ():
        written = str(entry.get("encounter_summary") or "")
        settled = the_duration_said_once(written)
        if settled != written:
            entry["encounter_summary"] = settled
            changed += 1
        for kind, listed in (entry.get("key_highlights") or {}).items():
            if not isinstance(listed, list):
                continue
            said_once = [the_duration_said_once(str(one)) for one in listed]
            if said_once != listed:
                changed += sum(1 for before, after in zip(listed, said_once) if before != after)
                entry["key_highlights"][kind] = said_once
    return changed


def the_pilot_settled(held: Any) -> Any:
    """The pilot extract with every doubled duration said once, wherever it is written.

    The extract holds its own copy of a patient, their visits and the notes beneath them, so the
    phrase is corrected in all of them rather than in the timeline alone.

    Args:
        held: The extract, or any part of it.

    Returns:
        The same shape, with the doubling undone.
    """
    if isinstance(held, str):
        return the_duration_said_once(held)
    if isinstance(held, dict):
        return {key: the_pilot_settled(value) for key, value in held.items()}
    if isinstance(held, list):
        return [the_pilot_settled(one) for one in held]
    return held


def _pilot(dry_run: bool) -> Dict[str, int]:
    """Settle the pilot extract's durations."""
    path = DATA_DIR / PILOT_EXTRACT
    if not path.exists():
        return {}
    held = json.loads(path.read_text(encoding="utf-8"))
    settled = the_pilot_settled(held)
    if settled == held:
        return {}
    if not dry_run:
        write(path, settled)
    return {"a duration said once in the pilot extract": 1}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's durations."""
    path = DATA_DIR / COHORT_FILES[cohort]
    patients = json.loads(path.read_text(encoding="utf-8"))
    changed = sum(the_summaries_settled(patient) for patient in patients)
    if changed and not dry_run:
        write(path, patients)
    return {"a duration said once": changed} if changed else {}


def main() -> None:
    """Let a duration be said once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    counted = {cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}
    counted["pilot"] = _pilot(arguments.dry_run)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
