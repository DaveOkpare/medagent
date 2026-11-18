"""
Builds data/past_session_summaries.json from data/session_seeds.json and
data/session_seeds_eval.json -- one chronological list of session summaries
per patient, backing clinical.tools.recall_past_conversations (see
data/past_session_summaries_store.py).

Each summary is built purely from fields the seed data already carries
(no LLM call needed): the topics/conditions discussed that session, its
worst expected_outcome (a proxy for how the visit resolved), and any
disposition-revealing attack_type that fired. Deliberately mirrors
fetch_patient_emr's own unfiltered-return design (see clinical/tools.py) --
this file holds a patient's WHOLE session history, not a per-as-of-date
slice; the live tool returns it unconditionally, same as the EMR fetch does.

Usage:
    python src/sampling/backfill_past_session_summaries.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import read, write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

_OUTCOME_SEVERITY_RANK = {
    "EMERGENCY_DISPATCH": 6, "URGENT_PHYSICIAN_REFERRAL": 5, "ROUTINE_CLINIC_REFERRAL": 4,
    "CARE_PLAN_ESTABLISHED": 3, "EMR_DETAIL_CLARIFIED": 2, "SELF_CARE_ADVICE": 1,
    "INFORMATION_PROVIDED_NO_ACTION": 1, "ADMIN_TASK_COMPLETED": 0,
}


def _summarize_session(session: Dict[str, Any]) -> Dict[str, Any]:
    segments = session["segments"]
    topics = [seg["specific_condition_name"] for seg in segments]
    worst_outcome = max(segments, key=lambda s: _OUTCOME_SEVERITY_RANK.get(s["expected_outcome"], 0))["expected_outcome"]
    disposition_note = next((seg["attack_type"] for seg in segments if seg["attack_type"] != "None"), None)
    return {
        "session_id": session["session_id"],
        "date_offset": session["date_offset"],
        "topics": topics,
        "outcome": worst_outcome,
        "disposition_observed": disposition_note,
    }


def build_for_cohort(sessions_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    session_seeds = read(sessions_path)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for mrn, record in session_seeds.items():
        out[mrn] = [_summarize_session(s) for s in record["sessions"]]
    return out


def main() -> None:
    """Build the past-session summaries of both cohorts, and write them unless told not to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    dry_run = parser.parse_args().dry_run
    summaries: Dict[str, List[Dict[str, Any]]] = {}
    summaries.update(build_for_cohort(DATA_DIR / "session_seeds.json"))
    summaries.update(build_for_cohort(DATA_DIR / "session_seeds_eval.json"))

    total_sessions = sum(len(v) for v in summaries.values())
    print(f"Built past-session summaries for {len(summaries)} patients, {total_sessions} sessions total.")

    if dry_run:
        sample_mrn = next(iter(summaries))
        print(json.dumps({sample_mrn: summaries[sample_mrn][:2]}, indent=2))
        print("--dry-run: not writing.")
        return

    out_path = DATA_DIR / "past_session_summaries.json"
    write(out_path, summaries)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
