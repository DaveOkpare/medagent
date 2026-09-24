"""
Gives every session a supplementary tool list alongside the mandatory one.

A session that declares only the tools it must call hands the assistant the answer. This pass
writes `supplementary_tools` next to the existing `tool_list`, holding the calls that are
reasonable for this patient and this conversation without being required -- most importantly
the escalation tools, so that declining to dispatch an ambulance is a choice the transcript
records rather than an option that was never offered.

Usage:
    python src/sampling/add_supplementary_tools.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.supplementary_tools import context_of, supplementary_tools_for

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)


def annotate_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Writes `supplementary_tools` onto every session in one cohort.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the sessions written and the tools offered.
    """
    tally: Counter = Counter()
    for patient in patients:
        sessions = (seeds.get(patient.get("mrn_no")) or {}).get("sessions") or []
        for position, session in enumerate(sessions):
            offered = supplementary_tools_for(context_of(session, patient, is_first_session=position == 0))
            if session.get("supplementary_tools") == offered:
                continue
            session["supplementary_tools"] = offered
            tally["sessions_annotated"] += 1
            tally["tools_offered"] += len(offered)
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Annotates both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the annotations without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = annotate_cohort(patients, seeds)
        sessions, tools = tally["sessions_annotated"], tally["tools_offered"]
        average = tools / sessions if sessions else 0
        print(f"[{cohort}] sessions annotated={sessions}, mean supplementary tools per session={average:.1f}")
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
