"""
Rewrites the reason-for-asking that contradicts the patient's own record.

`data/presentation_axes` drew "what brought them here today" from one pool for everybody, so
hundreds of briefs open a patient recorded as using no traditional or complementary medicine
with a home remedy that has stopped working. The pool is now conditioned on that record; this
pass brings the briefs already written into line by re-drawing the same axis with the same
segment key, so a segment keeps every other part of its brief.

Usage:
    python src/sampling/repair_prompted_today.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.presentation_axes import prompted_today

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)
CONTRADICTED_PROMPT = "what brought them here today is that a home remedy has stopped working"


def segment_keys(mrn: str, session_id: str, segment: Dict[str, Any]) -> Tuple[str, ...]:
    """The key `data/presentation_axes` draws a segment's axes with.

    Args:
        mrn: The patient's medical record number.
        session_id: The session the segment belongs to.
        segment: The segment record.

    Returns:
        The key tuple.
    """
    return (mrn, session_id, segment["segment_id"], segment["specific_condition_name"])


def repair_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Redraws the contradicted axis wherever it reached the wrong patient.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the segments rewritten.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient.get("mrn_no")
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if not isinstance(details, str) or CONTRADICTED_PROMPT not in details:
                    continue
                redrawn = prompted_today(patient, *segment_keys(mrn, session["session_id"], segment))
                if redrawn == CONTRADICTED_PROMPT:
                    tally["kept_for_a_traditional_medicine_user"] += 1
                    continue
                segment["details"] = details.replace(CONTRADICTED_PROMPT, redrawn)
                tally["redrawn"] += 1
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Repairs both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the repairs without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = repair_cohort(patients, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to repair"))
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
