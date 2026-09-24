"""
Redraws the three pooled sentences in every brief, now that the pools are conditioned.

`data/presentation_axes` used to hand every segment its reason for asking, its opening move and
the other voice in the room from one shared pool each -- ten, eight and six options for 16,928
segments, sampled round-robin. A model trained or judged on that can learn the frame instead of
the medicine: one brief in ten opened on "a relative who kept pushing them to ask", word for
word.

The pools are now widened and conditioned on the patient's own record, so this pass redraws all
three axes for the briefs already written, leaving every other sentence of each brief alone.
Each draw is a stable function of the segment, so a rerun reproduces it rather than reshuffling.

Usage:
    python src/sampling/repair_presentation_axes.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.presentation_axes import (
    HOW_THEY_ASK,
    WHAT_PROMPTED_TODAY,
    WHOSE_VOICE_IS_IN_THE_ROOM,
    how_they_ask,
    prompted_today,
    whose_voice,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)

# Each axis: its name, the pool the briefs were written from, and the conditioned draw.
Axis = Tuple[str, Sequence[str], Callable[..., str]]
AXES: Tuple[Axis, ...] = (
    ("prompt", WHAT_PROMPTED_TODAY, prompted_today),
    ("ask", HOW_THEY_ASK, how_they_ask),
    ("voice", WHOSE_VOICE_IS_IN_THE_ROOM, whose_voice),
)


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


def redrawn(details: str, patient: Dict[str, Any], keys: Tuple[str, ...], tally: Counter) -> str:
    """One brief with each pooled sentence replaced by the conditioned draw.

    Args:
        details: The brief as written.
        patient: The biodata record.
        keys: Identifies the segment.
        tally: Counter of redraws made, updated in place.

    Returns:
        The rewritten brief.
    """
    for name, pool, draw in AXES:
        replacement = draw(patient, *keys)
        if replacement in details:
            continue
        written = next((option for option in pool if option in details), None)
        if written is None:
            continue
        details = details.replace(written, replacement)
        tally[name] += 1
    return details


def repair_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Redraws all three axes across one cohort.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the redraws made, by axis.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient.get("mrn_no")
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if not isinstance(details, str):
                    continue
                rewritten = redrawn(details, patient, segment_keys(mrn, session["session_id"], segment), tally)
                if rewritten != details:
                    segment["details"] = rewritten
                    tally["segments_touched"] += 1
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Redraws both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the redraws without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = repair_cohort(patients, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to redraw"))
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
