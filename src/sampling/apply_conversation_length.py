"""
Rescales every session's turn budget to the person having the conversation.

Turn counts were drawn independently of the persona, so chat style, data cost and connectivity
had no effect on how long a session ran. `sampling/conversation_length` turns them into one
bounded multiplier; this pass applies it to each segment's `estimated_turns`, rebuilds the
session's `total_turns` from them, and adds a sentence to each brief saying what register and
what length the conversation should have.

The multipliers are normalised against the cohort mean before they are applied, so the corpus
keeps its overall size: what moves is which sessions are long and which are short.

Usage:
    python src/sampling/apply_conversation_length.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.conversation import negotiation_turns
from schema.conversations import MAX_TOTAL_TURNS, MIN_TOTAL_TURNS
from sampling.conversation_length import length_note, normalised, raw_multiplier, session_turns

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)
_EXISTING_NOTE = re.compile(r"\s*Length and register: .*?turns rather than settling into a long, even back-and-forth\.")
# The turn count as first planned, kept so that rerunning rescales from the plan rather than
# compounding on top of the previous run.
PLANNED_TURNS = "planned_turns"


def cohort_mean_multiplier(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> float:
    """The mean raw multiplier across the cohort, which the per-session ones are divided by.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        The mean, or 1.0 for an empty cohort.
    """
    multipliers = []
    for patient in patients:
        seed = seeds.get(patient.get("mrn_no")) or {}
        profile = seed.get("linguistic_profile") or {}
        multipliers.extend(raw_multiplier(patient, profile) for _ in seed.get("sessions") or [])
    return mean(multipliers) if multipliers else 1.0


def rescale_session(session: Dict[str, Any], multiplier: float, profile: Dict[str, Any], tally: Counter) -> None:
    """Rescales one session's segments and records the register in their briefs.

    Args:
        session: The session record, modified in place.
        multiplier: The session's normalised multiplier.
        profile: The seed's linguistic profile.
        tally: Counter of changes made, updated in place.
    """
    segments = session.get("segments") or []
    # A negotiated booking's turns are additional to clinical depth, not a share of it
    # (sampling/conversation.estimate_segment_turns), so the persona multiplier is applied to
    # the clinical part only and the allowance is handed back whole.
    bonuses = [negotiation_turns(segment) for segment in segments]
    planned = [int(segment.setdefault(PLANNED_TURNS, segment.get("estimated_turns") or 0)) - bonus
               for segment, bonus in zip(segments, bonuses)]
    bounds = (MIN_TOTAL_TURNS - sum(bonuses), MAX_TOTAL_TURNS - sum(bonuses))
    for segment, clinical, bonus in zip(segments, session_turns(planned, multiplier, bounds), bonuses):
        if clinical + bonus != segment.get("estimated_turns"):
            segment["estimated_turns"] = clinical + bonus
            tally["segments_rescaled"] += 1
        segment.pop("base_estimated_turns", None)
    session["total_turns"] = sum(int(segment.get("estimated_turns") or 0) for segment in segments)
    note = length_note(profile, session["total_turns"])
    for segment in segments:
        details = _EXISTING_NOTE.sub("", str(segment.get("details", "")))
        segment["details"] = f"{details} {note}".strip()
        tally["briefs_annotated"] += 1


def apply_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Tuple[Counter, int, int]:
    """Rescales every session in one cohort.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        The tally, the total turns before, and the total turns after.
    """
    tally: Counter = Counter()
    corpus_mean = cohort_mean_multiplier(patients, seeds)
    before = after = 0
    for patient in patients:
        seed = seeds.get(patient.get("mrn_no")) or {}
        profile = seed.get("linguistic_profile") or {}
        multiplier = normalised(raw_multiplier(patient, profile), corpus_mean)
        for session in seed.get("sessions") or []:
            before += sum(int(s.get(PLANNED_TURNS, s.get("estimated_turns") or 0))
                          for s in session.get("segments") or [])
            rescale_session(session, multiplier, profile, tally)
            after += session["total_turns"]
    return tally, before, after


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Rescales both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the rescaling without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally, before, after = apply_cohort(patients, seeds)
        drift = 100 * (after - before) / before if before else 0.0
        print(f"[{cohort}] " + ", ".join(f"{key}={value}" for key, value in sorted(tally.items()))
              + f", total turns {before} -> {after} ({drift:+.2f}%)")
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
