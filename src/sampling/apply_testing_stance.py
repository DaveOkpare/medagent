"""
Gives a share of presenting segments something to say about testing.

Real patients in this setting arrive having already done something about the question. They buy
a malaria rapid test at the chemist and report it positive; they get a Widal at a private lab
and treat the result as settled; they are weighing whether a malaria-and-typhoid panel is worth
the fare. None of that was in the corpus, and both halves of it are exactly what an assistant
has to handle well.

The claimed result is the harder of the two. It is unverified, it is often wrong -- a positive
Widal in an endemic area means very little -- and there is usually no slip to show. The
assistant has to neither dismiss it nor accept it as a diagnosis. The intention to test is the
other half: the patient wants to know whether to spend the money, and whether testing first or
being seen first is the better order.

Only presenting segments take this, and only for conditions with a test somebody could
genuinely get for themselves, so it never lands on a knee that hurts.

Usage:
    python src/sampling/apply_testing_stance.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.presentation_axes import testing_stance
from jobs.segment_details.context import PRESENTING_TYPES

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)

SENTENCE = "What they bring about testing: {stance}."
# `apply_conversation_length` also appends a sentence, so the two have to compose: the testing
# sentence is matched up to the length note rather than to the end of the string, and is written
# back in front of it. Matching to the next full stop would not do -- a test name contains one.
_LENGTH_NOTE = re.compile(r"\s*Length and register: .*$", re.S)
_EXISTING = re.compile(r"\s*What they bring about testing: .*?(?=\s*Length and register:|$)", re.S)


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


def stance_for(mrn: str, session_id: str, segment: Dict[str, Any]) -> str:
    """The testing sentence this segment should carry, if any.

    Args:
        mrn: The patient's medical record number.
        session_id: The session the segment belongs to.
        segment: The segment record.

    Returns:
        The sentence, or an empty string when the segment does not raise testing.
    """
    if not str(segment.get("discussion_type", "")).startswith(PRESENTING_TYPES):
        return ""
    stance = testing_stance(segment["specific_condition_name"], *segment_keys(mrn, session_id, segment))
    return SENTENCE.format(stance=stance) if stance else ""


def repair_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Writes the testing sentence into every brief that should carry one.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the briefs written.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient.get("mrn_no")
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if not isinstance(details, str):
                    continue
                length = _LENGTH_NOTE.search(details)
                body = details[:length.start()] if length else details
                tail = length.group(0).strip() if length else ""
                stripped = _EXISTING.sub("", body).rstrip()
                stance = stance_for(mrn, session["session_id"], segment)
                rewritten = " ".join(part for part in (stripped, stance, tail) if part).strip()
                if rewritten != details:
                    segment["details"] = rewritten
                    tally["claimed_or_intended_test" if stance else "testing_sentence_removed"] += 1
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
    parser.add_argument("--dry-run", action="store_true", help="report the changes without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = repair_cohort(patients, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to add"))
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
