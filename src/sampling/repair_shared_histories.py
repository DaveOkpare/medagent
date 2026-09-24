"""
Breaks up the presenting histories that several patients share word for word.

A history shared by one patient and written once is fine. A history shared by fourteen is a
template showing through, and it is the first thing a model keyed to surface form will latch
onto. This pass finds the subjectives that recur across patients once the name is removed, and
rewrites each instance through `sampling/history_variation`, which moves the opening verb, the
way the duration is said and the order of the pertinent negatives while leaving every clinical
fact untouched.

Histories that only one patient has are not touched, so the diff stays proportionate to the
problem.

Usage:
    python src/sampling/repair_shared_histories.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.history_variation import canonical_history, varied_history

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)
HISTORY_FIELDS = ("subjective", "hospital_course_narrative")


def anonymised(text: str, own_name: str) -> str:
    """The history with the name removed and any earlier variation undone.

    Comparing canonical forms rather than current ones keeps this pass a pure function of the
    corpus it started from: a chart already rewritten still resolves to the template it came
    from, so a rerun reproduces the same result instead of shuffling the wording again.

    Args:
        text: The history as written.
        own_name: The patient's full name.

    Returns:
        The comparable form.
    """
    text = canonical_history(text)
    for part in str(own_name).split():
        text = re.sub(rf"\b{re.escape(part)}\b", "«PT»", text)
    return re.sub(r"\s+", " ", text).strip()


def _owners(patients: List[Dict[str, Any]], emr: Dict[str, Any]) -> Dict[str, Set[str]]:
    """Which patients tell each anonymised history.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.

    Returns:
        History to the MRNs that tell it.
    """
    owners: Dict[str, Set[str]] = defaultdict(set)
    for patient in patients:
        mrn = patient.get("mrn_no")
        for encounter in emr.get(mrn) or []:
            body = (encounter.get("note") or {}).get("note") or {}
            for field in HISTORY_FIELDS:
                text = body.get(field)
                if isinstance(text, str) and text:
                    owners[anonymised(text, patient.get("name", ""))].add(mrn)
    return owners


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any], shared: Set[str]) -> Counter:
    """Rewrites every shared history in one cohort.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.
        shared: The histories that more than one patient tells, across both cohorts.

    Returns:
        A tally of the histories rewritten.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient.get("mrn_no")
        for encounter in emr.get(mrn) or []:
            body = (encounter.get("note") or {}).get("note") or {}
            key = f"{mrn}-{(encounter.get('metadata') or {}).get('event_index')}"
            for field in HISTORY_FIELDS:
                text = body.get(field)
                if not isinstance(text, str) or anonymised(text, patient.get("name", "")) not in shared:
                    continue
                rewritten = varied_history(text, key)
                if rewritten != text:
                    body[field] = rewritten
                    tally[field] += 1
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
    parser.add_argument("--dry-run", action="store_true", help="report the rewrites without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    loaded = [(cohort, patients_file, emr_file, _load(patients_file), _load(emr_file))
              for cohort, patients_file, emr_file in COHORT_FILES]
    # A history shared across the two cohorts leaks the training set into the benchmark just as
    # surely as one shared within a cohort, so both are counted together.
    shared: Set[str] = set()
    seen: Dict[str, str] = {}
    for _, _, _, patients, emr in loaded:
        for history, mrns in _owners(patients, emr).items():
            if len(mrns) > 1 or history in seen:
                shared.add(history)
            seen[history] = next(iter(mrns))
    for cohort, _, emr_file, patients, emr in loaded:
        tally = repair_cohort(patients, emr, shared)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to rewrite"))
        if not args.dry_run:
            _save(emr_file, emr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
