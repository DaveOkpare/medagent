"""
Rewrites the evaluation assessments that the training cohort already contains word for word.

154 assessment paragraphs appear identically in both cohorts, covering 306 evaluation
encounters. Paraphrasing alone would not fix the leak -- both cohorts still come from the same
template -- but the form the sentence takes is itself a thing a model can memorise, and the
evaluation set is supposed to be the harder one.

So the evaluation copies are turned round: where the training note states its conclusion and
then justifies it, the evaluation note reasons first and names the conclusion at the end, the
way a registrar writes an impression. Every clinical fact, the diagnosis and the severity all
survive; what changes is that the evaluation set no longer rewards recognising a sentence.

Usage:
    python src/sampling/separate_cohort_assessments.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATIENTS, TRAIN_EMR = "patients.json", "emr.json"
EVAL_PATIENTS, EVAL_EMR = "patient_eval.json", "emr_eval.json"

# "<Diagnosis>, <severity> presentation[ on a background of ...]. <reasoning>"
_CONCLUSION_FIRST = re.compile(
    r"^(?P<diagnosis>[^.]+?),\s*(?P<severity>stable|mild|moderate|severe|life-threatening|life threatening)"
    r"\s+presentation(?P<background>[^.]*)\.\s*(?P<reasoning>.+)$", re.S | re.I)
_REASONING_FIRST = re.compile(r"\bImpression:\s", re.I)


def reasoning_first(assessment: str) -> Optional[str]:
    """The same assessment with its reasoning before its conclusion.

    Args:
        assessment: The assessment as written.

    Returns:
        The rewritten paragraph, or `None` when the paragraph is not in the form this rewrites
        (or has already been rewritten).
    """
    if _REASONING_FIRST.search(assessment):
        return None
    match = _CONCLUSION_FIRST.match(assessment.strip())
    if not match:
        return None
    reasoning = match.group("reasoning").strip()
    background = match.group("background").strip()
    conclusion = f"{match.group('diagnosis').strip()}, {match.group('severity').lower()}"
    tail = f" {background}" if background else ""
    return f"{reasoning} Impression: {conclusion}{tail}."


def _anonymised(text: str, own_name: str) -> str:
    """The paragraph with the patient's name removed, so two cohorts can be compared."""
    for part in str(own_name).split():
        text = re.sub(rf"\b{re.escape(part)}\b", "«PT»", text)
    return re.sub(r"\s+", " ", text).strip()


def assessments_in(patients: List[Dict[str, Any]], emr: Dict[str, Any]) -> Set[str]:
    """Every assessment a cohort holds, with names removed.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.

    Returns:
        The comparable forms.
    """
    forms: Set[str] = set()
    for patient in patients:
        for encounter in emr.get(patient.get("mrn_no")) or []:
            body = (encounter.get("note") or {}).get("note") or {}
            text = body.get("assessment")
            if isinstance(text, str) and text:
                forms.add(_anonymised(text, patient.get("name", "")))
    return forms


def separate(evaluation: List[Dict[str, Any]], eval_emr: Dict[str, Any], shared_with_train: Set[str]) -> Counter:
    """Turns every shared evaluation assessment round.

    Args:
        evaluation: Evaluation biodata records.
        eval_emr: Evaluation encounters keyed by MRN.
        shared_with_train: Assessment forms the training cohort also holds.

    Returns:
        A tally of the rewrites made.
    """
    tally: Counter = Counter()
    for patient in evaluation:
        for encounter in eval_emr.get(patient.get("mrn_no")) or []:
            body = (encounter.get("note") or {}).get("note") or {}
            text = body.get("assessment")
            if not isinstance(text, str) or _anonymised(text, patient.get("name", "")) not in shared_with_train:
                continue
            rewritten = reasoning_first(text)
            if rewritten is None:
                tally["left_in_its_own_form"] += 1
                continue
            body["assessment"] = rewritten
            tally["assessments_reversed"] += 1
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Separates the two cohorts' assessments and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the rewrites without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    train, evaluation = _load(TRAIN_PATIENTS), _load(EVAL_PATIENTS)
    train_emr, eval_emr = _load(TRAIN_EMR), _load(EVAL_EMR)
    shared = assessments_in(train, train_emr) & assessments_in(evaluation, eval_emr)
    tally = separate(evaluation, eval_emr, shared)
    print(f"[eval] shared with train={len(shared)}, "
          + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to rewrite"))
    if not args.dry_run:
        _save(EVAL_EMR, eval_emr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
