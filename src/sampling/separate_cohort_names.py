"""
Gives evaluation patients names that no training patient has.

Twenty-two evaluation patients share a full name with somebody in the training cohort. For a
benchmark that is a real leak: a model that memorised "Mukamana Mukandayisenga" from training
meets the name again at evaluation attached to a different person, and identity handling is one
of the things the benchmark is supposed to measure.

Only the evaluation side moves, and only the name: the same patient, the same chart, called
something else. Replacements come from `data/name_pools`, matched on nationality and sex, and
checked against every name in use in either cohort.

Usage:
    python src/sampling/separate_cohort_names.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.name_pools import candidate_names

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATIENTS, EVAL_PATIENTS = "patients.json", "patient_eval.json"
EVAL_EMR, EVAL_SEEDS = "emr_eval.json", "session_seeds_eval.json"

_NOTE_FIELDS = ("subjective", "objective", "assessment", "plan", "admission_diagnosis", "discharge_diagnosis",
                "hospital_course_narrative", "discharge_condition", "post_discharge_plan", "indication",
                "procedure_findings", "reason_for_visit", "interval_history", "impression", "disposition",
                "observations")


def taken_names(*cohorts: List[Dict[str, Any]]) -> Set[str]:
    """Every full name already in use across the given cohorts.

    Args:
        cohorts: Lists of biodata records.

    Returns:
        The names.
    """
    return {str(patient.get("name", "")) for cohort in cohorts for patient in cohort}


def replacement_for(patient: Dict[str, Any], taken: Set[str]) -> Optional[str]:
    """A name of the patient's own culture that nobody in either cohort is using.

    Args:
        patient: The biodata record to rename.
        taken: Names already in use.

    Returns:
        The new name, or `None` when the culture has no spare vocabulary.
    """
    for candidate in candidate_names(str(patient.get("nationality", "")), str(patient.get("sex", ""))):
        if candidate not in taken:
            return candidate
    return None


def renamed(text: str, old_name: str, new_name: str) -> str:
    """Prose in which the patient is called by their new name.

    The full name is replaced first, so a chart that writes "Mukamana Mukandayisenga" in one
    place and "Mukamana" in another ends up consistent rather than half-renamed.

    Args:
        text: One prose field.
        old_name: The name being retired.
        new_name: The name replacing it.

    Returns:
        The rewritten text.
    """
    old_parts, new_parts = old_name.split(), new_name.split()
    text = re.sub(rf"\b{re.escape(old_name)}\b", new_name, text)
    for old_part, new_part in zip(old_parts, new_parts):
        text = re.sub(rf"\b{re.escape(old_part)}\b", new_part, text)
    return text


def rename_patient(patient: Dict[str, Any], encounters: List[Dict[str, Any]], seed: Dict[str, Any],
                   new_name: str, tally: Counter) -> None:
    """Renames one patient everywhere their own records name them.

    Args:
        patient: The biodata record, modified in place.
        encounters: That patient's EMR encounters.
        seed: That patient's session seed.
        new_name: The name replacing the old one.
        tally: Counter of changes made, updated in place.
    """
    old_name = str(patient.get("name", ""))
    patient["name"] = new_name
    for field in ("proxy_details",):
        if isinstance(patient.get(field), str):
            patient[field] = renamed(patient[field], old_name, new_name)
    tally["patients_renamed"] += 1
    for encounter in encounters:
        body = (encounter.get("note") or {}).get("note") or {}
        for field in _NOTE_FIELDS:
            if isinstance(body.get(field), str):
                body[field] = renamed(body[field], old_name, new_name)
                tally["note_fields"] += 1
    for event in patient.get("expected_event_timeline") or []:
        if isinstance(event.get("encounter_summary"), str):
            event["encounter_summary"] = renamed(event["encounter_summary"], old_name, new_name)
            tally["timeline_summaries"] += 1
    for session in (seed or {}).get("sessions") or []:
        for segment in session.get("segments") or []:
            if isinstance(segment.get("details"), str):
                segment["details"] = renamed(segment["details"], old_name, new_name)
                tally["briefs"] += 1


def separate(train: List[Dict[str, Any]], evaluation: List[Dict[str, Any]], emr: Dict[str, Any],
             seeds: Dict[str, Any]) -> Counter:
    """Renames every evaluation patient whose name a training patient already has.

    Args:
        train: Training biodata records.
        evaluation: Evaluation biodata records.
        emr: Evaluation encounters keyed by MRN.
        seeds: Evaluation session seeds keyed by MRN.

    Returns:
        A tally of the changes made.
    """
    tally: Counter = Counter()
    training_names = taken_names(train)
    taken = taken_names(train, evaluation)
    for patient in evaluation:
        if str(patient.get("name", "")) not in training_names:
            continue
        new_name = replacement_for(patient, taken)
        if new_name is None:
            tally["left_alone_for_want_of_a_name"] += 1
            continue
        taken.add(new_name)
        rename_patient(patient, emr.get(patient["mrn_no"]) or [], seeds.get(patient["mrn_no"]) or {},
                       new_name, tally)
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Separates the two cohorts' names and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the renames without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    train, evaluation = _load(TRAIN_PATIENTS), _load(EVAL_PATIENTS)
    emr, seeds = _load(EVAL_EMR), _load(EVAL_SEEDS)
    tally = separate(train, evaluation, emr, seeds)
    print("[eval] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "no shared names"))
    if not args.dry_run:
        _save(EVAL_PATIENTS, evaluation)
        _save(EVAL_EMR, emr)
        _save(EVAL_SEEDS, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
