"""
Makes the stroke a late effect follows come before it.

Twenty-four records open with a visit coded "Hemiparesis as a late effect of ischaemic stroke" and
then admit an acute stroke a year or more later. Read as one stroke that is impossible: the weakness
is dated before the event that caused it. Read as two it is ordinary medicine -- a patient left
hemiparetic by an earlier stroke has another -- and that is what the records almost say already.
Twenty-two of the twenty-four carry chronic post-stroke care on their problem list, which places the
first stroke before the record begins, and half of the acute admissions mention a known stroke in
their own prose.

So the fix is to finish what the records started. The problem list says the patient was already
post-stroke wherever it did not. The acute admission is coded as the recurrence it is, so nothing
reads it as the cause of a weakness that predates it. And the one admission that claims no prior
stroke stops claiming it.

Usage:
    python src/sampling/let_the_stroke_precede_its_late_effect.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The corpus hyphenates "post-stroke" three ways -- plain, non-breaking and as an en dash -- and a
# pattern that reads only the plain one lets a late effect pass for an acute stroke.
A_HYPHEN = r"[-\u2010\u2011\u2013]?"
A_LATE_EFFECT = re.compile(rf"late effects? of|as a late effect|post{A_HYPHEN}stroke", re.I)
AN_ACUTE_STROKE = re.compile(r"\bstroke\b|cerebral infarction|cerebrovascular accident|\bCVA\b", re.I)
NOT_AN_ACUTE_STROKE = re.compile(
    rf"post{A_HYPHEN}stroke|heat stroke|mini{A_HYPHEN}stroke|late effect|sequela", re.I)
# What the problem list says when the first stroke happened before the record begins.
A_STROKE_ALREADY_BEHIND_THEM = "Chronic post-stroke care"
ALREADY_ON_THE_LIST = re.compile(rf"post{A_HYPHEN}stroke", re.I)
# How the coding names a stroke in a patient who has had one before.
A_RECURRENCE = "Recurrent "
ALREADY_A_RECURRENCE = re.compile(r"^recurrent\b", re.I)
# A note cannot call an admission the patient's first stroke when their weakness long predates it.
A_FIRST_STROKE_DENIED: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"no (?:prior|previous|known) history of stroke", re.I), "a previous stroke on record"),
    (re.compile(r"no (?:prior|previous|known) stroke", re.I), "a previous stroke"),
    (re.compile(r"first[- ]ever stroke", re.I), "recurrent stroke"),
    (re.compile(r"first episode of stroke", re.I), "further episode of stroke"),
)
# A late effect recorded within a month of the stroke is the same admission written twice.
THE_SAME_ADMISSION_WITHIN_DAYS = 30.0


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _diagnoses_of(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What one visit was coded for."""
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def _named(encounter: Dict[str, Any]) -> str:
    """Everything one visit was coded for, as one string."""
    return " | ".join(str(item.get("name") or "") for item in _diagnoses_of(encounter))


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections."""
    return (encounter.get("note") or {}).get("note") or {}


def the_late_effect_without_its_cause(encounters: List[Dict[str, Any]]) -> Optional[float]:
    """When a late effect is recorded that no earlier stroke in the record explains.

    Args:
        encounters: The patient's visits.

    Returns:
        The day of the earliest acute stroke, or `None` when the record is already in order.
    """
    dated = [(days, encounter) for encounter in encounters
             if (days := _days_ago(encounter)) is not None]
    strokes = [days for days, encounter in dated
               if AN_ACUTE_STROKE.search(_named(encounter))
               and not NOT_AN_ACUTE_STROKE.search(_named(encounter))]
    if not strokes:
        return None
    first_stroke = max(strokes)
    behind_it = [days for days, encounter in dated if A_LATE_EFFECT.search(_named(encounter))
                 and days > first_stroke + THE_SAME_ADMISSION_WITHIN_DAYS]
    return first_stroke if behind_it else None


def _listed(patient: Dict[str, Any]) -> bool:
    """Whether the problem list already places a stroke behind the patient."""
    return bool(ALREADY_ON_THE_LIST.search(" | ".join(
        str(item) for item in patient.get("medical_conditions") or [])))


def _coded_as_a_recurrence(encounter: Dict[str, Any]) -> int:
    """Name one visit's stroke as the recurrence it is, in place.

    Args:
        encounter: The acute admission.

    Returns:
        How many diagnoses were renamed.
    """
    renamed = 0
    for item in _diagnoses_of(encounter):
        name = str(item.get("name") or "")
        if (AN_ACUTE_STROKE.search(name) and not NOT_AN_ACUTE_STROKE.search(name)
                and not ALREADY_A_RECURRENCE.search(name)):
            item["name"] = A_RECURRENCE + name[0].lower() + name[1:]
            renamed += 1
    return renamed


def _first_stroke_claims_dropped(encounter: Dict[str, Any]) -> int:
    """Stop one note claiming the patient had never had a stroke, in place.

    Args:
        encounter: The acute admission.

    Returns:
        How many passages were corrected.
    """
    corrected = 0
    for section, written in _notes_of(encounter).items():
        if not isinstance(written, str):
            continue
        settled = written
        for denial, instead in A_FIRST_STROKE_DENIED:
            settled = denial.sub(instead, settled)
        if settled != written:
            _notes_of(encounter)[section] = settled
            corrected += 1
    return corrected


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Put the first stroke behind the late effect it caused, in place.

    Args:
        patient: The patient, whose problem list carries the stroke already behind them.
        encounters: Their visits.

    Returns:
        What was changed, by kind.
    """
    first_stroke = the_late_effect_without_its_cause(encounters)
    if first_stroke is None:
        return {}
    done = {"problem lists": 0, "admissions coded as recurrences": 0, "denials dropped": 0}
    if not _listed(patient):
        patient.setdefault("medical_conditions", []).append(A_STROKE_ALREADY_BEHIND_THEM)
        done["problem lists"] = 1
    for encounter in encounters:
        if _days_ago(encounter) != first_stroke:
            continue
        done["admissions coded as recurrences"] += _coded_as_a_recurrence(encounter)
        done["denials dropped"] += _first_stroke_claims_dropped(encounter)
    return done


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's strokes and the weakness they left."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally = {"patients": 0, "problem lists": 0, "admissions coded as recurrences": 0, "denials dropped": 0}
    for patient in patients:
        done = settled(patient, emr.get(patient["mrn_no"]) or [])
        if not done:
            continue
        tally["patients"] += 1
        for key, count in done.items():
            tally[key] += count
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return tally


def main() -> None:
    """Let every stroke come before the weakness it left."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
