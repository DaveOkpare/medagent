"""
Brings two notes' reasoning back in line with the patient the note is about.

A stroke note written for an older patient explains itself with "hypertension and atrial
fibrillation are the main risk factors assessed". Twenty-five encounters carry that sentence on
patients under 35 who have neither, and whose work-up therefore never looks for what actually
causes stroke at that age in this setting: sickle cell disease, rheumatic or structural heart
disease, HIV vasculopathy, thrombophilia. The diagnosis is right and stays; the aetiology
paragraph and the investigations that follow from it are replaced.

The second pass is narrower. A dehydration label is a clinical grade, not a free-text
adjective: an infant recorded at 65/39 with a pulse of 157 and a respiratory rate of 51 has
severe dehydration whatever the diagnosis line says, and the severity and the antibiotic
decision both follow from that grade.

Usage:
    python src/sampling/repair_recorded_reasoning.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)
DAYS_PER_YEAR = 365.25

# ==========================================================================
# STROKE IN A YOUNG ADULT
# ==========================================================================

YOUNG_STROKE_MAX_AGE = 35.0
_ISCHAEMIC_STROKE = re.compile(r"isch[ae]?emic stroke", re.I)
_VASCULAR_BACKGROUND = re.compile(r"hypertension|atrial fibrillation|diabetes|sickle|rheumatic heart|hiv", re.I)
_OLDER_AETIOLOGY = re.compile(r"hypertension and atrial fibrillation are the main risk factors assessed", re.I)
YOUNG_STROKE_AETIOLOGY = (
    "at this age the cause is established rather than assumed, so sickle cell status, echocardiography for "
    "rheumatic or structural heart disease, HIV status and a thrombophilia screen decide secondary prevention")
YOUNG_STROKE_INVESTIGATIONS = ("Sickling Test and Haemoglobin Electrophoresis", "Echocardiogram",
                               "HIV Rapid Test", "Thrombophilia Screen")
_INVESTIGATION_LINE = re.compile(r"(Investigations:\s*)(.+?)(\.\s)", re.S)


def _age_at(patient: Dict[str, Any], date_offset: Any) -> float:
    """The patient's age at an encounter."""
    days_ago = parse_date_offset_days_ago(date_offset) or 0.0
    return float(patient.get("age", 0)) - days_ago / DAYS_PER_YEAR


def is_young_stroke(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Whether this is a stroke in someone too young for the recorded aetiology.

    Args:
        patient: The biodata record.
        encounter: The EMR encounter.

    Returns:
        `True` when the note explains the stroke by risk factors the patient does not have.
    """
    metadata = encounter.get("metadata") or {}
    names = " ".join([metadata.get("linked_condition") or ""]
                     + [d.get("name", "") for d in metadata.get("diagnoses") or []])
    body = (encounter.get("note") or {}).get("note") or {}
    background = " ".join(patient.get("medical_conditions") or [])
    return bool(_ISCHAEMIC_STROKE.search(names)
                and _age_at(patient, metadata.get("date_offset")) < YOUNG_STROKE_MAX_AGE
                and not _VASCULAR_BACKGROUND.search(background)
                and _OLDER_AETIOLOGY.search(str(body.get("assessment", ""))))


def with_investigations(plan: str, extra: Iterable[str]) -> str:
    """A plan whose investigation line also orders the tests the aetiology needs.

    Args:
        plan: The plan as written.
        extra: Investigations to add, skipping any already ordered.

    Returns:
        The rewritten plan.
    """
    match = _INVESTIGATION_LINE.search(plan)
    if not match:
        return plan
    ordered = match.group(2)
    added = [test for test in extra if test.lower() not in ordered.lower()]
    if not added:
        return plan
    return plan[:match.start(2)] + ", ".join([ordered] + added) + plan[match.end(2):]


def repair_young_stroke(patient: Dict[str, Any], encounter: Dict[str, Any], tally: Counter) -> None:
    """Replaces an older patient's stroke aetiology with a young adult's.

    Args:
        patient: The biodata record.
        encounter: The EMR encounter, modified in place.
        tally: Counter of repairs made, updated in place.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    body["assessment"] = _OLDER_AETIOLOGY.sub(YOUNG_STROKE_AETIOLOGY, str(body.get("assessment", "")))
    tally["stroke_aetiology_rewritten"] += 1
    if isinstance(body.get("plan"), str):
        rewritten = with_investigations(body["plan"], YOUNG_STROKE_INVESTIGATIONS)
        if rewritten != body["plan"]:
            body["plan"] = rewritten
            tally["stroke_workup_extended"] += 1


# ==========================================================================
# A DEHYDRATION GRADE THE VITAL SIGNS CONTRADICT
# ==========================================================================

_UNDERSTATED_DEHYDRATION = re.compile(r"\b(some|mild|no) dehydration\b", re.I)
SEVERE_DEHYDRATION = "severe dehydration"
# Systolic pressure, pulse and respiratory rate at which a child of this age is in shock.
_SHOCK_THRESHOLDS: Tuple[Tuple[float, int, int, int], ...] = (
    (1.0, 70, 160, 60), (5.0, 75, 140, 40), (12.0, 85, 130, 30), (200.0, 90, 120, 28),
)


def in_shock(age: float, vitals: Dict[str, Any]) -> bool:
    """Whether the recorded vital signs are those of circulatory shock at this age.

    Args:
        age: The patient's age at the encounter.
        vitals: The recorded vital signs.

    Returns:
        `True` when any of pressure, pulse or respiratory rate crosses the age threshold.
    """
    try:
        systolic = int(str(vitals.get("BP", "")).split("/")[0])
    except (TypeError, ValueError):
        return False
    for max_age, floor_systolic, ceiling_pulse, ceiling_respiration in _SHOCK_THRESHOLDS:
        if age < max_age:
            return (systolic < floor_systolic or (vitals.get("PR") or 0) > ceiling_pulse
                    or (vitals.get("RR") or 0) > ceiling_respiration)
    return False


def repair_dehydration_grade(patient: Dict[str, Any], encounter: Dict[str, Any], tally: Counter) -> None:
    """Regrades a dehydration label that the recorded physiology contradicts.

    Args:
        patient: The biodata record.
        encounter: The EMR encounter, modified in place.
        tally: Counter of repairs made, updated in place.
    """
    metadata = encounter.get("metadata") or {}
    diagnoses = metadata.get("diagnoses") or []
    names = " ".join([d.get("name", "") for d in diagnoses])
    if not _UNDERSTATED_DEHYDRATION.search(names):
        return
    if not in_shock(_age_at(patient, metadata.get("date_offset")), encounter.get("vitals") or {}):
        return
    for diagnosis in diagnoses:
        diagnosis["name"] = _UNDERSTATED_DEHYDRATION.sub(SEVERE_DEHYDRATION, diagnosis.get("name", ""))
    metadata["severity"] = "Life Threatening"
    body = (encounter.get("note") or {}).get("note") or {}
    for field, text in list(body.items()):
        if isinstance(text, str):
            body[field] = _UNDERSTATED_DEHYDRATION.sub(SEVERE_DEHYDRATION, text)
    body["assessment"] = re.sub(r",\s*moderate presentation", ", life-threatening presentation",
                                str(body.get("assessment", "")), flags=re.I)
    _regrade_timeline(patient, metadata, tally)
    tally["dehydration_regraded"] += 1


def _regrade_timeline(patient: Dict[str, Any], metadata: Dict[str, Any], tally: Counter) -> None:
    """Carries a regraded severity into the planned event the encounter realises."""
    for event in patient.get("expected_event_timeline") or []:
        if event.get("event_index") != metadata.get("event_index"):
            continue
        if event.get("severity") != metadata.get("severity"):
            event["severity"] = metadata.get("severity")
            tally["timeline_regraded"] += 1
        for field in ("linked_condition", "encounter_summary"):
            if isinstance(event.get(field), str):
                event[field] = _UNDERSTATED_DEHYDRATION.sub(SEVERE_DEHYDRATION, event[field])


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any]) -> Counter:
    """Runs both passes over one cohort.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.

    Returns:
        A tally of the repairs made.
    """
    tally: Counter = Counter()
    for patient in patients:
        for encounter in emr.get(patient.get("mrn_no")) or []:
            if is_young_stroke(patient, encounter):
                repair_young_stroke(patient, encounter, tally)
            repair_dehydration_grade(patient, encounter, tally)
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

    for cohort, patients_file, emr_file in COHORT_FILES:
        patients, emr = _load(patients_file), _load(emr_file)
        tally = repair_cohort(patients, emr)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to repair"))
        if not args.dry_run:
            _save(patients_file, patients)
            _save(emr_file, emr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
