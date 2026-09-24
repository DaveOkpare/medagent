"""
Rewrites encounters whose clinical content does not fit the patient who owns them.

Applies `sampling/clinical_sex_age_fit` and `sampling/paediatric_prescribing` across both
cohorts: diagnosis names that carry the wrong sex or the wrong age group, note prose that
examines anatomy the patient does not have, investigations that cannot apply, imaging that
reports the wrong organs, and prescriptions a child is too young to receive.

A repair is not finished in the EMR. The planned timeline quotes each encounter's summary and
the session seeds quote the timeline, so the same rewrite runs over `expected_event_timeline`
and over every segment's `details`; otherwise a chat would go on discussing an ovary that the
chart no longer mentions.

Usage:
    python src/sampling/repair_clinical_sex_age_fit.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.clinical_sex_age_fit import (
    HIV_RAPID_TEST,
    HIV_RAPID_TEST_PANEL,
    Subject,
    applies_to,
    fitted_diagnosis_name,
    fitted_icd10_code,
    fitted_imaging_text,
    fitted_prose,
)
from sampling.paediatric_prescribing import Order, aligned_doses, rewritten_plan, substitute

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)
DAYS_PER_YEAR = 365.25
_NOTE_FIELDS = ("subjective", "objective", "assessment", "plan", "admission_diagnosis", "discharge_diagnosis",
                "hospital_course_narrative", "discharge_condition", "post_discharge_plan", "indication",
                "procedure_findings", "reason_for_visit", "interval_history", "impression", "disposition")
_IMAGING_FIELDS = ("description", "clinical_impression")


def subject_at(patient: Dict[str, Any], date_offset: Any) -> Subject:
    """The patient as they were at an encounter.

    Args:
        patient: The biodata record.
        date_offset: The encounter's offset from today, such as `-18 months`.

    Returns:
        Sex and age at that visit.
    """
    days_ago = parse_date_offset_days_ago(date_offset) or 0.0
    return Subject(sex=str(patient.get("sex", "")), age=float(patient.get("age", 0)) - days_ago / DAYS_PER_YEAR)


def _repair_diagnoses(metadata: Dict[str, Any], subject: Subject, tally: Counter) -> List[Tuple[str, str]]:
    """Renames the diagnoses and linked condition a template left unbranched.

    Args:
        metadata: The encounter metadata.
        subject: Who the record belongs to.
        tally: Counter of repairs made, updated in place.

    Returns:
        The (old name, new name) pairs, so prose that quotes the diagnosis can follow.
    """
    renames: List[Tuple[str, str]] = []
    for diagnosis in metadata.get("diagnoses") or []:
        name = diagnosis.get("name") or ""
        fitted = fitted_diagnosis_name(name, subject)
        if fitted != name:
            diagnosis["icd10_code"] = fitted_icd10_code(name, diagnosis.get("icd10_code", ""), subject)
            diagnosis["name"] = fitted
            renames.append((name, fitted))
            tally["diagnosis_renamed"] += 1
    linked = metadata.get("linked_condition")
    if linked and fitted_diagnosis_name(linked, subject) != linked:
        renames.append((linked, fitted_diagnosis_name(linked, subject)))
        metadata["linked_condition"] = fitted_diagnosis_name(linked, subject)
        tally["linked_condition_renamed"] += 1
    return renames


def _repair_note(note: Dict[str, Any], subject: Subject, renames: Sequence[Tuple[str, str]], tally: Counter) -> None:
    """Rewrites every prose field of a note to fit the patient.

    Args:
        note: The note record.
        subject: Who the record belongs to.
        renames: Diagnosis renames the prose repeats and must follow.
        tally: Counter of repairs made, updated in place.
    """
    body = note.get("note") or {}
    for field in _NOTE_FIELDS:
        original = body.get(field)
        if not isinstance(original, str):
            continue
        fitted = _with_renames(fitted_prose(original, subject), renames)
        if fitted != original:
            body[field] = fitted
            tally[f"note_{field}"] += 1


def _with_renames(text: str, renames: Sequence[Tuple[str, str]]) -> str:
    """Prose in which a renamed diagnosis is called by its new name."""
    for old, new in renames:
        text = text.replace(old, new)
    return text


def _repair_investigations(encounter: Dict[str, Any], subject: Subject, tally: Counter) -> None:
    """Replaces panels the patient's sex rules out and corrects the organs imaging reports.

    Args:
        encounter: The EMR encounter.
        subject: Who the record belongs to.
        tally: Counter of repairs made, updated in place.
    """
    panels = encounter.get("lab_results") or []
    kept = [panel for panel in panels if applies_to(panel.get("panel_name", ""), subject)]
    if len(kept) != len(panels):
        encounter["lab_results"] = kept
        tally["lab_panel_dropped"] += len(panels) - len(kept)
    _ensure_screening_panel(encounter, subject, tally)
    for study in encounter.get("imaging_results") or []:
        for field in _IMAGING_FIELDS:
            original = study.get(field)
            if isinstance(original, str) and fitted_imaging_text(original, subject) != original:
                study[field] = fitted_imaging_text(original, subject)
                tally["imaging_text"] += 1


def _ensure_screening_panel(encounter: Dict[str, Any], subject: Subject, tally: Counter) -> None:
    """Gives the plan's screening test a result to point at once a pregnancy test is gone."""
    if subject.is_female:
        return
    body = (encounter.get("note") or {}).get("note") or {}
    plan = " ".join(str(body.get(field, "")) for field in ("plan", "post_discharge_plan"))
    panels = encounter.setdefault("lab_results", [])
    if HIV_RAPID_TEST not in plan or any(HIV_RAPID_TEST in (p.get("panel_name") or "") for p in panels):
        return
    panels.append(dict(HIV_RAPID_TEST_PANEL))
    tally["screening_panel_added"] += 1


def _order_of(medication: Dict[str, Any]) -> Order:
    """The recorded prescription as an `Order`."""
    return Order(drug_name=str(medication.get("drug_name", "")), dosage=float(medication.get("dosage") or 0),
                 dosage_unit=str(medication.get("dosage_unit", "")), route=str(medication.get("route", "")),
                 frequency=str(medication.get("frequency", "")), duration=str(medication.get("duration", "")))


def _repair_prescriptions(encounter: Dict[str, Any], subject: Subject, tally: Counter) -> List[Tuple[Order, Order]]:
    """Swaps age-inappropriate drugs and rewrites the plan lines that name them.

    Args:
        encounter: The EMR encounter.
        subject: Who the record belongs to.
        tally: Counter of repairs made, updated in place.

    Returns:
        The (withdrawn, substituted) pairs, for propagation into the timeline and seeds.
    """
    metadata = encounter.get("metadata") or {}
    indication = " ".join([metadata.get("linked_condition") or ""]
                          + [d.get("name", "") for d in metadata.get("diagnoses") or []])
    weight = float((encounter.get("vitals") or {}).get("weight_kg") or 0)
    swaps: List[Tuple[Order, Order]] = []
    for medication in encounter.get("medications") or []:
        order = _order_of(medication)
        replacement = substitute(order, indication, subject.age, weight)
        if replacement is None:
            continue
        medication.update({"drug_name": replacement.drug_name, "dosage": replacement.dosage,
                           "dosage_unit": replacement.dosage_unit, "route": replacement.route,
                           "frequency": replacement.frequency, "duration": replacement.duration})
        swaps.append((order, replacement))
        tally["prescription_substituted"] += 1
    body = (encounter.get("note") or {}).get("note") or {}
    orders = [_order_of(medication) for medication in encounter.get("medications") or []]
    for field in _NOTE_FIELDS:
        if not isinstance(body.get(field), str):
            continue
        for withdrawn, substituted in swaps:
            body[field] = rewritten_plan(body[field], withdrawn, substituted)
        realigned = aligned_doses(body[field], orders)
        if realigned != body[field]:
            body[field] = realigned
            tally["plan_dose_realigned"] += 1
    return swaps


def _repair_timeline(patient: Dict[str, Any], swaps: Dict[int, List[Tuple[Order, Order]]],
                     renames: Dict[int, List[Tuple[str, str]]], tally: Counter) -> None:
    """Applies the same rewrite to the planned timeline the seeds quote.

    Args:
        patient: The biodata record.
        swaps: Prescription substitutions, keyed by event index.
        renames: Diagnosis renames, keyed by event index.
        tally: Counter of repairs made, updated in place.
    """
    for event in patient.get("expected_event_timeline") or []:
        subject = subject_at(patient, event.get("planned_date_offset"))
        index = event.get("event_index")
        for field in ("linked_condition", "encounter_summary"):
            original = event.get(field)
            if not isinstance(original, str):
                continue
            fitted = fitted_diagnosis_name(original, subject) if field == "linked_condition" else fitted_prose(original, subject)
            fitted = _with_renames(fitted, renames.get(index, []))
            for withdrawn, substituted in swaps.get(index, []):
                fitted = rewritten_plan(fitted, withdrawn, substituted)
            if fitted != original:
                event[field] = fitted
                tally[f"timeline_{field}"] += 1
        _repair_highlights(event, subject, swaps.get(index, []), renames.get(index, []), tally)


def _repair_highlights(event: Dict[str, Any], subject: Subject, swaps: Sequence[Tuple[Order, Order]],
                       renames: Sequence[Tuple[str, str]], tally: Counter) -> None:
    """Rewrites the highlight bullets that repeat the note's wording."""
    for name, bullets in (event.get("key_highlights") or {}).items():
        if not isinstance(bullets, list):
            continue
        for index, bullet in enumerate(bullets):
            if not isinstance(bullet, str):
                continue
            fitted = _with_renames(fitted_prose(fitted_diagnosis_name(bullet, subject), subject), renames)
            for withdrawn, substituted in swaps:
                fitted = rewritten_plan(fitted, withdrawn, substituted)
            if fitted != bullet:
                bullets[index] = fitted
                tally[f"highlight_{name}"] += 1


def _repair_segments(seed: Dict[str, Any], patient: Dict[str, Any], swaps: Dict[int, List[Tuple[Order, Order]]],
                     renames: Dict[int, List[Tuple[str, str]]], tally: Counter) -> None:
    """Applies the rewrite to the segment prose that quotes the chart.

    Only the quoted prose moves. A segment's `specific_condition_name` is the chat topic, not a
    diagnosis on this patient -- family planning is a subject a man may raise for himself -- so
    renaming it would distort the corpus topic distribution for no clinical gain.

    Args:
        seed: The patient's session seed.
        patient: The biodata record.
        swaps: Prescription substitutions, keyed by event index.
        renames: Diagnosis renames, keyed by event index.
        tally: Counter of repairs made, updated in place.
    """
    today = Subject(sex=str(patient.get("sex", "")), age=float(patient.get("age", 0)))
    every_swap = [swap for event_swaps in swaps.values() for swap in event_swaps]
    every_rename = [rename for event_renames in renames.values() for rename in event_renames]
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            original = segment.get("details")
            if not isinstance(original, str):
                continue
            fitted = _with_renames(fitted_prose(original, today), every_rename)
            for withdrawn, substituted in every_swap:
                fitted = rewritten_plan(fitted, withdrawn, substituted)
            if fitted != original:
                segment["details"] = fitted
                tally["segment_details"] += 1


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any]) -> Counter:
    """Repairs one cohort in place.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the repairs made.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient.get("mrn_no")
        swaps: Dict[int, List[Tuple[Order, Order]]] = {}
        diagnosis_renames: Dict[int, List[Tuple[str, str]]] = {}
        for encounter in emr.get(mrn) or []:
            metadata = encounter.get("metadata") or {}
            subject = subject_at(patient, metadata.get("date_offset"))
            renames = _repair_diagnoses(metadata, subject, tally)
            _repair_note(encounter.get("note") or {}, subject, renames, tally)
            if renames:
                diagnosis_renames[metadata.get("event_index")] = renames
            _repair_investigations(encounter, subject, tally)
            made = _repair_prescriptions(encounter, subject, tally)
            if made:
                swaps[metadata.get("event_index")] = made
        _repair_timeline(patient, swaps, diagnosis_renames, tally)
        if mrn in seeds:
            _repair_segments(seeds[mrn], patient, swaps, diagnosis_renames, tally)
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

    for cohort, patients_file, emr_file, seeds_file in COHORT_FILES:
        patients, emr, seeds = _load(patients_file), _load(emr_file), _load(seeds_file)
        tally = repair_cohort(patients, emr, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to repair"))
        if not args.dry_run:
            _save(patients_file, patients)
            _save(emr_file, emr)
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
