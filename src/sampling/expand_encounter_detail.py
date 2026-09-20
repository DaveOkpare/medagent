"""
Brings thin encounters up to what a clinician would actually have written and ordered.

Some encounters in this corpus were written before the clinical library existed and read
like a summary rather than a note: a line of history with no negatives, an examination with
no findings, an assessment that names the diagnosis without saying why, a plan with no
safety-net, and no investigations at all on an admission. A record an assistant is expected
to read back, explain and reason from cannot be that thin.

This pass fills the gaps rather than rewriting the prose. Anything the condition's own
authored template supplies and the encounter lacks is added: the pertinent negatives, the
examination findings, the clinical reasoning, the safety-net advice, and the labs, imaging
and drug orders that condition warrants at that severity. An admission with no bloods at all
gets the panel any ward would send on arrival.

What is already there is left alone. A note that already records its negatives keeps its own
wording, and a full note is not padded.

Usage:
    python src/sampling/expand_encounter_detail.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.condition_profiles import severity_rank
from data.encounter_clinical_library import ClinicalTemplate, has_template, lab, template_for
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.body_weight_coherence import recorded_weights
from sampling.emr_encounter_builder import (
    PatientRecord,
    clinical_reasoning,
    exam_text,
    lab_reports,
    measured_exam,
    medication_records,
    visit_patient,
)
from schema.base import SeverityLevel
from schema.EMR import EMRTimelineEvent

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORTS: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "emr.json"),
    ("eval", "patient_eval.json", "emr_eval.json"),
)

# A note shorter than this is missing something a clinician would have recorded. The corpus's
# own median sits comfortably above it, so a complete note is never padded.
THIN_NOTE_CHARACTERS = 900
_ADMISSION_SETTINGS = frozenset({"Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room"})

# What any ward sends on arrival, for an admission whose condition has no panel of its own.
ADMISSION_PANEL = lab(
    "Admission Screen", "blood",
    ("Haemoglobin", "11.8 g/dL", "9.4 g/dL*", "12.0-16.0 g/dL"),
    ("White cell count", "9.1 x10^9/L", "16.8 x10^9/L*", "4.0-11.0 x10^9/L"),
    ("Sodium", "138 mmol/L", "131 mmol/L*", "135-145 mmol/L"),
    ("Potassium", "4.1 mmol/L", "3.2 mmol/L*", "3.5-5.1 mmol/L"),
    ("Creatinine", "84 umol/L", "162 umol/L*", "60-110 umol/L"),
    ("Random blood glucose", "5.6 mmol/L", "3.1 mmol/L*", "3.9-7.8 mmol/L"),
)

# Which note field each missing piece of clinical content belongs in, per note type.
_NOTE_FIELDS: Dict[str, Dict[str, str]] = {
    "Outpatient SOAP Note (Fresh/Outpatient visits)": {
        "negatives": "subjective", "exam": "objective", "reasoning": "assessment", "safety_net": "plan"},
    "Inpatient Note": {
        "negatives": "subjective", "exam": "objective", "reasoning": "assessment", "safety_net": "plan"},
    "Hospital Discharge Summary": {
        "negatives": "hospital_course_narrative", "exam": "hospital_course_narrative",
        "reasoning": "discharge_diagnosis", "safety_net": "post_discharge_plan"},
    "ICU Daily Progress Note": {
        "negatives": "daily_notes", "exam": "observations", "reasoning": "assessment", "safety_net": "daily_notes"},
    "Surgical / Operative Procedure Note": {
        "negatives": "daily_notes", "exam": "observations", "reasoning": "assessment", "safety_net": "daily_notes"},
}


def _words(text: str) -> set:
    return set(re.findall(r"[a-z]{4,}", (text or "").lower()))


def without_what_is_already_said(note_text: str, content: str) -> str:
    """The clauses of a piece of template content that the note does not already state.

    An appended examination should not tell the reader that heart sounds are normal when the
    line above it already did.

    Args:
        note_text: The note field's current text.
        content: The template content being appended.

    Returns:
        The content with its already-stated clauses dropped, possibly empty.
    """
    kept = [clause.strip() for clause in content.split(",")
            if clause.strip() and not already_records(note_text, clause)]
    return ", ".join(kept)


def already_records(note_text: str, content: str) -> bool:
    """Whether a note already says what a piece of template content would add.

    Compares the content words rather than the exact wording, because a note written by hand
    says the same thing differently.

    Args:
        note_text: The note field's current text.
        content: The template content that might be appended.

    Returns:
        `True` when most of the content's distinctive words are already in the note.
    """
    wanted = _words(content)
    if not wanted:
        return True
    return len(wanted & _words(note_text)) / len(wanted) > 0.6


# ==========================================================================
# INVESTIGATIONS
# ==========================================================================

def missing_investigations(event: Dict[str, Any], template: Optional[ClinicalTemplate],
                           record: PatientRecord) -> Dict[str, List[Dict[str, Any]]]:
    """The labs, imaging and drug orders this encounter should carry and does not.

    Args:
        event: The EMR event.
        template: The condition's clinical template, when it has one.
        record: The patient and their measured weights.

    Returns:
        Field name to the records to write, for each field that is currently empty.
    """
    severe = severity_rank(event["metadata"]["severity"]) >= severity_rank(SeverityLevel.SEVERE.value)
    filled: Dict[str, List[Dict[str, Any]]] = {}
    if not event.get("lab_results"):
        if template and template.labs:
            filled["lab_results"] = lab_reports(template.labs, severe)
        elif event["metadata"]["setting"] in _ADMISSION_SETTINGS:
            filled["lab_results"] = [ADMISSION_PANEL.report(severe)]
    if not event.get("imaging_results") and template and template.imaging:
        studies = [study for study in template.imaging if severe or not study.only_when_severe]
        if studies:
            filled["imaging_results"] = [study.report(severe) for study in studies]
    if not event.get("medications") and template and template.drugs:
        visit = visit_patient(record, parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0)
        orders = template.severe_drugs if severe and template.severe_drugs else template.drugs
        records = medication_records(orders, visit)
        if records:
            filled["medications"] = records
    return filled


# ==========================================================================
# NOTE CONTENT
# ==========================================================================

def _clinical_content(template: ClinicalTemplate, event: Dict[str, Any], record: PatientRecord) -> Dict[str, str]:
    """The four pieces of a proper note, as this condition's template writes them."""
    severe = severity_rank(event["metadata"]["severity"]) >= severity_rank(SeverityLevel.SEVERE.value)
    visit = visit_patient(record, parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0)
    negatives = (template.severe_negatives if severe and template.severe_exam else template.pertinent_negatives) or ""
    return {
        "negatives": negatives,
        "exam": measured_exam(template, severe, visit) if exam_text(template, severe) else "",
        "reasoning": clinical_reasoning(template, severe),
        "safety_net": template.safety_net,
    }


def note_text_of(event: Dict[str, Any]) -> str:
    """Every prose field of an encounter note, joined."""
    body = (event.get("note") or {}).get("note") or {}
    return " ".join(value for value in body.values() if isinstance(value, str))


def expand_note(event: Dict[str, Any], template: ClinicalTemplate, record: PatientRecord) -> int:
    """Append the clinical content a thin note is missing, in place.

    Args:
        event: The EMR event.
        template: The condition's clinical template.
        record: The patient and their measured weights.

    Returns:
        How many pieces of content were added.
    """
    note = event["note"]
    fields = _NOTE_FIELDS.get(note["note_type"])
    body = note.get("note")
    if not fields or not isinstance(body, dict):
        return 0
    added = 0
    for piece, content in _clinical_content(template, event, record).items():
        field = fields.get(piece)
        if not content or not field or not isinstance(body.get(field), str):
            continue
        fresh = without_what_is_already_said(body[field], content)
        if not fresh or already_records(note_text_of(event), content):
            continue
        body[field] = f"{body[field].rstrip().rstrip('.')}. {fresh[0].upper()}{fresh[1:].rstrip('.')}."
        added += 1
    return added


# ==========================================================================
# THE PASS
# ==========================================================================

def expand_encounter(event: Dict[str, Any], record: PatientRecord) -> Counter:
    """Fill in one encounter's missing investigations and thin note, in place.

    Args:
        event: The EMR event.
        record: The patient and their measured weights.

    Returns:
        Counts of what was added.
    """
    condition = event["metadata"].get("linked_condition") or ""
    template = template_for(condition) if has_template(condition) else None
    counts: Counter = Counter()
    for field, records in missing_investigations(event, template, record).items():
        event[field] = records
        counts[field] += 1
    if template and len(note_text_of(event)) < THIN_NOTE_CHARACTERS:
        added = expand_note(event, template, record)
        counts["note_content"] += added
        counts["notes_expanded"] += bool(added)
    return counts


def run_cohort(patients_file: str, emr_file: str, dry_run: bool) -> Counter:
    """Expand every thin encounter in one cohort.

    Args:
        patients_file: The cohort's patients file name.
        emr_file: The cohort's EMR file name.
        dry_run: When set, report without writing.

    Returns:
        Counts of what was added across the cohort.
    """
    patients = {patient["mrn_no"]: patient for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, events in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        record = PatientRecord(patient=patient, weights=tuple(recorded_weights(events)))
        for event in events:
            counts.update(expand_encounter(event, record))
            EMRTimelineEvent.model_validate(event)
    if not dry_run:
        (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, patients_file, emr_file in COHORTS:
        counts = run_cohort(patients_file, emr_file, arguments.dry_run)
        print(f"{name}: {counts['lab_results']} encounters given bloods, {counts['imaging_results']} given imaging, "
              f"{counts['medications']} given drug orders, {counts['notes_expanded']} thin notes expanded "
              f"({counts['note_content']} pieces of clinical content added)")


if __name__ == "__main__":
    main()
