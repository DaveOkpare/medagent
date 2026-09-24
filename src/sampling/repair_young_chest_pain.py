"""
Rewrites young patients' chest-pain encounters onto a cause their age can actually have.

Fourteen encounters in the corpus run an acute-coronary-syndrome pathway on a 15- to 25-year-old.
Each is rebuilt here from `data/young_chest_pain`: the history, examination, reasoning,
investigations and drugs are replaced together, so the note stays internally consistent instead
of acquiring a new diagnosis over an old plan.

Which cause an encounter takes is decided by what it already records -- a reproducible
costochondral tenderness stays musculoskeletal, an ischaemic-looking ECG moves to one of the
causes that can produce one -- and then spread across the eligible causes by a stable hash, so
seven ST-change encounters do not all become the same pericarditis.

Usage:
    python src/sampling/repair_young_chest_pain.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.young_chest_pain import (
    COSTOCHONDRITIS,
    ISCHAEMIC_LOOKING,
    SEVERITY_IN_PROSE,
    Presentation,
    eligible,
)
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.repair_acute_vitals import rewritten_figures

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)
DAYS_PER_YEAR = 365.25

# Above this age an acute coronary syndrome is an ordinary thing to work up.
CORONARY_PLAUSIBLE_FROM_AGE = 25.0

_CHEST_PAIN = re.compile(r"chest pain", re.I)
_CORONARY_FRAMING = re.compile(r"ACS pathway|acute coronary|ischaemic features mandate", re.I)
_CHEST_WALL = re.compile(r"costochondral", re.I)
# The examination opens with the vital signs; only what follows them describes the patient.
_VITALS_PREFIX = re.compile(r"^(.*?\bweight [\d.]+ kg\.\s*)", re.S)


def _age_at(patient: Dict[str, Any], date_offset: Any) -> float:
    """The patient's age at an encounter."""
    days_ago = parse_date_offset_days_ago(date_offset) or 0.0
    return float(patient.get("age", 0)) - days_ago / DAYS_PER_YEAR


def needs_rewriting(encounter: Dict[str, Any], age: float) -> bool:
    """Whether this encounter works a young patient up for coronary disease.

    Args:
        encounter: The EMR encounter.
        age: The patient's age at the visit.

    Returns:
        `True` when the encounter is a chest-pain presentation framed as coronary below the age
        at which that is plausible.
    """
    if age >= CORONARY_PLAUSIBLE_FROM_AGE:
        return False
    metadata = encounter.get("metadata") or {}
    names = " ".join([metadata.get("linked_condition") or ""]
                     + [d.get("name", "") for d in metadata.get("diagnoses") or []])
    body = (encounter.get("note") or {}).get("note") or {}
    prose = " ".join(str(value) for value in body.values())
    return bool(_CHEST_PAIN.search(names) and _CORONARY_FRAMING.search(prose + names))


def chosen_presentation(encounter: Dict[str, Any], sex: str, age: float) -> Presentation:
    """The cause this encounter's own findings point to.

    Args:
        encounter: The EMR encounter.
        sex: The patient's recorded sex.
        age: The patient's age at the visit.

    Returns:
        One presentation from `data/young_chest_pain`.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    if _CHEST_WALL.search(str(body.get("objective", ""))):
        return COSTOCHONDRITIS
    candidates = [cause for cause in ISCHAEMIC_LOOKING if eligible(cause, sex, age)]
    metadata = encounter.get("metadata") or {}
    key = f"{metadata.get('mrn_no')}-{metadata.get('event_index')}".encode("utf-8")
    return candidates[int(hashlib.sha256(key).hexdigest()[:8], 16) % len(candidates)]


def _rebuilt_examination(existing: str, presentation: Presentation) -> str:
    """The examination with its findings replaced and its vital-sign prefix kept."""
    match = _VITALS_PREFIX.match(existing or "")
    prefix = match.group(1) if match else ""
    return f"{prefix}{presentation.examination}"


def _rebuilt_plan(presentation: Presentation, orders: List[Dict[str, Any]]) -> str:
    """A numbered plan whose drug lines match the orders the encounter now carries."""
    lines = [f"Investigations: {', '.join(presentation.investigations)}."]
    for order in orders:
        dose = order["dosage"]
        dose = int(dose) if float(dose).is_integer() else dose
        counts_days = re.match(r"^\d", str(order["duration"]))
        tail = f" for {order['duration']}" if counts_days else f", {order['duration']}"
        lines.append(f"{order['drug_name']} {dose} {order['dosage_unit']} {order['route']} "
                     f"{order['frequency']}{tail}.")
    lines.extend(presentation.directions)
    return " ".join(f"{number}. {line}" for number, line in enumerate(lines, start=1))


def _dosed(presentation: Presentation, weight_kg: float) -> List[Dict[str, Any]]:
    """The presentation's orders, with any weight-based one worked out for this patient."""
    orders = []
    for drug in presentation.drugs:
        record = drug.as_record()
        if record["dosage"] == 0.0:
            rate = re.search(r"([\d.]+)\s*mg/kg", str(record["duration"]))
            record["dosage"] = float(round((float(rate.group(1)) if rate else 1.0) * weight_kg / 10) * 10)
        orders.append(record)
    return orders


def rewrite(encounter: Dict[str, Any], patient: Dict[str, Any], presentation: Presentation) -> None:
    """Puts one encounter onto a new cause, note and orders together.

    Args:
        encounter: The EMR encounter, modified in place.
        patient: The biodata record that owns it.
        presentation: The cause to rewrite it onto.
    """
    metadata = encounter.get("metadata") or {}
    body = (encounter.get("note") or {}).get("note") or {}
    metadata["diagnoses"] = [{"name": presentation.diagnosis, "icd10_code": presentation.icd10_code}]
    if presentation.severity:
        metadata["severity"] = presentation.severity
    (encounter.setdefault("vitals", {})).update(presentation.vitals)
    weight = float((encounter.get("vitals") or {}).get("weight_kg") or 0)
    orders = _dosed(presentation, weight)
    encounter["medications"] = orders
    first_name = str(patient.get("name", "")).split()[0]
    severity = str(metadata.get("severity", ""))
    body["subjective"] = presentation.history.format(first=first_name)
    body["objective"] = rewritten_figures(_rebuilt_examination(str(body.get("objective", "")), presentation),
                                          encounter.get("vitals") or {})
    body["assessment"] = (f"{presentation.diagnosis}, {SEVERITY_IN_PROSE.get(severity, severity.lower())} "
                          f"presentation. {presentation.reasoning}")
    body["plan"] = _rebuilt_plan(presentation, orders)


def rebuilt_summary(patient: Dict[str, Any], metadata: Dict[str, Any], presentation: Presentation) -> str:
    """The planned timeline's one-paragraph account of the rewritten encounter.

    Args:
        patient: The biodata record.
        metadata: The encounter metadata, already rewritten.
        presentation: The cause the encounter now carries.

    Returns:
        The summary sentence the seeds quote.
    """
    first_name = str(patient.get("name", "")).split()[0]
    setting = str(metadata.get("setting", "clinic")).lower()
    return (f"{first_name} was seen in {setting} with {presentation.summary_complaint}. "
            f"{presentation.examination} Diagnosed with {presentation.diagnosis}; {presentation.summary_plan}.")


def _retimeline(patient: Dict[str, Any], metadata: Dict[str, Any], presentation: Presentation,
                seeds: Dict[str, Any], tally: Counter) -> None:
    """Brings the planned timeline and every brief that quotes it onto the new cause."""
    for event in patient.get("expected_event_timeline") or []:
        if event.get("event_index") != metadata.get("event_index"):
            continue
        previous = str(event.get("encounter_summary", ""))
        event["encounter_summary"] = rebuilt_summary(patient, metadata, presentation)
        event["severity"] = metadata.get("severity")
        event["key_highlights"] = {
            "diagnosis_highlights": [presentation.diagnosis],
            "vitals_highlights": [],
            "lab_highlights": list(presentation.investigations),
            "imaging_highlights": [],
            "medication_highlights": [f"{drug.drug_name} {drug.dosage_unit}" for drug in presentation.drugs],
            "note_highlights": [presentation.examination],
        }
        tally["timeline_rewritten"] += 1
        for session in (seeds.get(patient.get("mrn_no")) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if isinstance(details, str) and previous and previous in details:
                    segment["details"] = details.replace(previous, event["encounter_summary"])
                    tally["brief_requoted"] += 1


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any]) -> Counter:
    """Rewrites every young coronary work-up in one cohort.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.
        seeds: Session seeds keyed by MRN, whose briefs quote the timeline.

    Returns:
        A tally of the encounters rewritten, by the cause each moved onto.
    """
    tally: Counter = Counter()
    for patient in patients:
        for encounter in emr.get(patient.get("mrn_no")) or []:
            age = _age_at(patient, (encounter.get("metadata") or {}).get("date_offset"))
            if not needs_rewriting(encounter, age):
                continue
            presentation = chosen_presentation(encounter, str(patient.get("sex", "")), age)
            rewrite(encounter, patient, presentation)
            _retimeline(patient, encounter.get("metadata") or {}, presentation, seeds, tally)
            tally[presentation.diagnosis] += 1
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

    for cohort, patients_file, emr_file, seeds_file in COHORT_FILES:
        patients, emr, seeds = _load(patients_file), _load(emr_file), _load(seeds_file)
        tally = repair_cohort(patients, emr, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to rewrite"))
        if not args.dry_run:
            _save(patients_file, patients)
            _save(emr_file, emr)
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
