"""
Takes cholera off the charts of infants, who in practice do not get it.

Cholera is uncommon under two and rare in the first year: breastfeeding is protective, and the
infective dose an infant would have to swallow is large. Five encounters in the corpus give it
to children under two, one of them a one-month-old of 3.4 kg who is also described with
rice-water stools and leg cramps -- a textbook adult cholera picture pasted onto a neonate.

What those children actually have is acute watery diarrhoea from rotavirus or another enteric
virus, which presents exactly the same way and is treated exactly the same way apart from the
antibiotic: cholera earns a single dose, viral gastroenteritis earns none. So the illness is
renamed, the stool test changes from a cholera rapid test to a rotavirus antigen, the antibiotic
is withdrawn, and the rehydration -- which was always the treatment that mattered -- is left
exactly as it was.

Usage:
    python src/sampling/repair_infant_cholera.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)
DAYS_PER_YEAR = 365.25

# Below this age, acute watery diarrhoea in this corpus is viral rather than cholera.
CHOLERA_PLAUSIBLE_FROM_AGE = 2.0
ROTAVIRUS_TEST = "Stool Rotavirus Antigen and Culture"
# Antibiotics given only because the illness was called cholera.
_CHOLERA_ANTIBIOTICS = re.compile(r"azithromycin|doxycycline|ciprofloxacin", re.I)

# Ordered so that the longer, more specific phrases are replaced before the bare word.
_CHOLERA_PHRASES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"acute gastroenteritis/cholera", re.I), "acute gastroenteritis"),
    (re.compile(r"Stool Cholera Rapid Test and Culture", re.I), ROTAVIRUS_TEST),
    (re.compile(r"stool rapid test positive for V\. cholerae O1", re.I),
     "stool rotavirus antigen positive"),
    (re.compile(r"cholera suspected in an outbreak area", re.I),
     "rotavirus the likely cause at this age"),
    (re.compile(r"Cholera with severe dehydration", re.I),
     "Acute viral gastroenteritis with severe dehydration"),
    (re.compile(r"Cholera with some dehydration", re.I),
     "Acute viral gastroenteritis with some dehydration"),
    (re.compile(r"at the cholera treatment unit", re.I), "in the paediatric rehydration bay"),
    (re.compile(r"during a local cholera outbreak", re.I), "with several other children on the ward unwell the same way"),
    (re.compile(r"\bcholera outbreak\b", re.I), "outbreak of acute watery diarrhoea"),
    (re.compile(r"\bCholera\b"), "Acute viral gastroenteritis"),
    (re.compile(r"\bcholera\b", re.I), "acute viral gastroenteritis"),
)
# Adult cholera wording that no infant presents with.
_ADULT_WORDING: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"rice-water stools, vomiting and leg cramps", re.I), "watery stools and vomiting"),
    (re.compile(r"profuse painless rice-water stools", re.I), "profuse painless watery stools"),
    (re.compile(r"\brice-water stools\b", re.I), "profuse watery stools"),
    (re.compile(r",? and leg cramps\b", re.I), ""),
)
_NOTE_FIELDS = ("subjective", "objective", "assessment", "plan", "admission_diagnosis", "discharge_diagnosis",
                "hospital_course_narrative", "discharge_condition", "post_discharge_plan", "reason",
                "daily_notes", "observations", "operative_log", "impression", "disposition")


def _age_at(patient: Dict[str, Any], date_offset: Any) -> float:
    """The patient's age at an encounter."""
    days_ago = parse_date_offset_days_ago(date_offset) or 0.0
    return float(patient.get("age", 0)) - days_ago / DAYS_PER_YEAR


def mentions_cholera(encounter: Dict[str, Any]) -> bool:
    """Whether this encounter calls the illness cholera anywhere.

    Args:
        encounter: The EMR encounter.

    Returns:
        `True` when the diagnosis, the linked condition or the note names it.
    """
    metadata = encounter.get("metadata") or {}
    body = (encounter.get("note") or {}).get("note") or {}
    text = " ".join([str(metadata.get("linked_condition") or "")]
                    + [d.get("name", "") for d in metadata.get("diagnoses") or []]
                    + [str(value) for value in body.values() if isinstance(value, str)])
    return bool(re.search(r"cholera", text, re.I))


def reworded(text: str) -> str:
    """Prose in which the illness is the viral one an infant actually gets.

    Args:
        text: One prose field.

    Returns:
        The rewritten text.
    """
    for pattern, replacement in _CHOLERA_PHRASES + _ADULT_WORDING:
        text = pattern.sub(replacement, text)
    return re.sub(r"\s+([,.])", r"\1", text)


def _withdraw_antibiotic(encounter: Dict[str, Any], tally: Counter) -> None:
    """Removes the single-dose antibiotic, and the plan line that ordered it."""
    body = (encounter.get("note") or {}).get("note") or {}
    kept = []
    for medication in encounter.get("medications") or []:
        if not _CHOLERA_ANTIBIOTICS.search(str(medication.get("drug_name", ""))):
            kept.append(medication)
            continue
        name = re.escape(str(medication.get("drug_name", "")))
        for field in _NOTE_FIELDS:
            if isinstance(body.get(field), str):
                body[field] = re.sub(rf"\s*\d+\.\s*{name}[^.]*\.", "", body[field], flags=re.I)
                body[field] = re.sub(rf",?\s*single-dose antibiotic", "", body[field], flags=re.I)
        tally["antibiotics_withdrawn"] += 1
    encounter["medications"] = kept
    for field in _NOTE_FIELDS:
        if isinstance(body.get(field), str):
            body[field] = renumbered(body[field])


_PLAN_ITEM = re.compile(r"(?<![\d.])(\d{1,2})\.\s")


def renumbered(plan: str) -> str:
    """A numbered plan whose items count from one again after a line was withdrawn.

    Args:
        plan: The plan as written.

    Returns:
        The renumbered plan, or the original when it is not a numbered list.
    """
    items = _PLAN_ITEM.findall(plan)
    if len(items) < 2:
        return plan
    counter = iter(range(1, len(items) + 1))
    return _PLAN_ITEM.sub(lambda _: f"{next(counter)}. ", plan)


def repair_encounter(encounter: Dict[str, Any], tally: Counter) -> None:
    """Renames one infant's cholera to the viral illness it really is.

    Args:
        encounter: The EMR encounter, modified in place.
        tally: Counter of repairs made, updated in place.
    """
    metadata = encounter.get("metadata") or {}
    if metadata.get("linked_condition"):
        metadata["linked_condition"] = reworded(str(metadata["linked_condition"]))
    for diagnosis in metadata.get("diagnoses") or []:
        diagnosis["name"] = reworded(diagnosis.get("name", ""))
    _withdraw_antibiotic(encounter, tally)
    body = (encounter.get("note") or {}).get("note") or {}
    for field in _NOTE_FIELDS:
        if isinstance(body.get(field), str):
            body[field] = reworded(body[field])
    for panel in encounter.get("lab_results") or []:
        panel["panel_name"] = reworded(str(panel.get("panel_name", "")))
    tally["encounters_reassigned"] += 1


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any]) -> Counter:
    """Reassigns every infant cholera encounter in one cohort, and the prose that quotes it.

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
        repaired_indices = set()
        for encounter in emr.get(mrn) or []:
            metadata = encounter.get("metadata") or {}
            if _age_at(patient, metadata.get("date_offset")) >= CHOLERA_PLAUSIBLE_FROM_AGE:
                continue
            if not mentions_cholera(encounter):
                continue
            repair_encounter(encounter, tally)
            repaired_indices.add(metadata.get("event_index"))
        if not repaired_indices:
            continue
        for event in patient.get("expected_event_timeline") or []:
            if event.get("event_index") not in repaired_indices:
                continue
            for field in ("linked_condition", "encounter_summary"):
                if isinstance(event.get(field), str):
                    event[field] = reworded(event[field])
            tally["timeline_rewritten"] += 1
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                if not set(segment.get("linked_emr_event_indices") or []) & repaired_indices:
                    continue
                for field in ("specific_condition_name", "details"):
                    if isinstance(segment.get(field), str):
                        segment[field] = reworded(segment[field])
                tally["briefs_rewritten"] += 1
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
