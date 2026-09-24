"""
Renames the stranger a note narrates back to the patient whose chart holds it.

`sampling/repair_identity_drift` resolves a note that borrowed another *patient's* name, by
matching against the cohort roster. A second kind of drift it cannot see is a note that opens
on a name belonging to nobody in the corpus -- "Olumide presents with a request for
contraceptive advice" on Emmanuel Uwimana's chart -- because there is no roster entry to match
it to.

Those names are found here by grammar instead of by roster: a capitalised word standing where
a note names its subject ("X presents", "X was brought in", "X's mother"), which is neither a
role word, a clinical term, nor part of the patient's own name. Once a stray name is
established for a patient, every occurrence of it in that patient's chart, timeline and
session briefs is replaced, so the possessives and mid-note references follow the opener.

Usage:
    python src/sampling/repair_stray_patient_names.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)
DAYS_PER_YEAR = 365.25

# Words that stand where a name stands without being one.
ROLE_WORDS = frozenset({
    "Patient", "Mother", "Father", "Daughter", "Son", "Grandson", "Granddaughter", "Wife", "Husband",
    "Sister", "Brother", "Family", "Neighbor", "Neighbour", "Caregiver", "Carer", "Parent", "Parents",
    "Guardian", "Client", "Nurse", "Doctor", "Child", "Baby", "Infant", "Adolescent", "Teacher",
    "Colleague", "Friend", "Aunt", "Uncle", "Niece", "Nephew", "Cousin", "Flatmate", "Housemate",
    "Grandmother", "Grandfather", "Partner", "Spouse", "Relative", "She", "He", "They", "The", "This",
})
# A subject position in a clinical note: the opener, and the possessive before a relative.
_SUBJECT_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"^\s*([A-Z][a-zà-ÿ'\-]{2,})\s+(?:presents|attended|was brought|reports|returns|came|brings)\b"),
    re.compile(r"^\s*([A-Z][a-zà-ÿ'\-]{2,})\s+is\s+(?:a|an)\s+\d"),
    re.compile(r"\b([A-Z][a-zà-ÿ'\-]{2,})['’]s\s+(?:mother|father|parent|daughter|son|wife|husband|sibling)\b"),
)
_NOTE_FIELDS = ("subjective", "objective", "assessment", "plan", "admission_diagnosis", "discharge_diagnosis",
                "hospital_course_narrative", "discharge_condition", "post_discharge_plan", "indication",
                "procedure_findings", "reason_for_visit", "interval_history", "impression", "disposition",
                "observations")


def _note_bodies(emr_for_patient: List[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    """Every note body in a patient's chart."""
    for encounter in emr_for_patient or []:
        body = (encounter.get("note") or {}).get("note") or {}
        if body:
            yield body


def stray_names(emr_for_patient: List[Dict[str, Any]], own_name: str) -> Set[str]:
    """The personal names a patient's own notes narrate instead of theirs.

    Args:
        emr_for_patient: The patient's encounters.
        own_name: The patient's full name.

    Returns:
        The stray names, which may be empty.
    """
    own = set(str(own_name).split())
    found: Set[str] = set()
    for body in _note_bodies(emr_for_patient):
        for field in _NOTE_FIELDS:
            text = body.get(field)
            if not isinstance(text, str):
                continue
            for pattern in _SUBJECT_PATTERNS:
                for match in pattern.finditer(text):
                    candidate = match.group(1)
                    if candidate not in ROLE_WORDS and candidate not in own:
                        found.add(candidate)
    return found


# "Olumide Bakare, a 33-year-old male executive" carries a surname and an age as well as a
# first name, and all three belong to the stranger.
_STATED_AGE = re.compile(r"(\d{1,3})(\s*[-\u2010\u2011\u2012\u2013\u2014]?\s*(?:year|yr)s?\s*[-\u2010\u2011\u2012\u2013\u2014]?\s*old)")
STATED_AGE_TOLERANCE_YEARS = 1.5


def renamed(text: str, strays: Set[str], first_name: str, surname: str) -> str:
    """Prose in which every stray name has become the patient's own.

    A stray first name followed by a stray surname is replaced as a pair, so the stranger's
    full name does not survive as a half-corrected hybrid.

    Args:
        text: One prose field.
        strays: The names to replace.
        first_name: The patient's own first name.
        surname: The patient's own surname, used where the stray carried one.

    Returns:
        The rewritten text.
    """
    full_name = f"{first_name} {surname}".strip()
    for stray in sorted(strays):
        text = re.sub(rf"\b{re.escape(stray)}\s+[A-Z][a-zà-ÿ'\-]+\b", full_name, text)
        text = re.sub(rf"\b{re.escape(stray)}\b", first_name, text)
    return text


def restated_age(text: str, age_at_visit: float) -> str:
    """Prose in which a stated age matches the patient's age at that visit.

    Args:
        text: One prose field.
        age_at_visit: The patient's age on the encounter date.

    Returns:
        The rewritten text.
    """
    def corrected(match: re.Match) -> str:
        stated = int(match.group(1))
        if abs(stated - age_at_visit) <= STATED_AGE_TOLERANCE_YEARS:
            return match.group(0)
        return f"{round(age_at_visit)}{match.group(2)}"

    return _STATED_AGE.sub(corrected, text)


def repair_cohort(patients: List[Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any]) -> Counter:
    """Renames every stray subject in one cohort.

    Args:
        patients: Biodata records.
        emr: Encounters keyed by MRN.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the fields rewritten.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient.get("mrn_no")
        strays = stray_names(emr.get(mrn) or [], patient.get("name", ""))
        if not strays:
            continue
        first_name, *rest = str(patient.get("name", "")).split()
        surname = " ".join(rest)
        tally["patients_repaired"] += 1
        tally["names_replaced"] += len(strays)
        for encounter in emr.get(mrn) or []:
            body = (encounter.get("note") or {}).get("note") or {}
            age = _age_at(patient, (encounter.get("metadata") or {}).get("date_offset"))
            _rewrite(body, _NOTE_FIELDS, strays, first_name, surname, age, tally, "note")
        for event in patient.get("expected_event_timeline") or []:
            age = _age_at(patient, event.get("planned_date_offset"))
            _rewrite(event, ("encounter_summary",), strays, first_name, surname, age, tally, "timeline")
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            age = _age_at(patient, session.get("date_offset"))
            for segment in session.get("segments") or []:
                _rewrite(segment, ("details",), strays, first_name, surname, age, tally, "segment")
    return tally


def _age_at(patient: Dict[str, Any], date_offset: Any) -> float:
    """The patient's age at a dated record."""
    days_ago = parse_date_offset_days_ago(date_offset) or 0.0
    return float(patient.get("age", 0)) - days_ago / DAYS_PER_YEAR


def _rewrite(record: Dict[str, Any], fields: Tuple[str, ...], strays: Set[str], first_name: str,
             surname: str, age_at_visit: float, tally: Counter, label: str) -> None:
    """Applies the rename and the age correction to the named fields of one record."""
    for field in fields:
        text = record.get(field)
        if not isinstance(text, str):
            continue
        replaced = restated_age(renamed(text, strays, first_name, surname), age_at_visit)
        if replaced != text:
            record[field] = replaced
            tally[f"{label}_{field}"] += 1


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
    parser.add_argument("--dry-run", action="store_true", help="report the renames without writing the files")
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
