"""
Gives back the clinical story an admission's plan summary lost.

Forty-two admissions have a plan summary that reads only " Stayed 5 nights; observations moved from
BP 73/44, PR 168 to BP 122/84, PR 72 by day 5." The sentence about the stay was appended to the
summary and the sentence about the illness went with the edit, so the plan for a shock admission says
nothing about shock. Every conversation that quotes such a visit quotes the fragment, which is how the
loss shows: a brief tells the user-simulator "back then: Stayed 5 nights" and nothing else.

The story is not gone -- the record itself is intact, and holds the admission diagnosis, the course
through the stay and the state at discharge. The summary is composed again from those, in the shape
the corpus's other admission summaries take, and the stay sentence is kept at the end where it
belongs.

Usage:
    python src/sampling/restore_admission_summaries.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# A summary that has lost everything but the sentence about the stay.
ONLY_THE_STAY = re.compile(r"^\s*Stayed \d+ nights?;")
# How the corpus's own admission summaries open, and where each part comes from in the record.
ADMITTED_TO = {"ICU / Intensive Care": "was admitted to intensive care",
               "Inpatient Ward": "was admitted to the ward",
               "Surgical Inpatient Ward / Operating Room": "was admitted to the surgical ward",
               "Emergency Department": "was seen in the emergency department"}
ADMITTED_ELSEWHERE = "was admitted"
# The first sentence of the course through the stay, which is what happened on arrival.
FIRST_SENTENCE = re.compile(r"^(.{40,400}?[.!?])(?:\s|$)", re.S)
# A day marker the course narrative opens with -- "Day 1 (06:00):", "09:30 -" -- which reads
# oddly as the opening of a summary, and takes its bracketed clock with it.
DAY_MARKER = re.compile(r"^\s*(?:day\s*\d+\s*(?:\([^)]*\))?|\d{1,2}:\d{2})\s*[:.‐-―-]*\s*", re.I)
# A course whose own first sentence already introduces the patient and says they came in: that
# sentence opens the summary as it stands, rather than being stitched onto one saying the same.
INTRODUCES_THE_PATIENT = re.compile(
    r"^[A-Z][\w\u2019\u2011-]*(?:[ ,][^.]{0,60})?\b(?:presented|was admitted|was brought|attended|arrived)\b", re.I)


def restored_summary(item: Dict[str, Any], event: Dict[str, Any], first_name: str) -> Optional[str]:
    """The summary this admission should carry, composed from its own record.

    Args:
        item: The plan item whose summary was lost.
        event: The visit as the record holds it.
        first_name: What the summary calls the patient.

    Where the record's own first sentence already introduces the patient and says they came in, that
    sentence opens the summary and the diagnosis follows it; otherwise the opening is composed from the
    setting and the diagnosis, and the record's sentence follows it.

    Returns:
        The composed summary, or `None` when the record holds too little to compose one.
    """
    note = (event.get("note") or {}).get("note") or {}
    diagnosis = _diagnosis(item, event)
    course = _opening_of_the_course(note)
    discharge = str(note.get("discharge_condition") or "").strip()
    if not diagnosis or not course:
        return None
    if INTRODUCES_THE_PATIENT.match(course):
        parts = [course, f"Diagnosed with {diagnosis}."]
    else:
        opening = ADMITTED_TO.get(str(item.get("care_setting")), ADMITTED_ELSEWHERE)
        parts = [f"{first_name} {opening} with {_lowered(diagnosis)}.", course]
    if discharge:
        parts.append(f"Discharged {_lowered(discharge)}." if not discharge.endswith(".") else discharge)
    parts.append(str(item.get("encounter_summary") or "").strip())
    return " ".join(part for part in parts if part)


def _diagnosis(item: Dict[str, Any], event: Dict[str, Any]) -> str:
    """What the admission was for, from the record's own diagnoses or the plan's highlight."""
    recorded = [str(entry.get("name") or "") for entry in event["metadata"].get("diagnoses") or []]
    highlighted = (item.get("key_highlights") or {}).get("diagnosis_highlights") or []
    named = next((name for name in recorded + [str(one) for one in highlighted] if name.strip()), "")
    return re.sub(r"\s*\((?:severe|moderate|mild|life.threatening)\)\s*$", "", named, flags=re.I).strip()


def _opening_of_the_course(note: Dict[str, Any]) -> str:
    """The first sentence of how the stay went, which says what the patient arrived with."""
    for field in ("hospital_course_narrative", "admission_diagnosis", "subjective"):
        written = str(note.get(field) or "").strip()
        if len(written) < 40:
            continue
        found = FIRST_SENTENCE.match(DAY_MARKER.sub("", written))
        if found:
            return found.group(1).strip()
    return ""


def _lowered(text: str) -> str:
    """A clause that reads properly mid-sentence, without lower-casing a name or an abbreviation."""
    first, rest = text[:1], text[1:]
    return text if first.isupper() and rest[:1].isupper() else first.lower() + rest


def restore(patients: List[Dict[str, Any]], emr: Dict[str, Any], tally: Counter) -> int:
    """Compose the lost summary again for every admission in one cohort.

    Args:
        patients: The cohort's patients, corrected in place.
        emr: The cohort's encounters, read for what happened.
        tally: Counter of what was restored, updated in place.

    Returns:
        How many summaries were restored.
    """
    restored = 0
    for patient in patients:
        events = {event["metadata"]["event_index"]: event for event in emr.get(patient["mrn_no"]) or []}
        first_name = str(patient.get("name") or "").split()[0] if patient.get("name") else "The patient"
        for item in patient.get("expected_event_timeline") or []:
            if not ONLY_THE_STAY.match(str(item.get("encounter_summary") or "")):
                continue
            event = events.get(item.get("event_index"))
            settled = restored_summary(item, event, first_name) if event else None
            if settled:
                item["encounter_summary"] = settled
                tally["an admission whose plan summary was only the stay sentence"] += 1
                restored += 1
            else:
                tally["an admission whose record holds too little to compose one"] += 1
    return restored


def restore_cohort(cohort: str, dry_run: bool) -> Counter:
    """Restore every lost admission summary in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was restored.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    restore(patients, emr, tally)
    if not dry_run:
        write(DATA_DIR / patient_file, patients)
    return tally


def main() -> None:
    """Gives back the clinical story the admission summaries lost."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = restore_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} summaries")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
