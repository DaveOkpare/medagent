"""Take the builder's own date offset out of the notes it opened.

Twenty-two notes across twenty-one records begin with the scaffolding the corpus was assembled
from rather than with anything a clinician wrote:

    "Visit: -54 months (outpatient clinic). The patient was informed that his recent fasting lipid
     panel showed elevated LDL cholesterol..."
    "Date of encounter: -16 months (routine outpatient review). Vitals on arrival: BP 118/76..."
    "Visit date: -1 month. Khaled reports that his tramadol taper has progressed steadily..."

A negative offset is a direction no note can have: a note is written on its own day and knows
nothing of the day the corpus is rendered from. Both facts the label states are already held as
fields -- `metadata.date_offset` carries the offset and `metadata.setting` the clinic -- and every
one of the twenty-two agrees with its own metadata, so the label adds nothing and is cut whole.
What follows it already opens the note properly: a name and an age, a complaint, or a vitals line.

Two labels carry something the fields do not, and keep it as prose. EV000114's reads "Visit date:
-12 months (12 months post-below-knee amputation)", where the interval since the amputation is
clinical; PT000330's gives the offset in words as well, "(approximately 5.5 years ago)". Both
become an opening clause instead of a label.

What is left alone. A bullet in a reference list -- "- 15 months ago: Severe inpatient admission
for bipolar depression" -- states an interval the way a note properly does, counting back from
today rather than naming a build step, and the corpus holds three hundred of those. "Collateral:
None" and "Imaging: None performed" are English, not a serialised `None`.

Usage:
    python src/sampling/let_a_note_open_the_way_a_clinician_wrote_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The label, anchored to the start of the field or of a line inside it. The body stops at the
# label's own full stop, so a sentence following it is never taken with it.
A_BUILD_STEP_AS_A_LABEL = re.compile(
    r"(?:^|(?<=\n))[ \t]*(?:Visit|Encounter|Date of encounter|Visit date|Review)"
    r"(?:\s+date)?\s*:?\s*[-+]\s?\d{1,3}\s?(?:month|year|week|day)s?\b[^.\n]*\.\s*", re.I)

# Every name this pass reports a rewrite under. A cohort is written out only when one of these
# counted, so a repair added outside this tuple would be made and then thrown away.
AS_A_REWRITE_IS_REPORTED = ("a build step cut from the note it opened",
                            "a build step rewritten as the clause it carried")

# The two labels holding something no field does: record, visit, field, the label, and the clause
# it becomes.
AS_THE_LABEL_BECOMES_A_CLAUSE: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("EV000114", 19, "subjective",
     "Visit date: -12 months (12 months post‑below‑knee amputation). Vimbai reports",
     "Twelve months after her below‑knee amputation, Vimbai reports"),
    ("PT000330", 4, "subjective",
     "Visit: -66 months (approximately 5.5 years ago). The daughter reports",
     "At this visit five and a half years ago, the daughter reports"),
)


def every_passage_of(encounter: Dict[str, Any]) -> List[Tuple[Any, Any]]:
    """Every string a visit's note holds, as the container and key that hold it.

    Args:
        encounter: The visit.

    Returns:
        One pair per string, so a caller can write a correction back in place.
    """
    found: List[Tuple[Any, Any]] = []

    def walk(held: Any, key: Any, within: Any) -> None:
        if isinstance(held, str):
            found.append((within, key))
        elif isinstance(held, dict):
            for inner, value in held.items():
                walk(value, inner, held)
        elif isinstance(held, list):
            for position, value in enumerate(held):
                walk(value, position, held)

    note = (encounter.get("note") or {}).get("note") or {}
    walk(note, "note", (encounter.get("note") or {}))
    return found


def the_label_rewritten(encounter: Dict[str, Any], field: str, written: str,
                        instead: str) -> int:
    """Turn one label into the clause it carried, in place.

    Args:
        encounter: The visit, corrected in place.
        field: Which field of the note holds it.
        written: The label and the words it runs into.
        instead: The opening clause it becomes.

    Returns:
        1 if it was rewritten, 0 if it already reads that way.

    Raises:
        ValueError: If the field reads neither way, so the row has gone stale.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    held = note.get(field)
    if not isinstance(held, str):
        msg = f"event {encounter['metadata'].get('event_index')} has no {field}"
        raise ValueError(msg)
    if written in held:
        note[field] = held.replace(written, instead)
        return 1
    if instead in held:
        return 0
    msg = (f"{field} of event {encounter['metadata'].get('event_index')} reads neither "
           f"{written!r} nor {instead!r}")
    raise ValueError(msg)


def the_label_cut(encounter: Dict[str, Any]) -> int:
    """Take the builder's label off every passage of one visit, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for container, key in every_passage_of(encounter):
        written = container[key]
        corrected = A_BUILD_STEP_AS_A_LABEL.sub("", written)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_rows_of(rows: Tuple[Tuple[Any, ...], ...], mrn: str,
                encounter: Dict[str, Any]) -> Tuple[Tuple[Any, ...], ...]:
    """Every hand row written for one visit of one record.

    Args:
        rows: The roster.
        mrn: Whose record.
        encounter: The visit.

    Returns:
        Those rows, with the record and the visit index dropped from each.
    """
    index = encounter["metadata"].get("event_index")
    return tuple(row[2:] for row in rows if row[0] == mrn and row[1] == index)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Let one record's notes open the way a clinician wrote them, in place.

    The two rewritten labels run first, because each holds a clause the plain cut would take
    with it.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    mrn = str(patient.get("mrn_no"))
    for encounter in encounters:
        for row in the_rows_of(AS_THE_LABEL_BECOMES_A_CLAUSE, mrn, encounter):
            count(AS_A_REWRITE_IS_REPORTED[1], the_label_rewritten(encounter, *row))
        count(AS_A_REWRITE_IS_REPORTED[0], the_label_cut(encounter))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's notes open the way their clinicians wrote them."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED) and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Take the builder's own date offset out of the notes it opened."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
