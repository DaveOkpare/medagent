"""
Brings an age back to what the patient's own illness allows.

A condition sets a bound on how old the person carrying it can be, and one persona was built past it.
A woman of 77 with sickle cell disease has outlived the disease by a wide margin, and the record holds
exactly what sickle cell does over a lifetime: avascular necrosis of both hips, sickle nephropathy,
severe anaemia.

She keeps her illness and her whole history; only the age moves, and the few phrases that call her
elderly move with it. Her consultation type does not: that field is a fixed vocabulary the generators
read, and rewording it would put a value in the record that no enum carries. The alternative -- taking the condition off the problem list -- would leave a
record whose complications have nothing behind them.

Two Down syndrome personas are deliberately left alone. At 54 and 60 they sit inside the documented
survival range rather than past it, and both records are built as older adults throughout -- the
occupation, the problem list, the phrasing of the visits -- so moving the age would contradict more
than it settles.

Usage:
    python src/sampling/settle_implausible_ages.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
from data.corpus_files import write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"


@dataclass(frozen=True)
class Correction:
    """An age a patient's own illness puts a bound on, and the age it should read."""

    mrn: str
    condition: str
    age: int
    reason: str


# Survival with sickle cell disease reaches the sixth decade where the disease is followed, and rarely
# beyond it where it is not.
CORRECTIONS = (
    Correction("PT000051", "Sickle Cell Disease", 61,
               "sickle cell disease with sickle nephropathy and bilateral avascular necrosis"),
)

# How an age is written into the persona's own framing, and what it becomes once the age has moved.
ELDERLY_FRAMING = (
    (re.compile(r"\ban elderly sibling\b", re.I), "an older sibling"),
    (re.compile(r"\belderly\s+(?=patient\b|man\b|woman\b|adult\b)", re.I), "older "),
    (re.compile(r"\bin the elderly\b", re.I), "in an older adult"),
    (re.compile(r"\belderly\b", re.I), "older"),
)
# Where the persona repeats the age in prose rather than carrying it as a number.
AGE_IN_PROSE = re.compile(r"\b(\d{1,3})([\s‐-―-]year[\s‐-―-]old)\b")


def settle_age(patient: Dict[str, Any], events: List[Dict[str, Any]], correction: Correction) -> int:
    """Move one patient's age, and the phrases that state it, onto what their illness allows.

    Args:
        patient: The patient's biodata entry, corrected in place.
        events: The patient's encounters, corrected in place.
        correction: The age this patient should read.

    Returns:
        How many fields changed.
    """
    # The planned timeline is restated whatever the age already reads, because a rename of the
    # framing has to reach it even on a record whose age was settled on an earlier run. Only the
    # framing is applied there: the age a note states is the age the patient was at that visit, and
    # stamping today's age onto a visit from seven years ago is what `fix_note_provenance` undoes.
    changed = _restate_the_plan(patient)
    if patient.get("age") == correction.age:
        return changed
    changed += 1
    patient["age"] = correction.age
    # `consultation_type` is a fixed vocabulary the generators read, so only the free text moves.
    for field in ("proxy_details",):
        written = patient.get(field)
        if isinstance(written, str):
            settled = _restated(written, correction.age)
            changed += settled != written
            patient[field] = settled
    for event in events:
        changed += _restate_framing(event, correction.age)
    return changed


def _restate_the_plan(patient: Dict[str, Any]) -> int:
    """Restate the elderly framing the planned timeline carries.

    The plan names the condition each visit is for and the encounter names it too, so a rename that
    reaches only the encounter leaves the two disagreeing about the same visit.

    Args:
        patient: The patient, whose planned timeline is corrected in place.

    Returns:
        How many entries changed.
    """
    changed = 0
    for planned in patient.get("expected_event_timeline") or []:
        written = planned.get("linked_condition")
        if isinstance(written, str):
            settled = _as_framed(written)
            changed += settled != written
            planned["linked_condition"] = settled
    return changed


def _as_framed(text: str) -> str:
    """Prose with the elderly framing brought into line, leaving any age it states alone."""
    for pattern, replacement in ELDERLY_FRAMING:
        if replacement is not None:
            text = pattern.sub(replacement, text)
    return text


def _restate_framing(event: Dict[str, Any], age: int) -> int:
    """Restate the age and the elderly framing one encounter states, wherever it states them."""
    changed = 0
    metadata = event.get("metadata") or {}
    for field in ("linked_condition",):
        written = metadata.get(field)
        if isinstance(written, str):
            settled = _restated(written, age)
            changed += settled != written
            metadata[field] = settled
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if isinstance(written, str):
            settled = _restated(written, age)
            changed += settled != written
            note[field] = settled
    return changed


def _restated(text: str, age: int) -> str:
    """Prose with the age it states, and any elderly framing, brought to this age."""
    return AGE_IN_PROSE.sub(lambda found: f"{age}{found.group(2)}", _as_framed(text))


def settle_cohort(dry_run: bool) -> Counter:
    """Bring every implausible age in the train cohort onto what the illness allows.

    Args:
        dry_run: Report without writing.

    Returns:
        Counter of what changed, by patient.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    by_mrn = {row["mrn_no"]: row for row in patients}
    tally: Counter = Counter()
    for correction in CORRECTIONS:
        patient = by_mrn.get(correction.mrn)
        if patient is None:
            continue
        changed = settle_age(patient, emr.get(correction.mrn) or [], correction)
        if changed:
            tally[f"{correction.mrn} to {correction.age}, for {correction.reason}"] = changed
    if not dry_run and tally:
        write(PATIENT_FILE, patients)
        write(EMR_FILE, emr)
    return tally


def main() -> None:
    """Brings the ages their own illness puts a bound on back inside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    tally = settle_cohort(arguments.dry_run)
    print(f"{len(tally)} ages settled")
    for reason, count in tally.most_common():
        print(f"  {count:5d} fields  {reason}")


if __name__ == "__main__":
    main()
