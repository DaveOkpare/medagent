"""
Tidies two things a written note can leave behind.

A word repeated three times over is a generator stutter, not emphasis: "definitive definitive
definitive therapy" is one word that got written three times. And malaria diagnosed in a patient who
lives where malaria does not transmit needs the journey that brought it, which the note simply did not
mention -- Addis Ababa sits too high for transmission, so somebody who has it caught it in the
lowlands.

Both are small, and both are the kind of thing a reader notices immediately.

Usage:
    python src/sampling/tidy_written_notes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import clinical_rules as rules
import semantic_checks as checks

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The same word written twice or more in a row, spelled identically both times. Case has to match, so
# `Loa loa` -- the worm's own name -- is left alone, and the word has to be letters, so two numbers
# separated by a thin space are not read as one number stuttered. Only spaces separate the two, so a
# word ending one line and opening the next is a layout, not a stutter.
STUTTER = re.compile(r"\b([A-Za-z]{2,})([ \t\u00a0\u202f]+\1\b)+")
# Words this corpus repeats on purpose. `small small` is how a West African speaker says "a little",
# and the conversations are written the way people actually talk.
REPEATED_ON_PURPOSE = frozenset({"small", "well", "very", "far", "now", "quick", "quick", "slowly",
                                 "softly", "gently", "little", "big"})
# Where somebody living above the transmission line catches malaria: the lowlands, a few weeks before.
CAUGHT_IN_THE_LOWLANDS = ("The family had travelled to the lowlands three weeks earlier, where malaria "
                          "transmits year round.")
TRAVEL_FIELDS = ("subjective", "reason_for_visit", "interval_history", "hospital_course_narrative")


def without_stutters(text: str) -> str:
    """The same prose with a word written twice or more in a row written once.

    Args:
        text: One note field.

    Returns:
        The tidied prose, leaving alone the words this corpus repeats on purpose.
    """
    return STUTTER.sub(lambda found: found.group(0) if found.group(1).lower() in REPEATED_ON_PURPOSE
                       else found.group(1), text)


def tidy_notes(record: checks.PatientRecord, events: List[Dict[str, Any]], tally: Counter) -> int:
    """Take the stutters out of one patient's notes, and explain a malaria they could not catch at home.

    Args:
        record: The patient as the viewer reads them, for where they live.
        events: The patient's encounters, corrected in place.
        tally: Counter of what was tidied, updated in place.

    Returns:
        How many note fields changed.
    """
    changed = 0
    at_altitude = _lives_where_malaria_does_not_transmit(record)
    for event in events:
        note = (event.get("note") or {}).get("note") or {}
        for field, written in note.items():
            if isinstance(written, str):
                settled = without_stutters(written)
                if settled != written:
                    note[field] = settled
                    tally["a word written twice over in a note"] += 1
                    changed += 1
        if at_altitude and _malaria_without_a_journey(event):
            _add_the_journey(event)
            tally["malaria caught where malaria does not transmit"] += 1
            changed += 1
    return changed


def _lives_where_malaria_does_not_transmit(record: checks.PatientRecord) -> bool:
    """Whether this patient's home is above or outside the transmission zone."""
    return (record.nationality in rules.MALARIA_FREE_NATIONALITIES
            or bool(rules.MALARIA_FREE_PLACES.search(record.address)))


def _malaria_without_a_journey(event: Dict[str, Any]) -> bool:
    """Whether this visit diagnoses malaria and says nothing about how the patient came by it."""
    diagnosed = " ; ".join([str(event["metadata"].get("linked_condition") or "")]
                           + [str(entry.get("name") or "")
                              for entry in event["metadata"].get("diagnoses") or []])
    note = (event.get("note") or {}).get("note") or {}
    written = " ".join(str(value) for value in note.values() if isinstance(value, str))
    return bool(rules.MALARIA.search(diagnosed)) and not rules.TRAVEL.search(written)


def _add_the_journey(event: Dict[str, Any]) -> None:
    """Say where the malaria was caught, in the first field of the note that tells the story."""
    note = (event.get("note") or {}).get("note") or {}
    for field in TRAVEL_FIELDS:
        written = note.get(field)
        if isinstance(written, str) and written.strip():
            note[field] = f"{written.rstrip()} {CAUGHT_IN_THE_LOWLANDS}"
            return


def tidy_cohort(cohort: str, dry_run: bool) -> Counter:
    """Tidy every note of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was tidied.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        tidy_notes(checks.build_record(patient, events, {}), events, tally)
    if not dry_run:
        (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    """Tidies the stutters and the malaria nobody could have caught at home."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = tidy_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} note fields")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
