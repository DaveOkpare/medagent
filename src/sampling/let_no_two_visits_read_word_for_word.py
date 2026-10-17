"""
Stops three hundred and eight pairs of visits sharing a summary word for word.

Three hundred and forty visits across the two cohorts carry an `encounter_summary` copied from an
earlier visit of the same patient. Seventy of the groups had two visits each cited by a
conversation, and those seventy-eight summaries were written out by hand in
`let_each_visit_tell_its_own_story`. What remains is the rest: real recurrences -- a second episode
of tinea pedis, a third osteoporosis review, a malaria that comes back each rainy season -- written
once and used again.

Nothing about them is false, and the clinical note under every one differs. What is wrong is that
the timeline cannot tell two episodes apart, so each later visit is given back the two things that
distinguish it and that its own record already holds: which episode it is, and what was measured at
it. PT000001's second bout of tinea pedis reads "This was the second such episode recorded, with
blood pressure 110/68 mmHg, weight 38.3 kg and temperature 37.0 °C"; his first reads what it always
read.

The measurements are read out of that visit's own note rather than composed, so a visit with none
recorded gets the ordinal alone and nothing is invented for it. The sentence is appended rather than
woven in, because the body of these summaries is hand-written clinical prose and the cheapest way
to spoil three hundred and forty of them would be to rewrite their middles by rule.

Usage:
    python src/sampling/let_no_two_visits_read_word_for_word.py [--dry-run]
"""

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_an_illness_had_once_be_had_once import said_everywhere, the_event_index_of

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A narrow no-break space runs through these notes, so every unit has to allow for one.
_GAP = r"[\s  ]*"
WHAT_WAS_MEASURED = (
    ("blood pressure", re.compile(rf"(?:blood pressure|BP)\D{{0,4}}(\d{{2,3}}/\d{{2,3}})", re.I),
     " mmHg"),
    ("weight", re.compile(rf"weigh\w*\D{{0,12}}([\d.]+){_GAP}kg|weight\D{{0,6}}([\d.]+){_GAP}kg",
                          re.I), " kg"),
    ("temperature", re.compile(rf"temperature\D{{0,6}}([\d.]+){_GAP}°?C", re.I), " °C"),
    ("haemoglobin", re.compile(rf"(?:haemoglobin|hemoglobin|Hb)\D{{0,6}}([\d.]+){_GAP}g/dL", re.I),
     " g/dL"),
    ("creatinine", re.compile(rf"creatinine\D{{0,8}}([\d.]+){_GAP}µmol", re.I), " µmol/L"),
)
HOW_MANY_MEASUREMENTS = 3
THE_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
AN_EPISODE_SAYS_WHICH = "This was the {ordinal} such episode recorded"


def what_was_measured_at(note: Dict[str, Any]) -> List[str]:
    """The measurements one visit's own note records, in a fixed order.

    Args:
        note: The clinical note.

    Returns:
        Up to three measurements, as they should read.
    """
    said = json.dumps(note, ensure_ascii=False)
    found = []
    for label, pattern, unit in WHAT_WAS_MEASURED:
        at = pattern.search(said)
        if at:
            found.append(f"{label} {next(seen for seen in at.groups() if seen)}{unit}")
    return found[:HOW_MANY_MEASUREMENTS]


def as_a_list(measurements: List[str]) -> str:
    """Several measurements written as a person would say them."""
    if len(measurements) == 1:
        return measurements[0]
    return f"{', '.join(measurements[:-1])} and {measurements[-1]}"


def the_sentence_for(which: int, note: Dict[str, Any]) -> Optional[str]:
    """What tells one repeated visit apart from the visit it was copied from.

    Args:
        which: Which episode this is, counting from one.
        note: The visit's own clinical note.

    Returns:
        The sentence, or `None` where the ordinal is past naming.
    """
    if which >= len(THE_ORDINALS):
        return None
    says = AN_EPISODE_SAYS_WHICH.format(ordinal=THE_ORDINALS[which])
    measured = what_was_measured_at(note)
    return f"{says}, with {as_a_list(measured)}." if measured else f"{says}."


def the_notes_of(encounters: List[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    """Each visit's clinical note, by the event it belongs to."""
    held = {}
    for encounter in encounters:
        inner = (encounter.get("note") or {}).get("note")
        if isinstance(inner, dict):
            held[the_event_index_of(encounter)] = inner
    return held


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Let no two of one patient's visits read word for word, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, read for what was measured at each.
        record: Their conversations, which quote the summaries.

    Returns:
        How many summaries were distinguished.
    """
    shared = collections.defaultdict(list)
    for entry in patient.get("expected_event_timeline") or []:
        summary = str(entry.get("encounter_summary") or "")
        if summary:
            shared[summary].append(entry)
    notes = the_notes_of(encounters)
    counted: Dict[str, int] = {}
    for summary, group in shared.items():
        if len(group) < 2:
            continue
        for which, entry in enumerate(sorted(group, key=lambda e: e["event_index"])):
            if which == 0:
                continue
            says = the_sentence_for(which, notes.get(entry["event_index"], {}))
            if not says:
                continue
            entry["encounter_summary"] = f"{summary} {says}"
            # A brief quotes the summary, so the quotation follows it.
            said_everywhere(record, ((summary, entry["encounter_summary"]),))
            counted["a repeated visit told apart from the first"] = counted.get(
                "a repeated visit told apart from the first", 0) + 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let no two of one cohort's visits read word for word."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for correction, how_many in settled(patient, emr.get(mrn) or [],
                                            seeds.get(mrn) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        for path, held in ((patients_file, patients), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let no two visits of one patient read word for word."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
