"""Let a brief call its patient by the first name the header has.

`add_segment_details` opens every brief with the patient's first name, `name.split()[0]`, and uses
it again in the persona sentence. Ten briefs in the main cohort and one in the eval do not.

One brief calls the patient by the other half of the name. Achieng Adhiambo is Achieng in the
header and in the sentence on her diabetes, and "Adhiambo" in the opening words and in the persona
sentence, so a model reading the brief meets two people. Her notes use neither name, so the header
decides. The other ten open "The patient brings up", which is how the generator wrote a segment
before the opening carried a name, and read against the rest of the brief, where the persona
sentence says "Divine is Impatient", it names nobody.

Nor does a brief moved to a new patient by a dispatch of one record's conversations to another:
the move renames the whole given name, and the brief wrote the first word of it, so a conversation
about a patient called Fidele can open "Jean's adult child". Any other name the brief opens with is
the name of whoever it was moved from, and goes the same way.

The opening is rewritten the way a speaker is named everywhere else, through
`let_a_brief_speak_in_the_voice_its_header_names.the_opener_for`, so a proxy record gets its proxy.

Usage:
    python src/sampling/let_a_brief_call_its_patient_by_the_first_name_the_header_has.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import speaker_relation
from sampling.let_a_brief_speak_in_the_voice_its_header_names import (
    THE_PERSONA_SENTENCE, the_first_name, the_opener_for)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
A_GENERIC_OPENING = "The patient"


def _the_stray_name_replaced(details: str, patient: Dict[str, Any], first: str) -> str:
    """A brief written under another name, or under the whole given name, put under the first.

    A brief opens with the patient's first name, so whatever capitalised word it opens with that is
    not that name is the name of whoever the record was moved away from. A whole given name of two
    words, "Nana Ama", is the move's spelling of a name the generator writes as "Nana".

    Args:
        details: The brief.
        patient: The patient.
        first: Their first name.

    Returns:
        The brief with that name replaced throughout.
    """
    given = " ".join(str(patient["name"]).split()[:-1])
    if given and given != first and details.startswith(given):
        details = re.sub(rf"\b{re.escape(given)}\b", first, details)
    opening = re.match(r"([A-Z][\w-]*)", details)
    stray = opening.group(1) if opening else ""
    if stray and stray not in (first, "The") and not details.startswith(first):
        details = re.sub(rf"\b{re.escape(stray)}\b", first, details)
    return details


def the_brief_naming_its_patient(details: str, patient: Dict[str, Any]) -> str:
    """A brief whose opening and persona sentence use the first name the header has.

    Args:
        details: The brief.
        patient: The patient.

    Returns:
        The brief, unchanged where it already does.
    """
    first = the_first_name(patient)
    opener = the_opener_for(speaker_relation(patient), first)
    if details.startswith(A_GENERIC_OPENING + " "):
        details = opener + details[len(A_GENERIC_OPENING):]
    details = _the_stray_name_replaced(details, patient, first)
    for other in str(patient["name"]).split()[1:]:
        if other == first or len(other) < 3:
            continue
        details = re.sub(rf"^{re.escape(other)}(?= )", first, details)
        details = details.replace(f"{THE_PERSONA_SENTENCE}{other} is ",
                                  f"{THE_PERSONA_SENTENCE}{first} is ")
    return details


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Make one record's briefs call the patient by the first name the header has, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = the_brief_naming_its_patient(str(segment.get("details") or ""), patient)
            if written != segment.get("details"):
                segment["details"] = written
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> int:
    """Settle one cohort."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients, seeds = read(DATA_DIR / patient_file), read(DATA_DIR / seed_file)
    changed = sum(settled(patient, seeds.get(patient["mrn_no"]) or {}) for patient in patients)
    if changed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return changed


def main() -> None:
    """Let every brief call its patient by the first name the header has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}))


if __name__ == "__main__":
    main()
