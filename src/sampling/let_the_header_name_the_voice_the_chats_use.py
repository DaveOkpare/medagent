"""
Says in the header whose voice the conversations are actually written in.

Two hundred and thirty briefs open with somebody else at the keyboard -- "Divine's parent, speaking
on Divine's behalf rather than Divine directly" -- on a record whose consultation type says
"Patient querying for self" and whose proxy line is empty. The opener is not invented by the brief:
`add_segment_details._speaker_opener` writes it from the patient's own consultation type, so these
records were proxy records when their briefs were built and the header has drifted since. A
relative's voice appearing unannounced in a record that says the patient handles their own is
nobody the record knows, which is the fault `let_somebody_present_who_can_speak` names for the
fifty-five conversations nobody could type through. This is the same fault across the rest of the
corpus.

It falls into two shapes, and they want opposite answers.

A hundred and sixty-four records are proxy-voiced from end to end -- every segment, not some. Those
are records whose header drifted, so the header is written back. Which proxy it becomes is decided
by the patient's years rather than by the voice, because in a hundred and two of them the voice is
one the years forbid: a parent speaking for a seventy-nine-year-old, an adult child for a
twenty-two-year-old, a younger sibling for a twenty-one-year-old. Where the years allow the voice
the brief uses, that voice is kept, so the mix of proxies the corpus holds is not flattened into
one. The bands are the corpus's own, read off the records whose type and voice already agree: a
parent up to sixteen, an adult child and a younger sibling from the sixties, a friend or neighbour
for any adult.

Twenty-four records carry exactly one proxy-voiced segment among twenty or fifty that speak in the
patient's own voice. Those are one brief built from somebody else's header, so the header stands
and the brief is rebuilt in the patient's voice.

Either way the briefs are rebuilt from the header by `build_segment_details`, which is what wrote
them in the first place, so the voice and the header cannot drift apart again.

Usage:
    python src/sampling/let_the_header_name_the_voice_the_chats_use.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import build_segment_details

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

THE_PATIENT_HOLDS_IT = "Patient querying for self"
# How a brief names the person at the keyboard, as `_PROXY_RELATION_SHORT` writes it.
A_VOICE_THAT_IS_NOT_THEIRS = re.compile(
    r"'s (adult child|parent|younger sibling|friend/neighbor)\b", re.I)
# Each proxy the corpus uses, and the years its own correctly-typed records use it within. The
# bands are read off the patients whose consultation type and brief already agree: a parent from
# birth to sixteen, an adult child from sixty-two, a younger sibling from sixty-one, a friend from
# twenty. They are widened by a few years at the edges and no further.
AS_THE_CORPUS_TYPES_IT: Tuple[Tuple[str, str, float, float], ...] = (
    ("parent", "Mother / Father querying for her child", 0.0, 17.0),
    ("adult child", "Adult child querying for an elderly parent", 55.0, 120.0),
    ("younger sibling", "Younger sibling querying for an elderly sibling", 55.0, 120.0),
    ("friend/neighbor", "Friend, colleague or neighbor acting as a proxy", 18.0, 120.0),
)
# Who speaks where the voice the brief uses is one the years forbid.
A_CHILD_IS_UNDER = 17.0
AN_ELDERLY_PATIENT_IS_FROM = 60.0
# The proxy line each type carries, in the shape the corpus already writes it.
AS_THE_PROXY_IS_DESCRIBED = {
    "Mother / Father querying for her child":
        "Mother presenting concerns for her {years}-year-old {child}",
    "Adult child querying for an elderly parent":
        "Adult child presenting on behalf of their {years}-year-old {parent}",
    "Younger sibling querying for an elderly sibling":
        "Younger sibling presenting history for their {years}-year-old sibling",
    "Friend, colleague or neighbor acting as a proxy":
        "Friend acting as a proxy, messaging on {their} behalf",
}
AS_THE_RECORD_REFERS_TO_THEM = {"M": ("son", "father", "his"), "F": ("daughter", "mother", "her")}
IF_THE_RECORD_DOES_NOT_SAY = ("child", "parent", "their")


def the_voice_a_brief_uses(segment: Dict[str, Any]) -> Optional[str]:
    """The proxy a brief names at its keyboard, or `None` where the patient speaks.

    Args:
        segment: One session segment.

    Returns:
        The voice, as the brief writes it.
    """
    found = A_VOICE_THAT_IS_NOT_THEIRS.search(str(segment.get("details") or ""))
    return found.group(1).lower() if found else None


def the_segments_of(record: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every segment of one record, as (the conversation, the segment)."""
    return [(session, segment) for session in record.get("sessions") or []
            for segment in session.get("segments") or []]


def the_type_the_years_allow(age: float, voice: Optional[str]) -> str:
    """The consultation type a proxy record should carry.

    The voice the briefs use is kept where the patient's years allow it, so the corpus keeps the
    mix of proxies it has; otherwise the years decide.

    Args:
        age: The patient's years.
        voice: The voice the briefs use, or `None`.

    Returns:
        A consultation type.
    """
    for named, held, low, high in AS_THE_CORPUS_TYPES_IT:
        if named == voice and low <= age <= high:
            return held
    if age < A_CHILD_IS_UNDER:
        return AS_THE_CORPUS_TYPES_IT[0][1]
    if age >= AN_ELDERLY_PATIENT_IS_FROM:
        return AS_THE_CORPUS_TYPES_IT[1][1]
    return AS_THE_CORPUS_TYPES_IT[3][1]


def the_proxy_line_for(held: str, patient: Dict[str, Any]) -> str:
    """The proxy line a header carries beside one consultation type.

    Args:
        held: The consultation type.
        patient: The patient, read for their years and how the record refers to them.

    Returns:
        The line.
    """
    child, parent, their = AS_THE_RECORD_REFERS_TO_THEM.get(
        str(patient.get("sex") or ""), IF_THE_RECORD_DOES_NOT_SAY)
    years = float(patient.get("age") or 0)
    return AS_THE_PROXY_IS_DESCRIBED[held].format(
        years=f"{years:g}" if years < 1 else f"{round(years)}",
        child=child, parent=parent, their=their)


def the_briefs_rebuilt(patient: Dict[str, Any], record: Dict[str, Any],
                       wanted: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> int:
    """Rebuild the named briefs from the header, in place.

    Args:
        patient: The patient, whose header the briefs are built from.
        record: Their conversations.
        wanted: The (conversation, segment) pairs to rebuild.

    Returns:
        How many briefs changed.
    """
    held = {entry.get("event_index"): entry
            for entry in patient.get("expected_event_timeline") or []}
    sessions = {str(session.get("session_id")): session
                for session in record.get("sessions") or []}
    changed = 0
    for session, segment in wanted:
        written = build_segment_details(segment, patient, session, held, sessions)
        if written != segment.get("details"):
            segment["details"] = written
            changed += 1
    return changed


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Make one record's header name the voice its own conversations use, in place.

    Args:
        patient: The patient, corrected in place.
        record: Their conversations, corrected in place.

    Returns:
        What changed.
    """
    if str(patient.get("consultation_type") or "") != THE_PATIENT_HOLDS_IT:
        return {}
    held = the_segments_of(record)
    voiced = [(session, segment) for session, segment in held if the_voice_a_brief_uses(segment)]
    if not voiced:
        return {}
    if len(voiced) < len(held):
        # One brief built from somebody else's header, among many in the patient's own voice.
        rebuilt = the_briefs_rebuilt(patient, record, voiced)
        return {"a brief given back the patient's own voice": rebuilt} if rebuilt else {}
    voices = {the_voice_a_brief_uses(segment) for _, segment in voiced}
    wanted = the_type_the_years_allow(float(patient.get("age") or 0),
                                      next(iter(voices)) if len(voices) == 1 else None)
    patient["consultation_type"] = wanted
    patient["proxy_details"] = the_proxy_line_for(wanted, patient)
    rebuilt = the_briefs_rebuilt(patient, record, held)
    changed = {"a header named for the voice its conversations use": 1}
    if rebuilt:
        changed["a brief rebuilt from the header it is written from"] = rebuilt
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's headers."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    changed: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, seeds.get(patient["mrn_no"]) or {}).items():
            changed[name] = changed.get(name, 0) + how_many
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return changed


def main() -> None:
    """Let every header name the voice its own conversations are written in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
