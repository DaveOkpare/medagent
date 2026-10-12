"""
Moves a conversation that cannot belong to the patient it is filed under onto a patient it can.

Theoneste Mukandayisenga is fourteen. In fourteen months his record carries tuberculosis, sepsis,
malaria twice, a penetrating gunshot wound, a first seizure, schistosomiasis, hepatitis A and, two
days before the corpus ends, a severe traumatic brain injury that put him in intensive care. On the
last day he chats about a sprained ankle and watery diarrhoea.

A boy with diffuse axonal injury is not typing. The chat is not wrong in itself -- a sprain and a
bout of diarrhoea are ordinary things to ask about -- it is only filed under the wrong person. So it
moves to a new one: same country, same kind of life, a name of their own, and no clinical record,
because the conversation was never grounded in a visit.

Only a session grounded in nothing can move. One that cites a visit belongs to whoever owns that
visit, and carrying it across would take the citation somewhere it does not exist.

Usage:
    python src/sampling/move_the_unrelated_chats_out.py [--dry-run]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.geography import phone_number
from data.name_pools import candidate_names

DATA_DIR = ROOT / "data"
PATIENTS_FILE = DATA_DIR / "patients.json"
SEEDS_FILE = DATA_DIR / "session_seeds.json"
# How many draws to take before giving up on finding a free telephone number.
A_NUMBER_IS_SEARCHED = 50

# The conversations that cannot belong where they are filed, and why.
WRONGLY_FILED: Tuple[Tuple[str, str, str], ...] = (
    ("PT000016", "S-035", "a sprain and watery diarrhoea, typed the day after the patient was "
                          "admitted to intensive care with a severe traumatic brain injury"),
)
# What a patient carries that belongs to them rather than to their record, and must not be copied.
THEIR_OWN: Tuple[str, ...] = ("mrn_no", "name", "phone_number", "address", "coordinates")


def the_next_record_number(patients: List[Dict[str, Any]]) -> str:
    """The record number after the highest one in use, in the cohort's own prefix.

    Args:
        patients: The cohort.

    Returns:
        The next record number.
    """
    prefix = str(patients[0]["mrn_no"])[:2] if patients else "PT"
    highest = max(int(str(patient["mrn_no"])[2:]) for patient in patients)
    return f"{prefix}{highest + 1:06d}"


def a_name_for(patients: List[Dict[str, Any]], nationality: str, sex: str, seed: str) -> str:
    """A name of this culture that nobody in the cohort already carries."""
    taken = {patient["name"] for patient in patients}
    free = [name for name in candidate_names(nationality, sex) if name not in taken]
    if not free:
        return ""
    digest = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)
    return free[digest % len(free)]


def a_number_nobody_holds(patients: List[Dict[str, Any]], nationality: str, seed: str) -> str:
    """A number on this country's network that no record on file carries.

    The generator takes a seed and gives the same number for the same seed, so two patients minted
    from one record came back with one telephone between them until the seed was varied here too.

    Args:
        patients: The cohort, read for the numbers already in use.
        nationality: Whose network the number belongs to.
        seed: What to draw from.

    Returns:
        The number.
    """
    taken = {str(patient.get("phone_number") or "") for patient in patients}
    for salt in range(A_NUMBER_IS_SEARCHED):
        drawn = phone_number(nationality, f"{seed}|{salt}" if salt else seed)
        if drawn not in taken:
            return drawn
    return phone_number(nationality, seed)


def a_patient_beside(source: Dict[str, Any], patients: List[Dict[str, Any]],
                     seed: str, called: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """A new patient who could have had this conversation, built beside the one who could not.

    They live where the conversation's clinic and language belong -- the same country, the same kind
    of household, the same way of writing -- and nothing else is theirs: a new record number, a name
    nobody else carries, a number on their own country's network, and no clinical record at all,
    because what moves to them is grounded in no visit.

    Args:
        source: The patient the conversation is leaving.
        patients: The cohort, read for what is already taken.
        seed: What to draw the name from, so a rerun gives the same person.
        called: A name to give them, for a caller that knows of one this module's own pool does
            not. The pool is keyed by country and sex and is empty for a few of them, which is no
            reason for a patient not to exist.

    Returns:
        The new patient, or `None` where this culture has no spare name to give them.
    """
    name = called or a_name_for(patients, source["nationality"], source["sex"], seed)
    if not name:
        return None
    minted = {key: value for key, value in source.items() if key not in THEIR_OWN}
    minted.update({
        "mrn_no": the_next_record_number(patients),
        "name": name,
        "phone_number": a_number_nobody_holds(patients, source["nationality"], seed),
        "address": source.get("address"),
        "coordinates": source.get("coordinates"),
        "medical_conditions": [],
        "has_clinical_notes": False,
        "expected_num_encounters": 0,
        "expected_event_timeline": [],
    })
    return minted


def _given_name(name: str) -> str:
    """What a patient is called, which is their name without the family name at the end."""
    parts = name.split()
    return " ".join(parts[:-1]) if len(parts) > 1 else name


def renamed_throughout(session: Dict[str, Any], was: str, now: str) -> None:
    """Put the new patient's name through the conversation, in place.

    Args:
        session: The conversation, corrected in place.
        was: The name it was written for.
        now: The name it is written for now.

    A brief written for Theoneste says Theoneste in every paragraph, and a chat that calls the
    patient by somebody else's name is the defect this move exists to avoid, not a smaller one.
    """
    # The given name is everything before the family name, which is not always one word: Jean
    # Claude Ntirenganya is called Jean Claude, and calling him Jean renames him again.
    swaps = [(was, now), (_given_name(was), _given_name(now))]
    for segment in session.get("segments") or []:
        for field, value in list(segment.items()):
            if not isinstance(value, str):
                continue
            for old, new in swaps:
                value = value.replace(old, new)
            segment[field] = value


def the_last_session_is_current(record: Dict[str, Any]) -> None:
    """Leave the record with exactly one current session: the latest one it still has.

    Args:
        record: The patient's conversations, corrected in place.

    Taking a conversation away can take the current one, and a record with none is a record nobody
    is talking to.
    """
    sessions = record.get("sessions") or []
    if not sessions or any(session.get("is_current") for session in sessions):
        return
    sessions[-1]["is_current"] = True


def is_groundless(session: Dict[str, Any]) -> bool:
    """Whether a session cites no visit, so it can move without taking a citation with it."""
    return not any(segment.get("linked_emr_event_indices") or segment.get("linked_past_session_ids")
                   for segment in session.get("segments") or [])


def moved(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """Move every wrongly filed conversation onto a patient of its own, in place.

    Args:
        patients: The cohort's biodata, added to in place.
        seeds: The cohort's session seeds, rewritten in place.

    Returns:
        One row per conversation moved: (from, to, the session).
    """
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    done = []
    for mrn, session_id, _ in WRONGLY_FILED:
        record = seeds.get(mrn)
        source = by_mrn.get(mrn)
        if record is None or source is None:
            continue
        session = next((item for item in record["sessions"] if item["session_id"] == session_id), None)
        if session is None or not is_groundless(session):
            continue
        minted = a_patient_beside(source, patients, f"{mrn}/{session_id}")
        if minted is None:
            continue
        record["sessions"] = [item for item in record["sessions"] if item["session_id"] != session_id]
        the_last_session_is_current(record)
        session["is_eval"] = False
        session["is_current"] = True
        renamed_throughout(session, source["name"], minted["name"])
        patients.append(minted)
        seeds[minted["mrn_no"]] = {**{key: value for key, value in record.items() if key != "sessions"},
                                   "sessions": [{**session, "session_id": "S-001"}]}
        done.append((mrn, minted["mrn_no"], session_id))
    return done


def main() -> None:
    """Move every wrongly filed conversation onto a patient who could have had it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients = json.loads(PATIENTS_FILE.read_text(encoding="utf-8"))
    seeds = json.loads(SEEDS_FILE.read_text(encoding="utf-8"))
    done = moved(patients, seeds)
    if not arguments.dry_run and done:
        write(PATIENTS_FILE, patients)
        write(SEEDS_FILE, seeds)
    print(json.dumps({"moved": [f"{was} {session} -> {now}" for was, now, session in done]}, indent=1))


if __name__ == "__main__":
    main()
