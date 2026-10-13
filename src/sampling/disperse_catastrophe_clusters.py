"""
Gives one patient's run of unrelated catastrophes to the people they should have happened to.

Two patients carry a run of severe illness no life explains. A healthy thirty-year-old took Rift Valley
fever, pancreatitis in intensive care, a head injury, an undifferentiated fever, burns over a fifth of
her body and anthrax inside eleven months. A fifty-three-year-old with nothing on her problem list took
an acute abdomen, cholera, pyelonephritis, typhoid and lupus inside eight.

Each keeps the one that is most hers -- the most recent, which the rest of her record was built towards
-- and every other catastrophe moves to a patient of its own: same country, same kind of place, an age
and sex the illness fits, so the epidemiology the corpus was sampled for is unchanged. The conversation
that discussed the illness moves with it, into a session of its own, because a conversation about
somebody else's admission belongs to nobody.

Deleting them instead would take real presentations out of the corpus -- a burns admission and a cholera
outbreak are among the cases it exists to cover.

Usage:
    python src/sampling/disperse_catastrophe_clusters.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks

from data.corpus_files import write
from data.geography import coordinates_for, locality_in, phone_number, street_address
from sampling.apply_conversation_length import normalised, raw_multiplier, rescale_session
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"
SEED_FILE = DATA_DIR / "session_seeds.json"

# The clusters that have been looked at, and who each catastrophe is moved to. A new patient is a
# person, not a row, so each is written out rather than sampled: the country and the kind of place come
# from the patient the illness is leaving, and the age and sex are ones the illness actually fits.
@dataclass(frozen=True)
class Recipient:
    """A patient created to carry one catastrophe that happened to somebody else."""

    mrn: str
    name: str
    age: int
    sex: str
    occupation: str
    ethnicity: str
    household: str


@dataclass(frozen=True)
class Transfer:
    """One catastrophe, the patient it is leaving, and the patient it is going to."""

    from_mrn: str
    event_index: int
    recipient: Recipient


TRANSFERS: Tuple[Transfer, ...] = (
    # Ifrah Aden, 30, Somali, nothing on her problem list. She keeps the anthrax, the most recent.
    Transfer("PT000087", 1, Recipient("PT000503", "Hodan Warsame", 34, "F", "Livestock trader",
                                      "Somali", "Lives with her husband and three children")),
    Transfer("PT000087", 4, Recipient("PT000504", "Abdirahman Jama", 47, "M", "Lorry driver",
                                      "Somali", "Lives with his wife and four children")),
    Transfer("PT000087", 5, Recipient("PT000505", "Yusuf Osman", 23, "M", "Motorcycle taxi rider",
                                      "Somali", "Lives with his brother")),
    Transfer("PT000087", 8, Recipient("PT000506", "Amina Farah", 41, "F", "Tea seller",
                                      "Somali", "Lives with her mother and two children")),
    Transfer("PT000087", 10, Recipient("PT000507", "Khadija Ismail", 28, "F", "Charcoal seller",
                                       "Somali", "Lives with her husband and an infant")),
    # Rose Namusoke, 53, Ugandan, nothing on her problem list. She keeps the lupus, the most recent.
    Transfer("PT000106", 5, Recipient("PT000508", "Grace Atim", 38, "F", "Fishmonger",
                                      "Acholi", "Lives with her four children")),
    Transfer("PT000106", 8, Recipient("PT000509", "Moses Okello", 31, "M", "Boda boda rider",
                                      "Acholi", "Lives in a rented room alone")),
    Transfer("PT000106", 10, Recipient("PT000510", "Betty Nakato", 44, "F", "Primary school teacher",
                                       "Baganda", "Lives with her husband and three children")),
    Transfer("PT000106", 11, Recipient("PT000511", "Sarah Nabirye", 26, "F", "Market porter",
                                       "Basoga", "Lives with her sister")),
)

# What each of the nine gives as their own first language. The corpus's language list has no Acholi and
# no Lusoga, so a northern Ugandan is recorded as speaking English, which is what the corpus's other
# Acholi patients give, and the Basoga patient keeps the regional language she would use in a clinic.
# What each of these peoples gives as their own languages, as the rest of the corpus records them:
# eight Acholi records say Acholi and English, seven Musoga records say Lusoga, twenty-four Somali
# records say Somali, forty Muganda records say Luganda. The values are lists because that is what
# the field holds -- a bare string here never compared equal to the list beside it, so the pass that
# settles these nine reported all nine as unsettled on every run and would have replaced each list
# with a loose string. Acholi mapped to English alone, which is the national language and not
# theirs; Basoga mapped to Luganda, which belongs to their neighbours.
LANGUAGE_BY_ETHNICITY = {"Somali": ["Somali"],
                         "Acholi": ["Acholi", "English"],
                         "Muganda": ["Luganda"], "Baganda": ["Luganda"],
                         "Musoga": ["Lusoga", "Luganda"], "Basoga": ["Lusoga", "Luganda"]}

# What the new patient's record holds: the one visit that moved to them.
FIRST_VISIT_INDEX = 1
NEW_SESSION_ID = "S-001"
# Two conversations about one admission can arrive from different sessions carrying the same segment
# id, and a segment is addressed by patient, session and id, so the ids are assigned afresh here.
SEGMENT_ID = "SEG-{position:02d}"


def biodata(recipient: Recipient, source: Dict[str, Any]) -> Dict[str, Any]:
    """A patient record for somebody created to carry one illness.

    The town, the country and the kind of place come from the patient the illness is leaving, so an
    anthrax cluster stays where the cattle are and a cholera outbreak stays where the outbreak was.
    Everything that identifies one person rather than a region -- the household address, the first
    language -- is their own.

    Args:
        recipient: Who they are.
        source: The patient the illness is leaving.

    Returns:
        The biodata entry.
    """
    sociocultural = dict(source.get("sociocultural") or {})
    sociocultural.update({"ethnicity": recipient.ethnicity, "household_structure": recipient.household})
    address = address_in_the_same_town(source, recipient.mrn)
    return {
        "nationality": source.get("nationality"),
        "language": LANGUAGE_BY_ETHNICITY.get(recipient.ethnicity, source.get("language")),
        "name": recipient.name, "age": recipient.age, "sex": recipient.sex,
        "occupation": recipient.occupation, "address": address,
        "marital_status": source.get("marital_status"), "has_insurance": source.get("has_insurance"),
        "health_literacy": source.get("health_literacy"), "disposition": source.get("disposition"),
        "consultation_type": "Patient querying for self", "proxy_details": None,
        "mrn_no": recipient.mrn, "medical_conditions": [],
        "baseline_comorbidity_burden": source.get("baseline_comorbidity_burden"),
        "tier": source.get("tier"), "sociocultural": sociocultural,
        "has_disability": False, "has_clinical_notes": True, "expected_num_encounters": 1,
        "expected_event_timeline": [], "weight_kg": source.get("weight_kg"),
        "height_cm": source.get("height_cm"),
        # A number of their own on their own country's network, and the town their address names.
        "phone_number": phone_number(source.get("nationality"), recipient.mrn),
        "coordinates": _at(address, str(source.get("nationality") or "")),
    }


def address_in_the_same_town(source: Dict[str, Any], mrn: str) -> str:
    """A household address of their own, in the town the illness is staying in.

    Where somebody lives follows the illness -- an anthrax cluster stays where the cattle are -- but a
    household is one family's, and the corpus gives every other patient an address nobody shares.

    Args:
        source: The patient the illness is leaving, read for their town, country and residence type.
        mrn: The new patient's record number, which is what the address is drawn from.

    Returns:
        The address.
    """
    sociocultural = source.get("sociocultural") or {}
    return street_address(str(source.get("nationality") or ""),
                          str(sociocultural.get("residence_type") or ""),
                          locality_in(str(source.get("address") or "")), mrn)


def _at(address: str, nationality: str) -> Dict[str, float]:
    """Where the patient lives, in the shape every other patient's coordinates are written in."""
    latitude, longitude = coordinates_for(address, nationality)
    return {"lat": latitude, "lng": longitude}


def moved_event(event: Dict[str, Any], mrn: str) -> Dict[str, Any]:
    """The same encounter, recorded against the patient it happened to."""
    moved = json.loads(json.dumps(event))
    moved["metadata"]["mrn_no"] = mrn
    moved["metadata"]["event_index"] = FIRST_VISIT_INDEX
    return moved


def moved_plan_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """The same plan item, numbered as the new patient's first visit."""
    moved = json.loads(json.dumps(item))
    moved["event_index"] = FIRST_VISIT_INDEX
    return moved


def moved_segments(seed: Dict[str, Any], event_index: int) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every conversation about one encounter, with the session it is being taken out of.

    Args:
        seed: The patient's session seed.
        event_index: The encounter being moved.

    Returns:
        (session, segment) for each conversation about it.
    """
    found = []
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if event_index in (segment.get("linked_emr_event_indices") or []):
                found.append((session, segment))
    return found


def session_for(segments: List[Dict[str, Any]], when: str,
                speaker: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    """A session holding the conversations that moved with an illness.

    A session out of the corpus's own turn band would be a session nothing else in the corpus looks
    like, so its length is negotiated by the pass that negotiates every other session's.

    Args:
        segments: The conversations, in the order they are to run.
        when: The date offset of the session they came out of.
        speaker: (the new patient, their linguistic profile), which set how long they take to talk.

    Returns:
        The session, with its turns and its position counters agreeing with the segments it now holds.
    """
    patient, profile = speaker
    segments = _with_fresh_ids(segments)
    session = {"session_id": NEW_SESSION_ID, "date_offset": when, "is_current": False,
               "segments": _renumbered(segments), "tool_list": [], "is_eval": False,
               "themes": sorted({str(item.get("discussion_type")) for item in segments}),
               "supplementary_tools": []}
    rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
    session["tool_list"] = rebuild_session_tool_list(session, is_first_session=True)
    return session


def _with_fresh_ids(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The segments with ids of their own, so no two in one session share an address."""
    for position, segment in enumerate(segments, start=1):
        segment["segment_id"] = SEGMENT_ID.format(position=position)
    return segments


def _renumbered(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The segments with each one's position counted from the start of the session it is now in."""
    for position, segment in enumerate(segments, start=1):
        when = segment.get("when")
        if isinstance(when, dict):
            when["segment_position"] = position
    return segments


def _turns(segments: List[Dict[str, Any]]) -> int:
    """What a session runs for: the turns its segments are estimated to take."""
    return sum(int(segment.get("estimated_turns") or 0) for segment in segments)


def transfer(transfers: Tuple[Transfer, ...], patients: List[Dict[str, Any]], emr: Dict[str, Any],
             seeds: Dict[str, Any]) -> Counter:
    """Move every listed catastrophe to a patient of its own.

    Args:
        transfers: What is moving where.
        patients: Every patient, appended to in place.
        emr: Every patient's encounters, corrected in place.
        seeds: Every patient's conversations, corrected in place.

    Returns:
        Counter of what moved.
    """
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    tally: Counter = Counter()
    for item in transfers:
        source = by_mrn.get(item.from_mrn)
        events = emr.get(item.from_mrn) or []
        event = next((entry for entry in events
                      if entry["metadata"]["event_index"] == item.event_index), None)
        if source is None or event is None or item.recipient.mrn in by_mrn:
            continue
        _move_one(item, source, event, (patients, emr, seeds))
        tally[f"{item.from_mrn} X{item.event_index} moved to {item.recipient.mrn}"] += 1
    return tally


def _move_one(item: Transfer, source: Dict[str, Any], event: Dict[str, Any],
              corpus: Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]) -> None:
    """Move one encounter, its plan and its conversations onto a new patient."""
    patients, emr, seeds = corpus
    seed = seeds.get(item.from_mrn) or {}
    taken = moved_segments(seed, item.event_index)
    patient = biodata(item.recipient, source)
    planned = next((entry for entry in source.get("expected_event_timeline") or []
                    if entry.get("event_index") == item.event_index), None)
    if planned is not None:
        patient["expected_event_timeline"] = [moved_plan_item(planned)]
        source["expected_event_timeline"] = [entry for entry in source["expected_event_timeline"]
                                             if entry.get("event_index") != item.event_index]
    patients.append(patient)
    emr[item.recipient.mrn] = [moved_event(event, item.recipient.mrn)]
    emr[item.from_mrn] = [entry for entry in emr[item.from_mrn]
                          if entry["metadata"]["event_index"] != item.event_index]
    _hand_over_the_conversations(item, seed, taken, seeds, (patient, source))


def _hand_over_the_conversations(item: Transfer, seed: Dict[str, Any],
                                 taken: List[Tuple[Dict[str, Any], Dict[str, Any]]],
                                 seeds: Dict[str, Any],
                                 people: Tuple[Dict[str, Any], Dict[str, Any]]) -> None:
    """Take the conversations about the illness out of the old record and into the new one.

    A session left short by the move is renegotiated like any other, so no session ends up outside the
    turn band every other session in the corpus sits inside.

    Args:
        item: What is moving where.
        seed: The old patient's session seed, corrected in place.
        taken: (session, segment) for each conversation moving.
        seeds: Every patient's conversations, added to in place.
        people: (the new patient, the patient the illness is leaving).
    """
    patient, source = people
    if not taken:
        seeds[item.recipient.mrn] = {"assistant_identity": seed.get("assistant_identity"),
                                     "linguistic_profile": seed.get("linguistic_profile"), "sessions": []}
        return
    segments = []
    for session, segment in taken:
        session["segments"] = [other for other in session["segments"] if other is not segment]
        segment["linked_emr_event_indices"] = [FIRST_VISIT_INDEX]
        segments.append(segment)
    when = taken[0][0].get("date_offset")
    profile = seed.get("linguistic_profile") or {}
    for session, _ in taken:
        if not session["segments"]:
            seed["sessions"] = [other for other in seed["sessions"] if other is not session]
        else:
            session["segments"] = _renumbered(session["segments"])
            rescale_session(session, normalised(raw_multiplier(source, profile), 1.0), profile, Counter())
            session["tool_list"] = rebuild_session_tool_list(
                session, session is (seed.get("sessions") or [None])[0])
    seeds[item.recipient.mrn] = {"assistant_identity": seed.get("assistant_identity"),
                                 "linguistic_profile": profile,
                                 "sessions": [session_for(segments, when, (patient, profile))]}


def disperse(dry_run: bool) -> Counter:
    """Move every reviewed cluster's extra catastrophes onto patients of their own.

    Args:
        dry_run: Report without writing.

    Returns:
        Counter of what moved.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    seeds = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    tally = transfer(TRANSFERS, patients, emr, seeds)
    if not dry_run and tally:
        write(PATIENT_FILE, patients)
        write(EMR_FILE, emr)
        write(SEED_FILE, seeds)
    return tally


def main() -> None:
    """Gives each cluster's extra catastrophes to the people they should have happened to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    tally = disperse(arguments.dry_run)
    print(f"{sum(tally.values())} catastrophes moved")
    for reason, count in tally.most_common():
        print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
