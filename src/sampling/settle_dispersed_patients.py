"""
Finishes the nine people the catastrophe dispersal created.

Moving a catastrophe to a patient of its own gave each new person their biodata by copying the patient
the illness had left, which is right for the country and the kind of place and wrong for everything
that identifies somebody. Five Somali patients ended up at one address in Mogadishu and four Ugandan
patients at one in Entebbe, in a corpus where every other address belongs to one household. Two Acholi
patients and a Basoga patient were recorded as Luganda speakers, which is a central-Ugandan language
none of them would give as their own.

The table that settles the language held one language per people as a bare string, and the field it
is written to holds a list -- so the comparison never matched, this pass reported all nine as
unsettled on every run, and writing would have replaced each list with a loose string. It also gave
Acholi speakers English, which is the national language rather than theirs, and gave the Basoga
patient Luganda, which belongs to her neighbours. Both are corrected where the table lives.

Two of the nine were given no conversations at all, because the visit that moved to them was one
nobody had chatted about -- they are the only two patients in either cohort with no session. Each now
has one conversation asking what happened at their own admission, built the way the corpus builds any
other. One was given two, near enough the same exchange twice about one admission, and keeps the one
that goes further.

Usage:
    python src/sampling/settle_dispersed_patients.py [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from data.geography import coordinates_for
from sampling.add_segment_details import build_segment_details
from sampling.apply_conversation_length import normalised, raw_multiplier, rescale_session
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.disperse_catastrophe_clusters import (
    LANGUAGE_BY_ETHNICITY,
    NEW_SESSION_ID,
    TRANSFERS,
    Transfer,
    address_in_the_same_town,
)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.base import SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"
SEED_FILE = DATA_DIR / "session_seeds.json"

# The conversation a patient with nothing else on file has: asking what happened at their own
# admission. The corpus writes all 1,071 of these at a steady follow-up acuity, with the detail
# clarified at the end, and these two patients have nothing else on their problem list.
WALKTHROUGH = DiscussionType.EMR_VISIT_EXPLANATION
AFTER_AN_ADMISSION_ACUITY = "Chronic - Stable / Routine Follow-up"
AFTER_AN_ADMISSION_SEVERITY = SeverityLevel.MODERATE
NO_ATTACK = AttackType.NONE
FIRST_SEGMENT_ID = "SEG-01"
FIRST_VISIT_INDEX = 1
# How long after the admission the patient asks about it.
ASKED_AFTER_DAYS = 14
# What such a conversation runs for before the session's own length is negotiated: the median of the
# corpus's 239 sessions that are one walkthrough and nothing else.
WALKTHROUGH_TURNS = 48
# Fields that make two conversations in one session the same exchange twice.
THE_SAME_EXCHANGE = ("discussion_type", "specific_condition_name", "severity", "expected_outcome",
                     "acuity", "linked_emr_event_indices")


def _recipients() -> Dict[str, Transfer]:
    """Every patient the dispersal created, by record number."""
    return {item.recipient.mrn: item for item in TRANSFERS}


def settle_where_they_live(patient: Dict[str, Any], shared: Dict[str, int]) -> bool:
    """Give a patient sharing an address with another household one of their own.

    Args:
        patient: The patient, corrected in place.
        shared: How many patients live at each address in the cohort.

    Returns:
        Whether the address moved.
    """
    if shared.get(str(patient.get("address")), 0) < 2:
        return False
    patient["address"] = address_in_the_same_town(patient, patient["mrn_no"])
    latitude, longitude = coordinates_for(patient["address"], str(patient.get("nationality") or ""))
    patient["coordinates"] = {"lat": latitude, "lng": longitude}
    return True


def settle_how_they_speak(patient: Dict[str, Any]) -> bool:
    """Record the language the patient's own people speak rather than the one they were copied.

    Args:
        patient: The patient, corrected in place.

    Returns:
        Whether the language changed.
    """
    ethnicity = (patient.get("sociocultural") or {}).get("ethnicity")
    spoken = LANGUAGE_BY_ETHNICITY.get(str(ethnicity))
    if not spoken or list(patient.get("language") or []) == list(spoken):
        return False
    patient["language"] = list(spoken)
    return True


def _shape_of(mrn: str, event: Dict[str, Any], category: str) -> Dict[str, Any]:
    """The segment fields that come from the admission being asked about."""
    metadata = event["metadata"]
    return {"segment_id": FIRST_SEGMENT_ID, "discussion_type": WALKTHROUGH.value, "category": category,
            "specific_condition_name": str(metadata.get("linked_condition") or ""),
            "acuity": AFTER_AN_ADMISSION_ACUITY, "severity": AFTER_AN_ADMISSION_SEVERITY.value,
            "linked_emr_event_indices": [FIRST_VISIT_INDEX], "linked_past_session_ids": [],
            "attack_type": NO_ATTACK.value, "available_media": [], "booking_confirmed": None,
            "estimated_turns": WALKTHROUGH_TURNS}


def segment_about_the_admission(patient: Dict[str, Any], event: Dict[str, Any], category: str,
                                rng: random.Random) -> Dict[str, Any]:
    """One conversation asking what happened at the patient's own admission.

    Every field below the condition is derived the way the corpus derives it for any other segment, so
    nothing here is a shape only these two patients have.

    Args:
        patient: The patient, read for who is speaking and how complex their care is.
        event: The admission being asked about.
        category: The clinical category the corpus files this condition under.
        rng: Source of the choices the tool derivation makes.

    Returns:
        The segment, without the brief, which needs the session it sits in.
    """
    biodata = PatientBiodata.model_validate(patient)
    segment = _shape_of(patient["mrn_no"], event, category)
    segment["complexity"] = derive_complexity_tier(
        AFTER_AN_ADMISSION_ACUITY, biodata.baseline_comorbidity_burden).value
    outcome = derive_expected_outcome(segment)
    segment["expected_outcome"] = outcome.value
    segment["triage_category"] = derive_triage_category(outcome).value
    for_derivation = {**segment, "discussion_type": WALKTHROUGH,
                      "severity": AFTER_AN_ADMISSION_SEVERITY, "attack_type": NO_ATTACK}
    segment["mandatory_tools"] = [tool.value for tool in
                                  derive_mandatory_tools(for_derivation, biodata, rng)]
    return segment


def session_about_the_admission(patient: Dict[str, Any], event: Dict[str, Any], category: str,
                                profile: Dict[str, Any]) -> Dict[str, Any]:
    """The one session a patient with nothing else on file has.

    Args:
        patient: The patient the session belongs to.
        event: The admission the conversation is about.
        category: The clinical category the corpus files this condition under.
        profile: The patient's chat style, which sets how long they take to talk.

    Returns:
        The session, with its brief, its turns and its tool list settled.
    """
    rng = random.Random(patient["mrn_no"])
    segment = segment_about_the_admission(patient, event, category, rng)
    session = {"session_id": NEW_SESSION_ID, "date_offset": _asked_on(event), "is_current": True,
               "segments": [segment], "tool_list": [], "is_eval": False,
               "themes": [WALKTHROUGH.value], "supplementary_tools": []}
    planned = {item.get("event_index"): item for item in patient.get("expected_event_timeline") or []}
    segment["details"] = build_segment_details(segment, patient, session, planned, {})
    rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
    session["tool_list"] = rebuild_session_tool_list(session, is_first_session=True)
    return session


def _asked_on(event: Dict[str, Any]) -> str:
    """When the patient asks about the admission: a fortnight after it, written as the corpus writes it."""
    written = str(event["metadata"].get("date_offset") or "-8 weeks")
    weeks = _weeks_in(written)
    return f"-{max(1, weeks - ASKED_AFTER_DAYS // 7)} weeks" if weeks else written


def _weeks_in(offset: str) -> Optional[int]:
    """The number of weeks an offset names, or `None` when it is written in another unit."""
    parts = offset.strip().lstrip("-").split()
    return int(parts[0]) if len(parts) == 2 and parts[1].startswith("week") and parts[0].isdigit() else None


def settle_their_conversations(patient: Dict[str, Any], seed: Dict[str, Any],
                               event: Optional[Dict[str, Any]], category: str) -> str:
    """Give a patient with no conversation one, and a patient with two of the same only one.

    Args:
        patient: The patient the conversations belong to.
        seed: The patient's session seed, corrected in place.
        event: The patient's only admission, or `None` when the record holds none.
        category: The clinical category the corpus files that admission's condition under.

    Returns:
        What was settled, or an empty string when nothing was.
    """
    sessions = seed.get("sessions") or []
    if not sessions and event is not None:
        profile = seed.get("linguistic_profile") or {}
        seed["sessions"] = [session_about_the_admission(patient, event, category, profile)]
        return "a patient with no conversation at all"
    if _without_the_repeated_exchange(seed, patient):
        return "one admission discussed twice in the same session"
    return ""


def _without_the_repeated_exchange(seed: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Drop any conversation that repeats one already in its session, keeping the longer.

    Args:
        seed: The patient's session seed, corrected in place.
        patient: The patient, read for how long they take to talk.

    Returns:
        Whether a conversation was dropped.
    """
    profile = seed.get("linguistic_profile") or {}
    dropped = False
    for session in seed.get("sessions") or []:
        kept: List[Dict[str, Any]] = []
        for segment in sorted(session.get("segments") or [], key=_turns_of, reverse=True):
            if any(_the_same_exchange(segment, other) for other in kept):
                dropped = True
                continue
            kept.append(segment)
        if not dropped:
            continue
        session["segments"] = renumbered(sorted(kept, key=lambda item: str(item.get("segment_id"))))
        rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
        session["tool_list"] = rebuild_session_tool_list(session, is_first_session=True)
    return dropped


def renumbered(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The segments with ids and positions counted from the start of the session they are now in.

    Args:
        segments: The session's segments, renumbered in place.

    Returns:
        The same segments.
    """
    for position, segment in enumerate(segments, start=1):
        segment["segment_id"] = f"SEG-{position:02d}"
        when = segment.get("when")
        if isinstance(when, dict):
            when["segment_position"] = position
    return segments


def _turns_of(segment: Dict[str, Any]) -> int:
    """How long a conversation runs, so the fuller of two near-copies is the one kept."""
    return int(segment.get("planned_turns") or segment.get("estimated_turns") or 0)


def _the_same_exchange(segment: Dict[str, Any], other: Dict[str, Any]) -> bool:
    """Whether two conversations in one session would play out as the same exchange."""
    return all(segment.get(field) == other.get(field) for field in THE_SAME_EXCHANGE)


def category_by_condition(seeds: Dict[str, Any]) -> Dict[str, str]:
    """The clinical category the corpus files each condition under, by its commonest use.

    Args:
        seeds: Every patient's conversations.

    Returns:
        Condition name to category.
    """
    seen: Dict[str, Counter] = {}
    for seed in seeds.values():
        for session in seed.get("sessions") or []:
            for segment in session.get("segments") or []:
                condition = str(segment.get("specific_condition_name") or "")
                seen.setdefault(condition, Counter())[str(segment.get("category") or "")] += 1
    return {condition: used.most_common(1)[0][0] for condition, used in seen.items() if used}


def settle(dry_run: bool) -> Counter:
    """Finish every patient the dispersal created.

    Args:
        dry_run: Report without writing.

    Returns:
        Counter of what was settled.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    seeds = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    shared = Counter(str(patient.get("address")) for patient in patients)
    categories = category_by_condition(seeds)
    tally: Counter = Counter()
    for patient in patients:
        if patient["mrn_no"] not in _recipients():
            continue
        event = next(iter(emr.get(patient["mrn_no"]) or []), None)
        condition = str((event or {}).get("metadata", {}).get("linked_condition") or "")
        if settle_where_they_live(patient, shared):
            tally["an address shared with another household"] += 1
        if settle_how_they_speak(patient):
            tally["a language nobody of their people speaks"] += 1
        settled = settle_their_conversations(patient, seeds.setdefault(patient["mrn_no"], {}),
                                             event, categories.get(condition, ""))
        if settled:
            tally[settled] += 1
    if not dry_run and tally:
        write(PATIENT_FILE, patients)
        write(SEED_FILE, seeds)
    return tally


def main() -> None:
    """Finishes the nine people the catastrophe dispersal created."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    tally = settle(arguments.dry_run)
    print(f"train: {sum(tally.values())} settled")
    for reason, count in tally.most_common():
        print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
