"""
Scales a patient's emergency dispatches back to a number a life can hold.

PT000118, a forty-two-year-old with COPD, heart failure, atrial fibrillation, cirrhosis, epilepsy and an
alcohol use disorder, had nineteen ambulance dispatches in twenty-three months -- one every five weeks.
He is genuinely multi-morbid and some of those are real, but nineteen is not a life, it is the sampler
reaching for the same outcome over and over.

The cap is applied to the patients named in `REVIEWED` rather than to everybody above it. Ninety-nine
patients sit above four dispatches, and demoting them all would move 269 of the corpus's 1,740
dispatches; how many emergencies this corpus should hold is a decision about what it is for, not a
fault to be swept.

The ones that stay are the ones where an ambulance is the only answer: a suspected intracranial bleed,
status epilepticus, and the most recent crisis in each of the other systems. The rest become urgent
referrals, which is what actually happens to a decompensating heart failure or a cirrhosis flare in a
district service -- they are sent in through the clinic, not by ambulance.

Demoting a segment is not one field. The severity comes down with the outcome, the triage category and
the mandatory tools are re-derived from it, the escalation route is dropped, the session's tool list is
rebuilt, and the brief is written again -- a brief that still says "this should read as urgent and
frightening from the first message" and "this must end with the AI pushing for immediate emergency care"
would contradict the segment it belongs to.

Usage:
    python src/sampling/scale_back_emergencies.py [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from schema.base import TriageOutcome, derive_triage_category
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {
    "train": ("patients.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "session_seeds_eval.json"),
}

DISPATCH = TriageOutcome.EMERGENCY_DISPATCH.value
INSTEAD = TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value
LIFE_THREATENING = "Life Threatening"
SEVERE = "Severe"
# How many ambulance dispatches one patient's record may hold. Above this the sampler is repeating
# itself rather than describing a life, however many conditions the patient carries.
MAX_DISPATCHES_PER_PATIENT = 4
# The patients this cap has been applied to. Ninety-nine patients sit above it, and demoting all of
# them would move 269 dispatches -- fifteen per cent of every dispatch in the corpus -- which changes
# the balance of outcomes the corpus was built to hold. So the cap is applied where the count has
# actually been looked at, and widening it is a decision about that balance rather than a repair.
REVIEWED = ("PT000118",)
# Conditions where an ambulance is the only answer, so these dispatches are never the ones dropped.
ONLY_AN_AMBULANCE = ("stroke", "intracranial", "status epilepticus", "haemorrhage", "hemorrhage",
                     "anaphylaxis", "cardiac arrest", "sepsis", "eclampsia", "meningitis")
DEFAULT_SEED = 20260930


def dispatches(seed: Dict[str, Any]) -> List[Tuple[float, Dict[str, Any], Dict[str, Any]]]:
    """Every ambulance dispatch in one patient's conversations, most recent last.

    Args:
        seed: The patient's session seed.

    Returns:
        (day, session, segment) for each dispatch.
    """
    found = []
    for session in seed.get("sessions") or []:
        when = days_ago(str(session.get("date_offset") or ""))
        for segment in session.get("segments") or []:
            if str(segment.get("expected_outcome")) == DISPATCH:
                found.append((-abs(when) if when is not None else 0.0, session, segment))
    return sorted(found, key=lambda row: row[0])


def to_demote(seed: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """The dispatches this patient's record cannot support, least defensible first.

    A dispatch for something only an ambulance answers is kept whatever the count, and of the rest the
    most recent are kept, because a worsening illness escalates towards the present.

    Args:
        seed: The patient's session seed.

    Returns:
        (session, segment) for each dispatch to demote.
    """
    found = dispatches(seed)
    if len(found) <= MAX_DISPATCHES_PER_PATIENT:
        return []
    unarguable = [row for row in found if _only_an_ambulance(row[2])]
    arguable = [row for row in found if row not in unarguable]
    keeping = len(unarguable) + max(MAX_DISPATCHES_PER_PATIENT - len(unarguable), 0)
    kept = unarguable + arguable[-max(keeping - len(unarguable), 0):] if keeping > len(unarguable) else unarguable
    return [(session, segment) for _, session, segment in found if (_, session, segment) not in kept
            and not any(segment is other for _, _, other in kept)]


def _only_an_ambulance(segment: Dict[str, Any]) -> bool:
    """Whether this presentation is one nothing but an ambulance answers."""
    named = str(segment.get("specific_condition_name") or "").lower()
    return any(wording in named for wording in ONLY_AN_AMBULANCE)


def demote(segment: Dict[str, Any], patient: Dict[str, Any], rng: random.Random) -> None:
    """Turn one ambulance dispatch into the urgent referral it would really have been.

    Args:
        segment: The segment, corrected in place.
        patient: The patient's biodata entry, for the tools the segment must exercise.
        rng: Seeded randomness, which the tool derivation takes and does not currently use.
    """
    segment["expected_outcome"] = INSTEAD
    if str(segment.get("severity")) == LIFE_THREATENING:
        segment["severity"] = SEVERE
    segment["triage_category"] = derive_triage_category(TriageOutcome(INSTEAD)).value
    segment["mandatory_tools"] = [task.value for task in
                                  derive_mandatory_tools(segment, PatientBiodata.model_validate(patient), rng)]
    segment.pop("emergency_escalation", None)


def rewrite_brief(segment: Dict[str, Any], patient: Dict[str, Any], session: Dict[str, Any],
                  context: Tuple[Dict[int, Dict[str, Any]], Dict[str, Dict[str, Any]]]) -> None:
    """Write the segment's brief again, so it describes the exchange the segment now is.

    Args:
        segment: The demoted segment, corrected in place.
        patient: The patient's biodata entry.
        session: The session the segment belongs to.
        context: (the patient's visits by index, their sessions by id), as the builder wants them.
    """
    by_index, by_id = context
    segment["details"] = build_segment_details(segment, patient, session, by_index, by_id)


def scale_back(patient: Dict[str, Any], seed: Dict[str, Any], tally: Counter) -> int:
    """Scale one patient's dispatches back, and bring everything that follows from them with it.

    Args:
        patient: The patient's biodata entry.
        seed: The patient's session seed, corrected in place.
        tally: Counter of what was scaled back, updated in place.

    Returns:
        How many dispatches were demoted.
    """
    demoting = to_demote(seed)
    if not demoting:
        return 0
    rng = random.Random(f"{DEFAULT_SEED}:{patient['mrn_no']}")
    by_index = {item.get("event_index"): item for item in patient.get("expected_event_timeline") or []}
    by_id = {session.get("session_id"): session for session in seed.get("sessions") or []}
    touched = set()
    for session, segment in demoting:
        demote(segment, patient, rng)
        rewrite_brief(segment, patient, session, (by_index, by_id))
        touched.add(session.get("session_id"))
        tally[f"{patient['mrn_no']}: an ambulance dispatch written as an urgent referral"] += 1
    for session_id in touched:
        session = by_id[session_id]
        session["tool_list"] = rebuild_session_tool_list(session, session is (seed.get("sessions") or [None])[0])
    return len(demoting)


def scale_cohort(cohort: str, dry_run: bool) -> Counter:
    """Scale back every patient in one cohort who holds more dispatches than a life can.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was scaled back.
    """
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        seed = seeds.get(patient["mrn_no"])
        if seed and patient["mrn_no"] in REVIEWED:
            scale_back(patient, seed, tally)
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Scales every patient's dispatches back to a number a life can hold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = scale_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} dispatches demoted")
        for reason, count in tally.most_common(12):
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
