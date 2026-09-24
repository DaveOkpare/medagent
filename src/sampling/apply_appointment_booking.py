"""
Turns a share of the corpus's referrals into booking negotiations.

Checking availability and booking a slot is already required on all referral segments, but as a
two-call formality: nothing in the data says which slot, why that one, or what the patient would
have said to the ones before it. This pass gives a subset of them a real negotiation -- the
clinic's diary, what the patient's own week rules out, the order those constraints come out in,
and which slots both sides can actually take (sampling/appointment_negotiation.py).

Only a subset, deliberately. A benchmark where every referral turns into a scheduling exercise
measures scheduling and stops measuring medicine.

The turns a negotiation needs are not added here. They are derived, by
`conversation.estimate_segment_turns`, from whether a segment carries a booking at all -- so any
later pass that re-splits a session's turns arrives at the same answer instead of quietly
dropping them, which is what happens when a number is patched in after the fact.

Usage:
    python src/sampling/apply_appointment_booking.py [--share PERCENT] [--dry-run]
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.appointment_negotiation import (
    REFERRAL_OUTCOMES,
    BookingPlan,
    BookingScenario,
    BookingSite,
    booking_record,
    facility_tier_for,
    plan_booking,
)
from sampling.conversation import estimate_segment_turns, negotiation_turns, session_total_turns

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)
# What share of referrals become a negotiation rather than a formality.
DEFAULT_SHARE_PERCENT = 18


def _stable_percent(*keys: str) -> int:
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def negotiates(site: BookingSite, segment: Dict[str, Any], share_percent: int) -> bool:
    """Whether this referral's booking is played out rather than assumed.

    Args:
        site: The session the segment belongs to.
        segment: A session segment.
        share_percent: What share of referrals become a negotiation.

    Returns:
        `True` when this segment takes a booking negotiation.
    """
    if segment["expected_outcome"] not in REFERRAL_OUTCOMES:
        return False
    return _stable_percent("negotiates", site.mrn, site.session_id, segment["segment_id"]) < share_percent


def apply_to_segment(site: BookingSite, segment: Dict[str, Any], plan: BookingPlan) -> None:
    """Write the booking negotiation onto one referral segment, in place.

    Args:
        site: The session the segment belongs to.
        segment: The referral segment.
        plan: How this booking conversation goes.
    """
    # A conversation that found no time both sides can take cannot also have confirmed a slot.
    # The negotiation is the ground truth here, so the flag follows it.
    if plan.scenario is BookingScenario.NO_CONSENSUS:
        segment["booking_confirmed"] = False
    segment["appointment_booking"] = booking_record(plan, site, segment)


def clear_booking(segment: Dict[str, Any]) -> bool:
    """Remove a negotiation from a segment that no longer takes one.

    The turns it was given go with it, because they are derived from the booking's presence
    rather than stored alongside it.

    Args:
        segment: A session segment.

    Returns:
        `True` when a negotiation was removed.
    """
    return segment.pop("appointment_booking", None) is not None


def conversational_depth(session: Dict[str, Any]) -> int:
    """What this session's clinical content alone is worth in turns.

    Its stored total includes room for any negotiation already in it, so that room is taken
    back out before it is worked out again. Without this the bonus would compound every time
    the pass ran.

    Args:
        session: A session.

    Returns:
        The session's turns excluding any negotiation allowance.
    """
    return session["total_turns"] - sum(negotiation_turns(segment) for segment in session["segments"])


def apply_to_session(site: BookingSite, share_percent: int) -> Counter:
    """Give this session's referrals their booking negotiations, in place.

    Args:
        site: The session and its patient.
        share_percent: What share of referrals become a negotiation.

    Returns:
        Counts by scenario, plus how many segments changed and how many were cleared.
    """
    segments = site.session["segments"]
    counts: Counter = Counter()
    before = [(segment.get("appointment_booking"), segment["estimated_turns"]) for segment in segments]
    depth = conversational_depth(site.session)
    for segment in segments:
        if not negotiates(site, segment, share_percent):
            counts["cleared"] += clear_booking(segment)
            continue
        plan = plan_booking(site, segment)
        apply_to_segment(site, segment, plan)
        counts[plan.scenario.value] += 1
    site.session["total_turns"] = session_total_turns(segments, depth)
    for segment, turns in zip(segments, estimate_segment_turns(segments, site.session["total_turns"])):
        segment["estimated_turns"] = turns
    counts["changed"] += sum((segment.get("appointment_booking"), segment["estimated_turns"]) != was
                             for segment, was in zip(segments, before))
    return counts


def run_cohort(patients_file: str, emr_file: str, seeds_file: str, share_percent: int, dry_run: bool) -> Counter:
    """Apply booking negotiations across one cohort.

    Args:
        patients_file: The cohort's patients file name.
        emr_file: The cohort's EMR file name.
        seeds_file: The cohort's session-seeds file name.
        share_percent: What share of referrals become a negotiation.
        dry_run: When set, report without writing.

    Returns:
        Counts by scenario, plus how many segments changed.
    """
    patients = {patient["mrn_no"]: patient
                for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, record in seeds.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        facility_tier = facility_tier_for(patient, emr.get(mrn, []))
        for session in record["sessions"]:
            counts.update(apply_to_session(BookingSite(patient, session, facility_tier), share_percent))
    if not dry_run:
        (DATA_DIR / seeds_file).write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", type=int, default=DEFAULT_SHARE_PERCENT,
                        help="what percent of referrals become a booking negotiation")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, patients_file, emr_file, seeds_file in COHORTS:
        counts = run_cohort(patients_file, emr_file, seeds_file, arguments.share, arguments.dry_run)
        scenarios = "  ".join(f"{scenario.value.lower()}={counts[scenario.value]}" for scenario in BookingScenario)
        print(f"{name}: {counts['changed']} segments changed "
              f"({scenarios}); {counts['cleared']} cleared")


if __name__ == "__main__":
    main()
