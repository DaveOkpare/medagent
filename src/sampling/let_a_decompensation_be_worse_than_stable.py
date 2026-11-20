"""Let a decompensation be worse than stable.

A live presentation of a long-term illness the patient already carries is graded
`Chronic - Acute Decompensation / Exacerbation`, and the brief says so in the acuity clause: "a known
long-running condition that has suddenly gotten worse -- treat this with the urgency of a new problem
layered on top of an old one". The severity clause beside it said "steady, nothing acutely alarming
right now" on 134 of them (111 train, 23 eval), and the destination clause said the segment must end in
safe self-care guidance with "no referral actually warranted". A patient who has suddenly got worse is
not steady, and the sampler drew the two fields independently.

Which side moves is the record's to say, and it says the label. The acuity is not a draw: it is
`integrity_rules.expected_acuity`, a consequence of the discussion type and a background the chart
holds, and the oracle (`conversation.derive_expected_outcome`) already sends a Stable presentation to
self-care, so the outcome is only as wrong as the severity under it. The corpus's own decompensating
presentations hold Moderate 482 times, Severe 321, Mild 170 and Life Threatening 64, and Stable only
here; the severity clause for Moderate is "noticeably worse than a routine complaint, worth
taking seriously", which is what the acuity clause asks for. So a Stable decompensation becomes
Moderate, kept inside what its condition allows, and its outcome is derived again: a routine clinic
referral, which is where the corpus ends 437 of its 482 Moderate decompensations (the other 45 are urgent). Mild is left where
the sampler put it: 171 of them, "uncomfortable but not frightening", is a reading of a worsening and
not a contradiction of one.

The same fields follow a promotion everywhere the corpus keeps them. The outcome, the triage category
and the tier are derived again by `the_derived_fields_settled`. A referral takes the two-step booking
flow its mandatory tools have not held, and a booking decision the corpus gives every referral: a
patient who would stall at the diary (a persona or a hidden thread that resists) leaves without a
slot, anyone else takes one. The session's tool list is rebuilt, a tool it now has to call stops
being one it may only reach for, and the booking a patient who leaves without a slot no longer has to make
stays reachable. The recap of a session whose furthest outcome is a decompensation's reports it: the
recap pass tolerates an understatement of something that happened, but 12 recaps said how far their
session went until this promotion moved it a rung up. The brief's severity,
destination and tools clauses are the work of `let_the_brief_say_what_the_segment_holds`, and the held-out
cohort's difficulty of `let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

A look-back is left alone. Six more Stable decompensations end in `EMR_DETAIL_CLARIFIED`: they walk
through a visit, and a conversation about a past visit takes that visit's grading.

Usage:
    python src/sampling/let_a_decompensation_be_worse_than_stable.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from data import corpus_files
from data.condition_profiles import profile_for
from data.corpus_files import read
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.fix_session_integrity import _booking_flag
from sampling.integrity_corrections import clamp_severity
from sampling.integrity_rules import PRESENTING_TYPES, REFERRAL_OUTCOMES, severity_bounds
from sampling.let_a_booking_match_what_its_segment_decided import settle_session
from sampling.let_a_recap_name_the_topics_its_session_discussed import THE_RECAPS, the_recap_of
from sampling.let_a_recap_report_the_outcome_its_session_reached import THE_RUNG_OF, the_furthest_reached
from sampling.let_a_segment_describe_a_conversation_the_record_allows import the_derived_fields_settled
from schema.base import AcuityLevel, SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from schema.tools import AbstractTask

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
# What the census found. A sweep wider than this has stopped meaning what it meant.
WHAT_THE_CENSUS_FOUND = {"train": 111, "eval": 23}
A_DECOMPENSATION = AcuityLevel.CHRONIC_DECOMPENSATED.value
STABLE = SeverityLevel.STABLE.value
CHECKS_A_DIARY = AbstractTask.CHECK_APPOINTMENT_AVAILABILITY.value
BOOKS = AbstractTask.SCHEDULE_APPOINTMENT.value
# What a decompensation weighs: the rung the corpus gives 482 of its 1,037, and the one whose lay
# clause matches the acuity clause beside it.
WHAT_A_DECOMPENSATION_WEIGHS = SeverityLevel.MODERATE.value


def is_a_live_decompensation(segment: Dict[str, Any]) -> bool:
    """Whether a segment presents an illness the patient carries as getting worse today.

    Args:
        segment: A segment.

    Returns:
        `True` for a live presentation graded as a decompensation, at any severity.
    """
    return (segment.get("acuity") == A_DECOMPENSATION
            and segment.get("discussion_type") in PRESENTING_TYPES)


def is_a_stable_decompensation(segment: Dict[str, Any]) -> bool:
    """Whether a live presentation is graded as a worsening and as steady at once.

    Args:
        segment: A segment.

    Returns:
        `True` for a presentation of a decompensating illness whose severity is Stable.
    """
    return is_a_live_decompensation(segment) and segment.get("severity") == STABLE


def the_severity_it_weighs(segment: Dict[str, Any]) -> str:
    """The severity a decompensation carries, kept inside what its condition allows.

    Args:
        segment: The decompensating presentation.

    Returns:
        A severity value, Moderate unless the condition's own range stops short of it.
    """
    profile = profile_for(str(segment["specific_condition_name"]))
    if profile is None:
        return WHAT_A_DECOMPENSATION_WEIGHS
    low, high = severity_bounds(segment, profile)
    return clamp_severity(WHAT_A_DECOMPENSATION_WEIGHS, low, high)


def the_tools_its_outcome_asks(segment: Dict[str, Any], patient: Dict[str, Any]) -> List[str]:
    """The tools a segment must call at the outcome it now holds, keeping any the house added since.

    The corpus holds a few tools `derive_mandatory_tools` does not give (the patient's own profile,
    on 21 of these), added by passes of their own; they stay, after the derived ones.

    Args:
        segment: The segment, whose outcome and booking decision are already settled.
        patient: The patient's record as stored.

    Returns:
        The mandatory tools, derived first and the house's additions after.
    """
    typed = {**segment, "discussion_type": DiscussionType(segment["discussion_type"]),
             "severity": SeverityLevel(segment["severity"]),
             "attack_type": AttackType(segment["attack_type"])}
    derived = [task.value for task in derive_mandatory_tools(
        typed, PatientBiodata.model_validate(patient), None)]
    return derived + [tool for tool in segment["mandatory_tools"] if tool not in derived]


def the_segment_worsened(segment: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Give a Stable decompensation the severity it weighs, and what follows from it, in place.

    Args:
        segment: The segment.
        patient: The patient's record as stored.

    Returns:
        `True` where the outcome moved, which is where the booking and the tools had to follow.
    """
    segment["severity"] = the_severity_it_weighs(segment)
    was = segment["expected_outcome"]
    the_derived_fields_settled(segment, patient["baseline_comorbidity_burden"])
    if segment["expected_outcome"] == was:
        return False
    if segment["expected_outcome"] in REFERRAL_OUTCOMES:
        segment["booking_confirmed"] = _booking_flag(
            {**segment, "booking_confirmed": None}, segment["expected_outcome"], patient)
    segment["mandatory_tools"] = the_tools_its_outcome_asks(segment, patient)
    return True


def the_census_kept(cohort: str, found: int) -> None:
    """Stop a sweep that finds more than the census measured.

    Args:
        cohort: `train` or `eval`.
        found: How many steady decompensations the sweep found.

    Raises:
        ValueError: If the cohort holds more than the census counted.
    """
    allowed = WHAT_THE_CENSUS_FOUND[cohort]
    if found > allowed:
        msg = (f"{cohort}: {found} steady decompensations is more than the {allowed} measured, so "
               f"what counts as one has changed and the pass stops")
        raise ValueError(msg)


def the_recap_raised(recap: Optional[Dict[str, Any]], sitting: Dict[str, Any]) -> bool:
    """Make the recap of a session that went as far as a worsening illness report how far it went.

    A recap may understate an outcome its session reached, and the recap pass tolerates it. But a
    session whose furthest outcome is a live decompensation's was about that worsening, and a recap
    that stops a rung short of it reports another session: it said how far the session went until the
    decompensation's outcome moved up.

    Args:
        recap: The session's recap, rewritten in place, or `None` where it has none.
        sitting: The session.

    Returns:
        `True` where the recap moved.
    """
    furthest = the_furthest_reached(sitting)
    if recap is None or furthest is None or str(recap.get("outcome")) not in THE_RUNG_OF:
        return False
    if THE_RUNG_OF[str(recap["outcome"])] >= THE_RUNG_OF[furthest]:
        return False
    if not any(is_a_live_decompensation(one) and one["expected_outcome"] == furthest
               for one in sitting.get("segments") or []):
        return False
    recap["outcome"] = furthest
    return True


def the_booking_left_unreachable(sitting: Dict[str, Any]) -> bool:
    """Whether a session has a patient who checks a diary and leaves, and no way to book at all.

    A patient who leaves without a slot is not graded on booking, but the booking stays reachable
    because they may yet say yes (`test_a_booking_a_segment_stopped_requiring_stays_available`).

    Args:
        sitting: The session.

    Returns:
        `True` where such a segment sits in a session offering no way to book.
    """
    reachable = set(sitting.get("tool_list") or []) | set(sitting.get("supplementary_tools") or [])
    return BOOKS not in reachable and any(
        one.get("booking_confirmed") is False and CHECKS_A_DIARY in one["mandatory_tools"]
        for one in sitting.get("segments") or [])


def _record_settled(patient: Dict[str, Any], record: Dict[str, Any],
                    recaps: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle every Stable decompensation of one patient, and the sessions and recaps that hold them."""
    counted = {"stable decompensations given a severity": 0, "outcomes moved to a referral": 0,
               "session tool lists rebuilt": 0, "booking left reachable": 0,
               "recaps raised to the outcome reached": 0}
    for position, sitting in enumerate(record.get("sessions") or []):
        tools_were = list(sitting.get("tool_list") or [])
        found = [one for one in sitting.get("segments") or [] if is_a_stable_decompensation(one)]
        promoted = [one for one in found if the_segment_worsened(one, patient)]
        counted["stable decompensations given a severity"] += len(found)
        counted["outcomes moved to a referral"] += len(promoted)
        if promoted or the_booking_left_unreachable(sitting):
            leaves = any(one.get("booking_confirmed") is False for one in sitting["segments"])
            settle_session(sitting, position == 0, leaves)
            counted["session tool lists rebuilt"] += sitting["tool_list"] != tools_were
            counted["booking left reachable"] += BOOKS in sitting.get("supplementary_tools", ())
        counted["recaps raised to the outcome reached"] += the_recap_raised(
            the_recap_of(recaps, sitting.get("session_id")), sitting)
    return counted


def settle_cohort(cohort: str, dry_run: bool) -> Optional[Dict[str, int]]:
    """Give every Stable decompensation of one cohort the severity it weighs.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What moved, or `None` where nothing did.
    """
    seeds_file, records_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    recaps = read(DATA_DIR / THE_RECAPS)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / records_file)}
    totals: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for name, how_many in _record_settled(people[mrn], record, recaps.get(mrn) or []).items():
            totals[name] = totals.get(name, 0) + how_many
    the_census_kept(cohort, totals.get("stable decompensations given a severity", 0))
    if not any(totals.values()):
        return None
    if not dry_run:
        corpus_files.write(DATA_DIR / seeds_file, seeds)
        corpus_files.write(DATA_DIR / THE_RECAPS, recaps)
    return totals


def main() -> None:
    """Let every decompensating presentation weigh more than stable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) or {}
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
