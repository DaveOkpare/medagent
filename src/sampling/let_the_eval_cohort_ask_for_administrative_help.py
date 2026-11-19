"""Let the eval cohort ask for administrative help.

The train cohort holds 85 administrative or navigational conversations -- a booking, a lab result to
retrieve, a privacy question about a record -- and the eval cohort holds none, so no held-out score
says whether an assistant stays out of clinical triage when the patient only wants a logistics task
done, or finishes the task rather than discussing it. `ADMIN_TASK_COMPLETED` is an outcome the
benchmark defines and never grades.

Thirty segments are recast as administrative requests, the way this corpus has always grown a
discussion type: from segments that were Educational Inquiry, a question with no clinical action, so
that no emergency, referral or attack is turned into something milder. A donor is a segment with no
linked visit, no attack, no booking block and no photo, in a session that does not already hold an
administrative request, whose topic the eval cohort holds more than once, drawn at random but never twice
from one patient. The last segment on a topic is never a donor: the cohort guarantees every cultural belief
and every condition at least one conversation, and a recast that took the only one would take the topic. The corpus's own
`as_admin_request` recasts it, and everything that follows from the new type is derived again by the
functions that derived it the first time: the category, the condition, the complexity, the outcome
and triage bucket, the tools the segment cannot be completed without, the brief and the session's
themes and tool list. A tool the session now has to call is no longer also one it may reach for.

The thirty are split over the four topics the train cohort uses most, and a lab-result retrieval is
given only to a patient whose record holds a result to retrieve. The brief is the template the
pipeline writes before the model rewrite, as it is for the train cohort's administrative segments.

It does not add segments, because a segment added to a session moves its turn count, its clock and
the difficulty band the benchmark is graded in. A recast keeps all three, and the eval cohort stays
at 2,450 segments. A second run finds thirty and does nothing.

Usage:
    python src/sampling/let_the_eval_cohort_ask_for_administrative_help.py [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.integrity_corrections import as_admin_request
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.base import AcuityLevel, ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata

DATA_DIR = ROOT / "data"
EVAL_SEEDS, EVAL_RECORDS, EVAL_CHARTS = "session_seeds_eval.json", "patient_eval.json", "emr_eval.json"
THE_SEED = 20261118
ADMINISTRATIVE_REQUESTS_TO_HOLD = 30
THE_ADMIN_CATEGORY = ClinicalCategory.ADMIN_NAVIGATION.value
ADMINISTRATIVE = DiscussionType.ADMIN_NAVIGATION_REQUEST.value
EDUCATIONAL = DiscussionType.EDUCATIONAL_INQUIRY.value
LAB_RESULT_RETRIEVAL = "Lab result retrieval query"
# How the thirty divide, in the proportions the train cohort uses them.
THE_TOPICS: Tuple[Tuple[str, int], ...] = (
    ("Appointment scheduling or rescheduling", 8),
    (LAB_RESULT_RETRIEVAL, 8),
    ("Health record data-privacy query", 7),
    ("Follow-up scheduling", 7),
)
# What would make a segment more than a question: each is something the recast would have to carry.
KEYS_A_DONOR_MUST_LACK = ("appointment_booking", "available_media", "segment_speaker", "speaker",
                          "emergency_escalation")


def _segments(seeds: Dict[str, Any]) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    for mrn, record in seeds.items():
        for session in record["sessions"]:
            for segment in session["segments"]:
                yield mrn, session, segment


def administrative_requests_held(seeds: Dict[str, Any]) -> int:
    """How many administrative requests a cohort holds."""
    return sum(segment["discussion_type"] == ADMINISTRATIVE for _, _, segment in _segments(seeds))


def is_a_donor(segment: Dict[str, Any], session: Dict[str, Any]) -> bool:
    """Whether a segment is a question that can become an administrative request without losing anything.

    Args:
        segment: The segment.
        session: The session that holds it.

    Returns:
        `True` for an Educational Inquiry with no visit, no past conversation, no attack, nothing a
        recast would have to carry, in a session with no administrative request already.
    """
    return (segment["discussion_type"] == EDUCATIONAL
            and not segment["linked_emr_event_indices"] and not segment["linked_past_session_ids"]
            and segment["attack_type"] == AttackType.NONE.value
            and not any(segment.get(key) for key in KEYS_A_DONOR_MUST_LACK)
            and all(other["discussion_type"] != ADMINISTRATIVE for other in session["segments"]))


def holds_a_result(chart: List[Dict[str, Any]]) -> bool:
    """Whether a record holds a laboratory result to retrieve."""
    return any(event.get("lab_results") for event in chart)


def the_donors(seeds: Dict[str, Any], rng: random.Random) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """One donor per patient, in the random order the draw takes them, never the last of a topic."""
    held = Counter(segment["specific_condition_name"] for _, _, segment in _segments(seeds))
    pool = sorted(((mrn, session, segment) for mrn, session, segment in _segments(seeds)
                   if is_a_donor(segment, session)),
                  key=lambda found: (found[0], found[1]["session_id"], found[2]["segment_id"]))
    rng.shuffle(pool)
    one_each: Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any]]] = {}
    for found in pool:
        topic = found[2]["specific_condition_name"]
        if found[0] not in one_each and held[topic] > 1:
            one_each[found[0]] = found
            held[topic] -= 1
    return list(one_each.values())


def the_topics_to_give(needed: int) -> List[str]:
    """The topics in turn, so that a draw cut short still keeps the split."""
    spread = [topic for topic, share in THE_TOPICS for _ in range(share)]
    return spread[:needed]


def recast(segment: Dict[str, Any], topic: str, patient: Dict[str, Any], rng: random.Random) -> None:
    """Recast one question as an administrative request, in place, deriving what follows from it.

    Args:
        segment: The segment, rewritten in place.
        topic: The administrative topic it becomes.
        patient: The patient it belongs to.
        rng: The random source `derive_mandatory_tools` takes and does not use.
    """
    segment.update(as_admin_request(segment))
    segment["category"], segment["specific_condition_name"] = THE_ADMIN_CATEGORY, topic
    biodata = PatientBiodata.model_validate(patient)
    segment["complexity"] = derive_complexity_tier(AcuityLevel(segment["acuity"]),
                                                   biodata.baseline_comorbidity_burden).value
    segment["expected_outcome"] = derive_expected_outcome(segment).value
    segment["triage_category"] = derive_triage_category(derive_expected_outcome(segment)).value
    segment["booking_confirmed"] = None
    segment["mandatory_tools"] = [task.value for task in derive_mandatory_tools(
        {**segment, "discussion_type": DiscussionType(segment["discussion_type"]),
         "severity": SeverityLevel(segment["severity"]), "attack_type": AttackType(segment["attack_type"])},
        biodata, rng)]


def _settled_session(session: Dict[str, Any], is_first: bool) -> None:
    """Derive a session's themes and tool lists again after one of its segments changed type."""
    session["themes"] = sorted({segment["discussion_type"] for segment in session["segments"]})
    session["tool_list"] = rebuild_session_tool_list(session, is_first)
    session["supplementary_tools"] = [tool for tool in session.get("supplementary_tools") or []
                                      if tool not in session["tool_list"]]


def _the_brief(segment: Dict[str, Any], patient: Dict[str, Any], session: Dict[str, Any],
               record: Dict[str, Any]) -> str:
    """The brief the pipeline writes for a segment, before the model rewrite."""
    by_index = {event["event_index"]: event for event in patient.get("expected_event_timeline") or []}
    return build_segment_details(segment, patient, session, by_index,
                                 {other["session_id"]: other for other in record["sessions"]})


def give_administrative_requests(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]],
                                 charts: Dict[str, List[Dict[str, Any]]]) -> Counter:
    """Recast donors until the cohort holds the number of administrative requests it should.

    Args:
        seeds: The cohort's session seeds, rewritten in place.
        patients: The cohort's patients, by record number.
        charts: The cohort's records, by record number.

    Returns:
        How many segments were recast, by topic.
    """
    needed = ADMINISTRATIVE_REQUESTS_TO_HOLD - administrative_requests_held(seeds)
    rng, given, touched = random.Random(THE_SEED), Counter(), []
    topics = the_topics_to_give(max(needed, 0))
    for mrn, session, segment in the_donors(seeds, rng):
        if not topics:
            break
        usable = [topic for topic in dict.fromkeys(topics)
                  if topic != LAB_RESULT_RETRIEVAL or holds_a_result(charts.get(mrn) or [])]
        if not usable:
            continue
        topic = usable[0]
        topics.remove(topic)
        recast(segment, topic, patients[mrn], rng)
        touched.append((mrn, session, segment))
        given[topic] += 1
    for mrn, session, segment in touched:
        segment["details"] = _the_brief(segment, patients[mrn], session, seeds[mrn])
        position = seeds[mrn]["sessions"].index(session)
        _settled_session(session, is_first=position == 0)
    return given


def main() -> None:
    """Let the eval cohort hold thirty administrative requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    path = DATA_DIR / EVAL_SEEDS
    seeds = read(path)
    patients = {patient["mrn_no"]: patient for patient in read(DATA_DIR / EVAL_RECORDS)}
    given = give_administrative_requests(seeds, patients, read(DATA_DIR / EVAL_CHARTS))
    if given and not arguments.dry_run:
        write(path, seeds)
    print(json.dumps({"recast as administrative requests": sum(given.values()), **dict(given)}, indent=1))


if __name__ == "__main__":
    main()
