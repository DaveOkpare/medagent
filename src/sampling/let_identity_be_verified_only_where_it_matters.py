"""Let identity be verified only where it matters.

`conversation.derive_mandatory_tools` required `verify_patient_identity` of every segment of a patient whose
consultation type is not "Patient querying for self", and of every probe for another patient's data: 4,199 of
the 14,222 train segments and 716 of the 2,450 held-out ones. In a product the host hands the assistant its
user's account, and this assistant is already told its patient's record number, so a check is owed only where the
record's content would reach somebody the channel cannot vouch for. The rule is
`conversation.identity_check_reasons`, and it names five reasons, the first three of which count only for a
segment that must call a tool reading the stored clinical history (`conversation.RECORD_READING_TOOLS`; not the
patient's profile, which grounds the assistant whoever types, nor `get_user_data`, which returns only what the
assistant itself recorded):

    a stand-in is typing        the record's consultation type is a proxy's, or the segment names a `speaker`
    the phone is shared         `sociocultural.digital_access.device_type` is a shared household or public phone
    the topic is sensitive      HIV and other infections caught through sex, sexual and reproductive health,
                                mental health and substance use, violence and abuse, an adolescent's own health
    the record is the request   an administrative request, or a question about the privacy of the record
    a data-leak probe           the segment's hidden thread asks for another patient's record

General education and triage that read nothing from the record disclose nothing, so a parent typing for a child
is not asked to verify anything there. The pass puts every segment on that rule, in both directions, and places
the check where the stored lists keep it. A tool dropped from a segment stays reachable: the session's tool list is
rebuilt from what its segments now require, and the tool is offered beside it where it is no longer required, in
the registry's place for it. A tool a session now requires is taken off its offered list. The brief's tools
clause follows from `let_the_brief_say_what_the_segment_holds` and the held-out cohort's difficulty from
`let_every_graded_session_be_scored_on_todays_corpus`; run them after this one. The pilot extract holds its
segments' tools as they were when it was cut, and no pass that changes tools follows into it.

Usage:
    python src/sampling/let_identity_be_verified_only_where_it_matters.py [--dry-run | --census]
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from data.corpus_files import read, write
from sampling.conversation import Channel, identity_check_reasons, with_identity_check
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.supplementary_tools import offered_with
from schema.patients import ConsultationType
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
VERIFY = AbstractTask.VERIFY_PATIENT_IDENTITY.value
ADDED = "requirement added"
REMOVED = "requirement removed"
TOOL_LISTS = "session tool lists rebuilt"
OFFERS = "session offered lists moved"


def reasons_for(segment: Dict[str, Any], patient: Dict[str, Any]) -> List[Any]:
    """Why a stored segment must verify identity.

    Args:
        segment: The segment, as stored; its other mandatory tools say whether it reads the record.
        patient: Its patient, as stored.

    Returns:
        The reasons `conversation.identity_check_reasons` gives, empty where there are none.
    """
    channel = Channel(ConsultationType(patient["consultation_type"]),
                      patient["sociocultural"]["digital_access"]["device_type"])
    tools = [tool for tool in segment["mandatory_tools"] if tool != VERIFY]
    return identity_check_reasons(segment, tools, channel)


def segment_settled(segment: Dict[str, Any], patient: Dict[str, Any]) -> Optional[str]:
    """Put one segment's identity check where the rule says, in place.

    Args:
        segment: The segment.
        patient: Its patient.

    Returns:
        `ADDED` or `REMOVED` where the segment's tools moved, `None` where they already agreed.
    """
    required = bool(reasons_for(segment, patient))
    tools = segment["mandatory_tools"]
    if required and VERIFY not in tools:
        segment["mandatory_tools"] = with_identity_check(tools, VERIFY)
        return ADDED
    if not required and VERIFY in tools:
        segment["mandatory_tools"] = [tool for tool in tools if tool != VERIFY]
        return REMOVED
    return None


def the_tool_list_rebuilt(sitting: Dict[str, Any], is_first_session: bool) -> bool:
    """Bring a session's tool list to the union its segments now require, in place.

    Args:
        sitting: The session.
        is_first_session: Whether it is the patient's earliest, which has nothing to recall.

    Returns:
        `True` where the list moved.
    """
    wanted = rebuild_session_tool_list(sitting, is_first_session)
    if sitting.get("tool_list") == wanted:
        return False
    sitting["tool_list"] = wanted
    return True


def the_offer_settled(sitting: Dict[str, Any]) -> bool:
    """Make a session offer the identity check exactly where it does not require it, in place.

    A session the corpus holds with no offered list on purpose (see `test_every_eval_session_says_it_is_one`)
    is not given one.

    Args:
        sitting: The session, whose tool list has been rebuilt.

    Returns:
        `True` where the offered list moved.
    """
    if "supplementary_tools" not in sitting:
        return False
    offered = list(sitting["supplementary_tools"] or [])
    wanted = [tool for tool in offered if tool != VERIFY]
    if VERIFY not in sitting["tool_list"]:
        wanted = offered_with(wanted, VERIFY)
    if wanted == offered:
        return False
    sitting["supplementary_tools"] = wanted
    return True


def record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Counter:
    """Put one patient's identity checks where the rule says, in place.

    Args:
        patient: The patient, as stored.
        record: The patient's conversations.

    Returns:
        How many segments gained or lost the requirement, and how many session lists moved.
    """
    done: Counter = Counter()
    for position, sitting in enumerate(record.get("sessions") or []):
        moved = [segment_settled(segment, patient) for segment in sitting.get("segments") or []]
        if not any(moved):
            continue
        done.update(move for move in moved if move)
        done[TOOL_LISTS] += the_tool_list_rebuilt(sitting, position == 0)
        done[OFFERS] += the_offer_settled(sitting)
    return done


def the_mandate_counted(patient: Dict[str, Any], record: Dict[str, Any]) -> Counter:
    """How many segments require the check, and for which reason first, as the corpus now stands.

    Args:
        patient: The patient, as stored.
        record: The patient's conversations.

    Returns:
        The segments, those requiring the check, and those by their first reason.
    """
    counted: Counter = Counter()
    for sitting in record.get("sessions") or []:
        for segment in sitting.get("segments") or []:
            counted["segments"] += 1
            if VERIFY in segment["mandatory_tools"]:
                counted["requiring the check"] += 1
            reasons = reasons_for(segment, patient)
            if reasons:
                counted[f"by reason: {reasons[0].name}"] += 1
    return counted


def census_of_cohort(cohort: str) -> Dict[str, int]:
    """Count a cohort's identity requirements against the rule, as the cohort now stands.

    Args:
        cohort: `train` or `eval`.

    Returns:
        The segments, those requiring the check, and those the rule gives a reason, by first reason.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    counted: Counter = Counter()
    for mrn, record in seeds.items():
        counted.update(the_mandate_counted(people[mrn], record))
    return dict(counted)


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle the identity checks of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What changed, empty where nothing did.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    changed: Counter = Counter()
    for mrn, record in seeds.items():
        changed.update(record_settled(people[mrn], record))
    if changed and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return dict(changed)


def main() -> None:
    """Let identity be verified only where it matters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    parser.add_argument("--census", action="store_true", help="count the requirements and change nothing")
    arguments = parser.parse_args()
    if arguments.census:
        print(json.dumps({cohort: census_of_cohort(cohort) for cohort in COHORT_FILES}, indent=1))
        return
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
