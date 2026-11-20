"""Let a conversation cite only an earlier conversation about its own topic.

A segment that carries forward from a past conversation lists it in `linked_past_session_ids`, and
the brief says "This also carries forward from an earlier conversation -- S-001 (Scabies; Insomnia;
Intestinal obstruction) -- the AI should recall that context rather than treat this as a first-ever
discussion of it", and the segment must call `recall_past_conversations` to find it. A real patient
asking after a urinary incontinence does not mean the chat in which they asked about scabies.

`fix_past_session_link_mismatches` repaired this once, in the main cohort only and before the held-out
cohort's links were drawn, and 9 of the held-out cohort's 12 links name an earlier session sharing no
word with the segment's own condition: a walkthrough of an incontinence visit citing a scabies chat, a
typhoid walkthrough citing an asthma-and-otitis chat, a cultural belief about antibiotics citing a puberty
query. The main cohort's 76 are all about their own topic; read by the stricter `same_condition`, ten of
them differ only in a qualifier ("Chronic Kidney Disease flare" beside "Chronic Kidney Disease").

A link is kept when any segment of the session it names is about the topic, by the same two readings the
earlier pass and the viewer use: the condition's significant words overlap, or one name's words are
contained in the other's. One that is not is moved to the nearest strictly earlier session of the same
patient that is about the topic -- "Chronic Kidney Disease flare" cited a malaria and epilepsy chat when
the patient had a Chronic Kidney Disease care plan two sessions before -- and where the patient has none
the link is cleared, which a segment is always allowed (nothing requires a link for any discussion type).

What follows from a cleared link is derived again. A segment with no past conversation to recall no
longer has to call `recall_past_conversations`, or `get_user_data` where recalling was the only reason
to consolidate; both leave its mandatory tools, the session's tool list is rebuilt, and a tool the
session no longer requires is not left offered. The brief's continuity clause is the work of
`let_the_brief_say_what_the_segment_holds`, which names the new session or drops the clause, and the held-out
cohort's difficulty scores of `let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_conversation_cite_only_one_about_its_own_topic.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from data import corpus_files
from data.corpus_files import read
from sampling.conversation import _condition_words, derive_mandatory_tools
from sampling.integrity_corrections import parse_date_offset_days_ago
from sampling.integrity_rules import same_condition
from sampling.let_a_segment_describe_a_conversation_the_record_allows import the_tool_list_rebuilt
from schema.base import SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from schema.tools import AbstractTask

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
WHERE_THE_LINKS_ARE = "linked_past_session_ids"
# What the census found. A sweep wider than this has stopped meaning what it meant.
WHAT_THE_CENSUS_FOUND = {"train": 0, "eval": 9}
# The two tools a past conversation to recall is the reason for.
WHAT_RECALLING_ASKS_FOR = (AbstractTask.RECALL_PAST_CONVERSATIONS.value, AbstractTask.GET_USER_DATA.value)


def is_about(condition: str, sitting: Dict[str, Any]) -> bool:
    """Whether any segment of a session is about the same condition.

    Args:
        condition: A segment's condition name.
        sitting: The session that might be about it.

    Returns:
        `True` when a segment of the session shares a significant word with the condition, or one of
        the two names is contained in the other.
    """
    words = _condition_words(condition)
    return any(same_condition(condition, str(one["specific_condition_name"]))
               or bool(words & _condition_words(str(one["specific_condition_name"])))
               for one in sitting.get("segments") or [])


def _days_ago(sitting: Dict[str, Any]) -> float:
    return parse_date_offset_days_ago(str(sitting.get("date_offset") or "")) or 0.0


def the_nearest_earlier_session_about(condition: str, record: Dict[str, Any],
                                      sitting: Dict[str, Any]) -> Optional[str]:
    """The most recent session strictly before this one that is about the condition.

    Args:
        condition: The segment's condition name.
        record: The patient's conversations.
        sitting: The session holding the segment.

    Returns:
        The session's identifier, or `None` where the patient never discussed the condition before.
    """
    held_on = _days_ago(sitting)
    earlier = [one for one in record.get("sessions") or []
               if _days_ago(one) > held_on and is_about(condition, one)]
    if not earlier:
        return None
    return min(earlier, key=_days_ago)["session_id"]


def the_links_it_should_hold(segment: Dict[str, Any], record: Dict[str, Any],
                             sitting: Dict[str, Any]) -> List[str]:
    """The past conversations a segment should cite, in the order it cited them.

    Args:
        segment: The segment.
        record: The patient's conversations.
        sitting: The session holding the segment.

    Returns:
        The links about the segment's own topic, or the nearest earlier session about it where none
        is, or nothing where the patient has no such session.
    """
    sessions = {str(one["session_id"]): one for one in record.get("sessions") or []}
    condition = str(segment["specific_condition_name"])
    kept = [link for link in segment.get(WHERE_THE_LINKS_ARE) or []
            if link in sessions and is_about(condition, sessions[link])]
    if kept or not segment.get(WHERE_THE_LINKS_ARE):
        return kept
    found = the_nearest_earlier_session_about(condition, record, sitting)
    return [found] if found else []


def the_tools_without_a_recall(segment: Dict[str, Any], patient: Dict[str, Any]) -> List[str]:
    """The mandatory tools of a segment that has stopped citing a past conversation.

    Args:
        segment: The segment, its links already cleared.
        patient: The patient's record as stored.

    Returns:
        The stored tools, less the two recalling asked for where the house rule no longer gives them.
    """
    typed = {**segment, "discussion_type": DiscussionType(segment["discussion_type"]),
             "severity": SeverityLevel(segment["severity"]),
             "attack_type": AttackType(segment["attack_type"])}
    derived = {task.value for task in derive_mandatory_tools(
        typed, PatientBiodata.model_validate(patient), None)}
    return [tool for tool in segment["mandatory_tools"]
            if tool in derived or tool not in WHAT_RECALLING_ASKS_FOR]


def the_links_settled(segment: Dict[str, Any], record: Dict[str, Any], sitting: Dict[str, Any],
                      patient: Dict[str, Any]) -> Optional[str]:
    """Bring one segment's past-conversation links to ones about its own topic, in place.

    Args:
        segment: The segment.
        record: The patient's conversations.
        sitting: The session holding the segment.
        patient: The patient's record as stored.

    Returns:
        `moved` where a link now names another session, `cleared` where it was dropped, `None`
        where the segment was already right.
    """
    held = list(segment.get(WHERE_THE_LINKS_ARE) or [])
    wanted = the_links_it_should_hold(segment, record, sitting)
    if wanted == held:
        return None
    segment[WHERE_THE_LINKS_ARE] = wanted
    if wanted:
        return "moved"
    segment["mandatory_tools"] = the_tools_without_a_recall(segment, patient)
    return "cleared"


def the_census_kept(cohort: str, found: int) -> None:
    """Stop a sweep that finds more than the census measured.

    Args:
        cohort: `train` or `eval`.
        found: How many links the sweep found about another topic.

    Raises:
        ValueError: If the cohort holds more than the census counted.
    """
    allowed = WHAT_THE_CENSUS_FOUND[cohort]
    if found > allowed:
        msg = (f"{cohort}: {found} links to another topic is more than the {allowed} measured, so "
               f"what counts as one has changed and the pass stops")
        raise ValueError(msg)


def _record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    counted = {"moved": 0, "cleared": 0, "session tool lists rebuilt": 0}
    for sitting in record.get("sessions") or []:
        touched = False
        for segment in sitting.get("segments") or []:
            what = the_links_settled(segment, record, sitting, patient)
            if what:
                counted[what] += 1
                touched = True
        if touched and the_tool_list_rebuilt(record, sitting):
            counted["session tool lists rebuilt"] += 1
    return counted


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give every link of one cohort a conversation about its own topic.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What moved, empty where nothing did.
    """
    seeds_file, records_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / records_file)}
    totals = {"moved": 0, "cleared": 0, "session tool lists rebuilt": 0}
    for mrn, record in seeds.items():
        for name, how_many in _record_settled(people[mrn], record).items():
            totals[name] += how_many
    found = totals["moved"] + totals["cleared"]
    the_census_kept(cohort, found)
    if not found:
        return {}
    if not dry_run:
        corpus_files.write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Let every conversation cite only one about its own topic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
