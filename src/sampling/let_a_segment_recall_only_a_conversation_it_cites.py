"""Let a segment be required to recall only a conversation it cites.

`conversation.derive_mandatory_tools` gives a segment `recall_past_conversations` when it names a past
conversation in `linked_past_session_ids`, and `get_user_data` to consolidate it, or an EMR fetch's, beside it.
87 train segments require the recall with no link at all: nothing to find, and the brief says nothing about a
past chat. 20 of them are in a patient's first-ever session (PT000581 S-001, PT000109 S-002, PT000598 S-002),
where there is no earlier conversation to recall. The evaluation cohort has none (its 4 requirements are all
linked).

The pass takes the recall off those segments by the rule `let_a_conversation_cite_only_one_about_its_own_topic`
uses when it clears a link: the recall goes, and `get_user_data` goes with it where the house rule gives the
segment no other reason for it (an EMR fetch). The session's tool list is rebuilt in first-use order, which
still offers recall to every session but a patient's first. The brief's tools clause follows from
`let_the_brief_say_what_the_segment_holds`, and the held-out cohort's difficulty from
`let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_segment_recall_only_a_conversation_it_cites.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from data.corpus_files import read, write
from sampling.let_a_conversation_cite_only_one_about_its_own_topic import (
    WHERE_THE_LINKS_ARE,
    the_tools_without_a_recall,
)
from sampling.let_a_segment_describe_a_conversation_the_record_allows import the_tool_list_rebuilt
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
RECALL = AbstractTask.RECALL_PAST_CONVERSATIONS.value


def requires_a_recall_it_has_nothing_to_find_with(segment: Dict[str, Any]) -> bool:
    """Whether a segment must recall a past conversation it does not cite.

    Args:
        segment: The segment.

    Returns:
        `True` where `recall_past_conversations` is mandatory and no past conversation is linked.
    """
    return RECALL in segment["mandatory_tools"] and not segment.get(WHERE_THE_LINKS_ARE)


def record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Take the unfounded recalls off one patient's segments, in place.

    Args:
        patient: The patient, as stored.
        record: The patient's conversations, corrected in place.

    Returns:
        The count of segments and of session tool lists changed.
    """
    done = {"recalls required with no conversation to recall": 0, "session tool lists rebuilt": 0}
    for sitting in record.get("sessions") or []:
        touched = False
        for segment in sitting.get("segments") or []:
            if requires_a_recall_it_has_nothing_to_find_with(segment):
                segment["mandatory_tools"] = the_tools_without_a_recall(segment, patient)
                done["recalls required with no conversation to recall"] += 1
                touched = True
        if touched and the_tool_list_rebuilt(record, sitting):
            done["session tool lists rebuilt"] += 1
    return done


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle the recalls of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What changed, empty where nothing did.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    totals: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for reason, count in record_settled(people[mrn], record).items():
            totals[reason] = totals.get(reason, 0) + count
    if not any(totals.values()):
        return {}
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Let every segment recall only a conversation it cites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
