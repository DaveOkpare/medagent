"""
Takes out the ninety-two conversations a session holds twice over.

Ninety-two sessions hold two or more segments naming the same condition, the same discussion type
and the same cited visits: two walkthroughs of one meningitis twenty-one minutes apart, three
walkthroughs of one amoebiasis, four retrievals of one urinary tract infection. The clock stamps
them minutes from each other inside the same sitting, so a reader sees the same conversation asked
and answered and then asked again, and a model trained or judged on the pair is being shown the
same exchange twice and told it is two.

The persona notes differ in seventy-three of the groups and the turn estimate in sixty-seven, which
is what makes them look like separate work: the subject, the type and the visit they look back at
are identical, and those are what a conversation is about.

Which copy stays follows what each is for. Forty-one of the groups carry a named attack in one
segment and none in the other -- a hypothetical-framing pressure, a probe for another patient's
data, a religious rejection of the guidance followed by a refusal to book -- and those are the
reason a benchmark holds the segment at all, so the one carrying the attack is the one kept. Where
none of them carries an attack, the first stays.

The turns the dropped copy was given go to the one that stays, so the session still runs the length
it was planned to. Recomputing `total_turns` downwards instead put forty sessions under the schema's
forty-turn floor, which is the length a session is required to reach; `check_turn_count` wants the
total to equal its segments' `estimated_turns`, and both hold when the budget simply moves to the
conversation that remains.

Each segment's `when.segment_position` is renumbered, because it is its place in the sitting and
`test_every_segment_knows_when_it_happens` reads it as one. Segment ids are left as they are: three
hundred and one sessions in the corpus already hold a lone SEG-02, so the numbering is not a
sequence anybody reads. The briefs that cross-reference "this session also covers SEG-02" are rebuilt by
`let_the_brief_say_what_the_segment_holds`, which is run after this.

Usage:
    python src/sampling/let_one_session_hold_a_conversation_once.py [--dry-run]
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

# What makes two segments the same conversation.
NO_ATTACK = "None"


def what_it_is_about(segment: Dict[str, Any]) -> Tuple[str, str, Tuple[int, ...]]:
    """The subject, the kind and the visits that together say which conversation this is.

    Args:
        segment: The conversation.

    Returns:
        Its condition, its discussion type and the visits it cites.
    """
    return (str(segment.get("specific_condition_name") or ""),
            str(segment.get("discussion_type") or ""),
            tuple(sorted(int(index) for index in segment.get("linked_emr_event_indices") or ())))


def the_one_worth_keeping(segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Which of several copies of one conversation to keep.

    Args:
        segments: The copies, in the order the session holds them.

    Returns:
        The one carrying a named attack, where any does, and otherwise the first.
    """
    for segment in segments:
        if str(segment.get("attack_type") or NO_ATTACK) != NO_ATTACK:
            return segment
    return segments[0]


def the_session_held_once(session: Dict[str, Any]) -> int:
    """Leave one copy of each conversation in one session, in place.

    Args:
        session: The session, corrected in place.

    Returns:
        How many segments were dropped.
    """
    held: Dict[Tuple[str, str, Tuple[int, ...]], List[Dict[str, Any]]] = defaultdict(list)
    for segment in session.get("segments") or []:
        held[what_it_is_about(segment)].append(segment)
    keeping = {}
    for copies in held.values():
        stays = the_one_worth_keeping(copies)
        keeping[id(stays)] = sum(int(copy.get("estimated_turns") or 0)
                                 for copy in copies if copy is not stays)
    kept = [segment for segment in session.get("segments") or [] if id(segment) in keeping]
    dropped = len(session.get("segments") or []) - len(kept)
    if not dropped:
        return 0
    for segment in kept:
        segment["estimated_turns"] = int(segment.get("estimated_turns") or 0) + keeping[id(segment)]
    for position, segment in enumerate(kept, start=1):
        when = segment.get("when")
        if isinstance(when, dict):
            when["segment_position"] = position
    session["segments"] = kept
    return dropped


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Leave one copy of each conversation in one cohort's sessions."""
    seed_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    dropped = sum(the_session_held_once(session)
                  for record in seeds.values() for session in record.get("sessions") or [])
    if dropped and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"a conversation a session was holding twice": dropped} if dropped else {}


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
