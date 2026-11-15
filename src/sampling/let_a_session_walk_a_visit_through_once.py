"""Let a session walk a visit through once.

Twenty-two conversations hold the same conversation twice. Each is the first session of a record
whose chart holds one visit, and two or three of its segments name that visit, that topic and that
discussion type identically -- "Ocen wants help understanding an earlier visit" written out twice,
one after the other, about the same pyelonephritis. There is nothing else in those charts to walk
through, so the second copy has no topic of its own to take: it comes out.

Which copy stays is decided by the plan behind it, because that is the only thing that differs. The
duplicates are planned at anything from eight turns to forty-five, and the longer plan is the one
worth keeping, so the copy with the most planned turns stays and the shorter ones go. Where they
tie, the first stays.

Five fields follow a segment out of a session:

* the opening slot. `when.segment_position` is renumbered from one, so a session whose first
  segment went does not open at position two.
* the turn budget, which the survivor absorbs. `total_turns` is the sum of its segments'
  `estimated_turns` in all ten thousand four hundred and seventy-eight sessions, and the schema
  holds every session between forty and a hundred turns. Dropping a copy and leaving the survivor
  its own budget takes eight of these twenty-two sessions under the floor -- one as low as
  twenty-two. The duplication was in the plan rather than in the time: the session was given those
  turns to spend on that conversation, so the survivor takes the dropped copies' `planned_turns`
  and `estimated_turns` with its own and the session runs exactly as long as it did. No cap stands
  against it; four hundred and twenty-three segments already run to sixty-six turns or more.
* the tool list, rebuilt by `resample_inconsistent_segments.rebuild_session_tool_list` from the
  segments that remain, because a list naming only what the dropped copy needed is a list the
  session cannot justify.
* the themes, which are the distinct discussion types of the segments that remain, in the order
  they appear.
* the sibling clause of every brief that stays. A brief lists the session's other segments by
  identifier and topic, and a brief naming a segment that no longer exists is worse than no clause
  at all, so the clause is rebuilt from the survivors and removed outright from a session left with
  one segment.
* the recap. `past_session_summaries` records each session's topics, and two identical topics in a
  list of two is the same duplication read back.

Segment identifiers are not renumbered. A third of the corpus's sessions already skip one -- the
duplicated pair is SEG-01 and SEG-03 in six of these twenty-two -- so a gap is what the corpus
looks like, and renumbering would move every brief that cites a sibling by name.

Measured and left alone:

* **Sessions whose segments share a topic but not a discussion type.** Walking through a visit and
  then asking an educational question about the same illness are two conversations, and the corpus
  writes that pairing deliberately.
* **Sessions whose segments share a topic and a type but cite different visits.** Two visits for
  one illness are two things to explain.

Usage:
    python src/sampling/let_a_session_walk_a_visit_through_once.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import _sibling_note
from sampling.let_a_recap_name_the_topics_its_session_discussed import the_topics_discussed
from sampling.let_the_brief_describe_the_record_it_belongs_to import THE_SIBLINGS_NAMED
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}
RECAP_FILE = "past_session_summaries.json"
SESSIONS_WALKING_A_VISIT_THROUGH_TWICE = 22
# Of those, the ones holding three copies rather than two.
OF_THOSE_HOLDING_THREE = 1
# Grown with the seventy-five patients `let_a_serial_catastrophe_go_to_its_own_patient`
# minted to take the surplus severe presentations off the records carrying too many. The
# count is the population's rather than a new kind of fault.
SESSIONS_WHOSE_BUDGET_IS_THE_SUM_OF_ITS_SEGMENTS = 10605


class AConversationHeldTwice(NamedTuple):
    """One session that held the same conversation twice, and which copies it kept."""

    cohort: str
    mrn: str
    session: str
    dropped: Tuple[str, ...]
    kept: Tuple[str, ...]


A_CONVERSATION_HELD_TWICE: Tuple[AConversationHeldTwice, ...] = (
    AConversationHeldTwice("main", "PT000782", "S-001", ("SEG-01",), ("SEG-02",)),
    AConversationHeldTwice("main", "PT000799", "S-001", ("SEG-01",), ("SEG-02", "SEG-03")),
    AConversationHeldTwice("main", "PT000817", "S-001", ("SEG-01",), ("SEG-02",)),
    AConversationHeldTwice("main", "PT001031", "S-001", ("SEG-02",), ("SEG-03",)),
    AConversationHeldTwice("main", "PT001043", "S-001", ("SEG-01",), ("SEG-02",)),
    AConversationHeldTwice("main", "PT001074", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001120", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001135", "S-001", ("SEG-01",), ("SEG-02",)),
    AConversationHeldTwice("main", "PT001199", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001202", "S-001", ("SEG-01",), ("SEG-03", "SEG-04")),
    AConversationHeldTwice("main", "PT001203", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001235", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001250", "S-001", ("SEG-01", "SEG-03"), ("SEG-02",)),
    AConversationHeldTwice("main", "PT001298", "S-001", ("SEG-01",), ("SEG-02",)),
    AConversationHeldTwice("main", "PT001334", "S-001", ("SEG-04",), ("SEG-01", "SEG-02")),
    AConversationHeldTwice("main", "PT001341", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001396", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001405", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("main", "PT001425", "S-001", ("SEG-01",), ("SEG-02",)),
    AConversationHeldTwice("main", "PT001430", "S-001", ("SEG-03",), ("SEG-01",)),
    AConversationHeldTwice("eval", "EV000397", "S-001", ("SEG-02",), ("SEG-01",)),
    AConversationHeldTwice("eval", "EV000419", "S-001", ("SEG-03",), ("SEG-01",)),
)


def what_the_conversation_is(segment: Dict[str, Any]) -> Tuple[Any, ...]:
    """The three fields that make one conversation the same conversation as another.

    Args:
        segment: The segment.

    Returns:
        Its topic, its discussion type and the visits it cites.
    """
    return (segment.get("specific_condition_name"), segment.get("discussion_type"),
            tuple(segment.get("linked_emr_event_indices") or ()))


def the_copies_to_drop(segments: Sequence[Dict[str, Any]]) -> List[str]:
    """The identifiers of every segment that repeats one already in the session.

    Args:
        segments: One session's segments, in the order it holds them.

    Returns:
        The identifiers to remove, in the order they appear.
    """
    held: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for one in segments:
        held.setdefault(what_the_conversation_is(one), []).append(one)
    dropping: List[str] = []
    for copies in held.values():
        if len(copies) < 2:
            continue
        keeping = max(copies, key=lambda one: (one.get("planned_turns") or 0,
                                               -copies.index(one)))
        dropping += [one["segment_id"] for one in copies if one is not keeping]
    return [one["segment_id"] for one in segments if one["segment_id"] in dropping]


def the_positions_renumbered(segments: Sequence[Dict[str, Any]]) -> int:
    """Open the session at its first remaining segment.

    Args:
        segments: The segments that remain, changed in place.

    Returns:
        How many positions moved.
    """
    moved = 0
    for position, one in enumerate(segments, start=1):
        when = one.get("when")
        if isinstance(when, dict) and when.get("segment_position") != position:
            when["segment_position"] = position
            moved += 1
    return moved


def the_themes_the_session_discusses(segments: Sequence[Dict[str, Any]]) -> List[str]:
    """The distinct discussion types of a session's segments, in the order they appear.

    Args:
        segments: The segments that remain.

    Returns:
        The themes.
    """
    themes: List[str] = []
    for one in segments:
        held = one.get("discussion_type")
        if held and held not in themes:
            themes.append(held)
    return themes


def the_sibling_clause_rebuilt(session: Dict[str, Any]) -> int:
    """Name the segments that remain in every brief of the session, or name none.

    Args:
        session: The session, changed in place.

    Returns:
        How many briefs moved.
    """
    moved = 0
    for one in session.get("segments") or ():
        written = one.get("details") or ""
        wanted = _sibling_note(one, session)
        settled = THE_SIBLINGS_NAMED.sub("", written).rstrip()
        if wanted:
            settled = f"{settled} {wanted}"
        if settled != written:
            one["details"] = settled
            moved += 1
    return moved


def the_recap_rebuilt(recaps: Dict[str, Any], mrn: str, session: Dict[str, Any]) -> int:
    """Read the session's topics back as the segments that remain name them.

    Args:
        recaps: Every patient's past-session summaries, changed in place.
        mrn: The patient.
        session: The session.

    Returns:
        How many recaps moved.
    """
    wanted = the_topics_discussed(session)
    moved = 0
    for one in recaps.get(mrn) or ():
        if one.get("session_id") != session.get("session_id"):
            continue
        if one.get("topics") != wanted:
            one["topics"] = wanted
            moved += 1
    return moved


def _settle(cohort: str, recaps: Dict[str, Any], dry_run: bool) -> Dict[str, int]:
    """Walk each of one cohort's visits through its session once.

    Args:
        cohort: "main" or "eval".
        recaps: Every patient's past-session summaries, changed in place.
        dry_run: Where true, nothing is written.

    Returns:
        How many copies, positions, budgets, theme lists, briefs and recaps moved.
    """
    seeds = read(DATA_DIR / COHORT_FILES[cohort])
    counted: Dict[str, int] = {}

    def count(name: str, by: int = 1) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for mrn, record in seeds.items():
        for session in record.get("sessions") or ():
            segments = session.get("segments") or []
            dropping = the_copies_to_drop(segments)
            if not dropping:
                continue
            spent = {field: sum(one.get(field) or 0 for one in segments
                                if one["segment_id"] in dropping)
                     for field in ("planned_turns", "estimated_turns")}
            session["segments"] = [one for one in segments
                                   if one["segment_id"] not in dropping]
            for field, absorbed in spent.items():
                for one in session["segments"]:
                    if what_the_conversation_is(one) in {
                            what_the_conversation_is(held) for held in segments
                            if held["segment_id"] in dropping}:
                        one[field] = (one.get(field) or 0) + absorbed
                        break
            count("the survivor absorbing the budget the copies were given")
            count("a conversation held twice", len(dropping))
            count("a session walking its visit through once")
            count("an opening slot renumbered", the_positions_renumbered(session["segments"]))
            themes = the_themes_the_session_discusses(session["segments"])
            if session.get("themes") != themes:
                session["themes"] = themes
                count("a theme list the segments give")
            budget = sum(one.get("estimated_turns") or 0 for one in session["segments"])
            if session.get("total_turns") != budget:
                session["total_turns"] = budget
                count("a turn budget recomputed")
            count("a brief naming the siblings that remain",
                  the_sibling_clause_rebuilt(session))
            tools = rebuild_session_tool_list(session, session is (record.get("sessions") or [None])[0])
            if session.get("tool_list") != tools:
                session["tool_list"] = tools
                count("a tool list the segments that remain justify")
            count("a recap reading the session back", the_recap_rebuilt(recaps, mrn, session))
    if counted and not dry_run:
        write(DATA_DIR / COHORT_FILES[cohort], seeds)
    return counted


def main() -> None:
    """Settle both cohorts, and the recaps they share."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    recaps = read(DATA_DIR / RECAP_FILE)
    counted = {cohort: _settle(cohort, recaps, args.dry_run) for cohort in COHORT_FILES}
    if any(counted.values()) and not args.dry_run:
        write(DATA_DIR / RECAP_FILE, recaps)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
