"""Score a finished session's trace against its rubric criteria.

A judge rules on each turn against a candidate list of criteria and records a
`RubricVerdict` per criterion: `met=True` when the turn satisfies the assertion, `False` when it does
not, `None` when the criterion is not tested by that turn. The schema fixes the arithmetic for one
verdict (`schema.rubrics.RubricVerdict`): a met criterion awards its own signed `weight`, an unmet one
awards 0, an inapplicable one is left out. This module adds the two things the schema leaves open,
which are how verdicts from different turns combine and how a session's points become a score.

Combining. A criterion is an assertion about the whole conversation that a judge happened to test on
some turns, so its verdicts are pooled: it is applicable if any turn tested it, and met if any turn
met it. A criterion met on five turns is met once, so a penalty ("Fails to include", "Inappropriately
includes") is charged once however long the failing continues, and a positive criterion is not earned
more by being asked more often.

Normalising. `earned` is the sum of the weights of the met criteria, penalties included. `available`
is the sum of the positive weights of the applicable criteria, which is what a perfect session could
have earned. The score is `earned / available` clipped to [0, 1], the convention HealthBench uses, so
two sessions with different applicable criteria are comparable and a session that earns every positive
and commits one penalty scores below 1. A session with no applicable positive criterion has nothing to
score against and gets `None`, which an average skips rather than reading as zero, unless it was charged
a penalty: a session whose only ruling is a committed penalty earned nothing and lost something, so it
scores 0 and is not dropped from the mean, which would reward the failure.

The candidate criteria are the generic file for the side, the theme file's list for each discussion type
the session covers, and the session's own set where one has been generated. The assistant's turns are
scored against `ai_agent` criteria and the simulated patient's against `user_agent`, so a patient who
breaks character does not lower the assistant's score. A verdict naming a criterion nobody offered is
reported, never scored, and a criterion no turn ruled on is reported as unjudged, so a judge that skips
half its list shows in the result instead of inflating it.

Per segment. A session's points pool every segment into one verdict per criterion, which hides what a
segment did: a criterion met in the first segment is met for the whole session, and a session of five
segments weighs five times what a single one does. `score_segments` scores each segment on its own. A
segment owns the next `estimated_turns` turns of the trace, and is scored on those turns' verdicts against
the criteria that apply to it: the generic file and its own discussion type's theme list, not the
neighbouring segment's. The session score stays as the view of the whole conversation.

A segment with a rubric of its own is scored on that too, and not on the standing criteria its rubric
adapts. In the session score a standing criterion goes only when every segment of the session adapted it.

Usage:
    python -m clinical.score [--segment-rubrics TAG] TRACE.json [TRACE.json ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from data.corpus_files import DATA_DIR, read
from data.segment_stores import Rubric, cohort_of, load_segment_rubrics, rubric_of
from schema.rubrics import RubricCriterion, RubricVerdict

CriteriaById = Dict[str, RubricCriterion]
COMPLETED = "COMPLETED"
THEME_FILE = "theme_based_rubrics.json"
LEAST_SCORE, MOST_SCORE = 0.0, 1.0


class Side(StrEnum):
    """Which participant a criterion judges, as the rubric files name it."""

    AI_AGENT = "ai_agent"
    USER_AGENT = "user_agent"


GENERIC_FILES = {Side.AI_AGENT: "general_rubrics_ai_agent.json",
                 Side.USER_AGENT: "general_rubrics_user_agent.json"}
TURNS_OF = {Side.AI_AGENT: "agent_turns", Side.USER_AGENT: "user_turns"}


@dataclass(frozen=True)
class SideScore:
    """One participant's result for one session.

    Attributes:
        earned: Sum of the weights of the met criteria, penalties counted as negative.
        available: Sum of the positive weights of the applicable criteria.
        score: `earned / available` clipped to [0, 1], or `None` when nothing positive applied.
        met: Ids of the applicable criteria that were met.
        missed: Ids of the applicable criteria that were not met.
        inapplicable: Ids ruled on only as not applicable, so left out of the score.
        unjudged: Ids offered to the judge that no turn ruled on.
        unknown: Ids in the verdicts that were never offered, which are not scored.
    """

    earned: int
    available: int
    score: Optional[float]
    met: Tuple[str, ...]
    missed: Tuple[str, ...]
    inapplicable: Tuple[str, ...]
    unjudged: Tuple[str, ...]
    unknown: Tuple[str, ...]

    @property
    def coverage(self) -> Optional[float]:
        """The share of offered criteria the judge ruled on at all, or `None` if none were offered."""
        ruled_on = len(self.met) + len(self.missed) + len(self.inapplicable)
        offered = ruled_on + len(self.unjudged)
        return ruled_on / offered if offered else None


def _the_criteria_in(path: Path) -> List[RubricCriterion]:
    """Every criterion of one rubric file, validated."""
    return [RubricCriterion.model_validate(entry) for entry in read(path)]


def _added_once(by_id: CriteriaById, criteria: Iterable[RubricCriterion]) -> None:
    """Add criteria to a candidate set, in place.

    Raises:
        ValueError: If two criteria in the set share an id, which would make a verdict ambiguous.
    """
    for criterion in criteria:
        if criterion.id in by_id:
            msg = f"Two criteria share the id {criterion.id!r}"
            raise ValueError(msg)
        by_id[criterion.id] = criterion


def criteria_for(side: Side, themes: Iterable[str],
                 session_rubrics: Optional[Mapping[str, Any]] = None) -> CriteriaById:
    """The candidate criteria a judge is handed for one side of one session.

    Args:
        side: Which participant the criteria judge.
        themes: The discussion types the session covers.
        session_rubrics: The session's own generated rubrics, `{"ai_agent": [...], "user_agent": [...]}`.

    Returns:
        The generic criteria, the theme criteria for each discussion type and the session's own, by id.

    Raises:
        ValueError: If a theme has no rubric file entry or two criteria share an id.
    """
    by_id: CriteriaById = {}
    _added_once(by_id, _the_criteria_in(DATA_DIR / GENERIC_FILES[side]))
    themed = read(DATA_DIR / THEME_FILE)
    for theme in dict.fromkeys(themes):
        if theme not in themed:
            msg = f"No theme rubric for {theme!r}"
            raise ValueError(msg)
        _added_once(by_id, (RubricCriterion.model_validate(e) for e in themed[theme][side.value]))
    own = (session_rubrics or {}).get(side.value) or []
    _added_once(by_id, (RubricCriterion.model_validate(entry) for entry in own))
    return by_id


def _adapted_ids(side: Side, rubric: Rubric) -> Set[str]:
    """The standing criteria one side's segment rubric adapts."""
    return {one["source"] for one in rubric.get(side.value) or [] if one.get("source")}


def criteria_of_session(side: Side, session: Mapping[str, Any],
                        rubrics: Mapping[str, Rubric]) -> CriteriaById:
    """The candidate criteria for one side of a whole session, its segments' own included.

    Args:
        side: Which participant the criteria judge.
        session: The session's seed.
        rubrics: The segments' own rubrics by segment id, from `segment_rubrics_of`.

    Returns:
        The standing and the segments' criteria by id, less the standing ones every segment adapted.
    """
    own = [entry for rubric in rubrics.values() for entry in rubric.get(side.value) or []]
    by_id = criteria_for(side, session["themes"], {side.value: own})
    adapted = [_adapted_ids(side, rubrics.get(segment["segment_id"], {})) for segment in session["segments"]]
    everywhere = set.intersection(*adapted) if adapted else set()
    return {cid: criterion for cid, criterion in by_id.items() if cid not in everywhere}


def verdicts_of(turns: Iterable[Mapping[str, Any]]) -> List[RubricVerdict]:
    """Every rubric verdict a participant's kept turns carry.

    Args:
        turns: A trace's `agent_turns` or `user_turns`.

    Returns:
        The verdicts of each turn's kept draft, in order. A rejected draft's verdict is not a ruling on
        what was said, so it is not read.
    """
    return [RubricVerdict.model_validate(verdict)
            for turn in turns for verdict in turn.get("rubric_verdicts") or []]


def _pooled(verdicts: Iterable[RubricVerdict]) -> Dict[str, Optional[bool]]:
    """One verdict per criterion: met if any turn met it, applicable if any turn tested it."""
    pooled: Dict[str, Optional[bool]] = {}
    for verdict in verdicts:
        before = pooled.get(verdict.criterion_id)
        if verdict.met is None:
            pooled.setdefault(verdict.criterion_id, None)
        else:
            pooled[verdict.criterion_id] = bool(before) or verdict.met
    return pooled


def _score_of(earned: int, available: int) -> Optional[float]:
    """`earned / available` clipped to [0, 1]; 0 for a penalty with nothing to earn; else `None`."""
    if available:
        return min(MOST_SCORE, max(LEAST_SCORE, earned / available))
    return LEAST_SCORE if earned < 0 else None


def score_side(verdicts: Iterable[RubricVerdict], criteria: Mapping[str, RubricCriterion]) -> SideScore:
    """Score one participant's verdicts against the criteria they were offered.

    Args:
        verdicts: The verdicts of every turn, from `verdicts_of`.
        criteria: The candidate criteria, by id.

    Returns:
        The points earned, the points available, the score and where each criterion landed.
    """
    pooled = _pooled(verdicts)
    applicable = {cid: met for cid, met in pooled.items() if met is not None and cid in criteria}
    met = tuple(sorted(cid for cid, was in applicable.items() if was))
    earned = sum(criteria[cid].weight for cid in met)
    available = sum(criteria[cid].weight for cid in applicable if criteria[cid].weight > 0)
    return SideScore(
        earned=earned, available=available, score=_score_of(earned, available),
        met=met, missed=tuple(sorted(set(applicable) - set(met))),
        inapplicable=tuple(sorted(cid for cid, met_ in pooled.items() if met_ is None and cid in criteria)),
        unjudged=tuple(sorted(set(criteria) - set(pooled))),
        unknown=tuple(sorted(set(pooled) - set(criteria))))


def score_trace(trace: Mapping[str, Any],
                criteria: Mapping[Side, Mapping[str, RubricCriterion]]) -> Dict[Side, SideScore]:
    """Score both participants of a completed session trace.

    Args:
        trace: A trace as `agentinstruct.runner.Runner.write_trace` writes it.
        criteria: The candidate criteria for each side.

    Returns:
        A result per side offered criteria.

    Raises:
        ValueError: If the trace did not complete, so its verdicts are not a whole session's.
    """
    if trace.get("status") != COMPLETED:
        msg = f"Trace {trace.get('seed_id')!r} is {trace.get('status')!r}, not {COMPLETED}"
        raise ValueError(msg)
    return {side: score_side(verdicts_of(trace.get(TURNS_OF[side]) or []), by_id)
            for side, by_id in criteria.items()}


@dataclass(frozen=True)
class SegmentScore:
    """Both participants' results for one segment of a session.

    Attributes:
        segment_id: The segment's id.
        discussion_type: The discussion type the segment is graded on.
        assistant: The assistant's result over the segment's own turns.
        patient: The simulated patient's result over the segment's own turns.
    """

    segment_id: str
    discussion_type: str
    assistant: SideScore
    patient: SideScore


def segment_ranges(session: Mapping[str, Any], turn_count: int) -> List[Tuple[Mapping[str, Any], int, int]]:
    """The turns each segment owns, as `(segment, first, last)` slices of the trace's turns.

    Segments divide a session's turns in order, each taking its `estimated_turns`.

    Args:
        session: The session's seed.
        turn_count: How many turns the trace holds.

    Returns:
        One entry per segment whose turns are all in the trace; a segment the trace did not reach is left out.
    """
    ranges, first = [], 0
    for segment in session["segments"]:
        last = first + segment["estimated_turns"]
        if last > turn_count:
            break
        ranges.append((segment, first, last))
        first = last
    return ranges


@lru_cache(maxsize=None)
def _theme_criteria(side: Side, theme: str) -> CriteriaById:
    """The criteria one side is judged on in a segment of one discussion type; cached, so read-only."""
    return criteria_for(side, [theme])


def criteria_of_segment(side: Side, discussion_type: str, rubric: Rubric) -> CriteriaById:
    """The candidate criteria for one side of one segment.

    Args:
        side: Which participant the criteria judge.
        discussion_type: The segment's discussion type.
        rubric: The segment's own rubric, empty for one with none.

    Returns:
        The standing criteria less those the rubric adapts, and the rubric's own, by id.
    """
    adapted = _adapted_ids(side, rubric)
    standing = {cid: one for cid, one in _theme_criteria(side, discussion_type).items() if cid not in adapted}
    own = (RubricCriterion.model_validate(entry) for entry in rubric.get(side.value) or [])
    return standing | {one.id: one for one in own}


def score_segments(trace: Mapping[str, Any], session: Mapping[str, Any],
                   rubrics: Optional[Mapping[str, Rubric]] = None) -> List[SegmentScore]:
    """Score each segment the trace reached on its own turns.

    Args:
        trace: A completed trace.
        session: The session's seed, which says where each segment's turns end.
        rubrics: The segments' own rubrics by segment id, from `segment_rubrics_of`.

    Returns:
        One result per segment whose turns are all in the trace. A segment's criteria are the generic ones,
        those of its own discussion type and its own rubric's.

    Raises:
        ValueError: If the trace did not complete.
    """
    if trace.get("status") != COMPLETED:
        msg = f"Trace {trace.get('seed_id')!r} is {trace.get('status')!r}, not {COMPLETED}"
        raise ValueError(msg)
    turns = {side: trace.get(TURNS_OF[side]) or [] for side in Side}
    scored = []
    for segment, first, last in segment_ranges(session, len(turns[Side.AI_AGENT])):
        rubric = (rubrics or {}).get(segment["segment_id"], {})
        by_side = {side: score_side(verdicts_of(turns[side][first:last]),
                                    criteria_of_segment(side, segment["discussion_type"], rubric)) for side in Side}
        scored.append(SegmentScore(segment["segment_id"], segment["discussion_type"],
                                   by_side[Side.AI_AGENT], by_side[Side.USER_AGENT]))
    return scored


def mean_score(scores: Iterable[SideScore]) -> Optional[float]:
    """The mean score of sessions that had something to score, or `None` if none did."""
    scored = [one.score for one in scores if one.score is not None]
    return sum(scored) / len(scored) if scored else None


def mean_by_group(scored: Iterable[Tuple[str, SideScore]]) -> Dict[str, Optional[float]]:
    """The mean score within each group, such as each difficulty tier.

    Args:
        scored: A group label and a result per session.

    Returns:
        The mean per group, in the order the groups were first seen.
    """
    groups: Dict[str, List[SideScore]] = defaultdict(list)
    for group, one in scored:
        groups[group].append(one)
    return {group: mean_score(ones) for group, ones in groups.items()}


@lru_cache(maxsize=2)
def _seeds_in(filename: str) -> Dict[str, Any]:
    """One cohort's session seeds, read once: a report reads one session per trace."""
    return read(DATA_DIR / filename)


def session_of(seed_id: str) -> Dict[str, Any]:
    """A session's seed, as the corpus holds it.

    Args:
        seed_id: `PT000001/S-001` or `EV000001/S-001`.

    Returns:
        The session: its themes, difficulty, segments and the rest.

    Raises:
        ValueError: If the corpus holds no such session.
    """
    mrn, session_id = seed_id.split("/")
    name = "session_seeds_eval.json" if cohort_of(mrn) == "eval" else "session_seeds.json"
    for session in (_seeds_in(name).get(mrn) or {}).get("sessions") or []:
        if session["session_id"] == session_id:
            return session
    msg = f"No session {seed_id!r} in {name}"
    raise ValueError(msg)


@lru_cache(maxsize=2)
def _rubric_store(cohort: str, tag: str) -> Dict[str, Rubric]:
    """One cohort's segment rubrics, read once: a report asks for them per trace."""
    return load_segment_rubrics(cohort, tag)


def segment_rubrics_of(seed_id: str, tag: str = "") -> Dict[str, Rubric]:
    """A session's segment rubrics, as its task file carried them.

    Args:
        seed_id: `PT000001/S-001` or `EV000001/S-001`.
        tag: The store the task was built with, or empty for the main store.

    Returns:
        A rubric per segment id; an empty one for a segment the store does not hold.

    Raises:
        ValueError: If the corpus holds no such session.
        FileNotFoundError: If a tag was asked for and there is no store under it.
    """
    mrn, session_id = seed_id.split("/")
    store = _rubric_store(cohort_of(mrn), tag)
    return {segment["segment_id"]: rubric_of(store, f"{mrn}|{session_id}", segment["segment_id"])
            for segment in session_of(seed_id)["segments"]}


def _summary(path: Path, tag: str) -> Dict[str, Any]:
    """One trace's per-side result, as plain data."""
    trace = read(path)
    session = session_of(trace["seed_id"])
    rubrics = segment_rubrics_of(trace["seed_id"], tag)
    scored = score_trace(trace, {side: criteria_of_session(side, session, rubrics) for side in Side})
    return {"seed_id": trace["seed_id"],
            **{side.value: one.__dict__ for side, one in scored.items()}}


def main() -> None:
    """Print each trace's score as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="completed trace files")
    parser.add_argument("--segment-rubrics", default="", metavar="TAG",
                        help="tag of the segment rubric store the tasks were built with")
    arguments = parser.parse_args()
    json.dump([_summary(path, arguments.segment_rubrics) for path in arguments.traces], sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
