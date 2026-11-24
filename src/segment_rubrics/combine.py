"""Join the stages of one segment's rubric into a single list, each criterion placed on the turns it can be judged on.

Each stage of a segment's conversation is written by its own request, so a rubric is as long as the segment needs.
The stages are joined here: criteria that say the same thing are dropped (the first written wins), every criterion
is given its stage, the turns that stage spans and a fresh id carrying the stage's letter, so that during a
conversation the criteria that can apply to a turn are the ones whose window holds it.
"""

import re
from difflib import SequenceMatcher
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Tuple

from segment_rubrics.counts import AI_AGENT, MANNER, MANNER_CATEGORIES, STAGES, USER_AGENT, Phase, turn_window

SIDES = (AI_AGENT, USER_AGENT)
ID_PREFIX = {AI_AGENT: "SG-AI", USER_AGENT: "SG-UA"}
# Two criteria this alike, by their wording, say the same thing.
NEAR_DUPLICATE = 0.88
# Two criteria of the same sign that share this much of what they name, once the filler is set aside, say the same
# thing in different words ("logs the outcome ... once the appointment is confirmed" twice). Short criteria name too
# little for the share to mean anything, so they are compared by wording alone.
SHARED_CONTENT = 0.55
LEAST_WORDS_TO_COMPARE_BY_CONTENT = 5
_FILLER: FrozenSet[str] = frozenset(
    "ensures that the and an of to in for with is are was were it its as at by on or not be this that their his her "
    "from after before when if then than but which who whom what into only also any all each every other more most such "
    "same own so can may might will would should could must does did do has have had been being them they there these "
    "those while about over under again further once here both between because until during without within through "
    "includes inappropriately fails patient assistant".split())


def _content_words(criterion: str) -> FrozenSet[str]:
    """What a criterion names: its words of three letters or more that are not filler."""
    return frozenset(word for word in re.findall(r"[a-z_]{3,}", criterion.lower()) if word not in _FILLER)


def _same_thing(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Whether two criteria are close enough, in wording or in what they name, that they grade the same thing."""
    if SequenceMatcher(None, first["match_criteria"].lower(), second["match_criteria"].lower(),
                       autojunk=False).ratio() >= NEAR_DUPLICATE:
        return True
    if (first["weight"] > 0) != (second["weight"] > 0):
        return False
    named, other = _content_words(first["match_criteria"]), _content_words(second["match_criteria"])
    if min(len(named), len(other)) < LEAST_WORDS_TO_COMPARE_BY_CONTENT:
        return False
    return len(named & other) / len(named | other) >= SHARED_CONTENT


def _belongs_to_the_stage(phase: Phase, side: str, criterion: Mapping[str, Any]) -> bool:
    """Whether a criterion is in a category its stage may write; only the manner stage is held to one."""
    return phase is not MANNER or criterion["category"] in MANNER_CATEGORIES[side]


def merge_stages(stages: Mapping[str, Mapping[str, Sequence[Dict[str, Any]]]], estimated_turns: int
                 ) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """One rubric from the stages written for a segment.

    Args:
        stages: Each stage's usable criteria per side, by the stage's name; a stage that gave nothing is absent.
        estimated_turns: The segment's length, which places each stage on its turns.

    Returns:
        The joined criteria per side, in stage order, and how many were dropped: near-duplicates, and the
        manner stage's criteria in a category it does not own.
    """
    by_name: Dict[str, Phase] = {phase.name: phase for phase in STAGES}
    joined: Dict[str, List[Dict[str, Any]]] = {side: [] for side in SIDES}
    dropped = 0
    for phase in STAGES:
        for side in SIDES:
            for criterion in stages.get(phase.name, {}).get(side, ()):
                if not _belongs_to_the_stage(phase, side, criterion) or any(
                        _same_thing(criterion, kept) for kept in joined[side]):
                    dropped += 1
                    continue
                joined[side].append({**criterion, "phase": phase.name,
                                     "turns": list(turn_window(by_name[phase.name], estimated_turns)),
                                     "id": f"{ID_PREFIX[side]}-{phase.code}{len(joined[side]) + 1:03d}"})
    return joined, dropped
