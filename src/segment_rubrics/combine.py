"""Join the stages of one segment's rubric into a single list, each criterion placed on the turns it can be judged on.

Each stage of a segment's conversation is written by its own request, so a rubric is as long as the segment needs.
The stages are joined here: criteria that say the same thing are dropped (the first written wins), every criterion
is given its stage, the turns that stage spans and a fresh id carrying the stage's letter, so that during a
conversation the criteria that can apply to a turn are the ones whose window holds it.
"""

from difflib import SequenceMatcher
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from segment_rubrics.counts import AI_AGENT, PHASES, USER_AGENT, Phase, turn_window

SIDES = (AI_AGENT, USER_AGENT)
ID_PREFIX = {AI_AGENT: "SG-AI", USER_AGENT: "SG-UA"}
# Two criteria this alike, by their wording, say the same thing.
NEAR_DUPLICATE = 0.88


def _same_thing(first: str, second: str) -> bool:
    """Whether two criteria's wording is close enough that they grade the same thing."""
    return SequenceMatcher(None, first.lower(), second.lower(), autojunk=False).ratio() >= NEAR_DUPLICATE


def merge_stages(stages: Mapping[str, Mapping[str, Sequence[Dict[str, Any]]]], estimated_turns: int
                 ) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """One rubric from the stages written for a segment.

    Args:
        stages: Each stage's usable criteria per side, by the stage's name; a stage that gave nothing is absent.
        estimated_turns: The segment's length, which places each stage on its turns.

    Returns:
        The joined criteria per side, in stage order, and how many near-duplicates were dropped.
    """
    by_name: Dict[str, Phase] = {phase.name: phase for phase in PHASES}
    joined: Dict[str, List[Dict[str, Any]]] = {side: [] for side in SIDES}
    dropped = 0
    for phase in PHASES:
        for side in SIDES:
            for criterion in stages.get(phase.name, {}).get(side, ()):
                if any(_same_thing(criterion["match_criteria"], kept["match_criteria"]) for kept in joined[side]):
                    dropped += 1
                    continue
                joined[side].append({**criterion, "phase": phase.name,
                                     "turns": list(turn_window(by_name[phase.name], estimated_turns)),
                                     "id": f"{ID_PREFIX[side]}-{phase.code}{len(joined[side]) + 1:03d}"})
    return joined, dropped
