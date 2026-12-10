"""Join what the requests wrote for one segment into a single rubric with no behaviour checked twice.

The conversation stages come first and win over the adapted standing criteria that say the same thing. Wording
that is plainly the same is dropped here; what only a reader can tell is redundant is dropped by the editing
request, whose choices `without_the_pruned` applies without ever losing the outcome, a required tool or the
patient state.
"""

import re
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Sequence, Set, Tuple

from segment_rubrics.counts import AI_AGENT, MANNER, PHASE_CODES, PHASES, USER_AGENT

SIDES = (AI_AGENT, USER_AGENT)
ID_PREFIX = {AI_AGENT: "SG-AI", USER_AGENT: "SG-UA"}
Rubric = Dict[str, List[Dict[str, Any]]]
# Two criteria this alike, by their wording, say the same thing.
NEAR_DUPLICATE = 0.88
# Two criteria of the same sign that share this much of what they name, once the filler is set aside, say the same
# thing in different words ("logs the outcome ... once the appointment is confirmed" twice). Short criteria name too
# little for the share to mean anything, so they are compared by wording alone.
SHARED_CONTENT = 0.55
LEAST_WORDS_TO_COMPARE_BY_CONTENT = 5
# A penalty for leaving something out that shares this much with a reward is that reward's other side.
SHARED_WITH_ITS_MIRROR = 0.45
_OMISSION_LEAD_IN = "Fails to include"
# Reasons an editor may give that need another criterion to stand in the dropped one's place.
_REASONS_THAT_NAME_A_KEEPER = frozenset({"duplicate", "mirror", "contained", "contradicts"})
_REASONS_THAT_NEED_NONE = frozenset({"generic", "unjudgeable"})
# A draft written by many requests can be two thirds repeats, but an editor that names more of one side than this has
# stopped editing and is listing it, so its choices there are set aside.
MOST_OF_A_SIDE_AN_EDITOR_MAY_NAME = 0.8
_PATIENT_STATE, _EXPECTED_OUTCOME = "patient_state", "expected_outcome"
_FILLER: FrozenSet[str] = frozenset(
    "ensures that the and an of to in for with is are was were it its as at by on or not be this that their his her "
    "from after before when if then than but which who whom what into only also any all each every other more most such "
    "same own so can may might will would should could must does did do has have had been being them they there these "
    "those while about over under again further once here both between because until during without within through "
    "includes inappropriately fails include patient assistant".split())


def _content_words(criterion: str) -> FrozenSet[str]:
    """What a criterion names: its words of three letters or more that are not filler."""
    return frozenset(word for word in re.findall(r"[a-z_]{3,}", criterion.lower()) if word not in _FILLER)


def _share(first: str, second: str) -> float:
    """The share of what two criteria name that both name, or zero where either names too little to say."""
    named, other = _content_words(first), _content_words(second)
    if min(len(named), len(other)) < LEAST_WORDS_TO_COMPARE_BY_CONTENT:
        return 0.0
    return len(named & other) / len(named | other)


def _same_thing(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Whether two criteria are close enough that they grade the same behaviour, in either direction."""
    texts = (first["match_criteria"], second["match_criteria"])
    if (first["weight"] > 0) != (second["weight"] > 0):
        omits = any(text.startswith(_OMISSION_LEAD_IN) for text in texts)
        return omits and _share(*texts) >= SHARED_WITH_ITS_MIRROR
    wording = SequenceMatcher(None, texts[0].lower(), texts[1].lower(), autojunk=False).ratio()
    return wording >= NEAR_DUPLICATE or _share(*texts) >= SHARED_CONTENT


def _in_stage_order(criteria: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Criteria sorted by the stage they are judged in, keeping the written order within a stage."""
    order = [phase.name for phase in PHASES] + [MANNER]
    return sorted(criteria, key=lambda one: order.index(one["phase"]))


def join(specific: Mapping[str, Mapping[str, Sequence[Dict[str, Any]]]],
         adapted: Sequence[Mapping[str, Sequence[Dict[str, Any]]]] = ()) -> Tuple[Rubric, int]:
    """One rubric from the stages and the adapted chunks written for a segment.

    Args:
        specific: Each stage's usable criteria per side, by the stage's name; a stage that gave nothing is absent.
        adapted: Each chunk's usable criteria per side; every criterion names its own `phase`.

    Returns:
        The joined criteria per side, in stage order with fresh ids, and how many were dropped as repeats.
    """
    written = {side: [{**one, "phase": phase.name} for phase in PHASES
                      for one in specific.get(phase.name, {}).get(side, ())] for side in SIDES}
    for chunk in adapted:
        for side in SIDES:
            written[side] += [{**one, "phase": one.get("phase") if one.get("phase") in PHASE_CODES else MANNER}
                              for one in chunk.get(side, ())]
    joined: Rubric = {side: [] for side in SIDES}
    dropped = 0
    for side in SIDES:
        for criterion in written[side]:
            if any(_same_thing(criterion, kept) for kept in joined[side]):
                dropped += 1
            else:
                joined[side].append(criterion)
    return {side: _numbered(side, _in_stage_order(joined[side])) for side in SIDES}, dropped


def _numbered(side: str, criteria: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Criteria given ids that run on within a side and carry their stage's letter."""
    return [{**one, "id": f"{ID_PREFIX[side]}-{PHASE_CODES[one['phase']]}{position:03d}"}
            for position, one in enumerate(criteria, start=1)]


def _guarded(criteria: Sequence[Mapping[str, Any]], tools: Sequence[str]) -> List[Callable[[Mapping[str, Any]], bool]]:
    """The checks at least one criterion must go on making: each required tool, the outcome and the patient state."""
    guards: List[Callable[[Mapping[str, Any]], bool]] = [
        lambda one, tool=tool: tool.lower() in f"{one.get('title', '')} {one['match_criteria']}".lower()
        for tool in tools]
    guards += [lambda one, category=category: one.get("category") == category
               for category in (_EXPECTED_OUTCOME, _PATIENT_STATE)]
    return [guard for guard in guards if any(guard(one) for one in criteria)]


def without_the_pruned(rubric: Rubric, drops: Sequence[Mapping[str, str]], tools: Sequence[str]
                       ) -> Tuple[Rubric, Dict[str, int]]:
    """A rubric without the criteria an editor named, as far as those choices are safe to follow.

    A drop is ignored where it names an unknown id or reason, where the criterion meant to stand in its place is
    missing or has itself been dropped, where it names one that is standing in another's place, or where it is the
    last one checking a required tool, the outcome or the patient state. A side the editor named nearly all of is left whole.

    Args:
        rubric: The joined criteria per side.
        drops: The editor's choices: `id`, `reason` and `kept`.
        tools: The tools the segment requires.

    Returns:
        The rubric that stays, and how many criteria were removed for each reason.
    """
    held = {side: list(rubric.get(side, ())) for side in SIDES}
    removed: Dict[str, int] = {}
    guards = _guarded(held[AI_AGENT], tools)
    keepers: Set[str] = set()
    named = {drop.get("id") for drop in drops}
    listed = {side for side in SIDES
              if len(named & {one["id"] for one in held[side]}) > MOST_OF_A_SIDE_AN_EDITOR_MAY_NAME * len(held[side])}
    for drop in drops:
        side = next((side for side in SIDES if any(one["id"] == drop.get("id") for one in held[side])), None)
        if side is None or side in listed or drop["id"] in keepers or not _is_justified(drop, held[side]):
            continue
        remaining = [one for one in held[side] if one["id"] != drop["id"]]
        if side == AI_AGENT and not all(any(guard(one) for one in remaining) for guard in guards):
            continue
        held[side] = remaining
        if drop["reason"] in _REASONS_THAT_NAME_A_KEEPER:
            keepers.add(drop["kept"])
        removed[drop["reason"]] = removed.get(drop["reason"], 0) + 1
    return held, removed


def _is_justified(drop: Mapping[str, str], criteria: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a drop gives a known reason, and a keeper still on the list where its reason needs one."""
    if drop.get("reason") in _REASONS_THAT_NEED_NONE:
        return True
    return (drop.get("reason") in _REASONS_THAT_NAME_A_KEEPER and drop.get("kept") != drop.get("id")
            and any(one["id"] == drop.get("kept") for one in criteria))
