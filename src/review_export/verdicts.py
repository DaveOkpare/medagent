"""Deterministic rubric verdicts for sample fixtures. No judge runs; a hash stands in for one.

Which criteria apply to a turn: a turn on one side (user turn -> `user_agent`, assistant turn ->
`ai_agent`) is tested by that side's criteria whose `phase` selects it, by position among that side's turns:

* `opening`: the first two turns of the side.
* `close`: the last two.
* `history`: turns in the 10% to 60% span of the side's turns.
* `advice`: turns in the 40% to 90% span.
* `record`: assistant turns that carry a tool call.
* `manner`: every turn of the side.

A criterion in the `tool_use` category also needs a tool call on the turn, and is narrowed to the turns
that call a tool the criterion's own text names when there are any. At most 12 verdicts are kept per
turn, those with the highest absolute weight.

Whether a criterion is met: a stable hash of the criterion id and the turn index. A criterion with a
positive weight is met about 80% of the time, a penalty (negative weight) about 10%, so the same input
always gives the same record.
"""

import hashlib
from dataclasses import dataclass

from review_export.rubrics import RUBRIC_SIDES

SIDE_BY_ROLE = {"user": "user_agent", "assistant": "ai_agent"}
TOOL_USE_CATEGORY = "tool_use"
OPENING_TURN_COUNT = 2
CLOSE_TURN_COUNT = 2
HISTORY_SPAN = (0.10, 0.60)
ADVICE_SPAN = (0.40, 0.90)
MAX_VERDICTS_PER_TURN = 12
HASH_BUCKET_COUNT = 100
REWARD_MET_PERCENT = 80
PENALTY_MET_PERCENT = 10
SCORE_DECIMAL_PLACES = 2


@dataclass(frozen=True)
class TurnView:
    """What the phase rules need to know about one turn.

    Attributes:
        role: `user` or `assistant`.
        position: The turn's place among the turns of its own side, from 0.
        side_total: How many turns that side has.
        tool_names: The tools the turn called.
    """

    role: str
    position: int
    side_total: int
    tool_names: tuple[str, ...]

    @property
    def side_fraction(self) -> float:
        """How far through its side's turns this one is."""
        return self.position / self.side_total

    @property
    def has_tool_calls(self) -> bool:
        """Whether the turn called any tool."""
        return bool(self.tool_names)


def turn_views(turns: list[dict]) -> list[TurnView]:
    """A view of each turn, with its position among its own side's turns.

    Args:
        turns: Dialogue turns, each with a `role` and, for the assistant, optional `tool_calls`.

    Returns:
        One view per turn, in order.
    """
    totals = {role: sum(turn["role"] == role for turn in turns) for role in SIDE_BY_ROLE}
    seen = dict.fromkeys(SIDE_BY_ROLE, 0)
    views = []
    for turn in turns:
        role = turn["role"]
        names = tuple(call["name"] for call in turn.get("tool_calls") or [])
        views.append(TurnView(role, seen[role], totals[role], names))
        seen[role] += 1
    return views


def phase_selects(phase: str, view: TurnView) -> bool:
    """Whether a criterion's phase picks this turn.

    Args:
        phase: The criterion's phase.
        view: The turn.

    Returns:
        `False` for a phase that is not one of the six.
    """
    fraction = view.side_fraction
    if phase == "opening":
        return view.position < OPENING_TURN_COUNT
    if phase == "close":
        return view.position >= view.side_total - CLOSE_TURN_COUNT
    if phase == "history":
        return HISTORY_SPAN[0] <= fraction < HISTORY_SPAN[1]
    if phase == "advice":
        return ADVICE_SPAN[0] <= fraction < ADVICE_SPAN[1]
    if phase == "record":
        return view.role == "assistant" and view.has_tool_calls
    return phase == "manner"


def applicable_turn_indices(criterion: dict, side: str, views: list[TurnView]) -> list[int]:
    """The turns a criterion is tested on.

    Args:
        criterion: The criterion.
        side: `ai_agent` or `user_agent`, the side whose list holds it.
        views: Every turn of the dialogue.

    Returns:
        Indices into `views`.
    """
    chosen = [
        index for index, view in enumerate(views)
        if SIDE_BY_ROLE[view.role] == side and phase_selects(criterion["phase"], view)
    ]
    if criterion["category"] != TOOL_USE_CATEGORY:
        return chosen
    with_tools = [index for index in chosen if views[index].has_tool_calls]
    named = [index for index in with_tools if _names_a_tool(criterion, views[index])]
    return named or with_tools


def criteria_per_turn(rubric: dict, views: list[TurnView]) -> list[list[dict]]:
    """For each turn, the criteria that apply to it, capped to the heaviest.

    Args:
        rubric: Both sides' criteria.
        views: Every turn of the dialogue.

    Returns:
        One list per turn.
    """
    per_turn: list[list[dict]] = [[] for _ in views]
    for side in RUBRIC_SIDES:
        for criterion in rubric.get(side, []):
            for index in applicable_turn_indices(criterion, side, views):
                per_turn[index].append(criterion)
    return [_heaviest(criteria) for criteria in per_turn]


def is_met(criterion: dict, seed: str) -> bool:
    """Whether the stand-in judge finds a criterion met.

    Args:
        criterion: The criterion; its weight picks the rate.
        seed: What the decision is stable for, usually the turn index.

    Returns:
        The same answer every time for the same criterion and seed.
    """
    digest = hashlib.sha256(f"{criterion['id']}:{seed}".encode()).digest()
    bucket = int.from_bytes(digest[:8]) % HASH_BUCKET_COUNT
    rate = PENALTY_MET_PERCENT if criterion["weight"] < 0 else REWARD_MET_PERCENT
    return bucket < rate


def verdict_of(criterion: dict, met: bool) -> dict:
    """The verdict on one criterion.

    Args:
        criterion: The criterion judged.
        met: Whether it was met.

    Returns:
        `{criterion_id, met, weight, reason}`.
    """
    label = "Shown" if met else "Not shown"
    return {
        "criterion_id": criterion["id"],
        "met": met,
        "weight": criterion["weight"],
        "reason": f"{label}: {criterion['title']}.",
    }


def verdicts_for(criteria: list[dict], seed: str) -> list[dict]:
    """Verdicts on a turn's criteria.

    Args:
        criteria: The criteria that apply.
        seed: See `is_met`.

    Returns:
        One verdict per criterion, in order.
    """
    return [verdict_of(criterion, is_met(criterion, seed)) for criterion in criteria]


def score_of(verdicts: list[dict]) -> float | None:
    """A turn's score: met weight over the positive weight that applied, within 0 and 1.

    Args:
        verdicts: The turn's verdicts.

    Returns:
        `None` when no applicable criterion has a positive weight.
    """
    possible = sum(verdict["weight"] for verdict in verdicts if verdict["weight"] > 0)
    if possible == 0:
        return None
    earned = sum(verdict["weight"] for verdict in verdicts if verdict["met"])
    return round(min(max(earned / possible, 0.0), 1.0), SCORE_DECIMAL_PLACES)


def degraded_below(criteria: list[dict], verdicts: list[dict], ceiling: float | None) -> list[dict]:
    """Verdicts with the heaviest met rewards withdrawn until the score is under a ceiling.

    Args:
        criteria: The criteria judged, in the verdicts' order.
        verdicts: Verdicts on them.
        ceiling: The score to get under; `None` leaves the verdicts as they are.

    Returns:
        New verdicts; the score is under the ceiling unless every reward is already withdrawn.
    """
    if ceiling is None:
        return verdicts
    result = list(verdicts)
    heaviest_first = sorted(range(len(result)), key=lambda at: -result[at]["weight"])
    for at in heaviest_first:
        score = score_of(result)
        if score is None or score < ceiling:
            break
        if result[at]["met"] and result[at]["weight"] > 0:
            result[at] = verdict_of(criteria[at], False)
    return result


def _heaviest(criteria: list[dict]) -> list[dict]:
    """The criteria with the highest absolute weight, up to the per-turn cap."""
    ranked = sorted(criteria, key=lambda criterion: (-abs(criterion["weight"]), criterion["id"]))
    return ranked[:MAX_VERDICTS_PER_TURN]


def _names_a_tool(criterion: dict, view: TurnView) -> bool:
    """Whether the criterion's text names a tool the turn called."""
    text = f"{criterion['title']} {criterion['match_criteria']}"
    return any(name in text for name in view.tool_names)
