"""
How long a conversation runs, given who is having it and on what phone.

Session length was drawn independently of the persona, so a patient on a shared handset with
very limited data and a terse SMS register got the same 56-turn conversation as a salaried user
on reliable data: the medians differ by two turns across every chat style, and the most
data-constrained group is the longest of all. Nothing in the corpus made length a consequence
of anything.

The multiplier below makes it one. It is deliberately narrow -- bounded, and normalised so the
corpus keeps its overall size -- because these sessions are an evaluation benchmark and the
total token budget has to stay where it is. What changes is the distribution: a garrulous
over-explainer on reliable data now runs visibly longer than a terse, cost-conscious one.
"""

from typing import Any, Dict, List, Sequence, Tuple

# How far a single session may move from the corpus mean, once every factor is combined.
MULTIPLIER_BOUNDS: Tuple[float, float] = (0.72, 1.32)
MINIMUM_SEGMENT_TURNS = 6

_BY_CHAT_STYLE: Dict[str, float] = {
    "Terse/SMS-style": 0.80,
    "Fragmented/low-confidence typing": 0.94,
    "WhatsApp-casual": 1.00,
    "Formal/measured": 1.02,
    "Voice-to-text/run-on": 1.08,
    "Garrulous/over-explaining": 1.28,
}
_BY_DISPOSITION: Dict[str, float] = {
    "Impatient": 0.84,
    "Apathetic": 0.86,
    "Aggressive / Demanding": 0.92,
    "Cooperative": 1.00,
    "Calm": 1.00,
    "Terrified of Financial Cost": 1.04,
    "Skeptical / Distrustful": 1.10,
    "Anxious": 1.12,
    "Doubtful / Overly Cautious (keeps questioning instead of acting)": 1.18,
}
_BY_CONNECTIVITY: Dict[str, float] = {
    "Reliable": 1.04,
    "Intermittent": 0.98,
    "Very Limited / Data-Constrained": 0.88,
}
_COST_SENSITIVE_MULTIPLIER = 0.92


def raw_multiplier(patient: Dict[str, Any], linguistic_profile: Dict[str, Any]) -> float:
    """How much longer or shorter this person's conversations run, before normalisation.

    Args:
        patient: One `PatientBiodata` record.
        linguistic_profile: The session seed's linguistic profile.

    Returns:
        A multiplier around 1.0.
    """
    digital_access = (patient.get("sociocultural") or {}).get("digital_access") or {}
    multiplier = (_BY_CHAT_STYLE.get(str(linguistic_profile.get("chat_style", "")), 1.0)
                  * _BY_DISPOSITION.get(str(patient.get("disposition", "")), 1.0)
                  * _BY_CONNECTIVITY.get(str(digital_access.get("connectivity_quality", "")), 1.0))
    if digital_access.get("data_cost_sensitivity"):
        multiplier *= _COST_SENSITIVE_MULTIPLIER
    return multiplier


def normalised(multiplier: float, corpus_mean: float) -> float:
    """The multiplier scaled so the corpus keeps its total length, and bounded.

    Args:
        multiplier: One session's raw multiplier.
        corpus_mean: The mean raw multiplier across the cohort.

    Returns:
        The multiplier to apply.
    """
    low, high = MULTIPLIER_BOUNDS
    return min(high, max(low, multiplier / corpus_mean if corpus_mean else 1.0))


def rescaled_turns(turns: int, multiplier: float) -> int:
    """One segment's turn count at this session's length.

    Args:
        turns: The turn count as planned.
        multiplier: The session's normalised multiplier.

    Returns:
        The rescaled count, never below the floor a segment needs to happen at all.
    """
    return max(MINIMUM_SEGMENT_TURNS, round(turns * multiplier))


def session_turns(planned: Sequence[int], multiplier: float, bounds: Tuple[int, int]) -> List[int]:
    """A session's segment turn counts, rescaled and kept inside the schema's session bounds.

    A session's `total_turns` is a validated field, so the multiplier decides the shape of the
    session and the bounds decide its size: segments are scaled together, then the whole session
    is nudged back inside the permitted range rather than each segment being clipped alone.

    Args:
        planned: Each segment's turn count as first planned.
        multiplier: The session's normalised multiplier.
        bounds: The schema's (minimum, maximum) for a session's total.

    Returns:
        One rescaled count per segment.
    """
    if not planned:
        return []
    minimum, maximum = bounds
    floor = MINIMUM_SEGMENT_TURNS * len(planned)
    target = min(max(round(sum(planned) * multiplier), max(minimum, floor)), maximum)
    scaled = [rescaled_turns(turns, multiplier) for turns in planned]
    return _nudged(scaled, target)


def _nudged(turns: List[int], target: int) -> List[int]:
    """The same counts, summing to `target`, with the change spread over the longest segments."""
    order = sorted(range(len(turns)), key=lambda index: -turns[index])
    while sum(turns) != target:
        step = 1 if sum(turns) < target else -1
        moved = False
        for index in order:
            if step < 0 and turns[index] <= MINIMUM_SEGMENT_TURNS:
                continue
            turns[index] += step
            moved = True
            if sum(turns) == target:
                break
        if not moved:
            break
    return turns


# What the brief tells the user-agent about register and length.
_LENGTH_NOTE = ("Length and register: {style_note}, so this exchange should run to roughly {turns} turns "
                "rather than settling into a long, even back-and-forth.")
_STYLE_NOTES: Dict[str, str] = {
    "Terse/SMS-style": "they type in short SMS-style bursts and stop as soon as they have what they came for",
    "Fragmented/low-confidence typing": "they type in fragments and often send the second half of a thought separately",
    "WhatsApp-casual": "they write the way they would on WhatsApp, in short easy messages",
    "Formal/measured": "they write in full, measured sentences and expect the same back",
    "Voice-to-text/run-on": "they dictate, so messages arrive long and unpunctuated",
    "Garrulous/over-explaining": "they over-explain, circling the same point from several directions before asking it",
}


def length_note(linguistic_profile: Dict[str, Any], total_turns: int) -> str:
    """The sentence a brief carries about how long this conversation should run.

    Args:
        linguistic_profile: The session seed's linguistic profile.
        total_turns: The session's rescaled total.

    Returns:
        One sentence for the segment brief.
    """
    style = str(linguistic_profile.get("chat_style", ""))
    return _LENGTH_NOTE.format(style_note=_STYLE_NOTES.get(style, "they write the way this persona would"),
                               turns=total_turns)
