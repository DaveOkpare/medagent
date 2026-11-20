"""How many criteria a segment's rubric holds, which scales with how much the segment decided.

A segment with four or more required tools, an escalation, a linked visit or a scripted booking has many
particular things to check; a short, tool-light question has few, and thirty criteria for it would be padding.
So the floor is 30 criteria in all for a complex segment and 20 for the rest, and the ceiling is 60 for a
complex one and 40 for the rest, split between the assistant and the patient.
"""

from typing import Any, Dict, Mapping, Tuple

AI_AGENT, USER_AGENT = "ai_agent", "user_agent"
MANY_TOOLS = 4
# (least, most) criteria on each side. Complex: 30 to 60 in all. Simple: 20 to 40 in all.
COMPLEX_COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (20, 42), USER_AGENT: (10, 18)}
SIMPLE_COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (14, 30), USER_AGENT: (6, 10)}
# A count a little outside its range is a rounding of the model's, not padding or thinness.
COUNT_LEEWAY = 0.1


def is_complex(segment: Mapping[str, Any]) -> bool:
    """Whether the segment has enough decided detail to carry the larger rubric.

    Args:
        segment: The segment.

    Returns:
        `True` for four or more required tools, an escalation, a linked visit or a scripted booking.
    """
    return bool(len(segment.get("mandatory_tools") or []) >= MANY_TOOLS or segment.get("emergency_escalation")
                or segment.get("linked_emr_event_indices") or segment.get("appointment_booking"))


def counts_for(segment: Mapping[str, Any]) -> Dict[str, Tuple[int, int]]:
    """The (least, most) criteria each side's list holds for this segment."""
    return COMPLEX_COUNTS if is_complex(segment) else SIMPLE_COUNTS


def counts_sentence(segment: Mapping[str, Any]) -> str:
    """The sizes of the two lists, as the request tells the model."""
    counts = counts_for(segment)
    (ai_least, ai_most), (user_least, user_most) = counts[AI_AGENT], counts[USER_AGENT]
    return (f"`ai_agent`: {ai_least} to {ai_most} criteria. `user_agent`: {user_least} to {user_most}. "
            f"Reach the least by looking harder at the brief and the record -- each value, each argument, each "
            f"ordering, each thing the patient withholds -- never by restating a criterion or the standing library.")


def allowed_range(segment: Mapping[str, Any], side: str) -> Tuple[int, int]:
    """The smallest and largest list the validator accepts for a side, the leeway included."""
    least, most = counts_for(segment)[side]
    return int(least * (1 - COUNT_LEEWAY)), int(most * (1 + COUNT_LEEWAY))
