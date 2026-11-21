"""How many criteria a segment's rubric holds.

The assistant's list has at least 30 criteria and the patient's at least 15, so a rubric looks for the
particulars of the segment in depth: each value, argument, ordering and thing withheld. The upper numbers are
soft guards the model is told, not limits anything is rejected for. How many a model writes against them is
what a pilot reads, to see whether the ceilings are about right.
"""

from typing import Dict, Tuple

AI_AGENT, USER_AGENT = "ai_agent", "user_agent"
# (least, most) criteria on each side, as the request tells the model.
COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (30, 120), USER_AGENT: (15, 35)}


def counts_sentence() -> str:
    """The sizes of the two lists, as the request tells the model."""
    (ai_least, ai_most), (user_least, user_most) = COUNTS[AI_AGENT], COUNTS[USER_AGENT]
    return (f"`ai_agent`: {ai_least} to {ai_most} criteria. `user_agent`: {user_least} to {user_most}. "
            f"Reach the least by looking harder at the brief and the record -- each value, each argument, each "
            f"ordering, each thing the patient withholds -- never by restating a criterion or the standing library. "
            f"Go past it only where the segment has more to check: every criterion must be relevant to this segment, "
            f"unique among your own, and grade exactly one thing.")
