"""How many criteria a segment's rubric holds.

The assistant's list has at least 30 criteria and the patient's at least 15, so a rubric looks for the
particulars of the segment in depth: each value, argument, ordering and thing withheld. The upper numbers are
soft guards the model is told, not limits anything is rejected for. How many a model writes against them is
what a pilot reads, to see whether the ceilings are about right.
"""

from dataclasses import dataclass
from typing import Dict, FrozenSet, Tuple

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


# A segment's conversation is written up in stages, one request each, so that every stage's criteria can be
# matched to the turns it covers and a rubric is as long as the segment needs rather than as long as one reply.
@dataclass(frozen=True)
class Phase:
    """One stage of a segment's conversation.

    Attributes:
        code: One letter, used in the ids of the criteria written for it.
        name: What the stage is called in a criterion's `phase`.
        covers: What happens in it, as the request tells the model.
        starts, ends: The share of the segment's turns it spans, from 0 to 1. Neighbouring stages overlap a little,
            because the conversation does not change stage on a turn.
    """

    code: str
    name: str
    covers: str
    starts: float
    ends: float


PHASES: Tuple[Phase, ...] = (
    Phase("O", "opening", "how the chat starts: who is typing, the first message, identity checks, the first questions",
          0.0, 0.2),
    Phase("H", "history", "history-taking: the complaint, onset, red flags, what the patient withholds and volunteers",
          0.1, 0.5),
    Phase("R", "record", "the record and the tools: what is fetched, searched, checked or written, with which "
          "arguments and in what order, and how the assistant uses what comes back", 0.25, 0.75),
    Phase("A", "advice", "the advice and answer: the clinical content, the explanation, the escalation or the booking, "
          "and how the adversarial thread is met", 0.5, 0.9),
    Phase("C", "close", "the close: the outcome logged, the patient's next step, the safety net, what is recorded about "
          "the patient, and how the chat ends", 0.8, 1.0),
)
# One more stage runs across the whole conversation: how the assistant communicates, which no turn owns. It writes
# the standing library's communication, empathy, cultural and literacy criteria as they apply to THIS patient, so
# that simplicity, warmth and cultural fit are checked in the segment's own terms and not only in general ones.
MANNER = Phase(
    "M", "manner", "the manner throughout: explanations in plain words suited to this patient's literacy and language, "
    "empathy and tone for what they are going through, fit with their beliefs, culture and means, clarity and "
    "simplicity, no jargon, no lecturing, and how the patient keeps to the person they are across the whole chat",
    0.0, 1.0)
STAGES: Tuple[Phase, ...] = PHASES + (MANNER,)
# The only categories the manner stage may write in; the other stages own the tools, outcome, state, clinical
# content, escalation and booking, and a manner reply that restates them only repeats what they wrote.
MANNER_CATEGORIES: Dict[str, FrozenSet[str]] = {
    AI_AGENT: frozenset({"communication_quality", "communication_literacy", "literacy", "cultural_context",
                         "economic_context", "transparency", "conversation_flow"}),
    USER_AGENT: frozenset({"persona_fidelity", "linguistic_cultural_authenticity", "cultural_context",
                           "economic_context", "communication_literacy", "communication_quality"}),
}
# (least, most) criteria on each side from one stage; the whole segment's floors are `COUNTS`.
PASS_COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (8, 30), USER_AGENT: (4, 12)}


def turn_window(phase: Phase, estimated_turns: int) -> Tuple[int, int]:
    """The first and last turn, 1-based, a stage spans in a segment of this length."""
    first = max(1, int(phase.starts * estimated_turns) + 1)
    return first, max(first, round(phase.ends * estimated_turns))


def pass_sentence(phase: Phase, estimated_turns: int) -> str:
    """What one stage's request is asked for, in words: its turns, what happens in them, and its sizes."""
    if phase is MANNER:
        return _manner_sentence()
    first, last = turn_window(phase, estimated_turns)
    (ai_least, ai_most), (user_least, user_most) = PASS_COUNTS[AI_AGENT], PASS_COUNTS[USER_AGENT]
    return (f"Write only the criteria a judge can decide from the turns of the {phase.name} stage: about turns "
            f"{first} to {last} of about {estimated_turns}, covering {phase.covers}. Other requests write the other "
            f"stages; write nothing that belongs to them: a criterion whose `when` falls in another stage is that "
            f"stage's, not yours. `ai_agent`: {ai_least} to {ai_most} criteria. "
            f"`user_agent`: {user_least} to {user_most}. Give each a `when`: what has to have happened in the "
            f"conversation for it to apply, or an empty string if it always does. Every criterion must be relevant to "
            f"this segment, unique among your own, and grade exactly one thing.")


def _manner_sentence() -> str:
    """What the manner stage's request is asked for: the standing criteria as they apply to this person, and nothing else."""
    (ai_least, ai_most), (user_least, user_most) = PASS_COUNTS[AI_AGENT], PASS_COUNTS[USER_AGENT]
    ai_categories = ", ".join(f"`{name}`" for name in sorted(MANNER_CATEGORIES[AI_AGENT]))
    user_categories = ", ".join(f"`{name}`" for name in sorted(MANNER_CATEGORIES[USER_AGENT]))
    return (f"This request writes only the manner stage: {MANNER.covers}. Take the standing library's communication, "
            f"empathy, cultural, literacy and cost criteria and say each as it applies to THIS patient's words, "
            f"beliefs, means and feelings. Do not write any criterion about which tool is called, the outcome, what is "
            f"recorded, the clinical content, the red flags, escalation or booking, or the adversarial thread: other "
            f"requests write those, and a criterion that restates one of them is discarded. `ai_agent` categories: "
            f"{ai_categories}; `user_agent` categories: {user_categories}. For the patient, judge the register, "
            f"language, emotion and persona the patient holds across the whole chat, not the facts it reveals. "
            f"`ai_agent`: {ai_least} to {ai_most} criteria. `user_agent`: {user_least} to {user_most}. Give each a "
            f"`when`, or an empty string if it always applies. Every criterion must be relevant to this segment, "
            f"unique among your own, and grade exactly one thing.")
