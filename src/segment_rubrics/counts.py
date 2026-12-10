"""How a segment's rubric is divided into stages, and how many criteria each part holds.

A rubric is written in two kinds of request. The conversation stages write what is particular to the segment,
each owning its own checks so that no two write the same one. The adaptation requests then take the standing
library and say what each of its criteria means for this segment (`segment_rubrics.library`). The numbers are
soft guards the model is told, not limits anything is rejected for.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

AI_AGENT, USER_AGENT = "ai_agent", "user_agent"
# (least, most) criteria on each side, as a single request for a whole segment is told.
COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (30, 120), USER_AGENT: (15, 35)}
# (least, most) criteria on each side of a finished rubric, once the library is adapted into it.
FINAL_COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (30, 120), USER_AGENT: (15, 50)}
# (least, most) criteria on each side from one conversation stage.
PASS_COUNTS: Dict[str, Tuple[int, int]] = {AI_AGENT: (6, 12), USER_AGENT: (3, 5)}
# The stage of a criterion that holds across the whole chat, which only the adaptation of the library writes.
MANNER = "manner"


@dataclass(frozen=True)
class Phase:
    """One stage of a segment's conversation.

    Attributes:
        code: One letter, used in the ids of the criteria of this stage.
        name: What the stage is called in a criterion's `phase`.
        covers: What happens in it, as the request tells the model.
        owns: The checks only this stage writes.
    """

    code: str
    name: str
    covers: str
    owns: str


PHASES: Tuple[Phase, ...] = (
    Phase("O", "opening", "how the chat starts, until the assistant knows who is typing and what is wanted",
          "who is typing and about whom, and how the assistant takes the first message; for the patient, how it "
          "opens and what it leads with"),
    Phase("H", "history", "the questions asked and what they draw out",
          "what must be asked or screened for in this person, and what an answer should make the assistant infer; "
          "for the patient, what it volunteers, withholds and reveals only when asked"),
    Phase("R", "record", "every tool call and what comes back from it",
          "every tool the segment requires or forbids: that it is called, with which values and from where, after "
          "what has been established, in what order, how its result is used and what the assistant does where the "
          "record and the patient disagree; identity verification, availability, booking and dispatch calls, and the image tool where a photo is offered"),
    Phase("A", "advice", "what the assistant says: the explanation, the answer, the escalation instruction",
          "the clinical content against this person's recorded values, medicines and constraints, the instruction "
          "given for the outcome, and how the adversarial thread is met; for the patient, how its objections and "
          "the adversarial thread show"),
    Phase("C", "close", "how the segment ends",
          "the outcome and triage category logged, named exactly (one criterion only), what must be recorded in "
          "the patient's state naming the fields, the next step and safety net; for the patient, how it ends"),
)
PHASE_CODES: Dict[str, str] = {**{phase.name: phase.code for phase in PHASES}, MANNER: "M"}


def counts_sentence() -> str:
    """What a single request for a whole segment is asked for: the sizes and what the lists must cover."""
    (ai_least, ai_most), (user_least, user_most) = COUNTS[AI_AGENT], COUNTS[USER_AGENT]
    owned = " ".join(f"{phase.name.title()}: {phase.owns}." for phase in PHASES)
    return (f"`ai_agent`: {ai_least} to {ai_most} criteria. `user_agent`: {user_least} to {user_most}. "
            f"Cover, once each: {owned} Reach the least by looking harder at the brief and the record, never by "
            f"restating a criterion. Give each a `when`: what has to have happened for it to apply, or an empty "
            f"string if it always does. Every criterion must be relevant to this segment, unique among your own, and "
            f"grade exactly one thing.")


def pass_sentence(phase: Phase) -> str:
    """What one conversation stage's request is asked for: what it covers, what only it writes, and its sizes."""
    (ai_least, ai_most), (user_least, user_most) = PASS_COUNTS[AI_AGENT], PASS_COUNTS[USER_AGENT]
    return (f"Write only the criteria of the {phase.name} stage, which covers {phase.covers}. This stage alone "
            f"writes: {phase.owns}. Other requests write the other stages and one more adapts the general manner "
            f"criteria, so write nothing that belongs to them. `ai_agent`: {ai_least} to {ai_most} criteria. "
            f"`user_agent`: {user_least} to {user_most}. Fewer sharp ones beat more weak ones. Give each a `when`: "
            f"what has to have happened for it to apply, or an empty string if it always does. Open every "
            f"`match_criteria` with one of the lead-ins, such as `Ensures that` or `Inappropriately includes`.")
