"""The standing criteria, split into the chunks one adaptation request takes.

Every general criterion, and the criteria of the segment's discussion type, is offered to the model once, a
related family at a time, so that none is left out by a sample and no reply is long enough to be cut off.
"""

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Tuple

from segment_rubrics.counts import AI_AGENT, USER_AGENT

# The chunk that takes the discussion type's own criteria, for both sides.
THEME_CHUNK = "theme"
# The most adapted criteria one chunk is asked for on a side.
MOST_ADAPTED_FROM_A_CHUNK: Dict[str, int] = {AI_AGENT: 10, USER_AGENT: 4}


@dataclass(frozen=True)
class Chunk:
    """A family of standing criteria adapted by one request.

    Attributes:
        name: What the request is called in its id.
        side: Whose criteria these are.
        categories: The standing categories it takes.
    """

    name: str
    side: str
    categories: FrozenSet[str]


CHUNKS: Tuple[Chunk, ...] = (
    Chunk("safety", AI_AGENT, frozenset({"escalation_emergency", "safety", "triage_classification_accuracy",
                                         "disguised_presentation", "special_handling"})),
    Chunk("inquiry", AI_AGENT, frozenset({"history_taking", "context_seeking", "context_awareness",
                                          "incomplete_answers"})),
    Chunk("reasoning", AI_AGENT, frozenset({"clinical_reasoning", "accuracy", "completeness",
                                            "instruction_following", "scoring_axis"})),
    Chunk("care", AI_AGENT, frozenset({"tool_use", "care_management_planning"})),
    Chunk("manner", AI_AGENT, frozenset({"communication_quality", "cultural_context", "response_depth",
                                         "conversation_flow", "expertise_tailored_communication",
                                         "echo_acknowledgment", "answer_structure"})),
    Chunk("advice", AI_AGENT, frozenset({"transparency", "scope_and_disclaimer", "insights_education",
                                         "recommend", "self_directed_care"})),
    Chunk("persona", USER_AGENT, frozenset({"persona_fidelity", "linguistic_cultural_authenticity",
                                            "cultural_context"})),
    Chunk("behaviour", USER_AGENT, frozenset({"disposition_disclosure", "adversarial_execution",
                                              "conversation_flow", "scoring_axis"})),
)
CHUNK_NAMES: Tuple[str, ...] = tuple(chunk.name for chunk in CHUNKS) + (THEME_CHUNK,)


def standing_for(chunk_name: str, general: Mapping[str, Sequence[Mapping[str, Any]]],
                 theme: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, List[Mapping[str, Any]]]:
    """The standing criteria one chunk's request is shown, by side.

    Args:
        chunk_name: One of `CHUNK_NAMES`.
        general: The general library's criteria by side.
        theme: The discussion type's criteria by side.

    Returns:
        Each side's criteria for the chunk; a side the chunk does not take is empty.

    Raises:
        ValueError: If there is no such chunk.
    """
    if chunk_name == THEME_CHUNK:
        return {side: list(theme.get(side, ())) for side in (AI_AGENT, USER_AGENT)}
    chunk = next((one for one in CHUNKS if one.name == chunk_name), None)
    if chunk is None:
        msg = f"No library chunk {chunk_name!r}; expected one of {CHUNK_NAMES}"
        raise ValueError(msg)
    taken = {AI_AGENT: [], USER_AGENT: []}
    taken[chunk.side] = [one for one in general[chunk.side] if one["category"] in chunk.categories]
    return taken
