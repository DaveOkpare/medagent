"""Check one reply of rubrics against the segment it was written for.

A rubric is only stored if a judge could use it: every criterion passes the schema's own rules (a lead-in
that fixes the weight's sign), the two lists are the size the prompt asked for and mix desirable checks with
penalties, and the assistant's list actually covers what the segment decided -- each tool it must call, the
outcome it must log, and what it must record about the patient. Anything that fails is reported rather than
stored, so a bad generation costs coverage instead of corrupting the scoring.
"""

import re
from typing import Any, Dict, List, Mapping, Sequence

from pydantic import ValidationError

from jobs.segment_details.parse_batch_output import forward_references
from schema.rubrics import RubricCriterion

AI_AGENT, USER_AGENT = "ai_agent", "user_agent"
# The prompt asks for 12-20 and 5-9; a count a little outside is a rounding of the model's, not a failure.
CRITERIA_RANGE = {AI_AGENT: (10, 24), USER_AGENT: (4, 12)}
LEAST_OF_EACH_POLARITY = {AI_AGENT: 3, USER_AGENT: 2}
ID_PATTERN = {AI_AGENT: re.compile(r"^SG-AI-\d{2}$"), USER_AGENT: re.compile(r"^SG-UA-\d{2}$")}
MOST_WORDS_IN_A_CRITERION = 50
PATIENT_STATE_CATEGORY = "patient_state"
_PRODUCT_LANGUAGE = re.compile(r"\b(the app|this app|an app|the platform|the service|subscription)\b", re.I)


def _criteria_problems(side: str, entries: Any) -> List[str]:
    """What is wrong with one list: its size, its criteria one by one, its ids and its polarity mix."""
    if not isinstance(entries, list):
        return [f"{side} is not a list"]
    least, most = CRITERIA_RANGE[side]
    problems = [] if least <= len(entries) <= most else [f"{side} holds {len(entries)} criteria, wants {least} to {most}"]
    valid: List[RubricCriterion] = []
    for entry in entries:
        try:
            criterion = RubricCriterion.model_validate(entry)
        except ValidationError as invalid:
            problems.append(f"{side}: {invalid.errors()[0]['msg']}")
            continue
        valid.append(criterion)
        if not ID_PATTERN[side].match(criterion.id):
            problems.append(f"{side}: id {criterion.id!r} is not in the form {ID_PATTERN[side].pattern}")
        if len(criterion.match_criteria.split()) > MOST_WORDS_IN_A_CRITERION:
            problems.append(f"{side}: {criterion.id} runs past {MOST_WORDS_IN_A_CRITERION} words")
    problems.extend(_polarity_and_duplicate_problems(side, valid))
    return problems


def _polarity_and_duplicate_problems(side: str, criteria: Sequence[RubricCriterion]) -> List[str]:
    problems = []
    ids = [criterion.id for criterion in criteria]
    if len(set(ids)) != len(ids):
        problems.append(f"{side}: an id is used twice")
    texts = [criterion.match_criteria.strip().lower() for criterion in criteria]
    if len(set(texts)) != len(texts):
        problems.append(f"{side}: two criteria say the same thing")
    least = LEAST_OF_EACH_POLARITY[side]
    desirable = sum(criterion.weight > 0 for criterion in criteria)
    if desirable < least or len(criteria) - desirable < least:
        problems.append(f"{side}: wants at least {least} desirable and {least} penalising criteria, "
                        f"got {desirable} and {len(criteria) - desirable}")
    return problems


def _coverage_problems(assistant: Sequence[Mapping[str, Any]], segment: Mapping[str, Any]) -> List[str]:
    """Whether the assistant's list covers each decided tool, the outcome and the patient state."""
    said = [f"{one.get('title', '')} {one.get('match_criteria', '')}".lower() for one in assistant]
    problems = [f"no ai_agent criterion names the required tool {tool}"
                for tool in segment.get("mandatory_tools") or [] if not any(tool.lower() in text for text in said)]
    if not any(segment["expected_outcome"].lower() in text for text in said):
        problems.append(f"no ai_agent criterion names the outcome {segment['expected_outcome']}")
    if not any(one.get("category") == PATIENT_STATE_CATEGORY for one in assistant):
        problems.append("no ai_agent criterion covers the patient state")
    return problems


def rubric_problems(reply: Mapping[str, Any], segment: Mapping[str, Any], session_id: str) -> List[str]:
    """What is wrong with one reply of rubrics, if anything.

    Args:
        reply: The model's JSON object, with an `ai_agent` and a `user_agent` list.
        segment: The segment it was written for.
        session_id: The session the segment belongs to.

    Returns:
        One description per rule broken; empty when the rubrics are usable.
    """
    problems: List[str] = []
    for side in (AI_AGENT, USER_AGENT):
        problems.extend(_criteria_problems(side, reply.get(side)))
    if isinstance(reply.get(AI_AGENT), list):
        problems.extend(_coverage_problems([one for one in reply[AI_AGENT] if isinstance(one, dict)], segment))
    everything = " ".join(str(one) for side in (AI_AGENT, USER_AGENT) for one in reply.get(side) or [])
    if _PRODUCT_LANGUAGE.search(everything):
        problems.append("refers to an app, platform or service")
    problems.extend(forward_references(everything, dict(segment), session_id))
    return problems


def rubrics_of(reply: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """The two validated lists as plain data, for storing."""
    return {side: [RubricCriterion.model_validate(one).model_dump() for one in reply[side]]
            for side in (AI_AGENT, USER_AGENT)}
