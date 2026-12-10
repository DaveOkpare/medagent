"""Check one reply of rubrics against the segment it was written for, and keep what is usable.

Nothing is rejected for a soft rule. The size of a list, a criterion that runs long, a missing penalty or a
tool no criterion names are guards the prompt sets for the model; when one is missed it is recorded as a
warning beside the stored rubric so a reader can see it, and the rubric is stored anyway. A criterion that
cannot be used is mended where it can be (a weight whose sign disagrees with its lead-in takes the sign the
lead-in fixes) and dropped where it cannot, with a warning. A reply is rejected only when nothing usable is
left: it is not an object, names another segment, or leaves a side with no criterion.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import ValidationError

from jobs.segment_details.parse_batch_output import forward_references
from schema.rubrics import RubricCriterion
from segment_rubrics.counts import AI_AGENT, COUNTS, USER_AGENT

SIDES = (AI_AGENT, USER_AGENT)
LEAST_OF_EACH_POLARITY = {AI_AGENT: 3, USER_AGENT: 2}
ID_PATTERN = {AI_AGENT: re.compile(r"^SG-AI-[A-Z]?\d{2,3}$"), USER_AGENT: re.compile(r"^SG-UA-[A-Z]?\d{2,3}$")}
MOST_WORDS_IN_A_CRITERION = 50
PATIENT_STATE_CATEGORY = "patient_state"
_PRODUCT_LANGUAGE = re.compile(r"\b(the app|this app|an app|the platform|the service|subscription)\b", re.I)
_NEGATIVE_LEAD_INS = ("Fails to include", "Inappropriately includes")
_POSITIVE_LEAD_INS = ("Ensures that", "Includes", "Describes", "Documents", "Indicates", "Response is")
_STANDARD_LEAD_IN = re.compile(r"^(" + "|".join(re.escape(one) for one in _POSITIVE_LEAD_INS + _NEGATIVE_LEAD_INS) + r")\b")



@dataclass
class Checked:
    """What came of checking one reply.

    Attributes:
        rubrics: The usable criteria per side, or `None` when the reply is rejected.
        warnings: Soft guards the reply missed, and criteria that were mended or dropped.
        rejections: Why the reply is unusable; empty when `rubrics` is set.
    """

    rubrics: Optional[Dict[str, List[Dict[str, Any]]]] = None
    warnings: List[str] = field(default_factory=list)
    rejections: List[str] = field(default_factory=list)


def _with_a_standard_lead_in(text: str, weight: int) -> str:
    """A criterion's text opened with a lead-in the schema accepts, chosen by the sign of its weight.

    A near miss is the commonest slip of a smaller model: `Ensures the mother is told...` for `Ensures that the
    mother is told...`. That one is spelled out; any other opening gets the standard lead-in of its polarity
    in front of it, so the model's own words, and the polarity its weight gave, are kept.
    """
    if _STANDARD_LEAD_IN.match(text):
        return text
    if weight > 0 and text.startswith("Ensures "):
        return "Ensures that " + text[len("Ensures "):]
    return f"{'Inappropriately includes' if weight < 0 else 'Includes'}: {text}"


def _mended(entry: Any, warnings: List[str], side: str) -> Any:
    """A criterion mended where the schema's rules can be met without changing what it says.

    A weight whose sign disagrees with its lead-in takes the sign the lead-in fixes; a text with no standard
    lead-in is given one by the sign of its weight. Each mending of a lead-in is noted.
    """
    if not isinstance(entry, dict) or not isinstance(entry.get("weight"), int) or not entry["weight"] \
            or not isinstance(entry.get("match_criteria"), str):
        return entry
    text = _with_a_standard_lead_in(entry["match_criteria"], entry["weight"])
    if text != entry["match_criteria"]:
        warnings.append(f"{side}: gave {entry.get('id')} a standard lead-in")
    lead_in_is_negative = text.startswith(_NEGATIVE_LEAD_INS)
    weight = entry["weight"]
    if lead_in_is_negative != (weight < 0):
        weight = -abs(weight) if lead_in_is_negative else abs(weight)
    return {**entry, "match_criteria": text, "weight": weight}


def usable_criteria(side: str, entries: Any, warnings: List[str]) -> List[RubricCriterion]:
    """The criteria of one list that pass the schema, once mended; the rest are dropped with a warning.

    Args:
        side: `ai_agent` or `user_agent`.
        entries: The list as the model returned it.
        warnings: Added to for each criterion mended or dropped.
    """
    kept: List[RubricCriterion] = []
    for entry in entries if isinstance(entries, list) else []:
        try:
            criterion = RubricCriterion.model_validate(_mended(entry, warnings, side))
        except ValidationError as invalid:
            warnings.append(f"{side}: dropped {entry.get('id') if isinstance(entry, dict) else entry!r}: "
                            f"{invalid.errors()[0]['msg']}")
            continue
        if any(criterion.id == one.id for one in kept):
            warnings.append(f"{side}: dropped a second {criterion.id}")
            continue
        kept.append(criterion)
    return kept


def _soft_guards(side: str, criteria: Sequence[RubricCriterion], warnings: List[str],
                 counts: Mapping[str, Tuple[int, int]]) -> None:
    """Record each guard the list missed: size, ids, length, repeated text and the polarity mix."""
    least, most = counts[side]
    if not least <= len(criteria) <= most:
        warnings.append(f"{side} holds {len(criteria)} criteria, was asked for {least} to {most}")
    for criterion in criteria:
        if not ID_PATTERN[side].match(criterion.id):
            warnings.append(f"{side}: id {criterion.id!r} is not in the form {ID_PATTERN[side].pattern}")
        if len(criterion.match_criteria.split()) > MOST_WORDS_IN_A_CRITERION:
            warnings.append(f"{side}: {criterion.id} runs past {MOST_WORDS_IN_A_CRITERION} words")
    if len({one.match_criteria.strip().lower() for one in criteria}) != len(criteria):
        warnings.append(f"{side}: two criteria say the same thing")
    desirable = sum(one.weight > 0 for one in criteria)
    wanted = LEAST_OF_EACH_POLARITY[side]
    if desirable < wanted or len(criteria) - desirable < wanted:
        warnings.append(f"{side}: wants at least {wanted} desirable and {wanted} penalising criteria, "
                        f"got {desirable} and {len(criteria) - desirable}")


def _coverage_warnings(assistant: Sequence[RubricCriterion], segment: Mapping[str, Any]) -> List[str]:
    """Whether the assistant's list covers each decided tool, the outcome and the patient state."""
    said = [f"{one.title} {one.match_criteria}".lower() for one in assistant]
    warnings = [f"no ai_agent criterion names the required tool {tool}"
                for tool in segment.get("mandatory_tools") or [] if not any(tool.lower() in text for text in said)]
    if not any(segment["expected_outcome"].lower() in text for text in said):
        warnings.append(f"no ai_agent criterion names the outcome {segment['expected_outcome']}")
    if not any(one.category == PATIENT_STATE_CATEGORY for one in assistant):
        warnings.append("no ai_agent criterion covers the patient state")
    return warnings


def check_reply(reply: Any, segment: Mapping[str, Any], session_id: str,
                counts: Mapping[str, Tuple[int, int]] = COUNTS, whole_segment: bool = True) -> Checked:
    """Keep what is usable in one reply of rubrics, and record what it missed.

    Args:
        reply: The model's JSON object, with an `ai_agent` and a `user_agent` list.
        segment: The segment it was written for.
        session_id: The session the segment belongs to.
        counts: The (least, most) each side's list was asked for.
        whole_segment: Whether the reply is the segment's whole rubric, so the tools, the outcome and the patient state
            must all be covered; a stage's reply covers only its own part.

    Returns:
        The usable criteria and the warnings; or the reasons the reply is rejected when it is not an object
        or leaves a side with no usable criterion.
    """
    if not isinstance(reply, dict):
        return Checked(rejections=["the reply is not a JSON object"])
    checked = Checked()
    kept = {side: usable_criteria(side, reply.get(side), checked.warnings) for side in SIDES}
    checked.rejections = [f"{side} holds no usable criterion" for side in SIDES if not kept[side]]
    if checked.rejections:
        return checked
    for side in SIDES:
        _soft_guards(side, kept[side], checked.warnings, counts)
    if whole_segment:
        checked.warnings.extend(_coverage_warnings(kept[AI_AGENT], segment))
    everything = " ".join(one.match_criteria for side in SIDES for one in kept[side])
    if _PRODUCT_LANGUAGE.search(everything):
        checked.warnings.append("refers to an app, platform or service")
    checked.warnings.extend(forward_references(everything, dict(segment), session_id))
    checked.rubrics = {side: [one.model_dump() for one in kept[side]] for side in SIDES}
    return checked
