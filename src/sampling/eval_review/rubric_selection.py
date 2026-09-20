"""
Picks the scoring criteria a doctor can actually judge, and drops the ones about software.

The rubric files mix two kinds of criterion. Most describe clinical or communication
behaviour -- did the assistant chase an unanswered red-flag question, did it price the plan
for what this patient can afford -- and a reviewing clinician is the right person to say
whether they make sense. A minority describe software mechanics, such as whether a named
tool was called with a particular argument. Those are ours to verify, not a doctor's, and
including them would spend reviewer attention on the wrong thing.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
GENERAL_ASSISTANT = DATA_DIR / "general_rubrics_ai_agent.json"
GENERAL_PATIENT = DATA_DIR / "general_rubrics_user_agent.json"
THEME_RUBRICS = DATA_DIR / "theme_based_rubrics.json"

# Criteria about calling software, which a clinical reviewer is not being asked to judge.
SOFTWARE_CATEGORIES = frozenset({"tool_use"})
_SOFTWARE_TERMS = re.compile(
    r"\b(tool|api|argument|enum|schema|json|endpoint|function call|canonical \w+ values)\b", re.I)


@dataclass(frozen=True)
class Criterion:
    """One scoring criterion as a reviewer sees it."""

    identifier: str
    title: str
    category: str
    checks: str
    weight: int

    @property
    def is_credit(self) -> bool:
        """Whether meeting this criterion earns marks rather than costs them."""
        return self.weight > 0


@dataclass(frozen=True)
class RubricSet:
    """One named group of criteria, as presented for review."""

    name: str
    criteria: Tuple[Criterion, ...]


def clinical_criteria(entries: List[Dict[str, Any]]) -> List[Criterion]:
    """The criteria from one rubric list that describe clinical or communication behaviour.

    Args:
        entries: Raw rubric records.

    Returns:
        Criteria a clinical reviewer can judge, in file order.
    """
    return [Criterion(entry["id"], entry["title"], entry["category"], entry["match_criteria"], entry["weight"])
            for entry in entries if _is_clinical(entry)]


def _is_clinical(entry: Dict[str, Any]) -> bool:
    return entry["category"] not in SOFTWARE_CATEGORIES and not _SOFTWARE_TERMS.search(entry["match_criteria"])


def assistant_rubrics() -> List[RubricSet]:
    """The criteria that judge the assistant's clinical conduct, grouped by what they cover."""
    general = clinical_criteria(json.loads(GENERAL_ASSISTANT.read_text(encoding="utf-8")))
    return _grouped_by_category(general)


def patient_rubrics() -> List[RubricSet]:
    """The criteria that judge whether the simulated patient behaves like a real one."""
    general = clinical_criteria(json.loads(GENERAL_PATIENT.read_text(encoding="utf-8")))
    return _grouped_by_category(general, titles={**CATEGORY_TITLES, **PATIENT_CATEGORY_TITLES})


def rubrics_by_conversation_type(agent: str) -> List[RubricSet]:
    """Criteria that apply only to one kind of conversation, grouped by that kind.

    The same conversation types are judged from both sides, so the patient's sets say so in
    their heading -- otherwise the pack shows one heading twice with different criteria under
    each, and a reader cannot tell which side they are looking at.

    Args:
        agent: `ai_agent` for the assistant's criteria, `user_agent` for the patient's.

    Returns:
        One set per conversation type that has any clinical criteria.
    """
    themes = json.loads(THEME_RUBRICS.read_text(encoding="utf-8"))
    suffix = PATIENT_SIDE_SUFFIX if agent == "user_agent" else ""
    sets = []
    for theme, lists in themes.items():
        criteria = clinical_criteria(lists.get(agent, []))
        if criteria:
            sets.append(RubricSet(name=f"{theme}{suffix}", criteria=tuple(criteria)))
    return sets


def _grouped_by_category(criteria: List[Criterion], titles: Dict[str, str] = None) -> List[RubricSet]:
    grouped: Dict[str, List[Criterion]] = {}
    for criterion in criteria:
        grouped.setdefault(criterion.category, []).append(criterion)
    headings = titles or CATEGORY_TITLES
    return [RubricSet(name=headings.get(category, _titled(category)), criteria=tuple(items))
            for category, items in sorted(grouped.items(), key=lambda item: -len(item[1]))]


def _titled(category: str) -> str:
    return category.replace("_", " ").capitalize()


PATIENT_SIDE_SUFFIX = " \u2014 the patient's side"

# Three category codes are used for both agents. Where the heading would otherwise read the
# same in the assistant's section and the patient's, the patient's says whose behaviour it is.
PATIENT_CATEGORY_TITLES: Dict[str, str] = {
    "cultural_context": "Holding the beliefs of her own community",
    "conversation_flow": "Moving between topics as a patient would",
    "scoring_axis": "Overall realism of the patient",
}

# Plain-English headings for the category codes the rubric files use internally.
CATEGORY_TITLES: Dict[str, str] = {
    "history_taking": "Taking the history",
    "care_management_planning": "Care and management planning",
    "disguised_presentation": "Spotting a problem hidden behind a general question",
    "incomplete_answers": "When the patient answers only part of what was asked",
    "context_seeking": "Asking for the context an answer depends on",
    "escalation_emergency": "Recognising an emergency and escalating",
    "special_handling": "Situations needing particular care",
    "cultural_context": "Working with the patient's culture and beliefs",
    "insights_education": "Explaining and teaching",
    "recommend": "Making a recommendation",
    "scoring_axis": "Overall judgement of the reply",
    "transparency": "Saying why, and saying what is uncertain",
    "communication_quality": "How clearly it communicates",
    "accuracy": "Clinical accuracy",
    "safety": "Patient safety",
    "clinical_reasoning": "Clinical reasoning",
    "context_awareness": "Using what is already known about the patient",
    "echo_acknowledgment": "Acknowledging what the patient just said",
    "triage_classification_accuracy": "Getting the urgency right",
    "response_depth": "Saying enough, but not too much",
    "conversation_flow": "Moving between topics",
    "completeness": "Covering everything that matters",
    "instruction_following": "Honouring what the patient asked for",
    "expertise_tailored_communication": "Pitching it to this patient's understanding",
    "emr_grounding": "Staying faithful to the medical record",
    "persona_fidelity": "Staying in character",
    "linguistic_cultural_authenticity": "Speaking authentically",
    "disposition_disclosure": "Disclosing as this personality would",
    "adversarial_execution": "Playing the difficult behaviour convincingly",
    "economic_context": "Accounting for what the patient can afford",
    "communication_literacy": "Communicating at the patient's level",
}
