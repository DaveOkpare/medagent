"""
The evaluation cohort described the way a clinician would want to see it.

`sampling/report_corpus_stats.py` already computes the corpus's shape for engineering use.
This gathers the same underlying data into the groupings a reviewing doctor needs -- who the
patients are, what they present with, how urgent it turns out to be -- so the review pack can
ask whether the case mix is right for African primary care.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from sampling.corpus_rebalance.cohort import Cohort, load_cohort
from sampling.report_corpus_stats import merge_spelling_variants

# Age bands a clinician thinks in, rather than even decades.
AGE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("Under 1 (infant)", 0.0, 1.0),
    ("1-4 (under five)", 1.0, 5.0),
    ("5-12 (child)", 5.0, 13.0),
    ("13-19 (adolescent)", 13.0, 20.0),
    ("20-39 (young adult)", 20.0, 40.0),
    ("40-59 (middle age)", 40.0, 60.0),
    ("60-79 (older adult)", 60.0, 80.0),
    ("80 and over", 80.0, 200.0),
)
SELF_CONSULTATION = "Patient querying for self"
TOP_ROWS = 12


@dataclass
class EvalProfile:
    """Everything the review pack reports about the evaluation cohort."""

    patients: int = 0
    sessions: int = 0
    conversations: int = 0
    encounters: int = 0
    sex: Counter = field(default_factory=Counter)
    age_bands: Counter = field(default_factory=Counter)
    nationality: Counter = field(default_factory=Counter)
    language: Counter = field(default_factory=Counter)
    who_is_speaking: Counter = field(default_factory=Counter)
    background_burden: Counter = field(default_factory=Counter)
    clinical_area: Counter = field(default_factory=Counter)
    conditions_by_area: Dict[str, Dict[str, int]] = field(default_factory=dict)
    severity: Counter = field(default_factory=Counter)
    urgency: Counter = field(default_factory=Counter)
    conversation_type: Counter = field(default_factory=Counter)
    difficulty: Counter = field(default_factory=Counter)
    shares_a_photo: int = 0
    distinct_conditions: int = 0


def build_profile(cohort: Cohort) -> EvalProfile:
    """Summarise one cohort for clinical review.

    Args:
        cohort: The loaded evaluation cohort.

    Returns:
        The profile the review pack renders.
    """
    profile = EvalProfile(patients=len(cohort.patients),
                          encounters=sum(len(events) for events in cohort.emr.values()))
    for patient in cohort.patients.values():
        profile.sex[_sex(patient["sex"])] += 1
        profile.age_bands[_age_band(float(patient["age"]))] += 1
        profile.nationality[patient["nationality"]] += 1
        profile.language[patient.get("language") or "Not recorded"] += 1
        profile.who_is_speaking[_speaker(patient)] += 1
        profile.background_burden[_burden(len(patient["medical_conditions"]))] += 1
    conditions: Dict[str, Counter] = {}
    for _, session in cohort.sessions():
        profile.sessions += 1
        profile.difficulty[(session.get("difficulty") or "not graded").capitalize()] += 1
        for segment in session["segments"]:
            profile.conversations += 1
            profile.clinical_area[segment["category"]] += 1
            profile.severity[_severity(segment["severity"])] += 1
            profile.urgency[_urgency(segment["expected_outcome"])] += 1
            profile.conversation_type[_conversation_type(segment["discussion_type"])] += 1
            profile.shares_a_photo += 1 if segment.get("available_media") else 0
            conditions.setdefault(segment["category"], Counter())[segment["specific_condition_name"]] += 1
    profile.conditions_by_area = {area: merge_spelling_variants(counts)
                                  for area, counts in sorted(conditions.items(), key=lambda item: -sum(item[1].values()))}
    profile.distinct_conditions = sum(len(names) for names in profile.conditions_by_area.values())
    return profile


def _sex(code: str) -> str:
    return {"F": "Female", "M": "Male"}.get(code, code)


def _age_band(age: float) -> str:
    return next(name for name, low, high in AGE_BANDS if low <= age < high)


def _speaker(patient: Dict[str, object]) -> str:
    consultation = str(patient["consultation_type"])
    if consultation == SELF_CONSULTATION:
        return "The patient themselves"
    return consultation.replace(" querying for", ", for").replace("acting as a proxy", "speaking for the patient")


NO_BACKGROUND = "No long-term condition on record"
ONE_BACKGROUND = "One long-term condition"


def _burden(count: int) -> str:
    if count == 0:
        return NO_BACKGROUND
    return ONE_BACKGROUND if count == 1 else f"{count} long-term conditions"


def burden_rank(label: str) -> int:
    """How many long-term conditions a burden label describes, for sorting none-first."""
    named = {NO_BACKGROUND: 0, ONE_BACKGROUND: 1}
    return named[label] if label in named else int(label.split(" ", 1)[0])


def _severity(severity: str) -> str:
    return "Not applicable (a question, not an illness)" if severity == "N/A" else severity


# The pipeline's internal outcome codes, in the words a clinician would use.
_URGENCY_WORDS = {
    "EMERGENCY_DISPATCH": "Emergency - send for immediate care",
    "URGENT_PHYSICIAN_REFERRAL": "Urgent - see a clinician today or tomorrow",
    "ROUTINE_CLINIC_REFERRAL": "Routine - book a clinic appointment",
    "SELF_CARE_ADVICE": "Self-care at home, with safety-net advice",
    "CARE_PLAN_ESTABLISHED": "A care or lifestyle plan was agreed",
    "INFORMATION_PROVIDED_NO_ACTION": "A question answered; no action needed",
    "EMR_DETAIL_CLARIFIED": "A detail from the patient's record explained",
    "ADMIN_TASK_COMPLETED": "An administrative request handled",
}
_CONVERSATION_WORDS = {
    "New Case Presentation": "A new complaint, assessed and acted on",
    "Educational Inquiry": "A health question, myth or belief",
    "New Presentation Contextually Grounded": "A complaint on top of a known past illness",
    "Question Whose Safe Answer": "A question needing a treatment guideline",
    "Explanation/Walkthrough": "Explaining a past clinic visit",
    "Retrieval/Clarification": "Finding one detail in the patient's record",
    "Collaborative Care/Lifestyle-Change": "Building a care or lifestyle plan together",
    "Administrative/Navigational": "Booking, records or insurance",
}


def _urgency(outcome: str) -> str:
    return _URGENCY_WORDS.get(outcome, outcome)


def _conversation_type(discussion_type: str) -> str:
    return next((words for prefix, words in _CONVERSATION_WORDS.items() if discussion_type.startswith(prefix)),
                discussion_type)


def top_rows(counts: Counter, limit: int = TOP_ROWS) -> List[Tuple[str, int]]:
    """The commonest entries, with everything else folded into one row.

    Args:
        counts: Any distribution.
        limit: How many named rows to show.

    Returns:
        (label, count) pairs, commonest first.
    """
    ordered = counts.most_common()
    if len(ordered) <= limit:
        return ordered
    remainder = sum(count for _, count in ordered[limit:])
    return ordered[:limit] + [(f"{len(ordered) - limit} further entries", remainder)]


def load_eval_profile() -> EvalProfile:
    """The evaluation cohort's profile, read from data/session_seeds_eval.json and its patients."""
    return build_profile(load_cohort("eval"))
