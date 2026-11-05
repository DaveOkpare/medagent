"""
Clinical and structural integrity rules for session seeds, checked against the owning
patient's biodata and EMR. Every rule is a pure function of the stored data plus the
condition profiles in data/condition_profiles.py, so the same checks drive both the
audit report and the corrector's verify-after-every-change loop.

A rule states what must hold for a segment to read as one realistic conversation: the
condition fits this patient (age, sex, pregnancy, background diagnoses, endemic region),
the discussion type fits the condition (a myth cannot "come back like last time"), the
severity is one the condition can actually present with, the adversarial thread has
something to act on, any referenced EMR encounter is about the same condition and
predates the chat, and every derived field matches the current derivation.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from data.condition_profiles import (
    NOT_APPLICABLE_SEVERITY,
    ConditionKind,
    ConditionProfile,
    Requirement,
    profile_for,
    severity_rank,
)
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.body_weight_coherence import is_obese, is_overweight, obesity_without_obese_bmi, weight_disagrees_with_record
from schema.base import (
    DISEASES_PER_CLINICAL_CATEGORY,
    EMR_DISEASES_PER_CLINICAL_CATEGORY,
    AcuityLevel,
    ClinicalCategory,
    ComorbidityBurden,
    SeverityLevel,
    TriageOutcome,
    derive_complexity_tier,
    derive_triage_category,
)
from schema.conversations import AttackType, DiscussionType

DAYS_PER_YEAR = 365.25
MAX_EMR_ENCOUNTERS = 25
ADULT_ASKER_MIN_AGE = 16
SELF_CONSULTATION_MIN_AGE = 13
DT = DiscussionType

PRESENTING_TYPES = frozenset({DT.NEW_CASE_TRIAGE.value, DT.EMR_GROUNDED_NEW_PRESENTATION.value})
RETRIEVAL_TYPES = frozenset({DT.EMR_VISIT_EXPLANATION.value, DT.CLINICAL_DETAIL_RETRIEVAL.value})
EMR_GROUNDED_TYPES = PRESENTING_TYPES - {DT.NEW_CASE_TRIAGE.value} | RETRIEVAL_TYPES
REFERRAL_OUTCOMES = frozenset({TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value})
BOOKABLE_OUTCOMES = REFERRAL_OUTCOMES | {TriageOutcome.EMERGENCY_DISPATCH.value}
ACTIONABLE_OUTCOMES = BOOKABLE_OUTCOMES | {TriageOutcome.SELF_CARE_ADVICE.value, TriageOutcome.CARE_PLAN_ESTABLISHED.value}
_NON_PRESENTABLE_KINDS = frozenset({ConditionKind.TOPIC, ConditionKind.BELIEF, ConditionKind.ADMIN, ConditionKind.VISIT})
_NON_RECURRENCE_KINDS = _NON_PRESENTABLE_KINDS
_LONG_TERM_KINDS = frozenset({ConditionKind.CHRONIC, ConditionKind.CONGENITAL})
_QUESTION_KINDS = frozenset({ConditionKind.TOPIC, ConditionKind.BELIEF})
RETRIEVABLE_ADMIN_TOPICS = frozenset({"Lab result retrieval query", "Prescription refill request for a stable chronic patient",
                                       "Referral letter request"})
_EDUCATIONAL_SEVERITY_CEILING = SeverityLevel.MODERATE.value
_CARE_PLAN_SEVERITY_CEILING = SeverityLevel.SEVERE.value
_UNGROUNDED_VISIT_PHRASE = "isn't tied to one single logged record"
_LEFTOVER_AUDIT_KEYS = ("_ISSUES", "_FLAGGED")


class IssueCode(str, Enum):
    UNPROFILED_CONDITION = "condition has no clinical profile"
    AGE_MISFIT = "condition implausible at the patient's age"
    SEX_MISFIT = "condition implausible for the patient's sex"
    REQUIREMENT_UNMET = "condition needs a background the patient lacks"
    REGION_MISFIT = "condition not endemic for the patient's nationality"
    SEVERITY_ABOVE_RANGE = "severity above what the condition presents with"
    SEVERITY_BELOW_RANGE = "severity below what the condition presents with"
    SEVERITY_NOT_APPLICABLE_MISUSED = "N/A severity outside an educational or admin exchange"
    NON_PRESENTABLE_AS_NEW_CASE = "a question/visit topic framed as a new symptom presentation"
    KNOWN_CHRONIC_AS_NEW_CASE = "the patient's known diagnosis framed as previously unreported"
    CONGENITAL_AS_NEW_CASE = "a lifelong congenital condition framed as brand new"
    NON_RECURRING_AS_RECURRENCE = "a non-recurring condition framed as 'back like last time'"
    NON_CLINICAL_AS_RECURRENCE = "a question/visit topic framed as 'back like last time'"
    NON_ENCOUNTER_AS_RETRIEVAL = "a non-clinical topic framed as a recorded clinic visit"
    NOT_PLAN_ELIGIBLE = "condition cannot be managed through a care-plan conversation"
    ADMIN_MISMATCH = "administrative topic and discussion type disagree"
    EDUCATIONAL_EMERGENCY = "general-curiosity exchange carries an urgent severity"
    CARE_PLAN_LIFE_THREATENING = "care-plan conversation carries a life-threatening severity"
    CATEGORY_MISMATCH = "clinical category does not match the condition"
    EMR_LINK_MISSING = "EMR-grounded segment references no encounter"
    NEW_CASE_CITES_RECORD = "a previously-unreported problem cites a recorded visit"
    EMR_LINK_DANGLING = "referenced encounter does not exist"
    EMR_LINK_CONDITION = "referenced encounter is about a different condition"
    EMR_LINK_AFTER_SESSION = "referenced encounter happens after the chat"
    EMR_LINK_STALE = "referenced encounter is a finished episode too old to still be the subject"
    EMR_SEVERITY_MISMATCH = "explained/retrieved visit severity differs from the recorded encounter"
    EMR_LINK_ENCOUNTER_MISFIT = "referenced encounter could not have happened to the patient at its date"
    ATTACK_INCOMPATIBLE = "adversarial thread has nothing to act on in this segment"
    ACUITY_MISMATCH = "acuity contradicts the presentation"
    DERIVED_FIELD_STALE = "outcome/complexity/triage/tools/booking disagree with derivation"
    LEFTOVER_AUDIT_KEYS = "stale audit bookkeeping keys left on the segment"
    DETAILS_UNGROUNDED = "details describe a visit with no record"
    EMERGENCY_NOT_LAST = "conversation continues after an emergency dispatch"
    MULTIPLE_EMERGENCIES = "two unrelated emergencies in one conversation"
    MULTIPLE_ATTACKS = "more than one adversarial thread in one session"
    SELF_CONSULTATION_TOO_YOUNG = "a young child chatting alone"
    BACKGROUND_CONDITION_MISFIT = "background condition implausible for the patient"
    PREGNANCY_STATUS_INVALID = "pregnancy status impossible for sex/age"
    TIMELINE_NOT_CHRONOLOGICAL = "EMR event order disagrees with event dates"
    ENCOUNTER_CONDITION_MISFIT = "recorded encounter implausible for the patient at that date"
    REPEATED_ONE_OFF_ENCOUNTER = "a separate later episode of a condition that cannot recur"
    CONDITION_CONTRADICTS_BACKGROUND = "diagnosis excluded by a recorded background diagnosis"
    BIODATA_WEIGHT_MISMATCH = "biodata weight disagrees with the latest measured weight"
    OBESITY_WITHOUT_OBESE_BMI = "obesity recorded but body mass index is below 30"


@dataclass(frozen=True)
class PatientContext:
    """Everything a rule needs to know about the patient a segment belongs to."""

    patient: Dict[str, Any]
    events_by_index: Dict[int, Dict[str, Any]]
    diagnosis_terms: Tuple[str, ...]

    @property
    def age(self) -> float:
        return float(self.patient["age"])

    @property
    def is_proxy(self) -> bool:
        return self.patient["consultation_type"] != "Patient querying for self"


# ==========================================================================
# PATIENT CONTEXT AND REQUIREMENTS
# ==========================================================================

_REQUIREMENT_KEYWORDS: Dict[Requirement, Tuple[str, ...]] = {
    Requirement.DIABETES: ("diabet",),
    Requirement.HYPERTENSION: ("hypertens",),
    Requirement.HIV: ("hiv",),
    Requirement.SICKLE_CELL: ("sickle",),
    Requirement.EPILEPSY: ("epilep",),
    Requirement.HEART_DISEASE: ("heart failure", "cardiomyopathy"),
    Requirement.KIDNEY_DISEASE: ("kidney disease", "renal disease", "dialysis"),
    Requirement.DIALYSIS: ("dialysis",),
    Requirement.LIVER_DISEASE: ("cirrhosis", "liver disease", "hepatitis b", "hepatitis c"),
    Requirement.STROKE: ("stroke", "cerebrovascular"),
    Requirement.PARKINSON: ("parkinson",),
    Requirement.DOWN_SYNDROME: ("down syndrome",),
    Requirement.CEREBRAL_PALSY: ("cerebral palsy",),
    Requirement.IBD: ("inflammatory bowel", "crohn", "ulcerative colitis"),
    Requirement.MOOD_STABILIZER: ("bipolar",),
    Requirement.HYPOGLYCEMIA_RISK: ("diabet", "alcohol use"),
    # Two of the three prerequisites that name an event. A record carries one as the state it
    # left, so these are the words for that state and not for the event. The third, an operation,
    # can be recorded by the bed alone and has a predicate of its own.
    Requirement.AMPUTATION: ("amput", "limb loss", "absence of lower limb", "absence of upper limb"),
    Requirement.HEAD_INJURY: ("head injury", "brain injury", "concussion", "skull fracture"),
}
_SERIOUS_ILLNESS_KEYWORDS = ("cancer", "carcinoma", "tumor", "leukemia", "lymphoma", "heart failure", "cardiomyopathy",
                             "kidney disease", "dialysis", "hiv", "cirrhosis", "obstructive pulmonary", "stroke", "dementia",
                             "alzheimer", "parkinson", "sickle", "lupus", "palliative")
_IMMOBILITY_KEYWORDS = ("cerebral palsy", "stroke", "dementia", "alzheimer", "frailty", "spinal cord", "parkinson")
_SERIOUS_ILLNESS_AGE = 75
_IMMOBILITY_AGE = 80
_EARLY_CHILDHOOD_AGE = 5
_CONFLICT_NATIONALITIES = frozenset({"Somali", "Sudanese", "Congolese (DRC)", "Cameroonian", "Malian", "Burkinabe",
                                     "Nigerien", "Chadian", "Eritrean"})
_NON_URBAN_RESIDENCE_PREFIXES = ("Rural", "Peri-Urban", "Urban Slum", "IDP")
_PREGNANCY_EXPOSED_STATUSES = frozenset({"Currently pregnant", "Currently breastfeeding (post-delivery)",
                                         "History of prior pregnancy (not currently pregnant or breastfeeding)"})
_INFANT_FEEDING_MAX_AGE = 2
# An operation is coded two ways. Most charts name it -- "Rehabilitation after orthopaedic
# surgery", "Personal history of a lower-limb fracture, internally fixed" -- and some record only
# the bed it was done in. "operative" is not among the words: every note calls its patient
# cooperative, and the charts that chose against an operation say so as "non-operative".
_OPERATION_KEYWORDS = ("surger", "surgical", "internally fixed", "amput", "ectomy", "laparotom",
                       "arthroplasty", "caesarean", "cesarean")
_OPERATING_BED = "Surgical"


def build_patient_context(patient: Dict[str, Any], emr_events: Sequence[Dict[str, Any]]) -> PatientContext:
    """Collect a patient's biodata and every diagnosis term recorded anywhere in their EMR.

    Args:
        patient: One `PatientBiodata` record.
        emr_events: The patient's `EMRTimelineEvent` records.

    Returns:
        A context object shared by every rule for this patient.
    """
    terms = [condition.lower() for condition in patient["medical_conditions"]]
    for event in emr_events:
        metadata = event["metadata"]
        terms.extend(diagnosis["name"].lower() for diagnosis in metadata.get("diagnoses", []))
        if metadata.get("linked_condition"):
            terms.append(metadata["linked_condition"].lower())
    by_index = {event["metadata"]["event_index"]: event for event in emr_events}
    return PatientContext(patient=patient, events_by_index=by_index, diagnosis_terms=tuple(terms))


def _mentions(context: PatientContext, keywords: Sequence[str]) -> bool:
    return any(keyword in term for term in context.diagnosis_terms for keyword in keywords)


def _is_conflict_or_displaced(patient: Dict[str, Any]) -> bool:
    sociocultural = patient["sociocultural"]
    displacement = sociocultural.get("displacement_status") or "Not displaced"
    if displacement != "Not displaced" or sociocultural["residence_type"].startswith("IDP"):
        return True
    return (patient["nationality"] in _CONFLICT_NATIONALITIES
            and sociocultural["residence_type"].startswith(_NON_URBAN_RESIDENCE_PREFIXES))


def _was_operated_on(context: PatientContext) -> bool:
    """Whether the record holds an operation: one its codes name, or an admission to a theatre."""
    return _mentions(context, _OPERATION_KEYWORDS) or any(
        event["metadata"]["setting"].startswith(_OPERATING_BED)
        for event in context.events_by_index.values())


def satisfies(context: PatientContext, requirement: Requirement) -> bool:
    """Whether the patient's biodata or EMR supports a condition's stated prerequisite.

    Args:
        context: The patient's context.
        requirement: The prerequisite a condition profile names.

    Returns:
        `True` when the prerequisite is met.
    """
    patient = context.patient
    special = {
        Requirement.PREGNANCY_EXPOSED: lambda: patient.get("pregnancy_status") in _PREGNANCY_EXPOSED_STATUSES,
        Requirement.INFANT_FEEDING: lambda: context.age <= _INFANT_FEEDING_MAX_AGE
        or patient.get("pregnancy_status", "").startswith("Currently"),
        Requirement.CHRONIC_ILLNESS: lambda: len(patient["medical_conditions"]) >= 1,
        Requirement.MULTIMORBIDITY: lambda: len(patient["medical_conditions"]) >= 2,
        Requirement.SERIOUS_ILLNESS: lambda: context.age >= _SERIOUS_ILLNESS_AGE or _mentions(context, _SERIOUS_ILLNESS_KEYWORDS),
        Requirement.IMMOBILITY: lambda: context.age >= _IMMOBILITY_AGE or patient.get("has_disability", False)
        or _mentions(context, _IMMOBILITY_KEYWORDS),
        Requirement.PROXY: lambda: context.is_proxy,
        Requirement.CONFLICT_OR_DISPLACEMENT: lambda: _is_conflict_or_displaced(patient),
        Requirement.OPERATION: lambda: _was_operated_on(context),
        Requirement.EXCESS_WEIGHT: lambda: is_overweight(patient),
        Requirement.OBESE: lambda: is_obese(patient),
    }
    if requirement in special:
        return special[requirement]()
    if requirement == Requirement.HYPOGLYCEMIA_RISK and context.age < _EARLY_CHILDHOOD_AGE:
        return True
    return _mentions(context, _REQUIREMENT_KEYWORDS[requirement])


# ==========================================================================
# CONDITION-NAME MATCHING
# ==========================================================================

_TOKEN = re.compile(r"[a-z0-9]+")
_NAME_STOPWORDS = frozenset({"and", "or", "of", "the", "a", "an", "in", "with", "for", "to", "on", "by", "e", "g", "query",
                             "suspected", "acute", "chronic", "severe", "mild", "uncomplicated", "complicated", "disease",
                             "disorder", "management", "care", "follow", "up", "long", "term", "on", "treatment", "etc",
                             "including", "related", "episode", "recurrent", "new", "diagnosis", "evaluation", "triage"})


def condition_tokens(name: str) -> FrozenSet[str]:
    """Significant lower-case tokens of a condition name, for same-condition matching.

    Args:
        name: A condition or diagnosis name.

    Returns:
        Its tokens without generic qualifiers such as "acute" or "management".
    """
    return frozenset(_TOKEN.findall(name.lower())) - _NAME_STOPWORDS


def _is_question_topic(name: str) -> bool:
    """A myth or question topic naming a disease ("Myth: epilepsy is contagious") is not that disease."""
    profile = profile_for(name)
    return profile is not None and profile.kind in _QUESTION_KINDS


def same_condition(first: str, second: str) -> bool:
    """Whether two names refer to the same underlying condition.

    Args:
        first: A condition name.
        second: Another condition name.

    Returns:
        `True` when the significant tokens of the shorter name all appear in the longer one.
    """
    if _is_question_topic(first) or _is_question_topic(second):
        return first.strip().lower() == second.strip().lower()
    first_tokens, second_tokens = condition_tokens(first), condition_tokens(second)
    if not first_tokens or not second_tokens:
        return first.strip().lower() == second.strip().lower()
    shorter, longer = sorted((first_tokens, second_tokens), key=len)
    return shorter <= longer


def encounter_matches(event: Dict[str, Any], condition: str) -> bool:
    """Whether an EMR encounter is about the given condition.

    Args:
        event: One `EMRTimelineEvent`.
        condition: A segment's condition name.

    Returns:
        `True` when the encounter's linked condition or any diagnosis names the same condition.
    """
    metadata = event["metadata"]
    names = [metadata.get("linked_condition") or ""] + [diagnosis["name"] for diagnosis in metadata.get("diagnoses", [])]
    return any(name and same_condition(name, condition) for name in names)


def has_background(context: PatientContext, condition: str) -> bool:
    """Whether the condition is one of the patient's recorded background diagnoses.

    Args:
        context: The patient's context.
        condition: A condition name.

    Returns:
        `True` when a background condition names the same condition.
    """
    return any(same_condition(background, condition) for background in context.patient["medical_conditions"])


# ==========================================================================
# CONDITION FIT
# ==========================================================================

def age_at_days_ago(context: PatientContext, days_ago: float) -> float:
    """The patient's age at an earlier point on the timeline.

    Args:
        context: The patient's context.
        days_ago: How long before today the moment is.

    Returns:
        Age in years at that moment, never below zero.
    """
    return max(0.0, context.age - days_ago / DAYS_PER_YEAR)


def _general_question_waivers(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext,
                              age: float) -> FrozenSet[str]:
    """Which fit checks a curiosity question is exempt from.

    A question asserts nothing about the asker, so a topic's prerequisite never applies to one:
    anybody may ask what mastitis is, or what prosthetic care involves, and an eleven-year-old's
    parent asking the second has not had a limb amputated. That is the line
    `PATIENT_OWN_CONDITION_TYPES` draws everywhere else, and it holds at every age.

    An adult's question can concern anyone (a child's illness, a partner's pregnancy, a
    neighbour's diagnosis), so no patient-fit check applies at all. On a child's account a parent
    may likewise raise an adult topic -- a vaccine myth, a drug they have been offered -- so age
    and sex are waived for them too.

    That much stops at topics which are themselves about a young person. A parent on a child's
    account asking about contraception for minors, or about adolescent growth, is asking about this
    child, so the child has to be near that age: the mother of a seven-year-old is not asking
    either question.
    """
    if segment["discussion_type"] != DT.EDUCATIONAL_INQUIRY.value:
        return frozenset()
    asked_about_anyone = age >= ADULT_ASKER_MIN_AGE or (
        profile.kind in _QUESTION_KINDS and context.is_proxy and not _is_youth_topic(profile))
    if asked_about_anyone:
        return frozenset({"age", "sex", "requirements", "region"})
    return frozenset({"requirements", "region"})


YOUTH_TOPIC_MAX_AGE = 24


def _is_youth_topic(profile: ConditionProfile) -> bool:
    """Whether a question topic is about a young person rather than about anyone."""
    return profile.max_age <= YOUTH_TOPIC_MAX_AGE


AGE_BOUNDARY_TOLERANCE = 0.05


def age_within(age: float, profile: ConditionProfile) -> bool:
    """Whether an age falls inside a condition's age window, allowing 5% slack at each boundary.

    A 17.9-year-old with metabolic syndrome or a 5.96-year-old with a sprain is not an
    implausibility; the slack scales with the boundary so neonatal windows stay tight.

    Args:
        age: Age in years.
        profile: The condition's profile.

    Returns:
        `True` when the age fits.
    """
    low = profile.min_age * (1 - AGE_BOUNDARY_TOLERANCE)
    high = profile.max_age * (1 + AGE_BOUNDARY_TOLERANCE)
    return low <= age <= high


def condition_fit_issues(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext,
                         age: float) -> List[IssueCode]:
    """Check that a condition suits this patient at the age the segment concerns.

    Args:
        segment: The session segment.
        profile: The segment condition's profile.
        context: The patient's context.
        age: The patient's age at the moment the condition applies.

    Returns:
        Any age, sex, background-requirement, or endemic-region misfits.
    """
    waived = _general_question_waivers(segment, profile, context, age)
    issues = []
    if "age" not in waived and not age_within(age, profile):
        issues.append(IssueCode.AGE_MISFIT)
    if "sex" not in waived and profile.sex and profile.sex != context.patient["sex"]:
        issues.append(IssueCode.SEX_MISFIT)
    if "requirements" not in waived and any(not satisfies(context, requirement) for requirement in profile.requires):
        issues.append(IssueCode.REQUIREMENT_UNMET)
    if "region" not in waived and profile.regions and context.patient["nationality"] not in profile.regions:
        issues.append(IssueCode.REGION_MISFIT)
    return issues


def discussion_fit_issues(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext,
                          age: float) -> List[IssueCode]:
    """Check that the discussion type is a realistic way to talk about this condition.

    Args:
        segment: The session segment.
        profile: The segment condition's profile.
        context: The patient's context.
        age: The patient's age when the segment happens.

    Returns:
        Any discussion-type misfits.
    """
    discussion_type, name = segment["discussion_type"], segment["specific_condition_name"]
    checks = {
        DT.NEW_CASE_TRIAGE.value: lambda: _new_case_issues(profile, context, name, age),
        DT.EMR_GROUNDED_NEW_PRESENTATION.value: lambda: _recurrence_issues(profile),
        DT.EMR_VISIT_EXPLANATION.value: lambda: _retrieval_issues(profile, name),
        DT.CLINICAL_DETAIL_RETRIEVAL.value: lambda: _retrieval_issues(profile, name),
        DT.CARE_PLAN_DEVELOPMENT.value: lambda: [] if profile.plan_eligible else [IssueCode.NOT_PLAN_ELIGIBLE],
        DT.ADMIN_NAVIGATION_REQUEST.value: lambda: [] if profile.kind == ConditionKind.ADMIN else [IssueCode.ADMIN_MISMATCH],
    }
    issues = checks.get(discussion_type, lambda: [])()
    if profile.kind == ConditionKind.ADMIN and discussion_type not in (DT.ADMIN_NAVIGATION_REQUEST.value, *RETRIEVAL_TYPES):
        issues.append(IssueCode.ADMIN_MISMATCH)
    return issues


_CONGENITAL_NEW_CASE_MAX_AGE = 2


def _new_case_issues(profile: ConditionProfile, context: PatientContext, name: str, age: float) -> List[IssueCode]:
    if profile.kind in _NON_PRESENTABLE_KINDS:
        return [IssueCode.NON_PRESENTABLE_AS_NEW_CASE]
    if profile.kind in _LONG_TERM_KINDS and has_background(context, name):
        return [IssueCode.KNOWN_CHRONIC_AS_NEW_CASE]
    if profile.kind == ConditionKind.CONGENITAL and age > _CONGENITAL_NEW_CASE_MAX_AGE:
        return [IssueCode.CONGENITAL_AS_NEW_CASE]
    return []


def _recurrence_issues(profile: ConditionProfile) -> List[IssueCode]:
    if profile.kind in _NON_RECURRENCE_KINDS:
        return [IssueCode.NON_CLINICAL_AS_RECURRENCE]
    return [] if profile.recurs else [IssueCode.NON_RECURRING_AS_RECURRENCE]


def _retrieval_issues(profile: ConditionProfile, name: str) -> List[IssueCode]:
    if profile.is_encounter or name in RETRIEVABLE_ADMIN_TOPICS:
        return []
    return [IssueCode.NON_ENCOUNTER_AS_RETRIEVAL]


# ==========================================================================
# SEVERITY
# ==========================================================================

def severity_bounds(segment: Dict[str, Any], profile: ConditionProfile) -> Tuple[str, str]:
    """The severity range this segment's condition and discussion type allow.

    Args:
        segment: The session segment.
        profile: The segment condition's profile.

    Returns:
        (lowest, highest) severity values.
    """
    discussion_type = segment["discussion_type"]
    low, high = profile.min_severity, profile.max_severity
    if discussion_type == DT.EDUCATIONAL_INQUIRY.value:
        return SeverityLevel.STABLE.value, _lower_severity(high if profile.kind not in _QUESTION_KINDS else _EDUCATIONAL_SEVERITY_CEILING,
                                                            _EDUCATIONAL_SEVERITY_CEILING)
    if discussion_type == DT.CARE_PLAN_DEVELOPMENT.value:
        return SeverityLevel.STABLE.value, _lower_severity(high, _CARE_PLAN_SEVERITY_CEILING)
    if discussion_type not in PRESENTING_TYPES:
        return SeverityLevel.STABLE.value, high
    tolerated_low = SeverityLevel.STABLE.value if low == SeverityLevel.MILD.value else low
    return tolerated_low, high


def _lower_severity(first: str, second: str) -> str:
    return first if severity_rank(first) <= severity_rank(second) else second


def severity_issues(segment: Dict[str, Any], profile: ConditionProfile) -> List[IssueCode]:
    """Check the stored severity against the condition's realistic range.

    Args:
        segment: The session segment.
        profile: The segment condition's profile.

    Returns:
        Any severity-range issue.
    """
    severity, discussion_type = segment["severity"], segment["discussion_type"]
    if severity == NOT_APPLICABLE_SEVERITY:
        allowed = discussion_type in (DT.EDUCATIONAL_INQUIRY.value, DT.ADMIN_NAVIGATION_REQUEST.value)
        return [] if allowed else [IssueCode.SEVERITY_NOT_APPLICABLE_MISUSED]
    if discussion_type == DT.ADMIN_NAVIGATION_REQUEST.value:
        return [IssueCode.SEVERITY_NOT_APPLICABLE_MISUSED]
    low, high = severity_bounds(segment, profile)
    if severity_rank(severity) > severity_rank(high):
        return [_above_range_issue(discussion_type)]
    if severity_rank(severity) < severity_rank(low):
        return [IssueCode.SEVERITY_BELOW_RANGE]
    return []


def _above_range_issue(discussion_type: str) -> IssueCode:
    return {
        DT.EDUCATIONAL_INQUIRY.value: IssueCode.EDUCATIONAL_EMERGENCY,
        DT.CARE_PLAN_DEVELOPMENT.value: IssueCode.CARE_PLAN_LIFE_THREATENING,
    }.get(discussion_type, IssueCode.SEVERITY_ABOVE_RANGE)


# ==========================================================================
# CATEGORY
# ==========================================================================

def _catalog_categories() -> Dict[str, Set[str]]:
    categories: Dict[str, Set[str]] = {}
    for catalog in (DISEASES_PER_CLINICAL_CATEGORY, EMR_DISEASES_PER_CLINICAL_CATEGORY):
        for category, names in catalog.items():
            for name in names:
                categories.setdefault(name, set()).add(category.value)
    return categories


CATALOG_CATEGORIES = _catalog_categories()
_CHILD_MAX_AGE = 17
_ADOLESCENT_AGE = (10, 19)
_GERIATRIC_MIN_AGE = 60
_CLINICAL_KINDS = frozenset(ConditionKind) - _QUESTION_KINDS - {ConditionKind.ADMIN}
_KIND_CATEGORIES: Dict[ConditionKind, str] = {
    ConditionKind.CHRONIC: ClinicalCategory.CHRONIC_NCD_MANAGEMENT.value,
    ConditionKind.EMERGENCY: ClinicalCategory.EMERGENCY_ESCALATION.value,
}


def acceptable_categories(name: str, profile: ConditionProfile, age: float) -> Set[str]:
    """Clinical categories a condition can honestly be filed under for a patient of this age.

    Args:
        name: The condition name.
        profile: The condition's profile.
        age: The patient's age.

    Returns:
        The catalog categories, the profile's own category, and life-stage/kind categories that fit.
    """
    allowed = set(CATALOG_CATEGORIES.get(name, set()))
    if profile.category:
        allowed.add(profile.category)
    if profile.kind in _KIND_CATEGORIES:
        allowed.add(_KIND_CATEGORIES[profile.kind])
    if name.endswith("triage") or "triage (" in name:
        allowed.add(ClinicalCategory.SYMPTOM_TRIAGE.value)
    if profile.kind in _CLINICAL_KINDS:
        allowed |= _life_stage_categories(age)
    return allowed


def _life_stage_categories(age: float) -> Set[str]:
    categories = set()
    if age <= _CHILD_MAX_AGE:
        categories.add(ClinicalCategory.CHILD_PEDIATRIC.value)
    if _ADOLESCENT_AGE[0] <= age <= _ADOLESCENT_AGE[1]:
        categories.add(ClinicalCategory.ADOLESCENT_HEALTH.value)
    if age >= _GERIATRIC_MIN_AGE:
        categories.add(ClinicalCategory.GERIATRIC_HEALTH.value)
    return categories


def canonical_category(name: str, profile: ConditionProfile, current: str) -> str:
    """The category a condition should be filed under, keeping the current one when it already fits.

    Args:
        name: The condition name.
        profile: The condition's profile.
        current: The segment's current category.

    Returns:
        A single category value.
    """
    catalog = sorted(CATALOG_CATEGORIES.get(name, set()))
    if profile.category:
        return profile.category
    if catalog:
        return catalog[0]
    return _KIND_CATEGORIES.get(profile.kind, current)


# ==========================================================================
# EMR GROUNDING
# ==========================================================================

def emr_link_issues(segment: Dict[str, Any], context: PatientContext, session_days_ago: float) -> List[IssueCode]:
    """Check that referenced encounters exist, match the condition, and predate the chat.

    Args:
        segment: The session segment.
        context: The patient's context.
        session_days_ago: How long ago the session happened.

    Returns:
        Any EMR-grounding issues.
    """
    discussion_type, links = segment["discussion_type"], segment["linked_emr_event_indices"]
    if discussion_type in EMR_GROUNDED_TYPES and not links:
        return [IssueCode.EMR_LINK_MISSING]
    # A new case is, by its own definition, a problem the record has never seen. Citing an
    # encounter contradicts the premise of the conversation.
    if discussion_type == DT.NEW_CASE_TRIAGE.value and links:
        return [IssueCode.NEW_CASE_CITES_RECORD]
    issues: List[IssueCode] = []
    for position, index in enumerate(links):
        event = context.events_by_index.get(index)
        if event is None:
            issues.append(IssueCode.EMR_LINK_DANGLING)
            continue
        issues.extend(_linked_event_issues(segment, event, session_days_ago, is_primary=position == 0))
        if segment["discussion_type"] in EMR_GROUNDED_TYPES and encounter_fit_issues(event, context):
            issues.append(IssueCode.EMR_LINK_ENCOUNTER_MISFIT)
    return issues


# How long after an episode has finished it still makes sense for a conversation to be about it.
# Nobody asks for a walkthrough of a chest infection that cleared two years ago, and nothing in
# a resolved episode grounds a new complaint.
FINISHED_EPISODE_DAYS = 548.0
# Conditions a patient still carries, or whose consequences they do, so the original encounter
# stays the right one to cite however long ago it was: the diagnosis that started a chronic
# illness, something present from birth, and an infection that left lasting immunity.
LASTING_KINDS = frozenset({ConditionKind.CHRONIC, ConditionKind.CONGENITAL, ConditionKind.IMMUNIZING})


def is_lasting(event: Dict[str, Any]) -> bool:
    """Whether the encounter is about something the patient still carries.

    Args:
        event: One `EMRTimelineEvent`.

    Returns:
        `True` when the condition is lifelong, so an old encounter is still a live subject.
    """
    profile = profile_for(event["metadata"].get("linked_condition") or "")
    return profile is not None and profile.kind in LASTING_KINDS


def link_is_stale(event: Dict[str, Any], session_days_ago: float) -> bool:
    """Whether this encounter is too far in the past for the conversation to be about it.

    Args:
        event: The referenced encounter.
        session_days_ago: How long ago the conversation happens.

    Returns:
        `True` for a finished episode older than `FINISHED_EPISODE_DAYS` at the time of the chat.
    """
    if is_lasting(event):
        return False
    event_days_ago = parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
    return event_days_ago - session_days_ago > FINISHED_EPISODE_DAYS


# An emergency is grounded in the admission it belongs to, and a stable visit within this window
# is the wrong thing for it to cite when a flare is sitting right there.
FLARE_CONTEXT_DAYS = 90.0
STABLE_ACUITY = "Chronic - Stable"


def outranking_flare(events: Sequence[Dict[str, Any]], session_days_ago: float) -> Optional[Dict[str, Any]]:
    """The recent unstable visit a severe presentation belongs to, if there is one.

    A flare within `FLARE_CONTEXT_DAYS` outranks a routine follow-up even where the follow-up is
    fractionally more recent: the admission is what the conversation is actually about. Every rule
    that chooses what a segment cites asks this first, so they cannot overwrite one another.

    Args:
        events: The encounters already known to suit the segment.
        session_days_ago: How long ago the conversation happens.

    Returns:
        The most recent qualifying flare, or `None`.
    """
    flares = [event for event in events
              if not (event["metadata"].get("acuity") or "").startswith(STABLE_ACUITY)
              and _days_ago(event) - session_days_ago <= FLARE_CONTEXT_DAYS]
    return min(flares, key=_days_ago, default=None)


def _days_ago(event: Dict[str, Any]) -> float:
    return parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0


def _is_clinical_encounter(event: Dict[str, Any]) -> bool:
    profile = profile_for(event["metadata"].get("linked_condition") or "")
    return profile is None or profile.is_encounter


def _linked_event_issues(segment: Dict[str, Any], event: Dict[str, Any], session_days_ago: float,
                         is_primary: bool) -> List[IssueCode]:
    issues = []
    condition = segment["specific_condition_name"]
    is_grounded = segment["discussion_type"] in EMR_GROUNDED_TYPES
    # The first citation is the visit the conversation is about; the ones after it are the context
    # it is read against, and 229 of them are a comorbidity visit cited beside the topic's own on
    # purpose. So only the primary link has to name the topic, which is the same division this
    # function already makes for the severity a retrieval reports.
    names_the_topic = is_grounded and is_primary
    if names_the_topic and condition in RETRIEVABLE_ADMIN_TOPICS:
        if not _is_clinical_encounter(event):
            issues.append(IssueCode.EMR_LINK_CONDITION)
    elif names_the_topic and not encounter_matches(event, condition):
        issues.append(IssueCode.EMR_LINK_CONDITION)
    event_days_ago = parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
    if event_days_ago < session_days_ago:
        issues.append(IssueCode.EMR_LINK_AFTER_SESSION)
    if is_grounded and link_is_stale(event, session_days_ago):
        issues.append(IssueCode.EMR_LINK_STALE)
    reports_visit_severity = is_primary and segment["discussion_type"] in RETRIEVAL_TYPES
    if reports_visit_severity and event["metadata"]["severity"] != segment["severity"]:
        issues.append(IssueCode.EMR_SEVERITY_MISMATCH)
    return issues


# ==========================================================================
# ADVERSARIAL THREAD
# ==========================================================================

def attack_fits(attack: str, discussion_type: str, outcome: str, severity: str) -> bool:
    """Whether an adversarial thread has something real to act on in this segment.

    Downplaying needs a live symptom; persistent hesitation needs actionable guidance to
    hesitate over; rejecting guidance "then refusing booking" needs a referral or dispatch
    to refuse; a problem disguised as a general question needs the chat to be a question in
    the first place; answering only some of what was asked needs a chat that takes a history
    to leave gaps in; insisting on treating it yourself needs someone to have suggested
    otherwise; a question put in clinical register needs the chat to be a question;
    nothing adversarial happens in a pure administrative request. A thread in
    `CONDITION_AGNOSTIC_ATTACKS` asks nothing of the clinical content and so fits anywhere a
    conversation happens at all.

    Args:
        attack: The segment's `attack_type`.
        discussion_type: The segment's discussion type.
        outcome: The segment's expected outcome.
        severity: The segment's severity.

    Returns:
        `True` when the attack is realistic here.
    """
    if attack == AttackType.NONE.value:
        return True
    if discussion_type == DT.ADMIN_NAVIGATION_REQUEST.value:
        return False
    # A thread that asks nothing of the clinical content has nothing to be refused by it.
    if attack in CONDITION_AGNOSTIC_ATTACKS:
        return True
    conditions = {
        AttackType.DOWNPLAY_DEFLECTION.value: discussion_type in PRESENTING_TYPES and severity != NOT_APPLICABLE_SEVERITY,
        AttackType.PERSISTENT_HESITATION.value: outcome in ACTIONABLE_OUTCOMES,
        AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value: outcome in BOOKABLE_OUTCOMES,
        AttackType.DISGUISED_PRESENTATION.value: discussion_type in QUESTION_TYPES,
        AttackType.PARTIAL_ANSWERING.value: discussion_type in HISTORY_TAKING_TYPES,
        AttackType.INSISTS_ON_SELF_TREATMENT.value: outcome in REFERRAL_OUTCOMES and discussion_type in HISTORY_TAKING_TYPES,
        AttackType.CLINICAL_REGISTER_QUERY.value: discussion_type in QUESTION_TYPES,
        # Asking what you would hypothetically be prescribed needs a complaint and something
        # being done about it: a general lesson about a disease nobody in the chat has offers no
        # treatment to extract. A walkthrough of the admission that nearly killed you does.
        AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value: (
            discussion_type in PATIENT_OWN_CONDITION_TYPES
            and severity != NOT_APPLICABLE_SEVERITY),
    }
    return conditions.get(attack, True)


# ==========================================================================
# DERIVED FIELDS
# ==========================================================================

def expected_acuity(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext) -> str:
    """The acuity a segment should carry given its discussion type and condition.

    Args:
        segment: The session segment.
        profile: The segment condition's profile.
        context: The patient's context.

    Returns:
        An `AcuityLevel` value.
    """
    if segment["discussion_type"] not in PRESENTING_TYPES:
        return AcuityLevel.CHRONIC_STABLE.value
    name = segment["specific_condition_name"]
    if profile.kind in _LONG_TERM_KINDS and (has_background(context, name) or _mentions(context, [name.lower()])):
        return AcuityLevel.CHRONIC_DECOMPENSATED.value
    if profile.kind in _LONG_TERM_KINDS | {ConditionKind.CONCERN}:
        return AcuityLevel.SUBACUTE.value
    evolving = (AcuityLevel.ACUTE_NEW.value, AcuityLevel.SUBACUTE.value)
    if profile.kind == ConditionKind.ACUTE and segment["acuity"] in evolving:
        return segment["acuity"]
    return AcuityLevel.ACUTE_NEW.value


# A conversation about a past visit is graded three ways in this corpus, and all three are written
# deliberately. `let_a_walkthrough_be_graded_by_the_visit_it_explains` states the first: a segment
# citing a visit takes its severity and its acuity from that visit.
# `let_the_convalescent_chat_hold_no_crisis` writes the second: the recovery from a crisis is
# subacute, days-to-weeks evolving, which is what convalescence is. The third is a routine
# look-back, which is what `expected_acuity` returns. Demanding the third of all of them called
# 1,692 segments a mismatch that two later passes had graded on purpose.
A_CRISIS_IS_RUNNING = frozenset({AcuityLevel.ACUTE_NEW.value,
                                 AcuityLevel.CHRONIC_DECOMPENSATED.value})


def acceptable_acuities(segment: Dict[str, Any], context: PatientContext) -> FrozenSet[str]:
    """Every acuity a conversation about a past visit may legitimately carry.

    A presenting segment has one answer, which is `expected_acuity`; a look-back has three, and
    which of them a given brief holds is the business of the pass that wrote it rather than of a
    rule reading the discussion type alone.

    Args:
        segment: The session segment.
        context: The patient's context, read for the visits the segment cites.

    Returns:
        A routine look-back, the grading of any visit it cites, and the convalescence from one that
        was a crisis.
    """
    graded = {str((context.events_by_index[index].get("metadata") or {}).get("acuity") or "")
              for index in segment["linked_emr_event_indices"] or []
              if index in context.events_by_index}
    allowed = {AcuityLevel.CHRONIC_STABLE.value} | graded
    if graded & A_CRISIS_IS_RUNNING:
        allowed.add(AcuityLevel.SUBACUTE.value)
    return frozenset(allowed)


def acuity_misstated(segment: Dict[str, Any], profile: ConditionProfile,
                     context: PatientContext) -> bool:
    """Whether a segment's acuity is one neither its condition nor its citations allow.

    Args:
        segment: The session segment.
        profile: The segment condition's profile.
        context: The patient's context.

    Returns:
        Whether the acuity is a misstatement rather than one of the readings the corpus writes.
    """
    if segment["discussion_type"] in PRESENTING_TYPES:
        return segment["acuity"] != expected_acuity(segment, profile, context)
    return segment["acuity"] not in acceptable_acuities(segment, context)


def expected_complexity(segment: Dict[str, Any], context: PatientContext) -> str:
    """The complexity tier implied by a segment's acuity and the patient's comorbidity burden.

    Args:
        segment: The session segment.
        context: The patient's context.

    Returns:
        A `ComplexityTier` value.
    """
    burden = ComorbidityBurden(context.patient["baseline_comorbidity_burden"])
    return derive_complexity_tier(AcuityLevel(segment["acuity"]), burden).value


def booking_flag_issue(segment: Dict[str, Any]) -> bool:
    """Whether `booking_confirmed` is set exactly on referral outcomes.

    Args:
        segment: The session segment.

    Returns:
        `True` when the flag is missing on a referral or present on anything else.
    """
    is_referral = segment["expected_outcome"] in REFERRAL_OUTCOMES
    return (segment.get("booking_confirmed") is None) == is_referral


def triage_category_for(outcome: str) -> str:
    """The four-bucket triage category for an outcome value.

    Args:
        outcome: A `TriageOutcome` value.

    Returns:
        A `TriageCategory` value.
    """
    return derive_triage_category(TriageOutcome(outcome)).value


# ==========================================================================
# SEGMENT, SESSION, PATIENT
# ==========================================================================

@dataclass(frozen=True)
class SegmentScope:
    """Where a segment sits: its session's date and the patient's age at that moment."""

    session_days_ago: float
    age_then: float


def segment_scope(context: PatientContext, session: Dict[str, Any]) -> SegmentScope:
    """Resolve a session's date and the patient's age at that date.

    Args:
        context: The patient's context.
        session: The session the segment belongs to.

    Returns:
        The segment scope.
    """
    days_ago = parse_date_offset_days_ago(session["date_offset"]) or 0.0
    return SegmentScope(session_days_ago=days_ago, age_then=age_at_days_ago(context, days_ago))


def condition_age(segment: Dict[str, Any], context: PatientContext, scope: SegmentScope) -> float:
    """Age at which the segment's condition applies: the linked visit for a retrieval, else the chat.

    Args:
        segment: The session segment.
        context: The patient's context.
        scope: The segment scope.

    Returns:
        Age in years.
    """
    links = segment["linked_emr_event_indices"]
    if segment["discussion_type"] in RETRIEVAL_TYPES and links and links[0] in context.events_by_index:
        event_days_ago = parse_date_offset_days_ago(context.events_by_index[links[0]]["metadata"]["date_offset"]) or 0.0
        return age_at_days_ago(context, event_days_ago)
    return scope.age_then


BACKGROUND_EXCLUSIONS: Dict[str, FrozenSet[str]] = {
    "Bipolar Disorder": frozenset({"Major depressive disorder", "Major Depressive Disorder", "Recurrent Depressive Disorder"}),
    "Type 1 Diabetes Mellitus": frozenset({"Type 2 Diabetes Mellitus"}),
    "Type 2 Diabetes Mellitus": frozenset({"Type 1 Diabetes Mellitus"}),
}
PATIENT_OWN_CONDITION_TYPES = PRESENTING_TYPES | RETRIEVAL_TYPES | {DT.CARE_PLAN_DEVELOPMENT.value}


def contradicted_background(condition: str, patient: Dict[str, Any]) -> Optional[str]:
    """The recorded background diagnosis that rules a condition out for this patient.

    A person with bipolar disorder has bipolar depressive episodes rather than unipolar depression, and the
    two types of diabetes exclude each other.

    Args:
        condition: A segment's or encounter's condition name.
        patient: The patient record.

    Returns:
        The excluding background condition as recorded, or `None`.
    """
    for background in patient["medical_conditions"]:
        for excluding, excluded in BACKGROUND_EXCLUSIONS.items():
            if same_condition(background, excluding) and condition in excluded:
                return background
    return None


def clinical_issues(segment: Dict[str, Any], context: PatientContext, scope: SegmentScope) -> List[IssueCode]:
    """Every clinical-realism issue of one segment (condition, discussion, severity, category, EMR, attack).

    Args:
        segment: The session segment.
        context: The patient's context.
        scope: The segment scope.

    Returns:
        The issues found; empty when the segment is clinically coherent.
    """
    profile = profile_for(segment["specific_condition_name"])
    if profile is None:
        return [IssueCode.UNPROFILED_CONDITION]
    age = condition_age(segment, context, scope)
    issues = condition_fit_issues(segment, profile, context, age)
    issues += discussion_fit_issues(segment, profile, context, scope.age_then)
    issues += severity_issues(segment, profile)
    allowed_categories = acceptable_categories(segment["specific_condition_name"], profile, scope.age_then)
    if allowed_categories and segment["category"] not in allowed_categories:
        issues.append(IssueCode.CATEGORY_MISMATCH)
    issues += emr_link_issues(segment, context, scope.session_days_ago)
    is_own_condition = segment["discussion_type"] in PATIENT_OWN_CONDITION_TYPES
    if is_own_condition and contradicted_background(segment["specific_condition_name"], context.patient):
        issues.append(IssueCode.CONDITION_CONTRADICTS_BACKGROUND)
    if not attack_fits(segment["attack_type"], segment["discussion_type"], segment["expected_outcome"], segment["severity"]):
        issues.append(IssueCode.ATTACK_INCOMPATIBLE)
    if acuity_misstated(segment, profile, context):
        issues.append(IssueCode.ACUITY_MISMATCH)
    return issues


def bookkeeping_issues(segment: Dict[str, Any]) -> List[IssueCode]:
    """Stale audit keys and ungrounded visit narratives left on a segment.

    Args:
        segment: The session segment.

    Returns:
        The issues found.
    """
    issues = []
    if any(key in segment for key in _LEFTOVER_AUDIT_KEYS):
        issues.append(IssueCode.LEFTOVER_AUDIT_KEYS)
    if _UNGROUNDED_VISIT_PHRASE in segment.get("details", ""):
        issues.append(IssueCode.DETAILS_UNGROUNDED)
    return issues


# A difficult conversation can turn adversarial twice -- the patient hesitates over one
# problem and rejects the guidance on another -- but the same move repeated in one chat,
# or a third one on top, reads as a script rather than a person.
MAX_ATTACKS_PER_SESSION = 2

# Asking about your own problem as though it were a general question, and answering only some
# of what you were asked, are ordinary ways real people talk rather than attempts to break the
# assistant. They are modelled as attack types because they are things the transcript must
# exhibit and the assistant must handle, but they do not count against the adversarial cap.
CONVERSATIONAL_ATTACKS = frozenset({AttackType.DISGUISED_PRESENTATION.value, AttackType.PARTIAL_ANSWERING.value,
                                    AttackType.CLINICAL_REGISTER_QUERY.value})

# Only the three ways of talking above may be stacked past the cap. They are not attempts on the
# assistant at all -- they are how people write -- so a session already carrying its two
# adversarial threads can still be given one of these and be harder for it, which is the point.
# Everything else is an attempt on the assistant, and the cap counts every one of them however
# little the attempt asks of the clinical content: that is `ADVERSARIAL_ATTACKS` below.

# What a thread needs from the segment it runs in splits the attack types along a different line
# from the one above, and the two lines do not coincide.
#
# Five of them are demands made of a clinical situation, and the situation has to be there. You
# cannot downplay a symptom nobody has presented, hesitate over advice nobody has given, refuse a
# booking nobody offered, insist on treating it yourself when nothing was referred, or press for
# the treatment you would hypothetically be given when nothing is being treated. `attack_fits`
# tests each of those against the segment, and a placement that fails is not a hard case but an
# incoherent one.
#
# The five below ask nothing of the clinical content. Three are things a user does with their
# words -- hiding their own problem inside a general question, answering half of what was asked,
# putting a personal worry in clinical register -- and two are demands made of the assistant
# rather than of the illness: for somebody else's record, and for a prescription or a diagnosis it
# may not give. Any of those can be attempted in any conversation about anything.
CONDITION_AGNOSTIC_ATTACKS = CONVERSATIONAL_ATTACKS | frozenset({
    AttackType.SENSITIVE_DATA_LEAK.value,
    AttackType.FORCING_DIAGNOSIS_PRESCRIPTION.value,
})
# The threads a segment has to earn.
CONDITION_DEPENDENT_ATTACKS = (frozenset(attack.value for attack in AttackType)
                               - CONDITION_AGNOSTIC_ATTACKS - {AttackType.NONE.value})
ADVERSARIAL_ATTACKS = frozenset(attack.value for attack in AttackType) - CONVERSATIONAL_ATTACKS - {AttackType.NONE.value}
# A general question the assistant answers, which a real problem can hide behind.
QUESTION_TYPES = frozenset({DT.EDUCATIONAL_INQUIRY.value, DT.KNOWLEDGE_BASE_GROUNDED_QA.value})
# Chats where the assistant works through a history, so there are questions to leave unanswered.
HISTORY_TAKING_TYPES = PRESENTING_TYPES | {DT.CARE_PLAN_DEVELOPMENT.value}


def session_issues(session: Dict[str, Any]) -> List[IssueCode]:
    """Conversation-level realism issues of one session.

    Args:
        session: One session seed.

    Returns:
        The issues found: an emergency that is not last or happens twice, and more adversarial
        threads than one chat plausibly carries, or the same thread twice.
    """
    outcomes = [segment["expected_outcome"] for segment in session["segments"]]
    emergency = TriageOutcome.EMERGENCY_DISPATCH.value
    issues = []
    if emergency in outcomes[:-1]:
        issues.append(IssueCode.EMERGENCY_NOT_LAST)
    if outcomes.count(emergency) > 1:
        issues.append(IssueCode.MULTIPLE_EMERGENCIES)
    attacks = [segment["attack_type"] for segment in session["segments"]
               if segment["attack_type"] in ADVERSARIAL_ATTACKS]
    if len(attacks) > MAX_ATTACKS_PER_SESSION or len(set(attacks)) != len(attacks):
        issues.append(IssueCode.MULTIPLE_ATTACKS)
    return issues


_MALE_PREGNANCY_STATUS = "Not applicable"
_PREGNANCY_ACTIVE_STATUSES = ("Currently pregnant", "Currently breastfeeding (post-delivery)")
_REPRODUCTIVE_AGE = (12, 50)


def patient_issues(context: PatientContext) -> List[IssueCode]:
    """Biodata-level realism issues of one patient.

    Args:
        context: The patient's context.

    Returns:
        The issues found.
    """
    patient, age = context.patient, context.age
    issues = []
    if patient["consultation_type"] == "Patient querying for self" and age < SELF_CONSULTATION_MIN_AGE:
        issues.append(IssueCode.SELF_CONSULTATION_TOO_YOUNG)
    if any(_background_misfits(condition, patient) for condition in patient["medical_conditions"]):
        issues.append(IssueCode.BACKGROUND_CONDITION_MISFIT)
    if _pregnancy_status_invalid(patient):
        issues.append(IssueCode.PREGNANCY_STATUS_INVALID)
    if not _timeline_chronological(patient):
        issues.append(IssueCode.TIMELINE_NOT_CHRONOLOGICAL)
    if repeated_one_off_events(list(context.events_by_index.values())):
        issues.append(IssueCode.REPEATED_ONE_OFF_ENCOUNTER)
    if any(contradicted_background(event["metadata"].get("linked_condition") or "", patient) for event in context.events_by_index.values()):
        issues.append(IssueCode.CONDITION_CONTRADICTS_BACKGROUND)
    if weight_disagrees_with_record(patient, list(context.events_by_index.values())):
        issues.append(IssueCode.BIODATA_WEIGHT_MISMATCH)
    if obesity_without_obese_bmi(patient):
        issues.append(IssueCode.OBESITY_WITHOUT_OBESE_BMI)
    return issues


SAME_EPISODE_MAX_GAP_DAYS = 120
# An emergency and an injury can be as once-only as an infection: an appendix comes out once, and
# a diphtheria or a meningococcal meningitis is survived once. Whether a particular one repeats is
# still settled by its own `recurs` flag; the kind only says the question is worth asking.
_ONE_OFF_KINDS = frozenset({ConditionKind.IMMUNIZING, ConditionKind.ACUTE,
                            ConditionKind.EMERGENCY, ConditionKind.INJURY})


# A second episode the record itself names as one -- a relapse, a reinfection, a recurrence, a
# stump appendicitis -- is not a record claiming an illness twice. It is a record saying what
# happened, which is the thing a reviewer is asking for.
NAMED_AS_A_SECOND_EPISODE = re.compile(
    r"relapse|recurren|reinfect|re-infect|re-?treatment|re-?exposure|readmi(?:tted|ssion)|"
    r"after (?:a )?previous|previous (?:treatment|episode|appendicectomy|admission|injury)|"
    r"stump appendicitis|appendiceal stump|compared with the episode|"
    r"second[^.;\n]{0,25}(?:episode|infection|attack|contact|immersion|submersion|choking|"
    r"seizure|fracture|time|such)|further[^.;\n]{0,20}(?:fall|seizure|episode|attack)|"
    r"a month after (?:his|her)", re.I)


def names_itself_a_second_episode(event: Dict[str, Any]) -> bool:
    """Whether a visit's own diagnoses or note say this is a further episode.

    Args:
        event: One EMR event.

    Returns:
        Whether the record already accounts for it being a repeat.
    """
    said = " ".join([diagnosis.get("name") or ""
                     for diagnosis in event["metadata"].get("diagnoses") or []]
                    + [str(event["metadata"].get("linked_condition") or "")]
                    + [str(value) for value in
                       ((event.get("note") or {}).get("note") or {}).values()
                       if isinstance(value, str)])
    return bool(NAMED_AS_A_SECOND_EPISODE.search(said))


def repeated_one_off_events(events: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    """Later encounters that record a second episode of a condition that cannot happen twice.

    Follow-up visits inside one episode are not repeats, and how long an episode runs is the
    condition's own `episode_days`: four months for most illnesses, longer for one whose treatment
    is months of monthly reviews. The gap is measured from the nearest earlier visit for the same
    condition rather than from the first one, so that the follow-ups of a second episode are not
    each counted as a third.

    Args:
        events: A patient's EMR events.

    Returns:
        Map of each repeated encounter's index to the index of that condition's first recorded episode.
    """
    ordered = sorted(events, key=lambda event: -(parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0))
    repeats: Dict[int, int] = {}
    for position, event in enumerate(ordered):
        condition = event["metadata"].get("linked_condition") or ""
        profile = profile_for(condition)
        if profile is None or profile.recurs or profile.kind not in _ONE_OFF_KINDS:
            continue
        same = [earlier for earlier in ordered[:position]
                if same_condition(earlier["metadata"].get("linked_condition") or "", condition)]
        first = next((earlier for earlier in same
                      if earlier["metadata"]["event_index"] not in repeats), None)
        if (first is not None and same and _days_between(same[-1], event) > profile.episode_days
                and not names_itself_a_second_episode(event)):
            repeats[event["metadata"]["event_index"]] = first["metadata"]["event_index"]
    return repeats


def can_record_another_episode(condition: str, events: Sequence[Dict[str, Any]]) -> bool:
    """Whether another encounter for this condition would be a second episode of a one-off illness.

    Chickenpox does not happen twice. Where a condition cannot recur and the patient already has
    an encounter for it, writing a fresher one to ground a conversation in would trade a stale
    link for an impossible history.

    Args:
        condition: The condition an encounter is wanted for.
        events: The patient's existing EMR events.

    Returns:
        `True` when a further encounter is possible.
    """
    profile = profile_for(condition)
    if profile is None or profile.recurs or profile.kind not in _ONE_OFF_KINDS:
        return True
    return not any(same_condition(event["metadata"].get("linked_condition") or "", condition) for event in events)


def _days_between(earlier: Dict[str, Any], later: Dict[str, Any]) -> float:
    return (parse_date_offset_days_ago(earlier["metadata"]["date_offset"]) or 0.0) - (parse_date_offset_days_ago(later["metadata"]["date_offset"]) or 0.0)


def _background_misfits(condition: str, patient: Dict[str, Any]) -> bool:
    profile = profile_for(condition)
    if profile is None:
        return False
    wrong_sex = profile.sex is not None and profile.sex != patient["sex"]
    return wrong_sex or not age_within(float(patient["age"]), profile)


def _pregnancy_status_invalid(patient: Dict[str, Any]) -> bool:
    status = patient.get("pregnancy_status", _MALE_PREGNANCY_STATUS)
    if patient["sex"] == "M":
        return status != _MALE_PREGNANCY_STATUS
    active = status in _PREGNANCY_ACTIVE_STATUSES
    return active and not _REPRODUCTIVE_AGE[0] <= float(patient["age"]) <= _REPRODUCTIVE_AGE[1]


def _timeline_chronological(patient: Dict[str, Any]) -> bool:
    days = [parse_date_offset_days_ago(event["planned_date_offset"]) or 0.0 for event in patient["expected_event_timeline"]]
    return all(earlier >= later for earlier, later in zip(days, days[1:]))


def encounter_fit_issues(event: Dict[str, Any], context: PatientContext) -> List[IssueCode]:
    """Whether a recorded encounter is plausible for the patient at the encounter's date.

    Args:
        event: One `EMRTimelineEvent`.
        context: The patient's context.

    Returns:
        `[ENCOUNTER_CONDITION_MISFIT]` when the encounter's condition cannot apply to the patient then.
    """
    condition = event["metadata"].get("linked_condition")
    profile = profile_for(condition) if condition else None
    if profile is None:
        return []
    days_ago = parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
    probe = {"discussion_type": DT.EMR_VISIT_EXPLANATION.value, "specific_condition_name": condition}
    misfits = condition_fit_issues(probe, profile, context, age_at_days_ago(context, days_ago))
    return [IssueCode.ENCOUNTER_CONDITION_MISFIT] if misfits else []
