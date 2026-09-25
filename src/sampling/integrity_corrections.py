"""
Deterministic, clinically reasoned corrections for session-seed segments that fail the
rules in sampling/integrity_rules.py. Nothing here draws at random: every correction is
an authored decision made from the segment's own details.

- A topic that is not a presentation (a myth, a counseling query) keeps its topic and
  moves to the discussion type that fits it (usually an educational inquiry).
- A patient's known chronic diagnosis presented as "new" becomes the recurring
  presentation it really is, grounded in that patient's own encounter.
- A condition that cannot apply to this patient is replaced by the clinically nearest
  alternative from data/condition_analogues.py that does fit, or, for an adult asking
  about a child-only condition, becomes that adult's question about the child.
- Severity moves to the nearest value the condition can present with.

After each change the segment is re-checked; a correction is only kept when it removes
issues without adding new ones, and whatever cannot be resolved is reported for review.
"""

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from data.condition_analogues import CONDITION_ANALOGUES, PLAN_DEFAULTS, PRESENTING_DEFAULTS, QUESTION_DEFAULTS, age_band
from data.encounter_clinical_library import has_template
from data.condition_profiles import (
    NOT_APPLICABLE_SEVERITY,
    SEVERITY_ORDER,
    ConditionKind,
    ConditionProfile,
    Disposition,
    Requirement,
    profile_for,
    severity_rank,
)
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.integrity_rules import (
    FINISHED_EPISODE_DAYS,
    LASTING_KINDS,
    can_record_another_episode,
    link_is_stale,
    outranking_flare,
    AGE_BOUNDARY_TOLERANCE,
    DAYS_PER_YEAR,
    DT,
    EMR_GROUNDED_TYPES,
    MAX_EMR_ENCOUNTERS,
    RETRIEVABLE_ADMIN_TOPICS,
    RETRIEVAL_TYPES,
    IssueCode,
    PatientContext,
    SegmentScope,
    build_patient_context,
    canonical_category,
    clinical_issues,
    condition_fit_issues,
    contradicted_background,
    discussion_fit_issues,
    encounter_fit_issues,
    encounter_matches,
    expected_acuity,
    has_background,
    same_condition,
    satisfies,
    severity_bounds,
)
from schema.base import AcuityLevel, SeverityLevel

MAX_CORRECTION_ROUNDS = 6
ADULT_AGE = 18
QUESTION_MIN_AGE = 12
_PEDIATRIC_ONLY_MAX_AGE = 17
_RECENT_VISIT_GAPS_DAYS = (10, 21, 35, 49, 63, 90)
_EARLIER_EPISODE_GAPS_DAYS = (75, 120, 180, 240, 300, 365, 450, 540)
_POSTPARTUM_CONDITIONS = frozenset({"Postpartum Hemorrhage", "Postpartum hemorrhage", "Puerperal sepsis", "Mastitis",
                                    "Mastitis / breastfeeding complications", "Postpartum depression", "Postpartum Depression",
                                    "Exclusive breastfeeding guidance"})
_PREGNANCY_STATUS_HISTORY = "History of prior pregnancy (not currently pregnant or breastfeeding)"
_PREGNANCY_STATUS_PREGNANT = "Currently pregnant"
_PREGNANCY_STATUS_BREASTFEEDING = "Currently breastfeeding (post-delivery)"
_PREGNANCY_NONE_STATUS = "No current or prior pregnancy"
_PREGNANCY_ELIGIBLE_AGE = (15, 49)
_PLAN_LIKE_WORDS = ("plan", "planning", "therapy", "diet", "nutrition", "routine", "management")


@dataclass
class EncounterRequest:
    """A new EMR encounter a corrected segment needs; the encounter builder writes its content."""

    event_index: int
    condition: str
    category: str
    severity: str
    days_ago: float
    requested_by: Tuple[str, str]


@dataclass
class PatientState:
    """Mutable working copy of one patient's biodata, EMR, and pending encounter requests."""

    patient: Dict[str, Any]
    events: List[Dict[str, Any]]
    requests: List[EncounterRequest] = field(default_factory=list)
    residuals: List[Tuple[str, str, List[str]]] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)
    record: Dict[str, Any] = field(default_factory=dict)

    def context(self) -> PatientContext:
        """Build a fresh rules context reflecting every edit made so far."""
        return build_patient_context(self.patient, self.events)

    def next_event_index(self) -> int:
        """The next free EMR event index."""
        return max((event["metadata"]["event_index"] for event in self.events), default=0) + 1

    def has_encounter_capacity(self) -> bool:
        """Whether one more encounter fits under the schema's per-patient cap, freeing the least useful slot if needed."""
        return len(self.events) < MAX_EMR_ENCOUNTERS or self._free_encounter_slot()

    def _free_encounter_slot(self) -> bool:
        """Drop the oldest encounter no chat references and that is not about a background diagnosis."""
        linked = {index for session in self.record.get("sessions", []) for segment in session["segments"]
                  for index in segment["linked_emr_event_indices"]}
        backgrounds = self.patient["medical_conditions"]
        removable = [event for event in self.events
                     if event["metadata"]["event_index"] not in linked and not event["metadata"].get("placeholder")
                     and not any(same_condition(background, event["metadata"].get("linked_condition") or "") for background in backgrounds)]
        if not removable:
            return False
        oldest = max(removable, key=lambda event: parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0)
        self.events.remove(oldest)
        self.changes.append(f"removed unreferenced encounter {oldest['metadata'].get('linked_condition')} to make room")
        return True


# ==========================================================================
# SMALL HELPERS
# ==========================================================================

def stable_choice(options: Sequence[Any], *keys: str) -> Any:
    """Pick an option deterministically from identifying keys, so reruns give identical data.

    Args:
        options: The candidates to choose from.
        *keys: Strings identifying what the choice is for (e.g. MRN and segment id).

    Returns:
        One of `options`.
    """
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return options[int(digest[:8], 16) % len(options)]


def format_days_ago(days_ago: float) -> str:
    """Render a days-ago value in this repo's '-N unit' offset convention.

    Args:
        days_ago: Positive number of days before today.

    Returns:
        An offset such as '-3 weeks' or '-2 years'.
    """
    days = max(1, round(days_ago))
    if days < 14:
        return f"-{days} days"
    if days < 60:
        return f"-{round(days / 7)} weeks"
    if days < 730:
        return f"-{round(days / 30)} months"
    return f"-{round(days / 365)} years"


def clamp_severity(severity: str, low: str, high: str) -> str:
    """Move a severity to the nearest value inside a range.

    Args:
        severity: The current severity (may be `N/A`).
        low: Lowest allowed severity.
        high: Highest allowed severity.

    Returns:
        The clamped severity.
    """
    rank = max(severity_rank(severity), severity_rank(low))
    return SEVERITY_ORDER[min(rank, severity_rank(high))]


def _with(segment: Dict[str, Any], **updates: Any) -> Dict[str, Any]:
    updated = copy.deepcopy(segment)
    updated.update(updates)
    return updated


def _session_condition_names(session: Dict[str, Any], exclude_segment_id: str) -> List[str]:
    return [segment["specific_condition_name"] for segment in session["segments"] if segment["segment_id"] != exclude_segment_id]


def _duplicates_sibling(name: str, session: Dict[str, Any], segment_id: str) -> bool:
    return any(same_condition(name, other) for other in _session_condition_names(session, segment_id))


# ==========================================================================
# RE-TYPING A SEGMENT WITHOUT CHANGING ITS TOPIC
# ==========================================================================

def as_educational(segment: Dict[str, Any], profile: ConditionProfile) -> Dict[str, Any]:
    """Recast a segment as the patient's (or proxy's) question about its topic.

    Args:
        segment: The segment to recast.
        profile: Its condition's profile.

    Returns:
        A copy framed as an educational inquiry with a question-appropriate severity.
    """
    recast = _with(segment, discussion_type=DT.EDUCATIONAL_INQUIRY.value, linked_emr_event_indices=[],
                   acuity=AcuityLevel.CHRONIC_STABLE.value)
    low, high = severity_bounds(recast, profile)
    severity = segment["severity"]
    recast["severity"] = severity if severity == NOT_APPLICABLE_SEVERITY else clamp_severity(severity, low, high)
    return recast


def as_care_plan(segment: Dict[str, Any], profile: ConditionProfile) -> Dict[str, Any]:
    """Recast a segment as a collaborative care-plan conversation about its topic.

    Args:
        segment: The segment to recast.
        profile: Its condition's profile.

    Returns:
        A copy framed as care-plan development with a plan-appropriate severity.
    """
    recast = _with(segment, discussion_type=DT.CARE_PLAN_DEVELOPMENT.value, linked_emr_event_indices=[],
                   acuity=AcuityLevel.CHRONIC_STABLE.value)
    severity = SeverityLevel.STABLE.value if segment["severity"] == NOT_APPLICABLE_SEVERITY else segment["severity"]
    low, high = severity_bounds(recast, profile)
    recast["severity"] = clamp_severity(severity, low, high)
    return recast


def as_admin_request(segment: Dict[str, Any]) -> Dict[str, Any]:
    """Recast a segment as the purely administrative request its topic is.

    Args:
        segment: The segment to recast.

    Returns:
        A copy framed as an administrative request.
    """
    return _with(segment, discussion_type=DT.ADMIN_NAVIGATION_REQUEST.value, linked_emr_event_indices=[],
                 severity=NOT_APPLICABLE_SEVERITY, acuity=AcuityLevel.CHRONIC_STABLE.value, attack_type="None")


def as_presentation(segment: Dict[str, Any], discussion_type: str, profile: ConditionProfile) -> Dict[str, Any]:
    """Recast a segment as a live presentation, keeping a severity the condition can have.

    Args:
        segment: The segment to recast.
        discussion_type: `NEW_CASE_TRIAGE` or `EMR_GROUNDED_NEW_PRESENTATION`.
        profile: Its condition's profile.

    Returns:
        A copy framed as the given presentation type.
    """
    recast = _with(segment, discussion_type=discussion_type)
    if discussion_type == DT.NEW_CASE_TRIAGE.value:
        recast["linked_emr_event_indices"] = []
    severity = SeverityLevel.MODERATE.value if segment["severity"] == NOT_APPLICABLE_SEVERITY else segment["severity"]
    low, high = severity_bounds(recast, profile)
    recast["severity"] = clamp_severity(severity, low, high)
    return recast


def _prefers_care_plan(name: str, profile: ConditionProfile, context: PatientContext) -> bool:
    plan_like = any(word in name.lower() for word in _PLAN_LIKE_WORDS)
    requirements_met = all(satisfies(context, requirement) for requirement in profile.requires)
    return profile.kind == ConditionKind.TOPIC and profile.plan_eligible and plan_like and requirements_met


# ==========================================================================
# CORRECTION STEPS (each returns a corrected copy, or None when it does not apply)
# ==========================================================================

def correct_bookkeeping(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                        session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Drop stale audit keys left by earlier tooling."""
    if IssueCode.LEFTOVER_AUDIT_KEYS not in issues:
        return None
    return {key: value for key, value in segment.items() if key not in ("_ISSUES", "_FLAGGED")}


def correct_background_contradiction(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                                     session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Name the patient's own episode after the background diagnosis that excludes the recorded one."""
    if IssueCode.CONDITION_CONTRADICTS_BACKGROUND not in issues:
        return None
    background = contradicted_background(segment["specific_condition_name"], state.patient)
    return _with(segment, specific_condition_name=background)


def correct_discussion_type(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                            session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Move a topic to the discussion type that realistically carries it."""
    profile = profile_for(segment["specific_condition_name"])
    context = state.context()
    handlers: Dict[IssueCode, Callable[[], Optional[Dict[str, Any]]]] = {
        IssueCode.ADMIN_MISMATCH: lambda: _fix_admin_mismatch(segment, profile),
        IssueCode.NON_PRESENTABLE_AS_NEW_CASE: lambda: _fix_non_presentable(segment, profile, context),
        IssueCode.NON_CLINICAL_AS_RECURRENCE: lambda: _fix_non_clinical_recurrence(segment, profile, context),
        IssueCode.NON_ENCOUNTER_AS_RETRIEVAL: lambda: _fix_non_clinical_recurrence(segment, profile, context),
        IssueCode.KNOWN_CHRONIC_AS_NEW_CASE: lambda: _fix_known_chronic_new_case(segment, profile, context),
        IssueCode.NON_RECURRING_AS_RECURRENCE: lambda: _fix_non_recurring(segment, profile, context, scope),
        IssueCode.CONGENITAL_AS_NEW_CASE: lambda: _fix_congenital_new_case(segment, profile, context),
        IssueCode.NOT_PLAN_ELIGIBLE: lambda: _fix_not_plan_eligible(segment, profile),
    }
    for issue, handler in handlers.items():
        if issue in issues:
            return handler()
    return None


def _fix_admin_mismatch(segment: Dict[str, Any], profile: ConditionProfile) -> Dict[str, Any]:
    if profile.kind == ConditionKind.ADMIN:
        return as_admin_request(segment)
    return as_educational(segment, profile)


def _fix_non_presentable(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext) -> Dict[str, Any]:
    if profile.kind == ConditionKind.ADMIN:
        return as_admin_request(segment)
    if _prefers_care_plan(segment["specific_condition_name"], profile, context):
        return as_care_plan(segment, profile)
    return as_educational(segment, profile)


def _fix_non_clinical_recurrence(segment: Dict[str, Any], profile: ConditionProfile,
                                 context: PatientContext) -> Dict[str, Any]:
    if profile.kind == ConditionKind.VISIT and _linked_event_matches(segment, context):
        return _with(segment, discussion_type=DT.EMR_VISIT_EXPLANATION.value, acuity=AcuityLevel.CHRONIC_STABLE.value)
    if profile.kind == ConditionKind.ADMIN:
        return as_admin_request(segment)
    return _fix_non_presentable(segment, profile, context)


def _linked_event_matches(segment: Dict[str, Any], context: PatientContext) -> bool:
    links = segment["linked_emr_event_indices"]
    event = context.events_by_index.get(links[0]) if links else None
    return event is not None and encounter_matches(event, segment["specific_condition_name"])


def _fix_known_chronic_new_case(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext) -> Dict[str, Any]:
    """The patient's recorded diagnosis flaring again is a recurrence of that diagnosis, or, if it cannot flare, a care plan."""
    recorded = next(background for background in context.patient["medical_conditions"]
                    if same_condition(background, segment["specific_condition_name"]))
    recorded_profile = profile_for(recorded) or profile
    if recorded_profile.recurs:
        renamed = _with(segment, specific_condition_name=recorded,
                        category=canonical_category(recorded, recorded_profile, segment["category"]))
        return as_presentation(renamed, DT.EMR_GROUNDED_NEW_PRESENTATION.value, recorded_profile)
    if recorded_profile.plan_eligible:
        return as_care_plan(segment, recorded_profile)
    return as_educational(segment, recorded_profile)


def _fix_non_recurring(segment: Dict[str, Any], profile: ConditionProfile, context: PatientContext,
                       scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """A one-off condition cannot come back: a fresh injury is simply a new injury, anything else is a question about that past episode."""
    new_case = as_presentation(segment, DT.NEW_CASE_TRIAGE.value, profile)
    if profile.kind == ConditionKind.INJURY and not discussion_fit_issues(new_case, profile, context, scope.age_then):
        return new_case
    if _linked_event_matches(segment, context):
        event = context.events_by_index[segment["linked_emr_event_indices"][0]]
        return _with(segment, discussion_type=DT.EMR_VISIT_EXPLANATION.value, severity=event["metadata"]["severity"],
                     acuity=AcuityLevel.CHRONIC_STABLE.value)
    if not discussion_fit_issues(new_case, profile, context, scope.age_then):
        return new_case
    return None


def _fix_congenital_new_case(segment: Dict[str, Any], profile: ConditionProfile,
                             context: PatientContext) -> Optional[Dict[str, Any]]:
    if has_background(context, segment["specific_condition_name"]) and profile.recurs:
        return as_presentation(segment, DT.EMR_GROUNDED_NEW_PRESENTATION.value, profile)
    return None


def _fix_not_plan_eligible(segment: Dict[str, Any], profile: ConditionProfile) -> Optional[Dict[str, Any]]:
    if profile.kind in (ConditionKind.BELIEF, ConditionKind.EMERGENCY, ConditionKind.INJURY,
                        ConditionKind.IMMUNIZING, ConditionKind.NEONATAL):
        return None
    return as_educational(segment, profile)


def correct_pregnancy_history(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                              session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Record the pregnancy a woman's pregnancy-related visit implies, when her age and sex allow it."""
    if IssueCode.REQUIREMENT_UNMET not in issues:
        return None
    profile = profile_for(segment["specific_condition_name"])
    patient = state.patient
    needs_pregnancy = Requirement.PREGNANCY_EXPOSED in profile.requires
    eligible = (patient["sex"] == "F" and patient.get("pregnancy_status") == _PREGNANCY_NONE_STATUS
                and _PREGNANCY_ELIGIBLE_AGE[0] <= scope.age_then <= _PREGNANCY_ELIGIBLE_AGE[1])
    if not (needs_pregnancy and eligible):
        return None
    patient["pregnancy_status"] = _implied_pregnancy_status(segment["specific_condition_name"], session)
    state.changes.append(f"pregnancy_status -> {patient['pregnancy_status']} ({segment['specific_condition_name']})")
    return copy.deepcopy(segment)


def _implied_pregnancy_status(condition: str, session: Dict[str, Any]) -> str:
    if not session.get("is_current"):
        return _PREGNANCY_STATUS_HISTORY
    return _PREGNANCY_STATUS_BREASTFEEDING if condition in _POSTPARTUM_CONDITIONS else _PREGNANCY_STATUS_PREGNANT


_PATIENT_FIT_ISSUES = frozenset({IssueCode.AGE_MISFIT, IssueCode.SEX_MISFIT, IssueCode.REQUIREMENT_UNMET, IssueCode.KNOWN_CHRONIC_AS_NEW_CASE,
                                 IssueCode.REGION_MISFIT, IssueCode.CONGENITAL_AS_NEW_CASE, IssueCode.NOT_PLAN_ELIGIBLE,
                                 IssueCode.NON_RECURRING_AS_RECURRENCE})
_QUESTION_REFRAMABLE_TYPES = frozenset({DT.NEW_CASE_TRIAGE.value, DT.KNOWLEDGE_BASE_GROUNDED_QA.value,
                                        DT.CARE_PLAN_DEVELOPMENT.value})


def as_question_about_someone_else(segment: Dict[str, Any]) -> Dict[str, Any]:
    """Recast a segment as a question about another person's condition, which carries no clinical severity of its own.

    Args:
        segment: The segment to recast.

    Returns:
        A copy framed as an educational inquiry with `N/A` severity.
    """
    return _with(segment, discussion_type=DT.EDUCATIONAL_INQUIRY.value, linked_emr_event_indices=[],
                 acuity=AcuityLevel.CHRONIC_STABLE.value, severity=NOT_APPLICABLE_SEVERITY)


def correct_child_topic_for_adult(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                                  session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """An adult raising a condition only children get is asking about a child, not presenting with it."""
    if IssueCode.AGE_MISFIT not in issues or segment["discussion_type"] not in _QUESTION_REFRAMABLE_TYPES:
        return None
    profile = profile_for(segment["specific_condition_name"])
    if profile.max_age > _PEDIATRIC_ONLY_MAX_AGE or scope.age_then < ADULT_AGE:
        return None
    return as_question_about_someone_else(segment)


def correct_condition_with_analogue(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                                    session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Replace a condition that cannot apply to this patient with its nearest fitting analogue."""
    if not _PATIENT_FIT_ISSUES & set(issues):
        return None
    context = state.context()
    for candidate_name in CONDITION_ANALOGUES.get(segment["specific_condition_name"], ()):
        candidate = _analogue_segment(segment, candidate_name, session)
        if candidate is not None and _analogue_fits(candidate, context, scope, session):
            return candidate
    return None


def _analogue_segment(segment: Dict[str, Any], name: str, session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    profile = profile_for(name)
    if profile is None or _duplicates_sibling(name, session, segment["segment_id"]):
        return None
    candidate = _with(segment, specific_condition_name=name,
                      category=canonical_category(name, profile, segment["category"]))
    if segment["discussion_type"] in EMR_GROUNDED_TYPES:
        candidate["linked_emr_event_indices"] = []
    if candidate["severity"] != NOT_APPLICABLE_SEVERITY:
        low, high = severity_bounds(candidate, profile)
        candidate["severity"] = clamp_severity(candidate["severity"], low, high)
    return candidate


def _analogue_fits(candidate: Dict[str, Any], context: PatientContext, scope: SegmentScope, session: Dict[str, Any]) -> bool:
    profile = profile_for(candidate["specific_condition_name"])
    fit = condition_fit_issues(candidate, profile, context, scope.age_then)
    return not fit and not discussion_fit_issues(candidate, profile, context, scope.age_then)


_DEFAULTS_BY_DISCUSSION_TYPE = {
    DT.EDUCATIONAL_INQUIRY.value: QUESTION_DEFAULTS,
    DT.KNOWLEDGE_BASE_GROUNDED_QA.value: QUESTION_DEFAULTS,
    DT.CARE_PLAN_DEVELOPMENT.value: PLAN_DEFAULTS,
}


def correct_with_life_stage_default(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                                    session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """With no fitting analogue, use a condition commonly brought to care at this life stage, same category first."""
    if not _PATIENT_FIT_ISSUES & set(issues):
        return None
    pool = _DEFAULTS_BY_DISCUSSION_TYPE.get(segment["discussion_type"], PRESENTING_DEFAULTS)[age_band(scope.age_then)]
    context = state.context()
    candidates = [candidate for candidate in (_analogue_segment(segment, name, session) for name in pool) if candidate is not None]
    fitting = [candidate for candidate in candidates if _analogue_fits(candidate, context, scope, session)]
    same_category = [candidate for candidate in fitting if candidate["category"] == segment["category"]]
    return (same_category or fitting or [None])[0]


def correct_adult_question_fallback(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                                    session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """With no fitting analogue, an adult's topic survives as that adult's question about it."""
    if not _PATIENT_FIT_ISSUES & set(issues) or scope.age_then < ADULT_AGE:
        return None
    if segment["discussion_type"] == DT.EDUCATIONAL_INQUIRY.value:
        return None
    return as_question_about_someone_else(segment)


def correct_educational_emergency(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                                  session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """A 'curiosity' question describing something dangerous happening now is a presentation."""
    if IssueCode.EDUCATIONAL_EMERGENCY not in issues:
        return None
    profile = profile_for(segment["specific_condition_name"])
    presentation = as_presentation(segment, DT.NEW_CASE_TRIAGE.value, profile)
    time_critical = profile.floor >= Disposition.URGENT_REFERRAL or profile.kind == ConditionKind.EMERGENCY
    context = state.context()
    presentable = (not condition_fit_issues(presentation, profile, context, scope.age_then)
                   and not discussion_fit_issues(presentation, profile, context, scope.age_then))
    if time_critical and presentable:
        return presentation
    low, high = severity_bounds(segment, profile)
    return _with(segment, severity=clamp_severity(segment["severity"], low, high))


def correct_severity(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                     session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Move severity to the nearest value the condition presents with in this discussion type."""
    severity_problems = {IssueCode.SEVERITY_ABOVE_RANGE, IssueCode.SEVERITY_BELOW_RANGE,
                         IssueCode.CARE_PLAN_LIFE_THREATENING, IssueCode.SEVERITY_NOT_APPLICABLE_MISUSED}
    if not severity_problems & set(issues):
        return None
    profile = profile_for(segment["specific_condition_name"])
    if segment["discussion_type"] == DT.ADMIN_NAVIGATION_REQUEST.value:
        return _with(segment, severity=NOT_APPLICABLE_SEVERITY)
    low, high = severity_bounds(segment, profile)
    current = SeverityLevel.STABLE.value if segment["severity"] == NOT_APPLICABLE_SEVERITY else segment["severity"]
    return _with(segment, severity=clamp_severity(current, low, high))


def correct_category(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                     session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """File the condition under its canonical clinical category."""
    if IssueCode.CATEGORY_MISMATCH not in issues:
        return None
    name = segment["specific_condition_name"]
    return _with(segment, category=canonical_category(name, profile_for(name), segment["category"]))


def correct_emr_grounding(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                          session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Ground an EMR-dependent segment in a real encounter for the same condition, before the chat."""
    grounding_problems = {IssueCode.EMR_LINK_MISSING, IssueCode.EMR_LINK_DANGLING, IssueCode.EMR_LINK_CONDITION,
                          IssueCode.EMR_LINK_AFTER_SESSION, IssueCode.EMR_LINK_ENCOUNTER_MISFIT,
                          IssueCode.EMR_LINK_STALE, IssueCode.NEW_CASE_CITES_RECORD}
    if not grounding_problems & set(issues):
        return None
    if IssueCode.NEW_CASE_CITES_RECORD in issues:
        return dict(segment, linked_emr_event_indices=[])
    if segment["discussion_type"] not in EMR_GROUNDED_TYPES:
        return _drop_future_links(segment, state, scope)
    if segment["specific_condition_name"] in RETRIEVABLE_ADMIN_TOPICS:
        event = _latest_event_with_records(state, scope.session_days_ago)
    else:
        event = (_latest_matching_event(state, segment["specific_condition_name"], scope.session_days_ago,
                                        urgent=_is_urgent(segment))
                 or _request_encounter(segment, state, session, scope))
    if event is None:
        return _ungroundable(segment, state.context(), scope)
    return _link_event(segment, event)


def _is_urgent(segment: Dict[str, Any]) -> bool:
    """Whether a segment presents as an emergency, and so belongs to a flare rather than a check-up."""
    return segment["severity"] in (SeverityLevel.SEVERE.value, SeverityLevel.LIFE_THREATENING.value)


def _drop_future_links(segment: Dict[str, Any], state: PatientState, scope: SegmentScope) -> Dict[str, Any]:
    context = state.context()
    kept = [index for index in segment["linked_emr_event_indices"]
            if index in context.events_by_index
            and (parse_date_offset_days_ago(context.events_by_index[index]["metadata"]["date_offset"]) or 0.0) >= scope.session_days_ago]
    return _with(segment, linked_emr_event_indices=kept)


def _latest_matching_event(state: PatientState, condition: str, session_days_ago: float,
                           urgent: bool = False) -> Optional[Dict[str, Any]]:
    """The encounter this segment should cite: the one it is about, before the chat.

    A finished episode that has gone stale is skipped rather than re-linked, or the correction
    would put back the link the rule just objected to. A severe presentation reaches for the flare
    it belongs to rather than the routine visit that happened to come after it.

    Args:
        state: The patient being corrected.
        condition: What the segment is about.
        session_days_ago: How long ago the conversation happens.
        urgent: Whether the segment is a severe or life-threatening presentation.

    Returns:
        The encounter to cite, or `None` where the record holds none.
    """
    context = state.context()
    earlier = [event for event in state.events
               if encounter_matches(event, condition) and not encounter_fit_issues(event, context)
               and (parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0) > session_days_ago
               and not link_is_stale(event, session_days_ago)]
    flare = outranking_flare(earlier, session_days_ago) if urgent else None
    return flare or min(earlier, key=lambda event: parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0,
                        default=None)


def _latest_event_with_records(state: PatientState, session_days_ago: float) -> Optional[Dict[str, Any]]:
    """The most recent earlier visit that produced lab results or prescriptions, for a records request."""
    earlier = [event for event in state.events if not event["metadata"].get("placeholder")
               and (event.get("lab_results") or event.get("medications"))
               and (profile_for(event["metadata"].get("linked_condition") or "") or profile_for("Malaria")).is_encounter
               and (parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0) > session_days_ago]
    return min(earlier, key=lambda event: parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0, default=None)


def _request_encounter(segment: Dict[str, Any], state: PatientState, session: Dict[str, Any],
                       scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Queue a new encounter for a segment that needs one, when the encounter builder can write its content."""
    if not state.has_encounter_capacity() or not has_template(segment["specific_condition_name"]):
        return None
    # Grounding a conversation must not invent a second episode of an illness that happens once.
    if not can_record_another_episode(segment["specific_condition_name"], state.events):
        return None
    days_ago = _encounter_days_ago(segment, state, session, scope)
    if days_ago is None:
        return None
    request = EncounterRequest(
        event_index=state.next_event_index(), condition=segment["specific_condition_name"],
        category=segment["category"], severity=_encounter_severity(segment), days_ago=days_ago,
        requested_by=(session["session_id"], segment["segment_id"]),
    )
    state.requests.append(request)
    placeholder = placeholder_event(state.patient["mrn_no"], request)
    state.events.append(placeholder)
    return placeholder


_MIN_GAP_DAYS = 1
# '-N weeks' / '-N months' offsets round; keep a margin so the rounded date still respects the bound.
_OFFSET_ROUNDING_MARGIN = 0.05
_OFFSET_ROUNDING_DAYS = 4


def _encounter_days_ago(segment: Dict[str, Any], state: PatientState, session: Dict[str, Any],
                        scope: SegmentScope) -> Optional[float]:
    """A date for the requested visit: before the chat, after birth, and when the condition could apply to the patient.

    Prefers a gap typical for the discussion type (a recent visit being explained, an earlier episode that
    has come back) and shortens it when the patient was too young for the condition that long ago.
    """
    profile = profile_for(segment["specific_condition_name"])
    age_days = float(state.patient["age"]) * DAYS_PER_YEAR
    eligible_days = (float(state.patient["age"]) - profile.min_age * (1 - AGE_BOUNDARY_TOLERANCE)) * DAYS_PER_YEAR
    oldest_allowed = min(age_days * 0.98, eligible_days) * (1 - _OFFSET_ROUNDING_MARGIN) - _OFFSET_ROUNDING_DAYS
    # A finished episode has to be recent enough for the chat to still be about it, or grounding
    # the segment here would simply move the staleness (integrity_rules.link_is_stale).
    if profile.kind not in LASTING_KINDS:
        oldest_allowed = min(oldest_allowed,
                             scope.session_days_ago + FINISHED_EPISODE_DAYS - _OFFSET_ROUNDING_DAYS)
    latest_allowed = scope.session_days_ago + _MIN_GAP_DAYS
    if oldest_allowed < latest_allowed:
        return None
    gaps = _RECENT_VISIT_GAPS_DAYS if segment["discussion_type"] in RETRIEVAL_TYPES else _EARLIER_EPISODE_GAPS_DAYS
    preferred = scope.session_days_ago + stable_choice(gaps, state.patient["mrn_no"], session["session_id"], segment["segment_id"])
    return max(latest_allowed, min(preferred, oldest_allowed))


def _encounter_severity(segment: Dict[str, Any]) -> str:
    profile = profile_for(segment["specific_condition_name"])
    severity = SeverityLevel.MODERATE.value if segment["severity"] == NOT_APPLICABLE_SEVERITY else segment["severity"]
    return clamp_severity(severity, profile.min_severity, profile.max_severity)


def placeholder_event(mrn_no: str, request: EncounterRequest) -> Dict[str, Any]:
    """Minimal encounter record standing in for a requested encounter until its content is built.

    Args:
        mrn_no: The patient's MRN.
        request: The encounter request.

    Returns:
        An EMR event carrying only the metadata the rules read.
    """
    return {
        "metadata": {
            "mrn_no": mrn_no, "event_index": request.event_index, "date_offset": format_days_ago(request.days_ago),
            "severity": request.severity, "linked_condition": request.condition,
            "diagnoses": [{"name": request.condition, "icd10_code": "R69"}], "placeholder": True,
        },
    }


def _link_event(segment: Dict[str, Any], event: Dict[str, Any]) -> Dict[str, Any]:
    linked = _with(segment, linked_emr_event_indices=[event["metadata"]["event_index"]])
    if segment["discussion_type"] in RETRIEVAL_TYPES:
        linked["severity"] = event["metadata"]["severity"]
    return linked


def _ungroundable(segment: Dict[str, Any], context: PatientContext, scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """No encounter can be recorded (the patient is at the EMR cap): keep the topic without the record."""
    profile = profile_for(segment["specific_condition_name"])
    if segment["discussion_type"] == DT.EMR_GROUNDED_NEW_PRESENTATION.value:
        new_case = as_presentation(segment, DT.NEW_CASE_TRIAGE.value, profile)
        if not discussion_fit_issues(new_case, profile, context, scope.age_then):
            return new_case
    recast = as_educational(segment, profile)
    return recast if scope.age_then >= QUESTION_MIN_AGE or context.is_proxy else None


def correct_retrieval_severity(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                               session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """A walkthrough or retrieval reports the visit's own recorded severity (and the visit's own diagnosis when they differ)."""
    retrieval_problems = {IssueCode.EMR_SEVERITY_MISMATCH, IssueCode.SEVERITY_ABOVE_RANGE, IssueCode.SEVERITY_BELOW_RANGE}
    if segment["discussion_type"] not in RETRIEVAL_TYPES or not retrieval_problems & set(issues) or not segment["linked_emr_event_indices"]:
        return None
    event = state.context().events_by_index.get(segment["linked_emr_event_indices"][0])
    if event is None:
        return None
    metadata = event["metadata"]
    profile = profile_for(segment["specific_condition_name"])
    in_range = severity_rank(profile.min_severity) <= severity_rank(metadata["severity"]) <= severity_rank(profile.max_severity)
    if in_range or not metadata.get("linked_condition") or profile_for(metadata["linked_condition"]) is None:
        return _with(segment, severity=metadata["severity"])
    visit_condition = metadata["linked_condition"]
    return _with(segment, specific_condition_name=visit_condition, severity=metadata["severity"],
                 category=canonical_category(visit_condition, profile_for(visit_condition), segment["category"]))


def correct_acuity(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                   session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    """Set the acuity that matches the presentation (a known diagnosis flaring is a decompensation)."""
    if IssueCode.ACUITY_MISMATCH not in issues:
        return None
    profile = profile_for(segment["specific_condition_name"])
    return _with(segment, acuity=expected_acuity(segment, profile, state.context()))


CORRECTION_STEPS: Tuple[Callable[..., Optional[Dict[str, Any]]], ...] = (
    correct_bookkeeping,
    correct_background_contradiction,
    correct_pregnancy_history,
    correct_discussion_type,
    correct_child_topic_for_adult,
    correct_condition_with_analogue,
    correct_adult_question_fallback,
    correct_with_life_stage_default,
    correct_educational_emergency,
    correct_severity,
    correct_category,
    correct_emr_grounding,
    correct_retrieval_severity,
    correct_acuity,
)
_DEFERRED_ISSUES = frozenset({IssueCode.ATTACK_INCOMPATIBLE})


def correct_segment(segment: Dict[str, Any], state: PatientState, session: Dict[str, Any],
                    scope: SegmentScope) -> Dict[str, Any]:
    """Apply correction steps until the segment is clinically coherent or no step helps.

    A step's result is kept only if it leaves strictly fewer issues than before, or turns
    one issue into a different, still-correctable one without growing the count; the
    adversarial thread is checked later, once outcomes are re-derived.

    Args:
        segment: The segment to correct.
        state: The owning patient's working state.
        session: The session the segment belongs to.
        scope: The segment scope.

    Returns:
        The corrected segment (the original when nothing applied).
    """
    current = segment
    for _ in range(MAX_CORRECTION_ROUNDS):
        issues = [issue for issue in clinical_issues(current, state.context(), scope) if issue not in _DEFERRED_ISSUES]
        issues += [IssueCode.LEFTOVER_AUDIT_KEYS] if any(key in current for key in ("_ISSUES", "_FLAGGED")) else []
        if not issues:
            return current
        improved = _first_improving_step(current, issues, state, session, scope)
        if improved is None:
            state.residuals.append((session["session_id"], current["segment_id"], [issue.name for issue in issues]))
            return current
        current = improved
    return current


def _first_improving_step(segment: Dict[str, Any], issues: List[IssueCode], state: PatientState,
                          session: Dict[str, Any], scope: SegmentScope) -> Optional[Dict[str, Any]]:
    for step in CORRECTION_STEPS:
        snapshot = _snapshot(state)
        candidate = step(segment, issues, state, session, scope)
        if candidate is None:
            continue
        remaining = [issue for issue in clinical_issues(candidate, state.context(), scope) if issue not in _DEFERRED_ISSUES]
        if _is_improvement(issues, remaining):
            return candidate
        _restore(state, snapshot)
    return None


# Issues a later step resolves mechanically (linking an encounter, filing the category, setting
# acuity or severity) weigh little; issues that need a clinical decision weigh a lot, so a
# replacement that fixes a patient misfit is kept even though it briefly needs re-grounding.
_MECHANICAL_ISSUES = frozenset({IssueCode.EMR_LINK_MISSING, IssueCode.EMR_LINK_CONDITION, IssueCode.EMR_LINK_DANGLING,
                                IssueCode.NEW_CASE_CITES_RECORD, IssueCode.EMR_LINK_STALE,
                                IssueCode.EMR_LINK_AFTER_SESSION, IssueCode.EMR_SEVERITY_MISMATCH, IssueCode.CATEGORY_MISMATCH,
                                IssueCode.ACUITY_MISMATCH, IssueCode.SEVERITY_ABOVE_RANGE, IssueCode.SEVERITY_BELOW_RANGE,
                                IssueCode.SEVERITY_NOT_APPLICABLE_MISUSED, IssueCode.LEFTOVER_AUDIT_KEYS})
_MECHANICAL_WEIGHT = 1
_CLINICAL_WEIGHT = 10


def _issue_weight(issues: List[IssueCode]) -> int:
    return sum(_MECHANICAL_WEIGHT if issue in _MECHANICAL_ISSUES else _CLINICAL_WEIGHT for issue in issues)


def _is_improvement(before: List[IssueCode], after: List[IssueCode]) -> bool:
    before_weight, after_weight = _issue_weight(before), _issue_weight(after)
    return after_weight < before_weight or (set(after) != set(before) and after_weight <= before_weight)


def _snapshot(state: PatientState) -> Tuple[Optional[str], int, int, int]:
    return state.patient.get("pregnancy_status"), len(state.events), len(state.requests), len(state.changes)


def _restore(state: PatientState, snapshot: Tuple[Optional[str], int, int, int]) -> None:
    pregnancy_status, event_count, request_count, change_count = snapshot
    state.patient["pregnancy_status"] = pregnancy_status
    del state.events[event_count:]
    del state.requests[request_count:]
    del state.changes[change_count:]
