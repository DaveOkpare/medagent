"""
Moves a chat segment onto a different condition, and only keeps the move when the
rewritten segment is still clinically sound for that patient at that point in their life.

Rebalancing a corpus by condition is only safe if every move is checked against the same
rules the integrity audit applies: the condition has to fit the patient's age, sex,
pregnancy status, background diagnoses and endemic region, the severity has to be one the
condition presents with in that kind of conversation, and an adversarial thread has to
still have something to act on. A move that fails any of these is rejected outright rather
than corrected into something else, so rebalancing never trades representation for realism.
"""

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from data.condition_profiles import ConditionProfile, profile_for
from sampling.conversation import derive_expected_outcome
from sampling.corpus_rebalance.cohort import Cohort, SegmentRef
from sampling.integrity_corrections import clamp_severity
from sampling.integrity_rules import (
    DT,
    EMR_GROUNDED_TYPES,
    NOT_APPLICABLE_SEVERITY,
    PatientContext,
    SegmentScope,
    attack_fits,
    build_patient_context,
    canonical_category,
    clinical_issues,
    expected_acuity,
    same_condition,
    segment_scope,
    severity_bounds,
    triage_category_for,
)
from schema.base import SeverityLevel
from schema.conversations import AttackType

NO_ATTACK = AttackType.NONE.value
RETARGETABLE_TYPES = frozenset({DT.NEW_CASE_TRIAGE.value, DT.EDUCATIONAL_INQUIRY.value,
                                DT.CARE_PLAN_DEVELOPMENT.value, DT.KNOWLEDGE_BASE_GROUNDED_QA.value,
                                DT.ADMIN_NAVIGATION_REQUEST.value})


@dataclass(frozen=True)
class Placement:
    """One segment's patient context and where in that patient's life the segment sits."""

    context: PatientContext
    scope: SegmentScope
    session: Dict[str, Any]
    segment: Dict[str, Any]


class Retargeter:
    """Rewrites segments onto new conditions, rejecting every move that would not stay realistic."""

    def __init__(self, cohort: Cohort):
        self.cohort = cohort
        self._contexts: Dict[str, PatientContext] = {}

    def context(self, mrn: str) -> PatientContext:
        """The patient's rules context, rebuilt only when their record changes.

        Args:
            mrn: The patient's MRN.

        Returns:
            The cached context.
        """
        if mrn not in self._contexts:
            self._contexts[mrn] = build_patient_context(self.cohort.patients[mrn], self.cohort.emr.get(mrn, []))
        return self._contexts[mrn]

    def forget(self, mrn: str) -> None:
        """Drop a cached context after the patient's biodata or encounters changed."""
        self._contexts.pop(mrn, None)

    def placement(self, ref: SegmentRef) -> Placement:
        """Everything a fit check needs about where a segment sits."""
        context = self.context(ref.mrn)
        session = self.cohort.session_of(ref)
        return Placement(context=context, scope=segment_scope(context, session), session=session,
                         segment=self.cohort.segment(ref))

    def rewritten(self, ref: SegmentRef, condition: str, discussion_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The segment as it would read under a new condition, or `None` when the move is unrealistic.

        Args:
            ref: The segment to move.
            condition: The condition to move it onto.
            discussion_type: A different kind of conversation to recast it as, keeping the current one by default.

        Returns:
            The rewritten segment, or `None` if any integrity rule rejects it.
        """
        place = self.placement(ref)
        profile = profile_for(condition)
        if profile is None or not self._movable(place, condition):
            return None
        source = dict(place.segment, discussion_type=discussion_type) if discussion_type else place.segment
        candidate = _with_condition(source, condition, profile, place.context)
        return None if clinical_issues(candidate, place.context, place.scope) else candidate

    def retarget(self, ref: SegmentRef, condition: str, discussion_type: Optional[str] = None) -> List[str]:
        """Move a segment onto a new condition when that stays realistic.

        Args:
            ref: The segment to move.
            condition: The condition to move it onto.
            discussion_type: A different kind of conversation to recast it as, keeping the current one by default.

        Returns:
            The condition the segment carried before the move, or an empty list when it was rejected.
        """
        candidate = self.rewritten(ref, condition, discussion_type)
        if candidate is None:
            return []
        replaced = self.cohort.segment(ref)["specific_condition_name"]
        self.cohort.replace(ref, candidate)
        return [replaced]

    def first_fitting(self, ref: SegmentRef, conditions: Sequence[str]) -> Optional[str]:
        """The first of several candidate conditions this segment could realistically carry."""
        return next((condition for condition in conditions if self.rewritten(ref, condition) is not None), None)

    def _movable(self, place: Placement, condition: str) -> bool:
        """A segment can only move if it is not anchored to an encounter and no sibling already covers the condition."""
        if place.segment["discussion_type"] in EMR_GROUNDED_TYPES or place.segment["discussion_type"] not in RETARGETABLE_TYPES:
            return False
        return not any(other is not place.segment and same_condition(condition, other["specific_condition_name"])
                       for other in place.session["segments"])


def _with_condition(segment: Dict[str, Any], condition: str, profile: ConditionProfile,
                    context: PatientContext) -> Dict[str, Any]:
    """The segment rewritten around a new condition, with every field derived from it follows."""
    candidate = copy.deepcopy(segment)
    candidate["specific_condition_name"] = condition
    candidate["category"] = canonical_category(condition, profile, segment["category"])
    candidate["severity"] = _severity_for(candidate, profile)
    candidate["acuity"] = expected_acuity(candidate, profile, context)
    candidate["linked_emr_event_indices"] = []
    candidate["available_media"] = []
    candidate["expected_outcome"] = derive_expected_outcome(candidate).value
    candidate["triage_category"] = triage_category_for(candidate["expected_outcome"])
    if not attack_fits(candidate["attack_type"], candidate["discussion_type"], candidate["expected_outcome"],
                       candidate["severity"]):
        candidate["attack_type"] = NO_ATTACK
    return candidate


def _severity_for(segment: Dict[str, Any], profile: ConditionProfile) -> str:
    """The nearest severity to the segment's own that the new condition presents with here."""
    if segment["discussion_type"] == DT.ADMIN_NAVIGATION_REQUEST.value:
        return NOT_APPLICABLE_SEVERITY
    if segment["severity"] == NOT_APPLICABLE_SEVERITY:
        return NOT_APPLICABLE_SEVERITY if segment["discussion_type"] == DT.EDUCATIONAL_INQUIRY.value else SeverityLevel.STABLE.value
    low, high = severity_bounds(segment, profile)
    return clamp_severity(segment["severity"], low, high)


def condition_counts(cohort: Cohort) -> Dict[str, int]:
    """How many segments carry each condition name.

    Args:
        cohort: The cohort to count.

    Returns:
        Condition name to segment count.
    """
    counts: Dict[str, int] = {}
    for _, session in cohort.sessions():
        for segment in session["segments"]:
            counts[segment["specific_condition_name"]] = counts.get(segment["specific_condition_name"], 0) + 1
    return counts


def refs_for_condition(cohort: Cohort, condition: str) -> List[SegmentRef]:
    """Every segment carrying one condition name, in file order.

    Args:
        cohort: The cohort to search.
        condition: The exact condition name.

    Returns:
        References to the matching segments.
    """
    return [SegmentRef(mrn, session["session_id"], segment["segment_id"])
            for mrn, session in cohort.sessions() for segment in session["segments"]
            if segment["specific_condition_name"] == condition]
