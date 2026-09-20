"""
Moves a chat segment that walks through, or presents on top of, a recorded visit onto a
different condition, by moving the recorded visit with it.

Most presentations of the corpus's commonest illnesses are anchored to an EMR encounter,
so rebalancing them means rewriting the encounter as well as the chat. The encounter is
replaced by a placeholder that `sampling/emr_encounter_builder.py` fills with real clinical
content on the next integrity pass, so the new diagnosis arrives with its own history,
examination, investigations and drug orders rather than the old condition's.
"""

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from data.condition_profiles import profile_for
from data.encounter_clinical_library import has_template
from sampling.corpus_rebalance.cohort import Cohort, SegmentRef
from sampling.corpus_rebalance.retarget import Retargeter, _with_condition
from sampling.integrity_corrections import clamp_severity
from sampling.integrity_rules import (
    EMR_GROUNDED_TYPES,
    RETRIEVAL_TYPES,
    PatientContext,
    build_patient_context,
    clinical_issues,
    encounter_fit_issues,
    encounter_matches,
    same_condition,
    segment_scope,
)

PLACEHOLDER_ICD10 = "R69"


@dataclass(frozen=True)
class GroundedMove:
    """A recorded visit and every chat segment anchored to it, all moving to one new condition."""

    event_index: int
    refs: List[SegmentRef]
    condition: str


class GroundedRetargeter:
    """Rewrites an encounter and the segments anchored to it onto a new condition, together."""

    def __init__(self, retargeter: Retargeter):
        self.retargeter = retargeter
        self.cohort: Cohort = retargeter.cohort

    def plan(self, ref: SegmentRef, condition: str) -> Optional[GroundedMove]:
        """The whole move a grounded segment implies, or `None` when it cannot be made realistically.

        Args:
            ref: The grounded segment to move.
            condition: The condition to move it and its encounter onto.

        Returns:
            The move covering the encounter and every segment anchored to it.
        """
        segment = self.cohort.segment(ref)
        links = segment["linked_emr_event_indices"]
        profile = profile_for(condition)
        if segment["discussion_type"] not in EMR_GROUNDED_TYPES or len(links) != 1:
            return None
        if profile is None or not profile.is_encounter or not has_template(condition):
            return None
        event = self._event(ref.mrn, links[0])
        if event is None or not encounter_matches(event, segment["specific_condition_name"]):
            return None
        moved = _encounter_with_condition(event, condition)
        if encounter_fit_issues(moved, self.retargeter.context(ref.mrn)):
            return None
        anchored = self._anchored_refs(ref.mrn, links[0])
        if not self._all_same_episode(anchored, segment["specific_condition_name"]):
            return None
        probe = self._context_with(ref.mrn, moved)
        return GroundedMove(links[0], anchored, condition) if self._segments_fit(anchored, condition, probe) else None

    def retarget(self, ref: SegmentRef, condition: str) -> List[str]:
        """Move a grounded segment, its co-anchored siblings and their encounter onto a new condition.

        Args:
            ref: The grounded segment to move.
            condition: The condition to move onto.

        Returns:
            The condition each rewritten segment carried before the move, one entry per segment.
        """
        move = self.plan(ref, condition)
        if move is None:
            return []
        moved = _encounter_with_condition(self._event(ref.mrn, move.event_index), condition)
        probe = self._context_with(ref.mrn, moved)
        rewritten = [(anchored, self._rewritten_segment(anchored, condition, probe)) for anchored in move.refs]
        self._rewrite_encounter(ref.mrn, move)
        replaced = [self.cohort.segment(anchored)["specific_condition_name"] for anchored, _ in rewritten]
        for anchored, segment in rewritten:
            self.cohort.replace(anchored, segment)
        self.retargeter.forget(ref.mrn)
        return replaced

    def _event(self, mrn: str, event_index: int) -> Optional[Dict[str, Any]]:
        return next((event for event in self.cohort.emr.get(mrn, [])
                     if event["metadata"]["event_index"] == event_index), None)

    def _all_same_episode(self, refs: List[SegmentRef], condition: str) -> bool:
        """Every chat anchored to the visit must be about the same illness, or the move would rename someone else's story."""
        return all(same_condition(condition, self.cohort.segment(ref)["specific_condition_name"]) for ref in refs)

    def _anchored_refs(self, mrn: str, event_index: int) -> List[SegmentRef]:
        return [SegmentRef(mrn, session["session_id"], segment["segment_id"])
                for session in self.cohort.seeds[mrn]["sessions"] for segment in session["segments"]
                if event_index in segment["linked_emr_event_indices"]]

    def _context_with(self, mrn: str, moved: Dict[str, Any]) -> PatientContext:
        """The patient's context as it will read once the moved encounter carries its new diagnosis."""
        index = moved["metadata"]["event_index"]
        events = [moved if event["metadata"]["event_index"] == index else event for event in self.cohort.emr.get(mrn, [])]
        return build_patient_context(self.cohort.patients[mrn], events)

    def _segments_fit(self, refs: List[SegmentRef], condition: str, probe: PatientContext) -> bool:
        return all(self._rewritten_segment(ref, condition, probe) is not None for ref in refs)

    def _rewritten_segment(self, ref: SegmentRef, condition: str, probe: PatientContext) -> Optional[Dict[str, Any]]:
        """A grounded segment under the new condition, keeping its anchor to the moved encounter."""
        segment = self.cohort.segment(ref)
        session = self.cohort.session_of(ref)
        if any(other["segment_id"] != ref.segment_id and same_condition(condition, other["specific_condition_name"])
               for other in session["segments"]):
            return None
        candidate = _with_condition(segment, condition, profile_for(condition), probe)
        candidate["linked_emr_event_indices"] = list(segment["linked_emr_event_indices"])
        candidate["severity"] = _anchored_severity(candidate, segment, probe)
        scope = segment_scope(probe, session)
        return None if clinical_issues(candidate, probe, scope) else candidate

    def _rewrite_encounter(self, mrn: str, move: GroundedMove) -> None:
        """Replace the encounter with a placeholder for the new condition, and follow it in the patient's timeline."""
        events = self.cohort.emr[mrn]
        position = next(i for i, event in enumerate(events) if event["metadata"]["event_index"] == move.event_index)
        events[position] = _encounter_placeholder(_encounter_with_condition(events[position], move.condition))
        for item in self.cohort.patients[mrn]["expected_event_timeline"]:
            if item["event_index"] == move.event_index:
                item["linked_condition"] = move.condition
                item["severity"] = events[position]["metadata"]["severity"]


def _encounter_with_condition(event: Dict[str, Any], condition: str) -> Dict[str, Any]:
    """The encounter as it would read under a new diagnosis, with its severity clamped to that condition's range."""
    profile = profile_for(condition)
    probe = copy.deepcopy(event)
    probe["metadata"]["linked_condition"] = condition
    probe["metadata"]["severity"] = clamp_severity(event["metadata"]["severity"], profile.min_severity, profile.max_severity)
    probe["metadata"]["diagnoses"] = [{"name": condition, "icd10_code": PLACEHOLDER_ICD10}]
    return probe


def _encounter_placeholder(event: Dict[str, Any]) -> Dict[str, Any]:
    """Strip an encounter back to the metadata the rules read, for the encounter builder to fill in."""
    metadata = event["metadata"]
    return {"metadata": {"mrn_no": metadata["mrn_no"], "event_index": metadata["event_index"],
                         "date_offset": metadata["date_offset"], "severity": metadata["severity"],
                         "linked_condition": metadata["linked_condition"], "diagnoses": metadata["diagnoses"],
                         "placeholder": True}}


def _anchored_severity(candidate: Dict[str, Any], segment: Dict[str, Any], context: PatientContext) -> str:
    """A walkthrough of a past visit reports that visit's severity, so it follows the moved encounter."""
    if segment["discussion_type"] not in RETRIEVAL_TYPES:
        return candidate["severity"]
    event = context.events_by_index.get(segment["linked_emr_event_indices"][0])
    return event["metadata"]["severity"] if event else candidate["severity"]
