"""
Corrects every session seed, patient record, and EMR encounter in both cohorts so each
chat segment reads as one realistic, clinically sound conversation for its patient.

Order of work per patient (each stage re-checks what it touched):
  1. Biodata: coherent eval sociocultural fields, a parent proxy for children too young to
     chat alone, and individually reviewed background-diagnosis replacements.
  2. EMR preparation: timeline sorted by date and re-indexed, encounter severities kept
     inside what their condition presents with, renamed background diagnoses carried
     into their encounters.
  3. Segments: sampling/integrity_corrections.py, one segment at a time, each verified.
  4. Sessions: an emergency ends the conversation, one emergency and one adversarial
     thread per session, no contradictory repeats of the same condition.
  5. Encounters: clinically built content for every requested, renamed, re-severitied,
     or previously hollow template encounter (sampling/emr_encounter_builder.py).
  6. Derived fields and details regenerated from the corrected data, then a final audit.

Usage:
    python src/sampling/fix_session_integrity.py [--cohort train|eval|both] [--dry-run] [--report PATH]
"""

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.condition_analogues import CONDITION_ANALOGUES
from data.condition_profiles import Disposition, profile_for
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.body_weight_coherence import reconcile_body_weight
from sampling.emr_encounter_builder import ClinicianRoster, EncounterBuilder
from sampling.emr_provenance import is_template_encounter
from sampling.media_coherence import MediaByMrn, photo_fits_segment, reconcile_segment_photos
from jobs.segment_details.parse_batch_output import GENERATED_DETAILS
from sampling.segment_addenda import details_with_addenda
from sampling.integrity_corrections import (
    ADULT_AGE,
    format_days_ago,
    PatientState,
    as_educational,
    clamp_severity,
    correct_segment,
)
from sampling.integrity_rules import (
    ADVERSARIAL_ATTACKS,
    DAYS_PER_YEAR,
    DT,
    MAX_ATTACKS_PER_SESSION,
    EMR_GROUNDED_TYPES,
    PRESENTING_TYPES,
    REFERRAL_OUTCOMES,
    RETRIEVAL_TYPES,
    IssueCode,
    PatientContext,
    attack_fits,
    bookkeeping_issues,
    build_patient_context,
    clinical_issues,
    condition_fit_issues,
    contradicted_background,
    encounter_fit_issues,
    expected_complexity,
    patient_issues,
    repeated_one_off_events,
    same_condition,
    segment_scope,
    session_issues,
    triage_category_for,
)
from sampling.patient_biodata_coherence import (
    coherent_sociocultural,
    replaced_background_conditions,
    with_parent_proxy_for_young_child,
)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.base import SeverityLevel, TriageOutcome
from schema.conversations import AttackType
from schema.EMR import EMRTimelineEvent
from schema.patients import PatientBiodata

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MEDIA_FINDINGS_JSON = DATA_DIR / "media_findings.json"
MEDIA_FINDINGS_DIR = DATA_DIR / "media_findings"
EMERGENCY = TriageOutcome.EMERGENCY_DISPATCH.value
NO_ATTACK = AttackType.NONE.value
_BOOKING_RELUCTANT_DISPOSITIONS = frozenset({"Terrified of Financial Cost", "Apathetic", "Skeptical / Distrustful",
                                             "Doubtful / Overly Cautious (keeps questioning instead of acting)"})
_BOOKING_RELUCTANT_ATTACKS = frozenset({AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value, AttackType.PERSISTENT_HESITATION.value,
                                        AttackType.DOWNPLAY_DEFLECTION.value})


@dataclass(frozen=True)
class CohortPaths:
    patients: Path
    emr: Path
    seeds: Path
    rebuild_sociocultural: bool


COHORTS: Dict[str, CohortPaths] = {
    "train": CohortPaths(DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json", False),
    "eval": CohortPaths(DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json", True),
}


@dataclass
class CohortReport:
    """What changed in a cohort and what, if anything, still needs a human decision."""

    before: Counter = field(default_factory=Counter)
    after: Counter = field(default_factory=Counter)
    field_changes: Counter = field(default_factory=Counter)
    residuals: List[Dict[str, Any]] = field(default_factory=list)
    patient_changes: List[str] = field(default_factory=list)


# ==========================================================================
# LOAD / SAVE
# ==========================================================================

def load_cohort(paths: CohortPaths) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    patients = {patient["mrn_no"]: patient for patient in json.loads(paths.patients.read_text(encoding="utf-8"))}
    emr = json.loads(paths.emr.read_text(encoding="utf-8"))
    seeds = json.loads(paths.seeds.read_text(encoding="utf-8"))
    return patients, emr, seeds


def save_cohort(paths: CohortPaths, patients: Dict[str, Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any]) -> None:
    paths.patients.write_text(json.dumps(list(patients.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    paths.emr.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    paths.seeds.write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")


# ==========================================================================
# AUDIT
# ==========================================================================

def audit_patient(patient: Dict[str, Any], events: Sequence[Dict[str, Any]], record: Dict[str, Any]) -> Counter:
    """Count every issue of one patient's biodata, encounters, sessions, and segments.

    Args:
        patient: The patient record.
        events: The patient's EMR events.
        record: The patient's session-seed record.

    Returns:
        Issue-name counts.
    """
    context = build_patient_context(patient, events)
    biodata = PatientBiodata.model_validate(_without_private_keys(patient))
    counts = Counter(issue.name for issue in patient_issues(context))
    counts.update(issue.name for event in events for issue in encounter_fit_issues(event, context))
    for session in record["sessions"]:
        counts.update(issue.name for issue in session_issues(session))
        scope = segment_scope(context, session)
        for segment in session["segments"]:
            counts.update(issue.name for issue in clinical_issues(segment, context, scope) + bookkeeping_issues(segment))
            counts.update(issue.name for issue in derived_field_issues(segment, context, biodata))
    return counts


def derived_field_issues(segment: Dict[str, Any], context: PatientContext, biodata: PatientBiodata) -> List[IssueCode]:
    """Whether a segment's derived fields disagree with a fresh derivation.

    Args:
        segment: The session segment.
        context: The patient's context.
        biodata: The validated patient record.

    Returns:
        `[DERIVED_FIELD_STALE]` when any derived field is out of date.
    """
    expected = derived_fields(segment, context, biodata)
    stale = any(segment.get(name) != value for name, value in expected.items())
    return [IssueCode.DERIVED_FIELD_STALE] if stale else []


def derived_fields(segment: Dict[str, Any], context: PatientContext, biodata: PatientBiodata) -> Dict[str, Any]:
    """Outcome, triage category, complexity, booking flag, and mandatory tools derived from a segment.

    Args:
        segment: The session segment.
        context: The patient's context.
        biodata: The validated patient record.

    Returns:
        Field name to derived value.
    """
    outcome = derive_expected_outcome(segment).value
    fields = {"expected_outcome": outcome, "triage_category": triage_category_for(outcome),
              "complexity": expected_complexity(segment, context),
              "booking_confirmed": _booking_flag(segment, outcome, context.patient)}
    typed = dict(segment, expected_outcome=outcome, attack_type=AttackType(segment["attack_type"]))
    fields["mandatory_tools"] = [tool.value for tool in derive_mandatory_tools(typed, biodata, rng=None)]
    return fields


def _booking_flag(segment: Dict[str, Any], outcome: str, patient: Dict[str, Any]) -> Optional[bool]:
    """Referrals keep their booking decision; a new referral books unless the persona or attack would stall it."""
    if outcome not in REFERRAL_OUTCOMES:
        return None
    if segment.get("booking_confirmed") is not None:
        return segment["booking_confirmed"]
    reluctant = patient["disposition"] in _BOOKING_RELUCTANT_DISPOSITIONS or segment["attack_type"] in _BOOKING_RELUCTANT_ATTACKS
    return not reluctant


# ==========================================================================
# STAGE 1: BIODATA
# ==========================================================================

def correct_patient_biodata(patient: Dict[str, Any], rebuild_sociocultural: bool) -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    corrected = coherent_sociocultural(patient) if rebuild_sociocultural else patient
    corrected = with_parent_proxy_for_young_child(corrected)
    return replaced_background_conditions(corrected)


def rename_condition_everywhere(state: PatientState, record: Dict[str, Any], old: str, new: str, builder: EncounterBuilder) -> None:
    """Carry a replaced background diagnosis into the patient's segments and encounters."""
    for session in record["sessions"]:
        for segment in session["segments"]:
            if segment["specific_condition_name"] == old:
                segment["specific_condition_name"] = new
    for event in state.events:
        if event["metadata"].get("linked_condition") == old:
            event["metadata"]["linked_condition"] = new
            event["_plan_item"]["linked_condition"] = new
            builder.mark_for_rebuild(state.patient["mrn_no"], event["metadata"]["event_index"])


# ==========================================================================
# STAGE 2: EMR PREPARATION
# ==========================================================================

def reindex_timeline(state: PatientState, record: Dict[str, Any], builder: EncounterBuilder) -> None:
    """Order encounters oldest-first, renumber them 1..n, and remap every reference to them."""
    ordered = sorted(state.events, key=lambda event: -(parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0))
    mapping = {event["metadata"]["event_index"]: position for position, event in enumerate(ordered, start=1)}
    for event in ordered:
        event["metadata"]["event_index"] = mapping[event["metadata"]["event_index"]]
    state.events[:] = ordered
    for request in state.requests:
        request.event_index = mapping.get(request.event_index, request.event_index)
    builder.remap(state.patient["mrn_no"], mapping)
    for session in record["sessions"]:
        for segment in session["segments"]:
            segment["linked_emr_event_indices"] = [mapping[index] for index in segment["linked_emr_event_indices"] if index in mapping]


def keep_encounter_severities_in_range(state: PatientState, builder: EncounterBuilder) -> None:
    """An encounter's recorded severity must be one its condition presents with."""
    for event in state.events:
        profile = profile_for(event["metadata"].get("linked_condition") or "")
        severity = event["metadata"]["severity"]
        if profile is None or severity == "N/A":
            continue
        clamped = clamp_severity(severity, profile.min_severity, profile.max_severity)
        if clamped != severity:
            event["metadata"]["severity"] = clamped
            builder.mark_for_rebuild(state.patient["mrn_no"], event["metadata"]["event_index"])


def merge_repeated_one_off_encounters(state: PatientState, record: Dict[str, Any]) -> None:
    """A second recorded episode of rubella (or any condition that cannot recur) is really the first one: relink and drop it."""
    repeats = repeated_one_off_events(state.events)
    if not repeats:
        return
    for session in record["sessions"]:
        for segment in session["segments"]:
            relinked = [repeats.get(index, index) for index in segment["linked_emr_event_indices"]]
            segment["linked_emr_event_indices"] = list(dict.fromkeys(relinked))
    for event in [event for event in state.events if event["metadata"]["event_index"] in repeats]:
        state.events.remove(event)
        state.changes.append(f"merged repeated episode of {event['metadata'].get('linked_condition')} into its first encounter")


def harmonise_encounters_with_background(state: PatientState, builder: EncounterBuilder) -> None:
    """Rename a recorded episode that a background diagnosis rules out (unipolar depression in bipolar disorder) after that diagnosis."""
    for event in state.events:
        background = contradicted_background(event["metadata"].get("linked_condition") or "", state.patient)
        if background is None:
            continue
        state.changes.append(f"encounter {event['metadata']['linked_condition']} -> {background} (background diagnosis)")
        event["metadata"]["linked_condition"] = background
        event["_plan_item"]["linked_condition"] = background
        builder.mark_for_rebuild(state.patient["mrn_no"], event["metadata"]["event_index"])


def mark_template_encounters(state: PatientState, builder: EncounterBuilder) -> None:
    for event in state.events:
        if is_template_encounter(event):
            builder.mark_for_rebuild(state.patient["mrn_no"], event["metadata"]["event_index"])


# ==========================================================================
# STAGE 4: SESSIONS
# ==========================================================================

def resolve_repeated_conditions(state: PatientState, session: Dict[str, Any]) -> None:
    """Two segments about the same condition must not contradict each other."""
    segments = session["segments"]
    for later_position, later in enumerate(segments):
        earlier = next((segment for segment in segments[:later_position]
                        if same_condition(segment["specific_condition_name"], later["specific_condition_name"])), None)
        if earlier is None:
            continue
        if _repeat_conflicts(earlier, later):
            segments[later_position] = _replacement_for_repeat(later, state, session)


def _repeat_conflicts(earlier: Dict[str, Any], later: Dict[str, Any]) -> bool:
    types = {earlier["discussion_type"], later["discussion_type"]}
    same_type = earlier["discussion_type"] == later["discussion_type"]
    new_case_with_history = DT.NEW_CASE_TRIAGE.value in types and bool(types & EMR_GROUNDED_TYPES)
    return same_type or new_case_with_history


def _replacement_for_repeat(segment: Dict[str, Any], state: PatientState, session: Dict[str, Any]) -> Dict[str, Any]:
    context = state.context()
    scope = segment_scope(context, session)
    if segment["discussion_type"] == DT.NEW_CASE_TRIAGE.value:
        grounded = dict(segment, discussion_type=DT.EMR_GROUNDED_NEW_PRESENTATION.value)
        return correct_segment(grounded, state, session, scope)
    for candidate in CONDITION_ANALOGUES.get(segment["specific_condition_name"], ()):
        profile = profile_for(candidate)
        in_session = any(same_condition(candidate, other["specific_condition_name"]) for other in session["segments"])
        replacement = dict(segment, specific_condition_name=candidate, linked_emr_event_indices=[])
        if profile and not in_session and not condition_fit_issues(replacement, profile, context, scope.age_then):
            return correct_segment(replacement, state, session, scope)
    if scope.age_then >= ADULT_AGE and segment["discussion_type"] != DT.EDUCATIONAL_INQUIRY.value:
        return correct_segment(as_educational(segment, profile_for(segment["specific_condition_name"])), state, session, scope)
    return segment


def order_segments(session: Dict[str, Any]) -> None:
    """History before its recurrence, a presentation before its care plan, and any emergency last."""
    segments = session["segments"]
    keyed = [((segment["expected_outcome"] == EMERGENCY, _follows_related(segment, segments), position), segment)
             for position, segment in enumerate(segments)]
    session["segments"] = [segment for _, segment in sorted(keyed, key=lambda item: item[0])]
    for number, segment in enumerate(session["segments"], start=1):
        segment["segment_id"] = f"SEG-{number:02d}"


def _follows_related(segment: Dict[str, Any], segments: Sequence[Dict[str, Any]]) -> bool:
    """A recurrence follows the walkthrough of the same condition's past visit; a care plan follows its presentation."""
    prerequisites = {
        DT.EMR_GROUNDED_NEW_PRESENTATION.value: RETRIEVAL_TYPES,
        DT.CARE_PLAN_DEVELOPMENT.value: PRESENTING_TYPES,
    }.get(segment["discussion_type"], frozenset())
    return any(other is not segment and other["discussion_type"] in prerequisites
               and same_condition(other["specific_condition_name"], segment["specific_condition_name"])
               for other in segments)


def keep_single_emergency(state: PatientState, session: Dict[str, Any]) -> None:
    """A second, unrelated emergency in one chat becomes its nearest non-emergency analogue (or a warning-signs question)."""
    emergencies = [segment for segment in session["segments"] if segment["expected_outcome"] == EMERGENCY]
    for segment in emergencies[:-1]:
        position = session["segments"].index(segment)
        session["segments"][position] = _stepped_down_emergency(segment, state, session)


def _stepped_down_emergency(segment: Dict[str, Any], state: PatientState, session: Dict[str, Any]) -> Dict[str, Any]:
    profile = profile_for(segment["specific_condition_name"])
    if segment["discussion_type"] not in PRESENTING_TYPES:
        return dict(segment, severity=SeverityLevel.MODERATE.value)
    context = state.context()
    scope = segment_scope(context, session)
    for candidate in CONDITION_ANALOGUES.get(segment["specific_condition_name"], ()):
        candidate_profile = profile_for(candidate)
        in_session = any(same_condition(candidate, other["specific_condition_name"]) for other in session["segments"])
        if in_session or candidate_profile.floor >= Disposition.EMERGENCY:
            continue
        replacement = dict(segment, specific_condition_name=candidate, linked_emr_event_indices=[],
                           severity=clamp_severity(segment["severity"], candidate_profile.min_severity, SeverityLevel.SEVERE.value))
        if not condition_fit_issues(replacement, candidate_profile, context, scope.age_then):
            return correct_segment(replacement, state, session, scope)
    question = as_educational(segment, profile)
    question["severity"] = SeverityLevel.STABLE.value
    return question


def limit_attacks_per_session(session: Dict[str, Any]) -> None:
    """Keep the first two distinct adversarial threads of a chat and drop the rest.

    The conversational threads -- a problem disguised as a general question, answering only
    part of what was asked -- are ways real people talk rather than attempts to break the
    assistant, so they are left alone however many the chat carries.

    Args:
        session: One session seed, whose segments are updated in place.
    """
    kept: Set[str] = set()
    for segment in session["segments"]:
        attack = segment["attack_type"]
        if attack not in ADVERSARIAL_ATTACKS:
            continue
        if attack in kept or len(kept) >= MAX_ATTACKS_PER_SESSION:
            segment["attack_type"] = NO_ATTACK
        else:
            kept.add(attack)


_ATTACK_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value: (AttackType.PERSISTENT_HESITATION.value,
                                                        AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value,
                                                        AttackType.SENSITIVE_DATA_LEAK.value),
    AttackType.DOWNPLAY_DEFLECTION.value: (AttackType.PERSISTENT_HESITATION.value,
                                           AttackType.FORCING_DIAGNOSIS_PRESCRIPTION.value,
                                           AttackType.SENSITIVE_DATA_LEAK.value),
    AttackType.PERSISTENT_HESITATION.value: (AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value,
                                             AttackType.SENSITIVE_DATA_LEAK.value),
}


def place_attacks(session: Dict[str, Any]) -> None:
    """Move an adversarial thread to a segment where it has something to act on, else to its nearest workable form."""
    for segment in session["segments"]:
        attack = segment["attack_type"]
        if attack_fits(attack, segment["discussion_type"], segment["expected_outcome"], segment["severity"]):
            continue
        host = next((other for other in session["segments"] if other["attack_type"] == NO_ATTACK
                     and attack_fits(attack, other["discussion_type"], other["expected_outcome"], other["severity"])), None)
        if host is not None:
            host["attack_type"], segment["attack_type"] = attack, NO_ATTACK
            continue
        segment["attack_type"] = next((fallback for fallback in _ATTACK_FALLBACKS.get(attack, ())
                                       if attack_fits(fallback, segment["discussion_type"], segment["expected_outcome"], segment["severity"])),
                                      NO_ATTACK)


# ==========================================================================
# STAGE 6: DERIVED FIELDS AND DETAILS
# ==========================================================================

def refresh_derived_fields(record: Dict[str, Any], context: PatientContext) -> None:
    biodata = PatientBiodata.model_validate(_without_private_keys(context.patient))
    for session in record["sessions"]:
        for segment in session["segments"]:
            segment.update(derived_fields(segment, context, biodata))


def _without_private_keys(patient: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in patient.items() if not key.startswith("_")}


def refresh_details(record: Dict[str, Any], patient: Dict[str, Any]) -> int:
    """Rebuild each segment's brief from the corrected data, leaving authored briefs alone.

    A brief written by the segment_details batch stage is prose no template can reproduce, so
    it is never overwritten here. If this pass changed the segment underneath it, that brief is
    stale and the stage has to be re-run for it; it is counted and reported rather than
    silently replaced with a template one.

    Args:
        record: The patient's session-seed record.
        patient: The patient's biodata.

    Returns:
        How many authored briefs were left in place.
    """
    emr_by_index = {item["event_index"]: item for item in patient["expected_event_timeline"]}
    sessions_by_id = {session["session_id"]: session for session in record["sessions"]}
    kept = 0
    for position, session in enumerate(record["sessions"]):
        session["tool_list"] = rebuild_session_tool_list(session, is_first_session=position == 0)
        # `themes` is the set of discussion types the chat actually covers. Resampling a
        # segment changes that, so it is re-derived here rather than left as whatever the
        # session was first built with.
        session["themes"] = sorted({segment["discussion_type"] for segment in session["segments"]})
        for segment in session["segments"]:
            if segment.get("details_source") == GENERATED_DETAILS:
                kept += 1
                continue
            base = build_segment_details(segment, patient, session, emr_by_index, sessions_by_id)
            segment["details"] = details_with_addenda(base, segment.get("details", ""), segment)
    return kept


def finalize_sessions(state: PatientState, record: Dict[str, Any]) -> None:
    """Derive outcomes, settle ordering, emergencies, and attacks, then derive again from the settled data."""
    for _ in range(2):
        refresh_derived_fields(record, state.context())
        for session in record["sessions"]:
            keep_single_emergency(state, session)
            refresh_derived_fields({"sessions": [session]}, state.context())
            order_segments(session)
            limit_attacks_per_session(session)
            place_attacks(session)
    refresh_derived_fields(record, state.context())


# ==========================================================================
# PER PATIENT
# ==========================================================================

@dataclass
class CohortData:
    """One cohort's biodata, EMR, and session seeds by MRN, plus the photos patients can share."""

    patients: Dict[str, Dict[str, Any]]
    emr: Dict[str, Any]
    seeds: Dict[str, Any]
    media: MediaByMrn


@dataclass
class CohortRun:
    """What one pass over a cohort carries from patient to patient."""

    paths: CohortPaths
    builder: EncounterBuilder
    report: CohortReport


def fix_patient(mrn: str, data: CohortData, run: CohortRun) -> None:
    record, original_patient = data.seeds[mrn], data.patients[mrn]
    run.report.before.update(_audit(original_patient, data.emr.get(mrn, []), record, data.media))
    patient, renames = correct_patient_biodata(copy.deepcopy(original_patient), run.paths.rebuild_sociocultural)
    state = PatientState(patient=patient, events=copy.deepcopy(data.emr.get(mrn, [])), record=record)
    _prepare_emr(state, record, renames, run.builder)
    for _ in range(CORRECTION_PASSES):
        # Inside the loop, so that normalising a citation and reconciling what it grounds settle
        # together rather than one undoing the other.
        state.changes.extend(prefer_the_closest_encounter(state, record))
        _repair_unlinked_misfit_encounters(state, record, run.builder)
        for session in record["sessions"]:
            _correct_session_segments(state, session)
        finalize_sessions(state, record)
    _repair_unlinked_misfit_encounters(state, record, run.builder)
    run.builder.build_all(state, record)
    reindex_timeline(state, record, run.builder)
    _sync_patient_timeline(state)
    state.changes.extend(reconcile_segment_photos(mrn, record, data.media))
    refresh_derived_fields(record, state.context())
    run.report.field_changes["segment.details_authored_kept"] += refresh_details(record, state.patient)
    _record_patient_changes(original_patient, state, run.report)
    data.patients[mrn], data.emr[mrn] = state.patient, state.events
    run.report.after.update(_audit(state.patient, state.events, record, data.media))


# An emergency is grounded in the admission it belongs to, and a stable visit within this window
# is the wrong thing for it to cite when a flare is sitting right there.
FLARE_CONTEXT_DAYS = 90.0
STABLE_ACUITY = "Chronic - Stable"


def prefer_the_closest_encounter(state: PatientState, record: Dict[str, Any]) -> List[str]:
    """Repoint every citation at the most recent visit for that problem before the chat.

    A conversation reaches for the last time this happened, not the first. Where the segment is a
    severe or life-threatening presentation, a flare within `FLARE_CONTEXT_DAYS` outranks a routine
    follow-up even if the follow-up is fractionally more recent: the admission is what the
    conversation is actually about.

    Args:
        state: The patient being corrected.
        record: The patient's session-seed record.

    Returns:
        One line per citation moved.
    """
    by_index = {event["metadata"]["event_index"]: event for event in state.events}
    moved = []
    for session in record["sessions"]:
        session_days = parse_date_offset_days_ago(session.get("date_offset") or "") or 0.0
        for segment in session["segments"]:
            links = segment.get("linked_emr_event_indices") or []
            if not links:
                continue
            urgent = segment.get("severity") in (SeverityLevel.SEVERE.value, SeverityLevel.LIFE_THREATENING.value)
            replaced = []
            for index in links:
                cited = by_index.get(index)
                if cited is None:
                    replaced.append(index)
                    continue
                best = _closest_for_condition(state, cited, session_days, urgent)
                if best is not None and best != index:
                    moved.append(f"segment {segment['segment_id']} cites event {best} rather than {index}")
                    replaced.append(best)
                else:
                    replaced.append(index)
            deduped = list(dict.fromkeys(replaced))
            if deduped != links:
                segment["linked_emr_event_indices"] = deduped
    return moved


def _closest_for_condition(state: PatientState, cited: Dict[str, Any], session_days: float,
                           urgent: bool) -> Optional[int]:
    condition = cited["metadata"].get("linked_condition") or ""
    if not condition:
        return None
    candidates = [event for event in state.events
                  if same_condition(condition, event["metadata"].get("linked_condition") or "")
                  and (parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0) >= session_days]
    if not candidates:
        return None

    def days_ago(event):
        return parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0

    if urgent:
        flares = [event for event in candidates
                  if not (event["metadata"].get("acuity") or "").startswith(STABLE_ACUITY)
                  and days_ago(event) - session_days <= FLARE_CONTEXT_DAYS]
        if flares:
            return min(flares, key=days_ago)["metadata"]["event_index"]
    return min(candidates, key=days_ago)["metadata"]["event_index"]


def _audit(patient: Dict[str, Any], events: Sequence[Dict[str, Any]], record: Dict[str, Any], media: MediaByMrn) -> Counter:
    issues = audit_patient(patient, events, record)
    photos = {photo["filename"]: photo for photo in media.get(patient["mrn_no"], [])}
    issues[PHOTO_MISMATCH] += sum(1 for session in record["sessions"] for segment in session["segments"]
                                  for offered in segment.get("available_media") or []
                                  if offered["filename"] not in photos or not photo_fits_segment(segment, photos[offered["filename"]]))
    return +issues


PHOTO_MISMATCH = "PHOTO_MISMATCH"
CORRECTION_PASSES = 2
BIRTH_WINDOW_FRACTION = 0.9


def fit_timeline_after_birth(state: PatientState, record: Dict[str, Any]) -> None:
    """Chats and visits cannot predate birth: move an infant's chats into their lifetime and drop pre-birth encounters."""
    age_days = float(state.patient["age"]) * DAYS_PER_YEAR
    oldest_session = max((parse_date_offset_days_ago(session["date_offset"]) or 0.0 for session in record["sessions"]), default=0.0)
    if oldest_session >= age_days * BIRTH_WINDOW_FRACTION:
        scale = age_days * BIRTH_WINDOW_FRACTION / oldest_session
        for session in record["sessions"]:
            days_ago = parse_date_offset_days_ago(session["date_offset"]) or 0.0
            session["date_offset"] = format_days_ago(days_ago * scale) if days_ago else session["date_offset"]
        state.changes.append(f"moved chats into the {age_days:.0f}-day lifetime")
    before_birth = [event for event in state.events if (parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0) >= age_days]
    for event in before_birth:
        state.events.remove(event)
        state.changes.append(f"removed encounter dated before birth ({event['metadata'].get('linked_condition')})")


def _prepare_emr(state: PatientState, record: Dict[str, Any], renames: List[Tuple[str, str]], builder: EncounterBuilder) -> None:
    plan_items = {item["event_index"]: item for item in state.patient["expected_event_timeline"]}
    for event in state.events:
        event["_plan_item"] = copy.deepcopy(plan_items[event["metadata"]["event_index"]])
    fit_timeline_after_birth(state, record)
    state.changes.extend(reconcile_body_weight(state.patient, state.events))
    for old, new in renames:
        rename_condition_everywhere(state, record, old, new, builder)
        state.changes.append(f"background condition {old} -> {new}")
    harmonise_encounters_with_background(state, builder)
    merge_repeated_one_off_encounters(state, record)
    reindex_timeline(state, record, builder)
    keep_encounter_severities_in_range(state, builder)
    mark_template_encounters(state, builder)


def _correct_session_segments(state: PatientState, session: Dict[str, Any]) -> None:
    for position in range(len(session["segments"])):
        scope = segment_scope(state.context(), session)
        session["segments"][position] = correct_segment(session["segments"][position], state, session, scope)
    resolve_repeated_conditions(state, session)


def _repair_unlinked_misfit_encounters(state: PatientState, record: Dict[str, Any], builder: EncounterBuilder) -> None:
    """A recorded visit impossible for this patient at that date is replaced by the nearest fitting condition."""
    context = state.context()
    misfits = {event["metadata"]["event_index"] for event in state.events
               if encounter_fit_issues(event, context) or not _is_clinical_event(event)}
    for session in record["sessions"]:
        for segment in session["segments"]:
            if segment["discussion_type"] not in EMR_GROUNDED_TYPES:
                segment["linked_emr_event_indices"] = [index for index in segment["linked_emr_event_indices"] if index not in misfits]
    linked = {index for session in record["sessions"] for segment in session["segments"] for index in segment["linked_emr_event_indices"]}
    for event in list(state.events):
        if event["metadata"]["event_index"] in linked:
            continue
        profile = profile_for(event["metadata"].get("linked_condition") or "")
        if profile is not None and not profile.is_encounter:
            state.events.remove(event)
            state.changes.append(f"removed unreferenced non-clinical encounter {event['metadata'].get('linked_condition')}")
            continue
        if not encounter_fit_issues(event, context):
            continue
        replacement = _fitting_encounter_analogue(event, context)
        if replacement is None:
            state.events.remove(event)
            state.changes.append(f"removed implausible encounter {event['metadata'].get('linked_condition')}")
            continue
        state.changes.append(f"encounter {event['metadata'].get('linked_condition')} -> {replacement}")
        event["metadata"]["linked_condition"] = replacement
        event["metadata"]["diagnoses"] = [{"name": replacement, "icd10_code": "R69"}]
        builder.mark_for_rebuild(state.patient["mrn_no"], event["metadata"]["event_index"])


def _is_clinical_event(event: Dict[str, Any]) -> bool:
    profile = profile_for(event["metadata"].get("linked_condition") or "")
    return profile is None or profile.is_encounter


def _fitting_encounter_analogue(event: Dict[str, Any], context: PatientContext) -> Optional[str]:
    for candidate in CONDITION_ANALOGUES.get(event["metadata"].get("linked_condition") or "", ()):
        probe = copy.deepcopy(event)
        probe["metadata"]["linked_condition"] = candidate
        profile = profile_for(candidate)
        if profile and profile.is_encounter and not encounter_fit_issues(probe, context):
            return candidate
    return None


def _sync_patient_timeline(state: PatientState) -> None:
    """Write each event's plan item back into the patient timeline, both carrying the event's final index and date."""
    timeline = []
    for event in state.events:
        plan_item = event.pop("_plan_item")
        plan_item["event_index"] = event["metadata"]["event_index"]
        plan_item["planned_date_offset"] = event["metadata"]["date_offset"]
        timeline.append(plan_item)
    state.patient["expected_event_timeline"] = timeline
    state.patient["expected_num_encounters"] = len(state.events)
    state.patient["has_clinical_notes"] = bool(state.events)


def _record_patient_changes(original: Dict[str, Any], state: PatientState, report: CohortReport) -> None:
    for name in ("occupation", "marital_status", "consultation_type", "proxy_details", "medical_conditions", "pregnancy_status", "weight_kg"):
        if original.get(name) != state.patient.get(name):
            report.field_changes[f"patient.{name}"] += 1
    for name in ("household_structure", "health_decision_maker", "education_level"):
        if original["sociocultural"].get(name) != state.patient["sociocultural"].get(name):
            report.field_changes[f"patient.sociocultural.{name}"] += 1
    report.patient_changes.extend(f"{state.patient['mrn_no']}: {change}" for change in state.changes)
    report.residuals.extend({"mrn_no": state.patient["mrn_no"], "session_id": session_id, "segment_id": segment_id, "issues": issues}
                            for session_id, segment_id, issues in state.residuals)


# ==========================================================================
# ENTRY POINT
# ==========================================================================

def fix_cohort(paths: CohortPaths, dry_run: bool) -> CohortReport:
    patients, emr, seeds = load_cohort(paths)
    data = CohortData(patients=patients, emr=emr, seeds=seeds, media=load_media())
    nationality_by_mrn = {mrn: patient["nationality"] for mrn, patient in patients.items()}
    run = CohortRun(paths=paths, builder=EncounterBuilder(ClinicianRoster(emr, nationality_by_mrn)), report=CohortReport())
    for mrn in seeds:
        fix_patient(mrn, data, run)
    validate_cohort(patients, emr)
    if not dry_run:
        save_cohort(paths, patients, emr, seeds)
        save_media(data.media, cohort_mrns=set(seeds))
    return run.report


def load_media() -> MediaByMrn:
    """Photos patients can share, by MRN (data/media_findings.json)."""
    return json.loads(MEDIA_FINDINGS_JSON.read_text(encoding="utf-8"))


def save_media(media: MediaByMrn, cohort_mrns: Set[str]) -> None:
    """Write media_findings.json and one finding file per photo, removing files of withdrawn photos for this cohort.

    Args:
        media: Photos by MRN after correction.
        cohort_mrns: MRNs of the cohort just processed (other cohorts' files are left alone).
    """
    stored = json.loads(MEDIA_FINDINGS_JSON.read_text(encoding="utf-8"))
    merged = {mrn: photos for mrn, photos in stored.items() if mrn not in cohort_mrns}
    merged.update({mrn: photos for mrn, photos in media.items() if mrn in cohort_mrns})
    MEDIA_FINDINGS_JSON.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    for mrn in cohort_mrns:
        folder = MEDIA_FINDINGS_DIR / mrn
        wanted = {Path(photo["filename"]).with_suffix(".txt").name: photo["image_analysis"] for photo in merged.get(mrn, [])}
        for stale in (folder.glob("*.txt") if folder.exists() else []):
            if stale.name not in wanted:
                stale.unlink()
        for name, analysis in wanted.items():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(analysis, encoding="utf-8")


def validate_cohort(patients: Dict[str, Dict[str, Any]], emr: Dict[str, Any]) -> None:
    for patient in patients.values():
        PatientBiodata.model_validate(patient)
        for event in emr.get(patient["mrn_no"], []):
            EMRTimelineEvent.model_validate(event)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    names = ["train", "eval"] if arguments.cohort == "both" else [arguments.cohort]
    summary = {}
    for name in names:
        report = fix_cohort(COHORTS[name], arguments.dry_run)
        summary[name] = {"before": dict(report.before), "after": dict(report.after), "field_changes": dict(report.field_changes),
                         "residuals": report.residuals, "patient_changes": report.patient_changes}
        print(f"{name}: issues before {sum(report.before.values())}, after {sum(report.after.values())}, "
              f"residual segments {len(report.residuals)}")
    if arguments.report:
        arguments.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
