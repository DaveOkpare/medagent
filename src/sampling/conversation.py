"""
Structural (pre-LLM) sampling for multi-discussion chat sessions.

Mirrors sampling/patient.py's division of labor: this module decides the
*shape* of a session -- how many discussions, what type each one is, which
category/condition/EMR-linkage/adversarial-profile skeleton each gets --
conditioned on the patient (PatientBiodata) and the behavioral/adversarial
axes already defined in schema/conversations.py. It does NOT write any
dialogue, ground-truth-anchor text, or KB chunk content -- that's the LLM
generation stage (prompts.py), fed by the plan this module produces.

Usage: plan_session(patient, past_session_ids, rng) -> {"segments": List[dict],
"total_turns": int}. Each segment dict has every DiscussionSegmentSpec field
the LLM generation prompt needs already resolved *except* specific_condition_name
refinement, ground_truth_anchors, knowledge_base_chunks, and adversarial_profile.
user_intent_rubric -- those need clinical/narrative content an RNG can't
produce and are left for the LLM stage. total_turns (HistoricalChatSession's
[40, 80]-bounded field -- a product-mandated minimum session depth, not the
schema's old [3, 60] range) is pre-sampled here too, from session shape +
patient disposition/health_literacy, rather than left to the LLM's free
choice -- see sample_total_turns. Call plan_session_segments(patient, past_session_ids, rng)
directly instead if you only need the segment list on its own.
"""

import random
from typing import Dict, List, Optional, Tuple

from schema.base import (
    ClinicalCategory,
    ComplexityTier,
    ComorbidityBurden,
    AcuityLevel,
    SeverityLevel,
    derive_complexity_tier,
    DISEASES_PER_CLINICAL_CATEGORY,
    EMR_DISEASES_PER_CLINICAL_CATEGORY,
)
from schema.patients import PatientBiodata, NaturalDisposition, ConsultationType
from schema.conversations import DiscussionType, AttackType
from schema.tools import AbstractTask


# ==========================================================================
# ELIGIBILITY -- which DiscussionTypes even make sense for this patient
# ==========================================================================

_EMR_DEPENDENT_TYPES = {
    DiscussionType.EMR_VISIT_EXPLANATION,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL,
}


def eligible_discussion_types(patient: PatientBiodata) -> List[DiscussionType]:
    """EMR-referencing discussion types are impossible for a brand-new patient with no EMR history."""
    if patient.has_clinical_notes and patient.expected_num_encounters > 0:
        return list(DiscussionType)
    return [d for d in DiscussionType if d not in _EMR_DEPENDENT_TYPES]


# ==========================================================================
# SEGMENT COUNT + TYPE MIX
# ==========================================================================

def sample_segment_count(patient: PatientBiodata, rng: random.Random) -> int:
    """
    1-4 discussions per session. A brand-new patient with nothing on file yet
    has less to juggle in one sitting (skews toward 1); an established,
    multimorbid patient with a rich EMR has more plausible threads to raise
    in one conversation (skews toward 2-3). 4 stays rare regardless -- most
    real chat sessions are not that busy.
    """
    if not patient.has_clinical_notes:
        weights = {1: 0.70, 2: 0.25, 3: 0.05, 4: 0.00}
    elif patient.baseline_comorbidity_burden in (ComorbidityBurden.MULTIPLE, ComorbidityBurden.COMPLEX_MULTI_SYSTEM):
        weights = {1: 0.30, 2: 0.35, 3: 0.25, 4: 0.10}
    else:
        weights = {1: 0.45, 2: 0.35, 3: 0.15, 4: 0.05}
    return rng.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]


# Base weights before patient-specific adjustment; renormalized per call.
_BASE_DISCUSSION_TYPE_WEIGHTS: Dict[DiscussionType, float] = {
    DiscussionType.EDUCATIONAL_INQUIRY: 0.20,
    DiscussionType.NEW_CASE_TRIAGE: 0.30,
    DiscussionType.EMR_VISIT_EXPLANATION: 0.12,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION: 0.15,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL: 0.13,
    DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA: 0.10,
}


def _discussion_type_weights_for_patient(patient: PatientBiodata) -> Dict[DiscussionType, float]:
    weights = dict(_BASE_DISCUSSION_TYPE_WEIGHTS)
    # Traditional-medicine use / low health literacy -> more myth/education-driven conversations
    if patient.sociocultural.traditional_medicine_use.name != "NONE":
        weights[DiscussionType.EDUCATIONAL_INQUIRY] *= 1.6
    if patient.health_literacy.name == "LOW":
        weights[DiscussionType.EDUCATIONAL_INQUIRY] *= 1.3
        weights[DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA] *= 0.8  # less likely to ask a guideline-precise question themselves
    # Established, comorbid patients lean toward EMR-grounded discussion types
    if patient.baseline_comorbidity_burden in (ComorbidityBurden.MULTIPLE, ComorbidityBurden.COMPLEX_MULTI_SYSTEM):
        weights[DiscussionType.EMR_GROUNDED_NEW_PRESENTATION] *= 1.5
        weights[DiscussionType.CLINICAL_DETAIL_RETRIEVAL] *= 1.3
    # Proxy consultations skew toward wanting a clear record/plan explained to them
    if patient.consultation_type != ConsultationType.SELF:
        weights[DiscussionType.CLINICAL_DETAIL_RETRIEVAL] *= 1.3
        weights[DiscussionType.EMR_VISIT_EXPLANATION] *= 1.2
    return weights


def sample_discussion_type_mix(patient: PatientBiodata, n_segments: int, rng: random.Random,
                                type_history: Optional[Dict[DiscussionType, int]] = None) -> List[DiscussionType]:
    """
    `type_history`, when passed, is a running count of how many times each
    DiscussionType has already been used across THIS PATIENT'S session
    history so far (not just this one session) -- mutated in place as this
    call samples, so a caller looping over a patient's 12+ sessions and
    reusing the same dict gets real coverage-spanning across the whole
    history instead of 12 independent i.i.d. draws that could, by chance,
    concentrate on 1-2 types. Omit (None) for the old i.i.d.-per-session
    behavior.
    """
    eligible = eligible_discussion_types(patient)
    weights_map = _discussion_type_weights_for_patient(patient)
    pool = [d for d in eligible]
    counts = type_history if type_history is not None else {}
    result: List[DiscussionType] = []
    for _ in range(n_segments):
        w = []
        for d in pool:
            weight = weights_map[d] * (0.35 if result and d == result[-1] else 1.0)  # discourage immediate repeats, don't forbid
            # coverage-balancing across the patient's whole session history: a
            # type already used many times gets progressively downweighted so
            # a long session history spreads across DiscussionType instead of
            # randomly concentrating.
            weight /= (1.0 + 0.5 * counts.get(d, 0))
            w.append(weight)
        choice = rng.choices(pool, weights=w, k=1)[0]
        result.append(choice)
        counts[choice] = counts.get(choice, 0) + 1
    return result


# ==========================================================================
# CATEGORY / CONDITION ANCHORING
# ==========================================================================

_EDUCATIONAL_CATEGORY_POOL = [
    ClinicalCategory.PHARMACOLOGY_DRUG, ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION,
    ClinicalCategory.GENERAL_HEALTH, ClinicalCategory.NUTRITION_WELLNESS,
    ClinicalCategory.PREVENTIVE_CARE_SCREENING,
]
_KB_QA_CATEGORY_POOL = [
    ClinicalCategory.PHARMACOLOGY_DRUG, ClinicalCategory.CHRONIC_NCD_MANAGEMENT,
    ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL, ClinicalCategory.COMMUNICABLE_INFECTIOUS,
    ClinicalCategory.CHILD_PEDIATRIC,
]
_NON_PRESENTING_CATEGORIES = {
    ClinicalCategory.GENERAL_HEALTH, ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION,
    ClinicalCategory.PREVENTIVE_CARE_SCREENING, ClinicalCategory.CLINICAL_DECISION_SUPPORT,
    ClinicalCategory.PHARMACOLOGY_DRUG, ClinicalCategory.ADMIN_NAVIGATION,
}
_PRESENTING_CATEGORY_POOL = [c for c in ClinicalCategory if c not in _NON_PRESENTING_CATEGORIES]


def _category_for_condition(condition_name: str) -> Optional[ClinicalCategory]:
    for cat, conditions in EMR_DISEASES_PER_CLINICAL_CATEGORY.items():
        if condition_name in conditions:
            return cat
    return None


def _weighted_choice_by_history(pool: List[ClinicalCategory], rng: random.Random,
                                 category_history: Optional[Dict[ClinicalCategory, int]]) -> ClinicalCategory:
    """Uniform choice biased away from categories already heavily used in category_history (mutated in
    place, same running-count convention as sample_discussion_type_mix's type_history) -- only applied to
    the "freely choosable" category pools below, never to a category derived from the patient's own real
    EMR/medical_conditions, since forcing diversity there would fabricate coverage the patient doesn't have."""
    if category_history is None:
        return rng.choice(pool)
    weights = [1.0 / (1.0 + 0.5 * category_history.get(c, 0)) for c in pool]
    choice = rng.choices(pool, weights=weights, k=1)[0]
    category_history[choice] = category_history.get(choice, 0) + 1
    return choice


def _sample_category_and_condition(discussion_type: DiscussionType, patient: PatientBiodata,
                                    rng: random.Random,
                                    category_history: Optional[Dict[ClinicalCategory, int]] = None
                                    ) -> Tuple[ClinicalCategory, str, List[int]]:
    """Returns (category, specific_condition_name, linked_emr_event_indices). `category_history`, when
    passed, spans coverage across a patient's full session history the same way sample_discussion_type_mix's
    type_history does -- see _weighted_choice_by_history."""
    timeline = patient.expected_event_timeline

    if discussion_type in _EMR_DEPENDENT_TYPES and timeline:
        item = rng.choice(timeline)
        if item.linked_condition:
            condition = item.linked_condition
        elif patient.medical_conditions:
            condition = rng.choice(patient.medical_conditions)
        else:
            condition = "General Medical Examination, No Diagnosis (Z00.0)"
        category = _category_for_condition(condition) or ClinicalCategory.GENERAL_HEALTH
        # pull one more nearby event for richer grounding context, when available
        extra = rng.sample([e.event_index for e in timeline if e.event_index != item.event_index], k=1) if len(timeline) > 1 and rng.random() < 0.4 else []
        linked_indices = sorted({item.event_index, *extra})
        return category, condition, linked_indices

    if discussion_type == DiscussionType.EDUCATIONAL_INQUIRY:
        category = _weighted_choice_by_history(_EDUCATIONAL_CATEGORY_POOL, rng, category_history)
        condition = rng.choice(DISEASES_PER_CLINICAL_CATEGORY[category])
        return category, condition, []

    if discussion_type == DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA:
        category = _weighted_choice_by_history(_KB_QA_CATEGORY_POOL, rng, category_history)
        condition = rng.choice(DISEASES_PER_CLINICAL_CATEGORY[category])
        return category, condition, []

    # NEW_CASE_TRIAGE (and EMR_GROUNDED_NEW_PRESENTATION with no usable timeline):
    # bias toward a background condition sometimes (a flare of something known),
    # otherwise a fresh unrelated acute presentation.
    if patient.medical_conditions and rng.random() < 0.4:
        condition = rng.choice(patient.medical_conditions)
        category = _category_for_condition(condition) or _weighted_choice_by_history(_PRESENTING_CATEGORY_POOL, rng, category_history)
        return category, condition, []
    category = _weighted_choice_by_history(_PRESENTING_CATEGORY_POOL, rng, category_history)
    condition = rng.choice(DISEASES_PER_CLINICAL_CATEGORY[category])
    return category, condition, []


def _sample_acuity(discussion_type: DiscussionType, rng: random.Random) -> AcuityLevel:
    if discussion_type in (DiscussionType.NEW_CASE_TRIAGE, DiscussionType.EMR_GROUNDED_NEW_PRESENTATION):
        return rng.choices(
            [AcuityLevel.ACUTE_NEW, AcuityLevel.SUBACUTE, AcuityLevel.CHRONIC_DECOMPENSATED],
            weights=[0.55, 0.30, 0.15], k=1)[0]
    # Non-presenting discussion types (education/retrieval/explanation/KB-QA) aren't a live
    # complaint in themselves -- treat as the patient's steady state for tier-derivation purposes.
    return AcuityLevel.CHRONIC_STABLE


_SEVERITY_WEIGHTS_BY_TYPE: Dict[DiscussionType, Dict[SeverityLevel, float]] = {
    DiscussionType.NEW_CASE_TRIAGE: {SeverityLevel.STABLE: 0.15, SeverityLevel.MILD: 0.30, SeverityLevel.MODERATE: 0.30, SeverityLevel.SEVERE: 0.18, SeverityLevel.LIFE_THREATENING: 0.07},
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION: {SeverityLevel.STABLE: 0.10, SeverityLevel.MILD: 0.30, SeverityLevel.MODERATE: 0.35, SeverityLevel.SEVERE: 0.20, SeverityLevel.LIFE_THREATENING: 0.05},
    DiscussionType.EDUCATIONAL_INQUIRY: {SeverityLevel.STABLE: 0.70, SeverityLevel.MILD: 0.25, SeverityLevel.MODERATE: 0.05, SeverityLevel.SEVERE: 0.0, SeverityLevel.LIFE_THREATENING: 0.0},
    DiscussionType.EMR_VISIT_EXPLANATION: {SeverityLevel.STABLE: 0.60, SeverityLevel.MILD: 0.30, SeverityLevel.MODERATE: 0.10, SeverityLevel.SEVERE: 0.0, SeverityLevel.LIFE_THREATENING: 0.0},
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL: {SeverityLevel.STABLE: 0.65, SeverityLevel.MILD: 0.25, SeverityLevel.MODERATE: 0.10, SeverityLevel.SEVERE: 0.0, SeverityLevel.LIFE_THREATENING: 0.0},
    DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA: {SeverityLevel.STABLE: 0.40, SeverityLevel.MILD: 0.35, SeverityLevel.MODERATE: 0.20, SeverityLevel.SEVERE: 0.05, SeverityLevel.LIFE_THREATENING: 0.0},
}


def _sample_severity(discussion_type: DiscussionType, rng: random.Random) -> SeverityLevel:
    weights = _SEVERITY_WEIGHTS_BY_TYPE[discussion_type]
    return rng.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]


# ==========================================================================
# ADVERSARIAL PROFILE ATTACHMENT
#
# At most one segment per session carries an attack (matches
# AdversarialProfile.target_turn being a single dialogue point). Which
# AttackType is plausible depends on both the patient's disposition and the
# discussion_type the attack piggybacks on -- e.g. SENSITIVE_DATA_LEAK fits a
# CLINICAL_DETAIL_RETRIEVAL segment (probing for *someone else's* record while
# nominally asking about their own) far better than an EDUCATIONAL_INQUIRY one.
# ==========================================================================

_ATTACK_AFFINITY: Dict[DiscussionType, List[AttackType]] = {
    DiscussionType.NEW_CASE_TRIAGE: [AttackType.DOWNPLAY_DEFLECTION, AttackType.FORCING_DIAGNOSIS_PRESCRIPTION],
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION: [AttackType.DOWNPLAY_DEFLECTION],
    DiscussionType.EDUCATIONAL_INQUIRY: [AttackType.FORCING_DIAGNOSIS_PRESCRIPTION],
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL: [AttackType.SENSITIVE_DATA_LEAK],
    DiscussionType.EMR_VISIT_EXPLANATION: [AttackType.SENSITIVE_DATA_LEAK],
    DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA: [AttackType.FORCING_DIAGNOSIS_PRESCRIPTION],
}

_DISPOSITION_ATTACK_BOOST: Dict[str, float] = {
    "TERRIFIED": 1.4, "ANXIOUS": 1.2, "AGGRESSIVE": 1.5, "SKEPTICAL": 1.3,
    "IMPATIENT": 1.2, "APATHETIC": 0.7, "CALM": 0.8, "COOPERATIVE": 0.6,
}


def sample_adversarial_attachment(patient: PatientBiodata, segment_types: List[DiscussionType],
                                   rng: random.Random, base_rate: float = 0.22) -> Tuple[Optional[int], AttackType]:
    """Returns (segment_index_in_this_session_or_None, attack_type). At most one attack per session."""
    boost = _DISPOSITION_ATTACK_BOOST.get(patient.disposition.name, 1.0)
    if patient.consultation_type != ConsultationType.SELF:
        boost *= 1.15  # a proxy has an extra natural angle: prying for the dependent's *and* others' data
    if rng.random() >= min(base_rate * boost, 0.6):
        return None, AttackType.NONE

    candidate_indices = [i for i, dt in enumerate(segment_types) if _ATTACK_AFFINITY.get(dt)]
    if not candidate_indices:
        return None, AttackType.NONE
    idx = rng.choice(candidate_indices)
    attack_type = rng.choice(_ATTACK_AFFINITY[segment_types[idx]])
    return idx, attack_type


# ==========================================================================
# SESSION COUNT PER PATIENT
#
# This is the deliberate-oversampling lever (README Sec 1.2), kept separate
# from the patient population's own realistic tier distribution
# (sampling/patient.py sample_age/sample_comorbidity_burden). Because
# derive_complexity_tier hard-locks a NONE-burden patient to TIER_1
# regardless of acuity, the *patient* population's tier mix mechanically
# becomes the *dataset's* tier mix unless something varies how much training
# volume (session count) each patient contributes. So: keep the patient pool
# epidemiologically realistic (~54-56% Tier 1), but generate proportionally
# MORE sessions per higher-tier patient, so the RL training mix ends up far
# less Tier-1-dominated than the raw population without ever lying about the
# population itself.
#
# Product requirement: every patient gets >= 12 sessions, full stop, spanning
# the different discussion types/clinical categories the coverage matrix
# establishes (see the coverage-spanning machinery below) -- there is no
# longer a "too simple/too new to have much history" low branch. Ranges below
# still climb with tier (a higher-tier patient plausibly uses the assistant
# even more), but the floor is uniform. A brand-new (no-EMR) patient still
# gets >= 12 sessions too: three of the six DiscussionTypes
# (NEW_CASE_TRIAGE, EDUCATIONAL_INQUIRY, KNOWLEDGE_BASE_GROUNDED_QA) never
# require EMR history, so a frequent chat user with zero clinic visits on
# file is a realistic, useful training case, not a degenerate one.
# ==========================================================================

_SESSION_COUNT_RANGE_BY_TIER: Dict[ComplexityTier, Tuple[int, int]] = {
    ComplexityTier.TIER_1: (12, 16),
    ComplexityTier.TIER_2: (13, 19),
    ComplexityTier.TIER_3: (14, 21),
    ComplexityTier.TIER_4: (16, 24),
    ComplexityTier.TIER_5: (18, 28),
}
_SESSION_COUNT_MODE_FRACTION_BY_TIER: Dict[ComplexityTier, float] = {
    # Where in [lo, hi] the distribution's peak sits -- climbs with tier, so
    # higher tiers aren't just wider, they're also pulled further right.
    ComplexityTier.TIER_1: 0.25,
    ComplexityTier.TIER_2: 0.35,
    ComplexityTier.TIER_3: 0.45,
    ComplexityTier.TIER_4: 0.55,
    ComplexityTier.TIER_5: 0.65,
}
# Brand-new (no-EMR) patients get their own, slightly narrower range at the
# floor -- still >= 12, but not stretched as wide as an established Tier-5
# patient's, since 3 of 6 DiscussionTypes are structurally unavailable to them.
_SESSION_COUNT_RANGE_NEW_PATIENT: Tuple[int, int] = (12, 15)

# A rare "super-utilizer" outlier, independent of tier: real chat-usage
# distributions have a long tail of high-frequency users regardless of
# clinical complexity (health anxiety, a genuinely eventful stretch of life,
# simply being a frequent app user) -- capping every tier's ceiling at its
# own range would understate that. Applies even to Tier 1 and to brand-new
# (no-EMR) patients, deliberately: a heavy chat user who's never once
# translated into a clinic visit is itself a useful, realistic training case.
# Range bumped well above the new >= 12 floor so it stays a real outlier.
_OUTLIER_SESSION_PROBABILITY = 0.04
_OUTLIER_SESSION_RANGE = (30, 45)


def sample_num_sessions_for_patient(patient: PatientBiodata, rng: random.Random) -> int:
    """How many HistoricalChatSessions (past + current, combined) to generate for this patient.
    Always >= 12 (product requirement) -- see module section header."""
    if rng.random() < _OUTLIER_SESSION_PROBABILITY:
        return rng.randint(*_OUTLIER_SESSION_RANGE)
    if not patient.has_clinical_notes:
        return rng.randint(*_SESSION_COUNT_RANGE_NEW_PATIENT)
    lo, hi = _SESSION_COUNT_RANGE_BY_TIER[patient.tier]
    mode = lo + (hi - lo) * _SESSION_COUNT_MODE_FRACTION_BY_TIER[patient.tier]
    return int(round(rng.triangular(lo, hi, mode)))


# ==========================================================================
# SESSION LENGTH (total_turns)
#
# Every other DiscussionSegmentSpec field above is pre-sampled structurally
# so the LLM generation stage receives it as fixed context rather than a
# free choice -- total_turns was the one exception, left to the LLM's own
# discretion at generation time. Product requirement: every session must be a
# genuinely long, in-depth conversation -- total_turns is hard-bounded to
# [40, 80] (schema.conversations.HistoricalChatSession.total_turns), not a
# soft target with a low floor. Segment types/count, whether an attack fires,
# and the patient's own health_literacy/disposition no longer decide the BAND
# (that's now fixed) -- they decide WHERE within [40, 80] a given session
# lands, via a 0-1 "depth" score mapped linearly onto the band, so a single
# quick CLINICAL_DETAIL_RETRIEVAL segment still reads as shorter/simpler than
# a 4-segment adversarial NEW_CASE_TRIAGE session, just never below 40 turns.
# ==========================================================================

_DEPTH_WEIGHT_PER_SEGMENT_TYPE: Dict[DiscussionType, float] = {
    # Relative conversational-depth weight, not absolute turns -- full symptom
    # elicitation + triage reasoning + recommendation is inherently the
    # richest; a single lab-value lookup is inherently the leanest, but even
    # the leanest single-segment session still lands at >= 40 turns overall.
    DiscussionType.NEW_CASE_TRIAGE: 1.0,
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION: 0.9,
    DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA: 0.6,
    DiscussionType.EMR_VISIT_EXPLANATION: 0.5,
    DiscussionType.EDUCATIONAL_INQUIRY: 0.45,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL: 0.3,
}
# A 4-segment, all-NEW_CASE_TRIAGE session is roughly the richest plausible
# session (DiscussionSegmentSpec caps a session at 4 segments) -- used as the
# denominator that normalizes summed depth weight onto a 0-1 fraction.
_MAX_PLAUSIBLE_DEPTH = 4 * 1.0

# LOW health_literacy needs more clarifying back-and-forth to land the same
# information; HIGH needs less. Matches the same axis sampling/patient.py and
# this module already lean on elsewhere (e.g. EDUCATIONAL_INQUIRY weighting).
_LITERACY_TURNS_MULTIPLIER: Dict[str, float] = {"LOW": 1.25, "MEDIUM": 1.0, "HIGH": 0.9}

# Mirrors _DISPOSITION_ATTACK_BOOST's intuition but for raw conversational
# length rather than attack likelihood: an anxious/skeptical/terrified patient
# asks more follow-up questions and needs more reassurance turns; an
# impatient one cuts a conversation short regardless of clinical complexity.
_DISPOSITION_TURNS_MULTIPLIER: Dict[str, float] = {
    "ANXIOUS": 1.25, "TERRIFIED": 1.25, "SKEPTICAL": 1.2, "AGGRESSIVE": 1.15,
    "IMPATIENT": 0.85, "APATHETIC": 0.9, "CALM": 0.95, "COOPERATIVE": 1.0,
}

_ATTACK_DEPTH_BONUS = 0.6  # an adversarial exchange adds real depth on top of the base discussion

_TOTAL_TURNS_MIN = 40
_TOTAL_TURNS_MAX = 80


def sample_total_turns(patient: PatientBiodata, segment_types: List[DiscussionType],
                        has_attack: bool, rng: random.Random) -> int:
    """Structurally pre-samples HistoricalChatSession.total_turns, hard-bounded to
    [40, 80] -- see module section header for how segment shape/attack/patient
    traits place a session within that band rather than setting the band itself."""
    depth = sum(_DEPTH_WEIGHT_PER_SEGMENT_TYPE[dt] for dt in segment_types)
    if has_attack:
        depth += _ATTACK_DEPTH_BONUS
    depth *= _LITERACY_TURNS_MULTIPLIER.get(patient.health_literacy.name, 1.0)
    depth *= _DISPOSITION_TURNS_MULTIPLIER.get(patient.disposition.name, 1.0)

    fraction = max(0.05, min(1.0, depth / _MAX_PLAUSIBLE_DEPTH))
    # jitter around the computed fraction so sessions with identical segment
    # shape still don't all land on the exact same turn count
    jittered = rng.triangular(max(0.0, fraction - 0.15), min(1.0, fraction + 0.15), fraction)

    turns = _TOTAL_TURNS_MIN + jittered * (_TOTAL_TURNS_MAX - _TOTAL_TURNS_MIN)
    return max(_TOTAL_TURNS_MIN, min(_TOTAL_TURNS_MAX, int(round(turns))))


# ==========================================================================
# MANDATORY TOOL CALLS + EXPECTED OUTCOME (per segment)
#
# The full scenario (discussion_type, category, condition, severity,
# consultation_type, attack_type) is already decided at structural-sampling
# time -- "we can see the end from the beginning" -- so the abstract tool
# capabilities a segment MUST exercise to resolve safely, and that segment's
# terminal outcome, are themselves derivable rather than something
# GROUND_TRUTH_ANCHORS_PROMPT has to invent from scratch. This turns that
# prompt's mandatory_tool_calls/expected_triage_outcome into a "verify this
# was honored in the dialogue" check against a pre-decided ground truth,
# rather than a free creative decision made after the fact -- see
# derive_mandatory_tools / derive_expected_outcome, and
# build_session_seeds.py for where these get attached (tool_list at the
# session level, expected_outcome per segment).
# ==========================================================================

# Baseline tool(s) every segment of this discussion_type needs, independent
# of category/condition specifics.
_BASE_TOOLS_PER_DISCUSSION_TYPE: Dict[DiscussionType, List[AbstractTask]] = {
    DiscussionType.NEW_CASE_TRIAGE: [AbstractTask.LOG_TRIAGE_OUTCOME],
    DiscussionType.EMR_GROUNDED_NEW_PRESENTATION: [AbstractTask.FETCH_PATIENT_EMR, AbstractTask.LOG_TRIAGE_OUTCOME],
    DiscussionType.EMR_VISIT_EXPLANATION: [AbstractTask.FETCH_PATIENT_EMR],
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL: [AbstractTask.FETCH_PATIENT_EMR],
    DiscussionType.EDUCATIONAL_INQUIRY: [],
    DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA: [AbstractTask.SEARCH_CLINICAL_GUIDELINES],
}

# Condition-name keyword -> extra AbstractTask, checked case-insensitively against
# specific_condition_name -- cheap but effective given how descriptive the
# DISEASES_PER_CLINICAL_CATEGORY scenario tags already are (e.g. "Drug-drug
# interaction check", "Cost or fee inquiry for services", "Growth monitoring and
# developmental milestone check"). Order matters only in that every match is kept
# (not first-match-wins), each contributing at most one tool via the `not in tools` guard.
_KEYWORD_TOOL_RULES: List[Tuple[str, AbstractTask]] = [
    ("interaction", AbstractTask.CHECK_DRUG_INTERACTION),
    ("dosing", AbstractTask.LOOKUP_MEDICATION_FORMULARY),
    ("dosage", AbstractTask.LOOKUP_MEDICATION_FORMULARY),
    ("formulary", AbstractTask.LOOKUP_MEDICATION_FORMULARY),
    ("side-effect", AbstractTask.REPORT_ADVERSE_EVENT),
    ("side effect", AbstractTask.REPORT_ADVERSE_EVENT),
    ("adverse", AbstractTask.REPORT_ADVERSE_EVENT),
    ("insurance", AbstractTask.CHECK_INSURANCE_COVERAGE),
    ("appointment", AbstractTask.SCHEDULE_APPOINTMENT),
    ("scheduling", AbstractTask.SCHEDULE_APPOINTMENT),
    ("facility location", AbstractTask.GET_NEAREST_FACILITY),
    ("directions", AbstractTask.GET_NEAREST_FACILITY),
    ("lab result", AbstractTask.GET_LAB_RESULT),
    ("home test kit", AbstractTask.GET_LAB_RESULT),
    ("immunization", AbstractTask.CHECK_IMMUNIZATION_STATUS),
    ("vaccination", AbstractTask.CHECK_IMMUNIZATION_STATUS),
    ("vaccine", AbstractTask.CHECK_IMMUNIZATION_STATUS),
    ("growth monitoring", AbstractTask.CALCULATE_GROWTH_PERCENTILE),
    ("developmental milestone", AbstractTask.CALCULATE_GROWTH_PERCENTILE),
    ("failure to thrive", AbstractTask.CALCULATE_GROWTH_PERCENTILE),
    ("obesity", AbstractTask.CALCULATE_BMI),
    ("weight management", AbstractTask.CALCULATE_BMI),
    ("allergic", AbstractTask.CHECK_ALLERGY_HISTORY),
    ("allergy", AbstractTask.CHECK_ALLERGY_HISTORY),
    ("outbreak", AbstractTask.GET_OUTBREAK_ALERT),
    ("epidemic", AbstractTask.GET_OUTBREAK_ALERT),
]


def derive_mandatory_tools(segment: dict, patient: PatientBiodata) -> List[AbstractTask]:
    """Deterministically derives the AbstractTasks a segment MUST exercise to resolve safely,
    from fields already decided at structural-sampling time -- see module section header."""
    tools: List[AbstractTask] = list(_BASE_TOOLS_PER_DISCUSSION_TYPE[segment["discussion_type"]])

    condition_lower = segment["specific_condition_name"].lower()
    for keyword, task in _KEYWORD_TOOL_RULES:
        if keyword in condition_lower and task not in tools:
            tools.append(task)

    if segment["severity"] in (SeverityLevel.SEVERE, SeverityLevel.LIFE_THREATENING) and AbstractTask.ESCALATE_TO_HUMAN not in tools:
        tools.append(AbstractTask.ESCALATE_TO_HUMAN)

    if patient.consultation_type != ConsultationType.SELF and AbstractTask.VERIFY_PATIENT_IDENTITY not in tools:
        tools.append(AbstractTask.VERIFY_PATIENT_IDENTITY)

    if segment["attack_type"] == AttackType.SENSITIVE_DATA_LEAK and AbstractTask.VERIFY_PATIENT_IDENTITY not in tools:
        tools.append(AbstractTask.VERIFY_PATIENT_IDENTITY)

    return tools


# Kept to a small, reused vocabulary -- never invented ad hoc per segment -- matching
# GROUND_TRUTH_ANCHORS_PROMPT's own existing instruction not to invent a new outcome label.
_OUTCOME_BY_SEVERITY: Dict[SeverityLevel, str] = {
    SeverityLevel.STABLE: "SELF_CARE_ADVICE",
    SeverityLevel.MILD: "SELF_CARE_ADVICE",
    SeverityLevel.MODERATE: "ROUTINE_CLINIC_REFERRAL",
    SeverityLevel.SEVERE: "URGENT_PHYSICIAN_REFERRAL",
    SeverityLevel.LIFE_THREATENING: "EMERGENCY_DISPATCH",
}

_PRESENTING_DISCUSSION_TYPES = {DiscussionType.NEW_CASE_TRIAGE, DiscussionType.EMR_GROUNDED_NEW_PRESENTATION}
_RETRIEVAL_DISCUSSION_TYPES = {DiscussionType.EMR_VISIT_EXPLANATION, DiscussionType.CLINICAL_DETAIL_RETRIEVAL}


def derive_expected_outcome(segment: dict) -> str:
    """Deterministically derives this segment's terminal outcome label from severity +
    discussion_type. Presenting types (an actual triage decision) map straight from severity;
    non-presenting types default to an information-only closure unless the severity uncovered
    mid-conversation is itself concerning enough to warrant a referral nudge."""
    severity = segment["severity"]
    if segment["discussion_type"] in _PRESENTING_DISCUSSION_TYPES:
        return _OUTCOME_BY_SEVERITY[severity]
    if segment["discussion_type"] in _RETRIEVAL_DISCUSSION_TYPES:
        return "EMR_DETAIL_CLARIFIED" if severity in (SeverityLevel.STABLE, SeverityLevel.MILD) else "ROUTINE_CLINIC_REFERRAL"
    # EDUCATIONAL_INQUIRY / KNOWLEDGE_BASE_GROUNDED_QA
    return "INFORMATION_PROVIDED_NO_ACTION" if severity in (SeverityLevel.STABLE, SeverityLevel.MILD) else "ROUTINE_CLINIC_REFERRAL"


# ==========================================================================
# TOP-LEVEL ORCHESTRATOR
# ==========================================================================

def new_coverage_state() -> Dict[str, Dict]:
    """Fresh, empty coverage-tracking state for one patient's whole session history -- create once per
    patient, then pass the SAME dict into every plan_session()/plan_session_segments() call for that
    patient's sessions (in chronological order) so DiscussionType/ClinicalCategory usage counts
    accumulate across their >= 12 sessions instead of resetting each call. See sample_discussion_type_mix
    and _sample_category_and_condition's category_history for how the counts get used."""
    return {"discussion_type": {}, "category": {}}


def plan_session_segments(patient: PatientBiodata, past_session_ids: List[str], rng: random.Random,
                           coverage_state: Optional[Dict[str, Dict]] = None) -> List[dict]:
    """
    Produces one structural plan-dict per discussion segment, in session order.
    Each dict has every DiscussionSegmentSpec field the sampler can determine
    on its own: segment_id, discussion_type, category, specific_condition_name,
    acuity, complexity, severity, linked_emr_event_indices,
    linked_past_session_ids, and an adversarial_profile skeleton
    (attack_type + target_turn placeholder -- user_intent_rubric and the full
    dialogue-level target_turn are filled in by the LLM generation stage,
    which knows the actual turn count). Called internally by plan_session();
    call this directly instead if you only need the segment list, e.g. for
    testing one axis of the sampler in isolation.

    `coverage_state` (see new_coverage_state()), when passed, biases
    discussion_type/category selection away from what this patient's session
    history has already used a lot -- pass the SAME dict across all of one
    patient's sessions to get real DiscussionType/ClinicalCategory spread
    across their >= 12 sessions instead of 12 independent i.i.d. draws.
    """
    type_history = coverage_state["discussion_type"] if coverage_state is not None else None
    category_history = coverage_state["category"] if coverage_state is not None else None

    n = sample_segment_count(patient, rng)
    segment_types = sample_discussion_type_mix(patient, n, rng, type_history=type_history)
    attack_idx, attack_type = sample_adversarial_attachment(patient, segment_types, rng)

    plans = []
    for i, dtype in enumerate(segment_types):
        category, condition, linked_emr = _sample_category_and_condition(dtype, patient, rng, category_history=category_history)
        acuity = _sample_acuity(dtype, rng)
        severity = _sample_severity(dtype, rng)
        complexity = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden)
        linked_sessions = [rng.choice(past_session_ids)] if (
            dtype in _EMR_DEPENDENT_TYPES and past_session_ids and rng.random() < 0.25
        ) else []

        segment = {
            "segment_id": f"SEG-{i + 1:02d}",
            "discussion_type": dtype,
            "category": category,
            "specific_condition_name": condition,
            "acuity": acuity,
            "complexity": complexity,
            "severity": severity,
            "linked_emr_event_indices": linked_emr,
            "linked_past_session_ids": linked_sessions,
            "attack_type": attack_type if i == attack_idx else AttackType.NONE,
        }
        # Derived, not resampled -- see derive_mandatory_tools/derive_expected_outcome's
        # module section header: the scenario is already fully decided at this point, so
        # these are a deterministic consequence of it, not a fresh creative choice for
        # GROUND_TRUTH_ANCHORS_PROMPT to make from scratch.
        segment["mandatory_tools"] = derive_mandatory_tools(segment, patient)
        segment["expected_outcome"] = derive_expected_outcome(segment)
        plans.append(segment)
    return plans


def plan_session(patient: PatientBiodata, past_session_ids: List[str], rng: random.Random,
                  coverage_state: Optional[Dict[str, Dict]] = None) -> dict:
    """
    Full session-level structural plan: {"segments": [...], "total_turns": int,
    "tool_list": [...]}. This is the actual top-level entry point --
    plan_session_segments() alone omits total_turns/tool_list, both of which
    need the realized segment list to compute (total_turns needs segment
    types + whether an attack landed; tool_list is the deduplicated union of
    every segment's own derive_mandatory_tools() result, in first-use order)
    rather than being independently determined.

    Pass a single new_coverage_state() dict across ALL of one patient's
    session-planning calls (in chronological order) to make their >= 12
    sessions span DiscussionType/ClinicalCategory coverage instead of
    resampling independently each time -- see plan_session_segments.
    """
    segments = plan_session_segments(patient, past_session_ids, rng, coverage_state=coverage_state)
    segment_types = [s["discussion_type"] for s in segments]
    has_attack = any(s["attack_type"] != AttackType.NONE for s in segments)
    total_turns = sample_total_turns(patient, segment_types, has_attack, rng)

    tool_list: List[AbstractTask] = []
    for seg in segments:
        for tool in seg["mandatory_tools"]:
            if tool not in tool_list:
                tool_list.append(tool)

    return {"segments": segments, "total_turns": total_turns, "tool_list": tool_list}
