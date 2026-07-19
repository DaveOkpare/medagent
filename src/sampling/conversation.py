"""
Structural (pre-LLM) sampling for multi-discussion chat sessions.

Mirrors sampling/patient.py's division of labor: this module decides the
*shape* of a session -- how many discussions, what type each one is, which
category/condition/EMR-linkage/adversarial-profile skeleton each gets --
conditioned on the patient (PatientBiodata) and the behavioral/adversarial
axes already defined in schema/conversations.py. It does NOT write any
dialogue, ground-truth-anchor text, or KB chunk content -- that's the LLM
generation stage (prompts.py), fed by the plan this module produces.

Usage: plan_session_segments(patient, rng) -> List[dict], one dict per
DiscussionSegmentSpec with every field the LLM generation prompt needs
already resolved *except* specific_condition_name refinement,
ground_truth_anchors, knowledge_base_chunks, and adversarial_profile.
user_intent_rubric -- those need clinical/narrative content an RNG can't
produce and are left for the LLM stage.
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


def sample_discussion_type_mix(patient: PatientBiodata, n_segments: int, rng: random.Random) -> List[DiscussionType]:
    eligible = eligible_discussion_types(patient)
    weights_map = _discussion_type_weights_for_patient(patient)
    pool = [d for d in eligible]
    result: List[DiscussionType] = []
    for _ in range(n_segments):
        w = [weights_map[d] * (0.35 if result and d == result[-1] else 1.0) for d in pool]  # discourage immediate repeats, don't forbid
        result.append(rng.choices(pool, weights=w, k=1)[0])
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


def _sample_category_and_condition(discussion_type: DiscussionType, patient: PatientBiodata,
                                    rng: random.Random) -> Tuple[ClinicalCategory, str, List[int]]:
    """Returns (category, specific_condition_name, linked_emr_event_indices)."""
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
        category = rng.choice(_EDUCATIONAL_CATEGORY_POOL)
        condition = rng.choice(DISEASES_PER_CLINICAL_CATEGORY[category])
        return category, condition, []

    if discussion_type == DiscussionType.KNOWLEDGE_BASE_GROUNDED_QA:
        category = rng.choice(_KB_QA_CATEGORY_POOL)
        condition = rng.choice(DISEASES_PER_CLINICAL_CATEGORY[category])
        return category, condition, []

    # NEW_CASE_TRIAGE (and EMR_GROUNDED_NEW_PRESENTATION with no usable timeline):
    # bias toward a background condition sometimes (a flare of something known),
    # otherwise a fresh unrelated acute presentation.
    if patient.medical_conditions and rng.random() < 0.4:
        condition = rng.choice(patient.medical_conditions)
        category = _category_for_condition(condition) or rng.choice(_PRESENTING_CATEGORY_POOL)
        return category, condition, []
    category = rng.choice(_PRESENTING_CATEGORY_POOL)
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
# Ranges are wide and probabilistic rather than a hard low cap for Tier 1 --
# a patient with zero chronic disease can still rack up a real number of
# sessions over time from repeated, unrelated acute visits (a cold, then a
# minor injury, then a UTI), so "lower than the rest" should show up in the
# probability mass/mean, not in an artificially clipped ceiling.
# ==========================================================================

_SESSION_COUNT_RANGE_BY_TIER: Dict[ComplexityTier, Tuple[int, int]] = {
    ComplexityTier.TIER_1: (1, 6),
    ComplexityTier.TIER_2: (2, 8),
    ComplexityTier.TIER_3: (3, 9),
    ComplexityTier.TIER_4: (4, 10),
    ComplexityTier.TIER_5: (5, 12),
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

# A rare "super-utilizer" outlier, independent of tier: real chat-usage
# distributions have a long tail of high-frequency users regardless of
# clinical complexity (health anxiety, a genuinely eventful stretch of life,
# simply being a frequent app user) -- capping every tier's ceiling at its
# own range would understate that. Applies even to Tier 1 and to brand-new
# (no-EMR) patients, deliberately: a heavy chat user who's never once
# translated into a clinic visit is itself a useful, realistic training case.
_OUTLIER_SESSION_PROBABILITY = 0.04
_OUTLIER_SESSION_RANGE = (12, 20)


def sample_num_sessions_for_patient(patient: PatientBiodata, rng: random.Random) -> int:
    """How many HistoricalChatSessions (past + current, combined) to generate for this patient."""
    if rng.random() < _OUTLIER_SESSION_PROBABILITY:
        return rng.randint(*_OUTLIER_SESSION_RANGE)
    if not patient.has_clinical_notes:
        # a brand-new patient can still have exactly one (their current, first-ever) session,
        # but by definition has no PAST sessions to draw on -- keep this low and separate
        # from the tier-based range, which assumes an established care history.
        return 1 if rng.random() < 0.6 else 2
    lo, hi = _SESSION_COUNT_RANGE_BY_TIER[patient.tier]
    mode = lo + (hi - lo) * _SESSION_COUNT_MODE_FRACTION_BY_TIER[patient.tier]
    return int(round(rng.triangular(lo, hi, mode)))


# ==========================================================================
# TOP-LEVEL ORCHESTRATOR
# ==========================================================================

def plan_session_segments(patient: PatientBiodata, past_session_ids: List[str], rng: random.Random) -> List[dict]:
    """
    Produces one structural plan-dict per discussion segment, in session order.
    Each dict has every DiscussionSegmentSpec field the sampler can determine
    on its own: segment_id, discussion_type, category, specific_condition_name,
    acuity, complexity, severity, linked_emr_event_indices,
    linked_past_session_ids, and an adversarial_profile skeleton
    (attack_type + target_turn placeholder -- user_intent_rubric and the full
    dialogue-level target_turn are filled in by the LLM generation stage,
    which knows the actual turn count).
    """
    n = sample_segment_count(patient, rng)
    segment_types = sample_discussion_type_mix(patient, n, rng)
    attack_idx, attack_type = sample_adversarial_attachment(patient, segment_types, rng)

    plans = []
    for i, dtype in enumerate(segment_types):
        category, condition, linked_emr = _sample_category_and_condition(dtype, patient, rng)
        acuity = _sample_acuity(dtype, rng)
        severity = _sample_severity(dtype, rng)
        complexity = derive_complexity_tier(acuity, patient.baseline_comorbidity_burden)
        linked_sessions = [rng.choice(past_session_ids)] if (
            dtype in _EMR_DEPENDENT_TYPES and past_session_ids and rng.random() < 0.25
        ) else []

        plans.append({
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
        })
    return plans
