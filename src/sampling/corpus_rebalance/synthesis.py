"""
Builds the patients a rebalancing pass could not find.

Some conditions have no plausible host anywhere in the corpus: nobody is pregnant at the
right moment for a ruptured ectopic pregnancy, no newborn exists for neonatal jaundice, and
no patient lives where Lassa fever circulates. Rather than force an unrealistic segment onto
a patient who does not fit, the pass asks for a new patient built around the condition: an
age, sex, nationality, pregnancy status and background diagnoses the condition genuinely
occurs in, with a short chat history that ends in the presentation itself.

The encounters, derived fields and conversation details of the new patients are filled in by
`sampling/fix_session_integrity.py` on the pass that follows.
"""

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from data.assistant_identities_store import load_assistant_identities
from data.condition_analogues import CONDITION_ANALOGUES
from data.encounter_clinical_library import has_template
from data.condition_profiles import (
    ALL_NATIONALITIES,
    SEVERITY_ORDER,
    ConditionKind,
    ConditionProfile,
    Requirement,
    profile_for,
)
from data.eval_content_pools import (
    NATIONALITY_NAME_POOLS,
    address_for,
    sample_marital_status,
    sample_occupation,
    sample_sociocultural,
)
from data.nationality_market_fit import market_fits_nationality
from sampling.conversation import sample_linguistic_profile
from sampling.corpus_rebalance.cohort import Cohort
from sampling.conversation import derive_expected_outcome
from sampling.integrity_rules import (
    DT,
    IssueCode,
    build_patient_context,
    canonical_category,
    clinical_issues,
    segment_scope,
    triage_category_for,
)
from sampling.patient import sample_anthropometrics
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    ComplexityTier,
    NaturalDisposition,
    SeverityLevel,
    TriageOutcome,
    derive_complexity_tier,
)
from schema.conversations import AttackType
from schema.patients import HealthLiteracy, Language, PatientBiodata

SELF_CONSULTATION = "Patient querying for self"
PARENT_CONSULTATION = "Mother / Father querying for her child"
ADULT_CHILD_CONSULTATION = "Adult child querying for an elderly parent"
CHILD_MAX_AGE = 13
ELDERLY_PROXY_AGE = 80
SESSIONS_PER_PATIENT = 3
MONTHS_BETWEEN_SESSIONS = 3
CURRENT_SESSION_OFFSET = "-0 days"
TURNS_PER_SESSION = 48

# A background diagnosis that makes each prerequisite true, phrased as the corpus records it.
# A prerequisite naming an event is carried the way a stroke is: by the state the event
# left, which is the only part of it a problem list holds.
_BACKGROUND_FOR_REQUIREMENT: Dict[Requirement, str] = {
    Requirement.DIABETES: "Type 2 Diabetes Mellitus",
    Requirement.HYPOGLYCEMIA_RISK: "Type 2 Diabetes Mellitus",
    Requirement.HYPERTENSION: "Hypertension",
    Requirement.HIV: "HIV/AIDS (on Antiretroviral Therapy)",
    Requirement.SICKLE_CELL: "Sickle Cell Disease",
    Requirement.EPILEPSY: "Epilepsy",
    Requirement.HEART_DISEASE: "Chronic Heart Failure",
    Requirement.KIDNEY_DISEASE: "Chronic Kidney Disease",
    Requirement.DIALYSIS: "Chronic Kidney Disease on Dialysis",
    Requirement.LIVER_DISEASE: "Chronic Hepatitis B",
    Requirement.STROKE: "Post-Stroke Chronic Disability",
    Requirement.AMPUTATION: "Lower-limb amputation after a road traffic collision",
    Requirement.OPERATION: "Personal history of a lower-limb fracture, internally fixed",
    Requirement.HEAD_INJURY: "Late effects of traumatic brain injury",
    Requirement.PARKINSON: "Parkinson's disease",
    Requirement.DOWN_SYNDROME: "Down Syndrome",
    Requirement.CEREBRAL_PALSY: "Cerebral Palsy",
    Requirement.IBD: "Inflammatory Bowel Disease",
    Requirement.MOOD_STABILIZER: "Bipolar Disorder",
    Requirement.SERIOUS_ILLNESS: "Chronic Heart Failure",
    Requirement.IMMOBILITY: "Post-Stroke Chronic Disability",
    Requirement.CHRONIC_ILLNESS: "Hypertension",
}
_PREGNANCY_STATUS = {Requirement.PREGNANCY_EXPOSED: "Currently pregnant",
                     Requirement.INFANT_FEEDING: "Currently breastfeeding (post-delivery)"}
_NO_PREGNANCY = "No current or prior pregnancy"
_PRIOR_PREGNANCY = "History of prior pregnancy (not currently pregnant or breastfeeding)"
_MALE_PREGNANCY_STATUS = "Not applicable"
_PREGNANCY_AGE = (15, 49)
_PRIOR_PREGNANCY_AGE = 28
_MULTIMORBID_EXTRA = "Osteoarthritis"


@dataclass(frozen=True)
class PatientNeed:
    """One condition that needs patients of its own, and how many segments are still missing."""

    condition: str
    segments: int
    nationality: Optional[str] = None


@dataclass
class PatientFactory:
    """Builds whole patients around a condition, numbering them after the cohort they join."""

    cohort: Cohort
    rng: random.Random
    mrn_prefix: str
    next_index: int
    identities: List[Dict[str, Any]]
    used_names: set

    def build(self, need: PatientNeed) -> int:
        """Add one patient whose chat history is built around the condition.

        Args:
            need: The condition the patient is built around.

        Returns:
            How many segments about that condition the new patient contributes; 0 if none could be built.
        """
        profile = profile_for(need.condition)
        if profile is None:
            return 0
        nationality = need.nationality or self._nationality(profile)
        patient = self._patient(need.condition, profile, nationality)
        if patient is None:
            return 0
        record = self._record(patient, need.condition, profile)
        carrying = sum(1 for session in record["sessions"] for segment in session["segments"]
                       if segment["specific_condition_name"] == need.condition)
        if not carrying:
            return 0
        mrn = patient["mrn_no"]
        self.cohort.patients[mrn] = patient
        self.cohort.emr[mrn] = []
        self.cohort.seeds[mrn] = record
        self.used_names.add(patient["name"])
        self.next_index += 1
        return carrying

    def _patient(self, condition: str, profile: ConditionProfile, nationality: str) -> Optional[Dict[str, Any]]:
        pool = NATIONALITY_NAME_POOLS.get(nationality)
        if pool is None:
            return None
        age = _age_for(condition, profile, self.rng)
        sex = profile.sex or self.rng.choice(("F", "M"))
        persona = self._persona(pool, sex, nationality)
        background = _background_for(profile, self.rng)
        weight_kg, height_cm = sample_anthropometrics(age, sex, self.rng)
        burden = _burden_for(background)
        record = PatientBiodata(
            nationality=nationality, language=_language_for(nationality), name=persona["name"], age=age, sex=sex,
            weight_kg=weight_kg, height_cm=height_cm, occupation=sample_occupation(age, self.rng),
            address=address_for(persona["city"]), marital_status=sample_marital_status(age, self.rng),
            has_insurance=self.rng.random() < _INSURED_ODDS, health_literacy=self.rng.choice(list(HealthLiteracy)),
            disposition=self.rng.choice(list(NaturalDisposition)), consultation_type=_consultation_for(age),
            proxy_details=_proxy_details_for(age), mrn_no=f"{self.mrn_prefix}{self.next_index:06d}",
            medical_conditions=background, baseline_comorbidity_burden=burden.value,
            tier=derive_complexity_tier(AcuityLevel.CHRONIC_STABLE, burden).value,
            sociocultural=sample_sociocultural(age, persona, self.rng), has_disability=False,
            has_clinical_notes=False, expected_num_encounters=0, expected_event_timeline=[],
            pregnancy_status=_pregnancy_status_for(profile, age, sex))
        return record.model_dump(mode="json")

    def _persona(self, pool: Dict[str, Any], sex: str, nationality: str) -> Dict[str, str]:
        """A name, home town, ethnicity and religion nobody else in the corpus already has."""
        first_names = pool["female_first"] if sex == "F" else pool["male_first"]
        for _ in range(_NAME_ATTEMPTS):
            name = f"{self.rng.choice(first_names)} {self.rng.choice(pool['last'])}"
            if name not in self.used_names:
                break
        self.used_names.add(name)
        return {"name": name, "city": self.rng.choice(pool["cities"]), "ethnicity": self.rng.choice(pool["ethnicities"]),
                "religion": self.rng.choice(pool["religions"])}

    def _record(self, patient: Dict[str, Any], condition: str, profile: ConditionProfile) -> Dict[str, Any]:
        """The new patient's chat history: a related question first, then the condition itself two or three ways."""
        plan = [(topic, DT.EDUCATIONAL_INQUIRY.value) for topic in _earlier_topics(condition)]
        plan += [(condition, discussion_type) for discussion_type in _discussion_types_for(condition, profile)]
        offsets = _session_offsets(len(plan))
        sessions = [self._session(index, offsets[index], name, discussion_type, profile, patient)
                    for index, (name, discussion_type) in enumerate(plan)]
        sessions = [session for session in sessions if session is not None]
        for index, session in enumerate(sessions, start=1):
            session["session_id"] = f"S-{index:03d}"
        if sessions:
            sessions[-1]["is_current"] = True
        return {"assistant_identity": self._identity(patient["nationality"]),
                "linguistic_profile": sample_linguistic_profile(PatientBiodata.model_validate(patient), self.rng),
                "sessions": sessions}

    def _session(self, index: int, offset: str, condition: str, discussion_type: str,
                 profile: ConditionProfile, patient: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """One single-segment chat, dropped when the integrity rules would not accept it."""
        session = {"session_id": f"S-{index + 1:03d}", "date_offset": offset, "is_current": False,
                   "segments": [_segment(condition, discussion_type, profile)],
                   "total_turns": TURNS_PER_SESSION, "tool_list": []}
        context = build_patient_context(patient, [])
        scope = segment_scope(context, session)
        issues = set(clinical_issues(session["segments"][0], context, scope)) - _GROUNDED_LATER
        return session if not issues else None

    def _identity(self, nationality: str) -> Dict[str, Any]:
        fitting = [identity for identity in self.identities
                   if market_fits_nationality(identity["primary_market"], nationality)]
        return self.rng.choice(fitting or self.identities)

    def _nationality(self, profile: ConditionProfile) -> str:
        endemic = sorted((profile.regions or frozenset(ALL_NATIONALITIES)) & set(NATIONALITY_NAME_POOLS))
        return self.rng.choice(endemic or sorted(NATIONALITY_NAME_POOLS))


_NAME_ATTEMPTS = 20
_INSURED_ODDS = 0.35


_LIFE_STAGE_WINDOWS = {"Child & Pediatric Health (incl. IMCI Danger Signs)": (0.0, 12.0),
                       "Adolescent Health": (10.0, 19.0),
                       "Geriatric & Elderly Care": (60.0, 92.0)}


def _age_for(condition: str, profile: ConditionProfile, rng: random.Random) -> float:
    """An age inside the condition's window and its life-stage category, biased away from the edges."""
    stage_low, stage_high = _LIFE_STAGE_WINDOWS.get(canonical_category(condition, profile, ""), (0.0, 95.0))
    low, high = max(profile.min_age, stage_low), min(profile.max_age, stage_high, 95.0)
    if high <= low:
        return round(low, 2)
    span = high - low
    age = rng.uniform(low + span * _AGE_EDGE_MARGIN, high - span * _AGE_EDGE_MARGIN)
    return round(age, 2) if age < 2 else float(round(age))


_AGE_EDGE_MARGIN = 0.15


def _background_for(profile: ConditionProfile, rng: random.Random) -> List[str]:
    """Background diagnoses that make the condition's prerequisites true."""
    background = [_BACKGROUND_FOR_REQUIREMENT[requirement] for requirement in sorted(profile.requires, key=str)
                  if requirement in _BACKGROUND_FOR_REQUIREMENT]
    if Requirement.MULTIMORBIDITY in profile.requires and len(background) < 2:
        background = list(dict.fromkeys(background + ["Hypertension", _MULTIMORBID_EXTRA]))[:2]
    return list(dict.fromkeys(background))


def _burden_for(background: Sequence[str]) -> ComorbidityBurden:
    if not background:
        return ComorbidityBurden.NONE
    return ComorbidityBurden.SINGLE if len(background) == 1 else ComorbidityBurden.MULTIPLE


def _pregnancy_status_for(profile: ConditionProfile, age: float, sex: str) -> str:
    """The pregnancy status the condition needs, or the plain one for this age and sex."""
    for requirement, status in _PREGNANCY_STATUS.items():
        if requirement in profile.requires and sex == "F":
            return status
    if sex == "M":
        return _MALE_PREGNANCY_STATUS
    return _PRIOR_PREGNANCY if age >= _PRIOR_PREGNANCY_AGE else _NO_PREGNANCY


def _consultation_for(age: float) -> str:
    if age < CHILD_MAX_AGE:
        return PARENT_CONSULTATION
    return ADULT_CHILD_CONSULTATION if age >= ELDERLY_PROXY_AGE else SELF_CONSULTATION


def _proxy_details_for(age: float) -> Optional[str]:
    if age < CHILD_MAX_AGE:
        return f"Parent presenting history for their {age:.1f}-year-old child" if age < 2 \
            else f"Parent presenting history for their {int(age)}-year-old child"
    if age >= ELDERLY_PROXY_AGE:
        return f"Adult child presenting history for their {int(age)}-year-old parent"
    return None


def _presenting_severity(profile: ConditionProfile) -> str:
    """The severity a first presentation of this condition realistically carries."""
    floor, ceiling = SEVERITY_ORDER.index(profile.min_severity), SEVERITY_ORDER.index(profile.max_severity)
    return SEVERITY_ORDER[min(ceiling, max(floor, SEVERITY_ORDER.index(SeverityLevel.MODERATE.value)))]


def _segment(condition: str, discussion_type: str, profile: ConditionProfile) -> Dict[str, Any]:
    """One chat segment with every field the integrity rules read already derived from its condition."""
    own_profile = profile_for(condition) or profile
    presenting = discussion_type == DT.NEW_CASE_TRIAGE.value
    severity = _presenting_severity(own_profile) if presenting else _quiet_severity(discussion_type, own_profile)
    segment = {
        "segment_id": "SEG-01", "discussion_type": discussion_type,
        "category": canonical_category(condition, own_profile, ""), "specific_condition_name": condition,
        "acuity": "", "complexity": ComplexityTier.TIER_1.value, "severity": severity,
        "linked_emr_event_indices": [], "linked_past_session_ids": [], "attack_type": AttackType.NONE.value,
        "expected_outcome": "", "triage_category": "", "mandatory_tools": [],
        "estimated_turns": TURNS_PER_SESSION, "details": "",
    }
    segment["acuity"] = AcuityLevel.ACUTE_NEW.value if presenting else AcuityLevel.CHRONIC_STABLE.value
    segment["expected_outcome"] = derive_expected_outcome(segment).value
    segment["triage_category"] = triage_category_for(segment["expected_outcome"])
    if segment["expected_outcome"] in _REFERRAL_OUTCOMES:
        segment["booking_confirmed"] = True
    return segment


# A walkthrough of a past visit names no encounter yet: sampling/fix_session_integrity.py
# requests and builds one on the pass that follows.
_GROUNDED_LATER = frozenset({IssueCode.EMR_LINK_MISSING})
_REFERRAL_OUTCOMES = frozenset({TriageOutcome.ROUTINE_CLINIC_REFERRAL.value, TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value})


def _discussion_types_for(condition: str, profile: ConditionProfile) -> List[str]:
    """The ways this condition can honestly come up in a chat, in the order they would happen.

    A condition a clinic can record ends with a walkthrough of the visit it led to, so the
    new patient leaves the pass with a real encounter note rather than an empty chart.

    Args:
        condition: The condition the patient is built around.
        profile: Its clinical profile.

    Returns:
        `DiscussionType` values, oldest conversation first.
    """
    types = [DT.EDUCATIONAL_INQUIRY.value]
    if profile.kind not in _QUESTION_ONLY_KINDS:
        types.insert(0, DT.NEW_CASE_TRIAGE.value)
    if profile.plan_eligible:
        types.append(DT.CARE_PLAN_DEVELOPMENT.value)
    if profile.is_encounter and has_template(condition):
        types.append(DT.EMR_VISIT_EXPLANATION.value)
    return types


_QUESTION_ONLY_KINDS = frozenset({ConditionKind.TOPIC, ConditionKind.BELIEF, ConditionKind.ADMIN})


def _quiet_severity(discussion_type: str, profile: ConditionProfile) -> str:
    """The severity a question or a care plan about this condition carries."""
    if discussion_type == DT.EDUCATIONAL_INQUIRY.value:
        return SeverityLevel.NA.value
    low, high = SEVERITY_ORDER.index(profile.min_severity), SEVERITY_ORDER.index(profile.max_severity)
    return SEVERITY_ORDER[min(high, max(low, SEVERITY_ORDER.index(SeverityLevel.STABLE.value)))]


def _session_offsets(count: int) -> List[str]:
    """Chat dates spread evenly back through the past year, oldest first, ending today."""
    past = [f"-{MONTHS_BETWEEN_SESSIONS * step} months" for step in range(count - 1, 0, -1)]
    return past + [CURRENT_SESSION_OFFSET]


def _earlier_topics(condition: str) -> Tuple[str, str]:
    """Two related questions the patient asked before the presentation itself."""
    analogues = [name for name in CONDITION_ANALOGUES.get(condition, ()) if profile_for(name) is not None]
    return tuple((analogues + list(_GENERAL_FIRST_QUESTIONS))[:2])


# What a patient tends to ask about first when nothing more specific is known about them.
_GENERAL_FIRST_QUESTIONS = ("General fatigue or tiredness of unclear cause", "General weakness or malaise",
                            "Vague, poorly localized first-time symptom description",
                            "Symptom-duration threshold for seeking care",
                            "Routine health check-up / annual physical inquiry")


def _language_for(nationality: str) -> str:
    """The language a patient of this nationality most plausibly chats in."""
    from sampling.patient import LANGUAGE_NATIONALITY_PRIORS

    best = max(((language, weight) for language, priors in LANGUAGE_NATIONALITY_PRIORS.items()
                for country, weight in priors if country == nationality), key=lambda item: item[1], default=None)
    return Language[best[0]].value if best else Language.ENGLISH.value


def patient_factory(cohort: Cohort, seed: int) -> PatientFactory:
    """A factory numbering new patients after the highest MRN the cohort already uses.

    Args:
        cohort: The cohort the new patients join.
        seed: Seed for the factory's random source, so a rerun builds the same people.

    Returns:
        The factory.
    """
    prefix = "EV" if cohort.name == "eval" else "PT"
    highest = max((int(mrn[len(prefix):]) for mrn in cohort.patients if mrn.startswith(prefix)), default=0)
    names = {patient["name"] for patient in cohort.patients.values()}
    return PatientFactory(cohort=cohort, rng=random.Random(seed), mrn_prefix=prefix, next_index=highest + 1,
                          identities=load_assistant_identities(), used_names=names)
