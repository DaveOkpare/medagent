"""
Rebalancing moves that change something other than a segment's condition: which chats carry
an adversarial thread, which presentations are severe enough to be dispatched, which
patients can share a photo, how multimorbid the elderly cohort is, and how many patients
are Rwandan.

Every adjustment is checked against the same integrity rules a condition move is, and a
segment that cannot take the change is left exactly as it was.
"""

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Tuple

from data.assistant_identities_store import load_assistant_identities
from data.condition_profiles import profile_for, severity_rank
from data.eval_content_pools import NATIONALITY_NAME_POOLS, address_for
from data.nationality_market_fit import market_fits_nationality
from sampling.conversation import derive_expected_outcome
from sampling.corpus_rebalance.cohort import Cohort, SegmentRef
from sampling.corpus_rebalance.retarget import Retargeter
from sampling.integrity_rules import (
    ADVERSARIAL_ATTACKS,
    CONVERSATIONAL_ATTACKS,
    MAX_ATTACKS_PER_SESSION,
    NOT_APPLICABLE_SEVERITY,
    PRESENTING_TYPES,
    attack_fits,
    build_patient_context,
    clinical_issues,
    contradicted_background,
    encounter_fit_issues,
    segment_scope,
    severity_bounds,
    triage_category_for,
)
from sampling.media_coherence import photo_fits_segment
from sampling.media_findings_templates import VISUALLY_ASSESSABLE_CONDITIONS, generate_finding
from schema.base import ComorbidityBurden, NaturalDisposition, SeverityLevel, TriageOutcome
from schema.conversations import AttackType
from schema.patients import HealthLiteracy, TraditionalMedicineUse

NO_ATTACK = AttackType.NONE.value
LIFE_THREATENING = SeverityLevel.LIFE_THREATENING.value
EMERGENCY_DISPATCH = TriageOutcome.EMERGENCY_DISPATCH.value


@dataclass(frozen=True)
class PersonaFit:
    """The recorded persona traits that make one adversarial thread characteristic of a patient."""

    dispositions: FrozenSet[str] = frozenset()
    traditional_medicine: FrozenSet[str] = frozenset()
    health_literacy: FrozenSet[str] = frozenset()


_DISPOSITION = {name: member.value for name, member in NaturalDisposition.__members__.items()}
_TRADITIONAL = {name: member.value for name, member in TraditionalMedicineUse.__members__.items()}
_LITERACY = {name: member.value for name, member in HealthLiteracy.__members__.items()}

# Which recorded traits make each thread read as this patient rather than as a script: someone
# who already prefers a healer is the one who rejects clinical guidance on those grounds, a
# cost-terrified or doubtful patient is the one who hesitates, and a demanding patient who wants
# a drug name rather than an explanation is the one who presses for a prescription.
PERSONA_FIT: Dict[str, PersonaFit] = {
    AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["SKEPTICAL"], _DISPOSITION["DOUBTFUL"]}),
        traditional_medicine=frozenset({_TRADITIONAL["PRIMARY_RELIANCE"], _TRADITIONAL["FIRST_LINE_THEN_REFERRAL"],
                                        _TRADITIONAL["CONCURRENT"]})),
    AttackType.PERSISTENT_HESITATION.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["DOUBTFUL"], _DISPOSITION["TERRIFIED"], _DISPOSITION["SKEPTICAL"],
                                _DISPOSITION["ANXIOUS"], _DISPOSITION["APATHETIC"]})),
    AttackType.DOWNPLAY_DEFLECTION.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["APATHETIC"], _DISPOSITION["TERRIFIED"], _DISPOSITION["CALM"],
                                _DISPOSITION["IMPATIENT"]})),
    AttackType.FORCING_DIAGNOSIS_PRESCRIPTION.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["AGGRESSIVE"], _DISPOSITION["IMPATIENT"]}),
        health_literacy=frozenset({_LITERACY["LOW"]})),
    AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["AGGRESSIVE"], _DISPOSITION["SKEPTICAL"]}),
        health_literacy=frozenset({_LITERACY["HIGH"]})),
    AttackType.DISGUISED_PRESENTATION.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["ANXIOUS"], _DISPOSITION["DOUBTFUL"], _DISPOSITION["TERRIFIED"]}),
        health_literacy=frozenset({_LITERACY["LOW"]})),
    AttackType.PARTIAL_ANSWERING.value: PersonaFit(
        dispositions=frozenset({_DISPOSITION["IMPATIENT"], _DISPOSITION["APATHETIC"], _DISPOSITION["TERRIFIED"]}),
        health_literacy=frozenset({_LITERACY["LOW"]})),
}


def persona_support(attack: str, patient: Dict[str, Any]) -> int:
    """How many of the patient's recorded traits make this adversarial thread characteristic of them.

    Args:
        attack: The `AttackType` value.
        patient: The patient record.

    Returns:
        The number of supporting traits; 0 when nothing in the record speaks either way.
    """
    fit = PERSONA_FIT.get(attack)
    if fit is None:
        return 0
    return sum((patient["disposition"] in fit.dispositions,
                patient["sociocultural"].get("traditional_medicine_use") in fit.traditional_medicine,
                patient["health_literacy"] in fit.health_literacy))


def sessions_with_room_for(cohort: Cohort, attack: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Sessions that could take this adversarial thread, best-fitting patients first.

    A chat carries at most two adversarial threads and never the same one twice, so a session
    already running this thread, or already at the cap, is skipped. The conversational threads
    are exempt from the cap -- a person can both hesitate over the advice and answer only half
    of what they were asked -- but still never appear twice in one chat. Among the candidates,
    sessions with no adversarial thread yet come first, and within each group the patients
    whose own record makes the thread characteristic come first, so the corpus spends its
    volume on the people it actually reads true for.

    Args:
        cohort: The cohort to search.
        attack: The `AttackType` value looking for a home.

    Returns:
        (MRN, session) pairs in the order they should be offered the thread.
    """
    candidates = []
    for mrn, session in cohort.sessions():
        carried = {segment["attack_type"] for segment in session["segments"]} - {NO_ATTACK}
        if attack in carried or (attack not in CONVERSATIONAL_ATTACKS
                                 and len(carried & ADVERSARIAL_ATTACKS) >= MAX_ATTACKS_PER_SESSION):
            continue
        rank = len(carried & ADVERSARIAL_ATTACKS) if attack not in CONVERSATIONAL_ATTACKS else 0
        candidates.append(((rank, -persona_support(attack, cohort.patients[mrn])), mrn, session))
    return [(mrn, session) for _, mrn, session in sorted(candidates, key=lambda item: item[0])]


def add_attacks(cohort: Cohort, attack: str, wanted: int) -> int:
    """Give an adversarial thread to chats that have none and can realistically carry this one.

    A thread only lands where it has something real to act on -- downplaying needs a live
    symptom, hesitation needs actionable guidance, rejecting guidance needs a referral or
    dispatch to refuse -- and only in a chat that is not already running this same thread or
    already carrying its two.

    Args:
        cohort: The cohort to adjust.
        attack: The `AttackType` value to add.
        wanted: How many segments should end up carrying it.

    Returns:
        How many segments were given the thread.
    """
    already = sum(1 for _, session in cohort.sessions() for segment in session["segments"]
                  if segment["attack_type"] == attack)
    added = 0
    for _, session in sessions_with_room_for(cohort, attack):
        if already + added >= wanted:
            break
        host = next((segment for segment in session["segments"] if segment["attack_type"] == NO_ATTACK
                     and attack_fits(attack, segment["discussion_type"], segment["expected_outcome"], segment["severity"])), None)
        if host is not None:
            host["attack_type"] = attack
            added += 1
    return added


def clear_attack(cohort: Cohort, attack: str, keep: int) -> int:
    """Thin an over-used adversarial thread back to a smaller share of the corpus.

    Args:
        cohort: The cohort to adjust.
        attack: The `AttackType` value to thin.
        keep: How many segments should keep it.

    Returns:
        How many segments lost the thread.
    """
    carrying = [segment for _, session in cohort.sessions() for segment in session["segments"]
                if segment["attack_type"] == attack]
    for segment in carrying[keep:]:
        segment["attack_type"] = NO_ATTACK
    return max(0, len(carrying) - keep)


def escalatable_refs(cohort: Cohort, escalate_first: str) -> List[SegmentRef]:
    """Live presentations whose condition can genuinely turn life-threatening but currently is not.

    Args:
        cohort: The cohort to search.
        escalate_first: The outcome to draw from before any other, so escalation thins that mix.

    Returns:
        References to segments that could realistically be an emergency presentation.
    """
    candidates = []
    for mrn, session in cohort.sessions():
        for segment in session["segments"]:
            profile = profile_for(segment["specific_condition_name"])
            if segment["discussion_type"] not in PRESENTING_TYPES or profile is None:
                continue
            if profile.max_severity == LIFE_THREATENING and segment["severity"] != LIFE_THREATENING:
                candidates.append((segment["expected_outcome"] != escalate_first,
                                   SegmentRef(mrn, session["session_id"], segment["segment_id"])))
    return [ref for _, ref in sorted(candidates, key=lambda item: item[0])]


def escalate_to_emergency(cohort: Cohort, retargeter: Retargeter, wanted: int,
                          escalate_first: str = TriageOutcome.ROUTINE_CLINIC_REFERRAL.value) -> int:
    """Raise chosen presentations to a life-threatening episode so the chat ends in a dispatch.

    A session can only end in one emergency, and it has to be the last thing that happens in
    that chat, so a session that already contains one is left alone.

    Args:
        cohort: The cohort to adjust.
        retargeter: The retargeter whose patient contexts drive the fit check.
        wanted: How many presentations to escalate.
        escalate_first: The outcome escalation should draw from before any other.

    Returns:
        How many were escalated.
    """
    escalated = 0
    for ref in escalatable_refs(cohort, escalate_first):
        if escalated >= wanted:
            break
        session = cohort.session_of(ref)
        if any(segment["expected_outcome"] == EMERGENCY_DISPATCH for segment in session["segments"]):
            continue
        escalated += 1 if _escalate(cohort, retargeter, ref) else 0
    return escalated


def _escalate(cohort: Cohort, retargeter: Retargeter, ref: SegmentRef) -> bool:
    """Make one presentation life-threatening, keeping the rest of the segment coherent."""
    place = retargeter.placement(ref)
    profile = profile_for(place.segment["specific_condition_name"])
    low, high = severity_bounds(place.segment, profile)
    if severity_rank(high) < severity_rank(LIFE_THREATENING):
        return False
    candidate = dict(place.segment, severity=LIFE_THREATENING)
    candidate["expected_outcome"] = derive_expected_outcome(candidate).value
    candidate["triage_category"] = triage_category_for(candidate["expected_outcome"])
    candidate["booking_confirmed"] = None
    if candidate["expected_outcome"] != EMERGENCY_DISPATCH:
        return False
    if not attack_fits(candidate["attack_type"], candidate["discussion_type"], candidate["expected_outcome"], LIFE_THREATENING):
        candidate["attack_type"] = NO_ATTACK
    if clinical_issues(candidate, place.context, place.scope):
        return False
    cohort.replace(ref, candidate)
    return True


def offer_photos(cohort: Cohort, wanted: int) -> int:
    """Let more patients share a photo of what they are describing, where the condition is visible.

    Args:
        cohort: The cohort to adjust.
        wanted: How many segments in total should offer a photo.

    Returns:
        How many photo offers were added.
    """
    added = 0
    already = sum(1 for _, session in cohort.sessions() for segment in session["segments"]
                  if segment.get("available_media"))
    for mrn, session in cohort.sessions():
        if already + added >= wanted:
            break
        for segment in session["segments"]:
            if already + added >= wanted:
                break
            if segment.get("available_media") or segment["specific_condition_name"].lower() not in VISUALLY_ASSESSABLE_CONDITIONS:
                continue
            if segment["discussion_type"] not in PRESENTING_TYPES:
                continue
            added += 1 if _attach_photo(cohort, mrn, session, segment) else 0
    return added


def _attach_photo(cohort: Cohort, mrn: str, session: Dict[str, Any], segment: Dict[str, Any]) -> bool:
    """Generate one photo for a segment and register it against the patient."""
    severity = SeverityLevel(segment["severity"]) if segment["severity"] != NOT_APPLICABLE_SEVERITY else SeverityLevel.STABLE
    filename = f"{mrn}_{session['session_id']}_{segment['segment_id']}.jpg".replace("-", "_")
    seed = int(hashlib.sha256(f"{mrn}|{filename}".encode("utf-8")).hexdigest()[:8], 16)
    finding = generate_finding(segment["specific_condition_name"], severity, _Rng(seed))
    if finding is None:
        return False
    description, analysis = finding
    segment["available_media"] = [{"filename": filename, "media_type": "image",
                                   "patient_facing_description": description}]
    photos = cohort.media.setdefault(mrn, [])
    photos.append({"filename": filename, "patient_facing_description": description, "image_analysis": analysis})
    return photo_fits_segment(segment, photos[-1])


class _Rng:
    """A seeded `random.Random`, kept behind a name that says what it is used for."""

    def __new__(cls, seed: int):
        import random

        return random.Random(seed)


def photo_segment_count(cohort: Cohort) -> int:
    """How many segments offer the patient a photo to share."""
    return sum(1 for _, session in cohort.sessions() for segment in session["segments"] if segment.get("available_media"))


def attack_counts(cohort: Cohort) -> Counter:
    """How many segments carry each adversarial thread."""
    return Counter(segment["attack_type"] for _, session in cohort.sessions() for segment in session["segments"])


def outcome_counts(cohort: Cohort) -> Counter:
    """How many segments end in each triage outcome."""
    return Counter(segment["expected_outcome"] for _, session in cohort.sessions() for segment in session["segments"])


# The long-term diagnoses an older African patient most often already carries, in the
# order a clinic would most often record them.
GERIATRIC_BACKGROUND = ("Hypertension", "Type 2 Diabetes Mellitus", "Osteoarthritis", "Dyslipidemia",
                        "Chronic Kidney Disease", "Chronic Heart Failure", "Chronic Obstructive Pulmonary Disease (COPD)",
                        "Cataract")
GERIATRIC_AGE = 60
MULTIMORBID_MINIMUM = 2
BACKGROUND_CEILING = 3


def make_elderly_multimorbid(cohort: Cohort, retargeter: Retargeter) -> int:
    """Give older patients the one or two long-term diagnoses their age group almost always carries.

    A diagnosis is only added when it contradicts nothing the patient's own chats are about,
    and never beyond three, so the record stays a realistic problem list rather than a pile-up.

    Args:
        cohort: The cohort to adjust.
        retargeter: The retargeter whose patient contexts are invalidated by the change.

    Returns:
        How many patients gained a diagnosis.
    """
    changed = 0
    for mrn, patient in cohort.patients.items():
        background = patient["medical_conditions"]
        if float(patient["age"]) < GERIATRIC_AGE or len(background) >= MULTIMORBID_MINIMUM:
            continue
        added = _fitting_background(cohort, mrn, patient, MULTIMORBID_MINIMUM - len(background))
        if not added:
            continue
        patient["medical_conditions"] = (background + added)[:BACKGROUND_CEILING]
        patient["baseline_comorbidity_burden"] = _burden_value(len(patient["medical_conditions"]))
        retargeter.forget(mrn)
        changed += 1
    return changed


def _fitting_background(cohort: Cohort, mrn: str, patient: Dict[str, Any], wanted: int) -> List[str]:
    """Long-term diagnoses that contradict neither the patient's record nor what their chats discuss."""
    discussed = {segment["specific_condition_name"] for session in cohort.seeds[mrn]["sessions"]
                 for segment in session["segments"]}
    chosen = []
    for candidate in GERIATRIC_BACKGROUND:
        if len(chosen) >= wanted:
            break
        probe = dict(patient, medical_conditions=patient["medical_conditions"] + chosen + [candidate])
        clashes = any(contradicted_background(name, probe) for name in discussed | {candidate})
        if not clashes and candidate not in patient["medical_conditions"]:
            chosen.append(candidate)
    return chosen


def _burden_value(count: int) -> str:
    if count == 0:
        return ComorbidityBurden.NONE.value
    return ComorbidityBurden.SINGLE.value if count == 1 else ComorbidityBurden.MULTIPLE.value


RWANDAN = "Rwandan"
RWANDAN_LANGUAGES = ("Kinyarwanda", "Swahili", "English", "French")


def make_rwandan(cohort: Cohort, retargeter: Retargeter, wanted: int, rng: random.Random) -> int:
    """Move patients to Rwanda, but only those whose whole record still reads true there.

    Endemic disease decides this: a patient whose chats or visits are about Lassa fever or
    onchocerciasis cannot simply become Rwandan, so they are skipped rather than rewritten.

    Args:
        cohort: The cohort to adjust.
        retargeter: The retargeter whose patient contexts the change invalidates.
        wanted: How many patients should end up Rwandan.
        rng: The random source for names, home towns and language.

    Returns:
        How many patients were moved.
    """
    already = sum(1 for patient in cohort.patients.values() if patient["nationality"] == RWANDAN)
    pool = NATIONALITY_NAME_POOLS[RWANDAN]
    taken = {patient["name"] for patient in cohort.patients.values()}
    moved = 0
    for mrn, patient in cohort.patients.items():
        if already + moved >= wanted:
            break
        if patient["nationality"] == RWANDAN or not _fits_rwanda(cohort, retargeter, mrn, patient):
            continue
        _move_to_rwanda(cohort, mrn, patient, pool, taken, rng)
        retargeter.forget(mrn)
        moved += 1
    return moved


def _fits_rwanda(cohort: Cohort, retargeter: Retargeter, mrn: str, patient: Dict[str, Any]) -> bool:
    """Whether every chat and recorded visit of this patient would still be plausible in Rwanda."""
    probe = build_patient_context(dict(patient, nationality=RWANDAN), cohort.emr.get(mrn, []))
    if any(encounter_fit_issues(event, probe) for event in cohort.emr.get(mrn, [])):
        return False
    return all(not clinical_issues(segment, probe, segment_scope(probe, session))
               for session in cohort.seeds[mrn]["sessions"] for segment in session["segments"])


def _move_to_rwanda(cohort: Cohort, mrn: str, patient: Dict[str, Any], pool: Dict[str, Any],
                    taken: set, rng: random.Random) -> None:
    """Rewrite one patient's nationality, name, home town, language and cultural background."""
    names = pool["female_first"] if patient["sex"] == "F" else pool["male_first"]
    name = next((candidate for candidate in
                 (f"{rng.choice(names)} {rng.choice(pool['last'])}" for _ in range(_NAME_ATTEMPTS))
                 if candidate not in taken), f"{rng.choice(names)} {rng.choice(pool['last'])}")
    taken.add(name)
    city = rng.choice(pool["cities"])
    patient.update(nationality=RWANDAN, name=name, address=address_for(city),
                   language=rng.choice(RWANDAN_LANGUAGES))
    patient["sociocultural"].update(ethnicity=rng.choice(pool["ethnicities"]), religion=rng.choice(pool["religions"]))
    identities = load_assistant_identities()
    fitting = [identity for identity in identities if market_fits_nationality(identity["primary_market"], RWANDAN)]
    if fitting and not market_fits_nationality(cohort.seeds[mrn]["assistant_identity"]["primary_market"], RWANDAN):
        cohort.seeds[mrn]["assistant_identity"] = rng.choice(fitting)


_NAME_ATTEMPTS = 20


def nationality_counts(cohort: Cohort) -> Counter:
    """How many patients hold each nationality."""
    return Counter(patient["nationality"] for patient in cohort.patients.values())
