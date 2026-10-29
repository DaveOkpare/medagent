"""
Builds complete, clinically specific EMR encounters (the EMRTimelineEvent record and its
EncounterPlanItem) for encounters a corrected session needs: a visit a chat segment
explains or retrieves, the earlier episode behind "it's back like last time", an
encounter whose diagnosis or severity was corrected, and the hollow template encounters
an earlier backfill produced.

Content comes from the condition's authored clinical template
(data/encounter_clinical_library.py): presenting history, examination, investigations
with results, imaging, weight-based or adult drug orders, and plan. The encounter's own
facts then shape it: severity decides care setting (clinic, emergency department, ward,
ICU, or theatre) and therefore the note type; the patient's age at the visit decides
normal vital-sign ranges, weight, and dosing; a proxy consultation decides who gave the
history; and the clinician is someone who already practises in that patient's country
in this cohort's records.
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from data.condition_profiles import ConditionKind, profile_for, severity_rank
from data.encounter_clinical_library import (
    ClinicalTemplate, DrugOrder, LabPanel, clinical_reasoning, diagnosis_entry, template_for, template_for_patient,
)
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.body_weight_coherence import RecordedWeight, body_mass_index, recorded_weights, size_on
from sampling.emr_provenance import is_template_encounter
from sampling.encounter_vitals import VitalsRequest, vital_signs, vitals_highlights
from sampling.integrity_rules import same_condition
from schema.base import AcuityLevel, SeverityLevel
from schema.EMR import CareSetting, NoteType

DAYS_PER_YEAR = 365.25
_PEDIATRIC_MAX_AGE = 16
_URGENT_KINDS = frozenset({ConditionKind.EMERGENCY, ConditionKind.INJURY})


def _stable_index(size: int, *keys: str) -> int:
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % size


# ==========================================================================
# PATIENT AT THE VISIT
# ==========================================================================

@dataclass(frozen=True)
class VisitPatient:
    """The patient as they were on the encounter date."""

    first_name: str
    sex: str
    age: float
    weight_kg: float
    height_cm: float
    consultation_type: str
    nationality: str
    background: Tuple[str, ...]


@dataclass(frozen=True)
class PatientRecord:
    """A patient's biodata with the weights measured at their recorded visits."""

    patient: Dict[str, Any]
    weights: Tuple[RecordedWeight, ...]


def visit_patient(record: PatientRecord, days_ago: float) -> VisitPatient:
    """Describe the patient on an encounter date.

    Args:
        record: The patient's biodata and measured weights.
        days_ago: How long before today the encounter happened.

    Returns:
        The patient as of that date.
    """
    patient = record.patient
    age = max(0.0, float(patient["age"]) - days_ago / DAYS_PER_YEAR)
    weight, height = size_on(patient, days_ago, record.weights)
    return VisitPatient(first_name=patient["name"].split()[0], sex=patient["sex"], age=age, weight_kg=weight, height_cm=height,
                        consultation_type=patient["consultation_type"], nationality=patient["nationality"],
                        background=tuple(patient["medical_conditions"]))


# ==========================================================================
# SETTING, VITALS, MEDICATIONS, LABS
# ==========================================================================

def care_setting_for(template: ClinicalTemplate, severity: str, kind: ConditionKind) -> str:
    """Where a visit of this severity for this condition is managed.

    Emergencies, injuries and acute presentations that need emergency assessment are seen in the emergency
    department once moderate or worse.

    Args:
        template: The condition's clinical template.
        severity: The encounter severity.
        kind: The condition's kind.

    Returns:
        A `CareSetting` value.
    """
    rank = severity_rank(severity)
    if template.surgical and rank >= severity_rank(SeverityLevel.SEVERE.value):
        return CareSetting.SURGICAL.value
    if rank == severity_rank(SeverityLevel.LIFE_THREATENING.value):
        return CareSetting.ICU.value if template.icu_when_critical else CareSetting.EMERGENCY.value
    urgent = kind in _URGENT_KINDS or template.emergency_presentation
    if rank == severity_rank(SeverityLevel.SEVERE.value):
        return CareSetting.EMERGENCY.value if urgent else CareSetting.INPATIENT.value
    if urgent and rank == severity_rank(SeverityLevel.MODERATE.value):
        return CareSetting.EMERGENCY.value
    return CareSetting.OUTPATIENT.value


_NOTE_TYPE_BY_SETTING = {
    CareSetting.OUTPATIENT.value: NoteType.SOAP.value,
    CareSetting.EMERGENCY.value: NoteType.SOAP.value,
    CareSetting.INPATIENT.value: NoteType.DISCHARGE_SUMMARY.value,
    CareSetting.ICU.value: NoteType.ICU.value,
    CareSetting.SURGICAL.value: NoteType.SURGICAL_OPERATIVE.value,
}

def exam_text(template: ClinicalTemplate, severe: bool) -> str:
    """The examination written for this encounter: the severe presentation's when it has one.

    Args:
        template: The condition's clinical template.
        severe: Whether the encounter was Severe or worse.

    Returns:
        The examination text.
    """
    return template.severe_exam if severe and template.severe_exam else template.exam


def vitals_record(values: Dict[str, float], visit: VisitPatient) -> Dict[str, Any]:
    """A `VitalSigns` record from measured values and the patient's size on the encounter date.

    Args:
        values: Pulse, respiration, blood pressure, temperature and saturation.
        visit: The patient on the encounter date.

    Returns:
        A `VitalSigns`-shaped dict.
    """
    return {
        "BP": f"{values['SBP']}/{values['DBP']}", "PR": values["PR"], "Temp_celsius": values["Temp_celsius"], "RR": values["RR"],
        "oxygen_saturation_pct": values["oxygen_saturation_pct"], "weight_kg": round(visit.weight_kg, 1), "muac_cm": None,
        "head_cm": None, "height_cm": round(visit.height_cm, 1),
    }


def medication_records(orders: Sequence[DrugOrder], visit: VisitPatient) -> List[Dict[str, Any]]:
    """Concrete medication records with weight-based dosing for children and child-only orders dropped for adults.

    Args:
        orders: The template's drug orders.
        visit: The patient on the encounter date.

    Returns:
        `MedicationRecord`-shaped dicts.
    """
    is_child = visit.age < _PEDIATRIC_MAX_AGE
    return [order.record(visit.weight_kg, is_child) for order in orders if is_child or not order.pediatric_only]


def lab_reports(panels: Sequence[LabPanel], severe: bool) -> List[Dict[str, Any]]:
    """Lab reports whose results reflect whether the encounter was severe.

    Args:
        panels: The template's lab panels.
        severe: Whether the encounter was Severe or worse.

    Returns:
        `LabInvestigationReport`-shaped dicts.
    """
    return [panel.report(severe) for panel in panels]


# ==========================================================================
# NOTE WRITING
# ==========================================================================

_HISTORIAN = {
    "Mother / Father querying for her child": "{name} was brought in by a parent, who reports",
    "Adult child querying for an elderly parent": "{name} attended with an adult child, who reports",
    "Younger sibling querying for an elderly sibling": "{name} attended with a younger sibling, who reports",
    "Friend, colleague or neighbor acting as a proxy": "{name} attended with a friend, who reports",
}
_SEVERITY_ADJECTIVE = {"Stable": "stable", "Mild": "mild", "Moderate": "moderate", "Severe": "severe",
                       "Life Threatening": "life-threatening"}


# Below this age the adult story does not apply: no job, no machinery, no workplace.
CHILD_HISTORY_MAX_AGE = 13.0


def _presenting_history(template: ClinicalTemplate, facts: "EncounterFacts") -> str:
    """The presenting history: an acute decompensation of a long-term condition is told as its own recent story."""
    if facts.severe and template.severe_history:
        history, durations = template.severe_history, template.severe_durations
    elif template.child_history and facts.visit.age < CHILD_HISTORY_MAX_AGE:
        history, durations = template.child_history, template.durations
    else:
        history, durations = template.history, template.durations
    return history.format(duration=_duration_within_a_lifetime(durations, facts))


_DURATION_YEARS = re.compile(r"(\d+)\s*year|several years")


def _duration_within_a_lifetime(durations: Sequence[str], facts: "EncounterFacts") -> str:
    """A duration the patient has actually lived long enough to have had.

    "Reduced hearing for 3 years" in a two-year-old is the template outrunning the patient.
    """
    def years(duration: str) -> float:
        match = _DURATION_YEARS.search(duration)
        if not match:
            return 0.0
        return 5.0 if match.group(1) is None else float(match.group(1))

    livable = [duration for duration in durations if years(duration) <= max(0.5, facts.visit.age * 0.6)]
    usable = livable or [min(durations, key=years)]
    return usable[_stable_index(len(usable), facts.key)]


# Negatives about periods, pregnancy and vaginal symptoms belong in the record of a woman who could
# be menstruating or pregnant. Asked of a man, a child or a woman past menopause they read as another
# patient's note.
_FEMALE_REPRODUCTIVE_NEGATIVE = re.compile(r"period|menstrua|vaginal|pregnan|obstetric", re.I)
MENARCHE_AGE = 10.0
MENOPAUSE_AGE = 55.0


def could_menstruate_or_conceive(visit: VisitPatient) -> bool:
    """Whether a negative about periods or pregnancy is worth recording for this patient.

    Args:
        visit: The patient as they were on the encounter date.

    Returns:
        `True` for a woman between menarche and menopause.
    """
    return visit.sex.upper().startswith("F") and MENARCHE_AGE <= visit.age < MENOPAUSE_AGE


def applicable_negatives(authored: str, visit: VisitPatient) -> str:
    """The authored negatives with those that cannot apply to this patient dropped.

    Args:
        authored: The template's negatives, one clause per comma.
        visit: The patient as they were on the encounter date.

    Returns:
        The remaining clauses as a sentence without its final period, empty when none remain.
    """
    if not authored or could_menstruate_or_conceive(visit):
        return authored
    kept = ", ".join(clause for clause in authored.split(", ") if not _FEMALE_REPRODUCTIVE_NEGATIVE.search(clause))
    return kept[:1].upper() + kept[1:]


def _pertinent_negatives(template: ClinicalTemplate, facts: "EncounterFacts") -> str:
    """Negatives that hold for this presentation: a distinct severe presentation must not inherit the mild case's negatives."""
    if facts.severe and template.severe_exam:
        authored = template.severe_negatives or ""
    else:
        authored = template.pertinent_negatives
    return applicable_negatives(authored, facts.visit)


def _history_sentence(template: ClinicalTemplate, facts: "EncounterFacts") -> str:
    opener = _HISTORIAN.get(facts.visit.consultation_type, "{name} presents with").format(name=facts.visit.first_name)
    negatives = _pertinent_negatives(template, facts)
    return f"{opener} {_presenting_history(template, facts)}." + (f" {negatives}." if negatives else "")


def _sentence_continuation(text: str) -> str:
    """The text as the continuation of a sentence rather than the start of one.

    A head carrying a capital of its own is an acronym and keeps it. Lowering it turned sixteen
    templates' plans into `iV artesunate`, the `sAFE strategy` and the `dKA protocol` on 770
    clauses, which `let_an_acronym_keep_its_capital` restored.

    Args:
        text: The clause being joined on.

    Returns:
        The clause, opening in lower case unless it opens on an acronym.
    """
    if len(text) > 1 and text[1].isupper():
        return text
    return text[:1].lower() + text[1:]


def _objective_sentence(facts: "EncounterFacts") -> str:
    vitals = facts.vitals
    return (f"BP {vitals['BP']} mmHg, PR {vitals['PR']} bpm, Temp {vitals['Temp_celsius']}°C, RR {vitals['RR']}/min, "
            f"SpO2 {vitals['oxygen_saturation_pct']}% on room air, weight {vitals['weight_kg']} kg. {facts.exam}.")


def measured_exam(template: ClinicalTemplate, severe: bool, visit: VisitPatient) -> str:
    """The examination text with the patient's own measurements filled in (the `{bmi}` placeholder).

    Args:
        template: The condition's clinical template.
        severe: Whether the encounter was Severe or worse.
        visit: The patient on the encounter date.

    Returns:
        The examination as written in the note.
    """
    bmi = body_mass_index(visit.weight_kg, visit.height_cm)
    return exam_text(template, severe).replace("{bmi}", f"{bmi:.1f}")


def _assessment_sentence(template: ClinicalTemplate, facts: "EncounterFacts") -> str:
    diagnosis, _ = diagnosis_entry(template, facts.severe)
    background = [condition for condition in facts.visit.background
                  if not same_condition(condition, diagnosis) and not same_condition(condition, template.diagnosis)]
    comorbidity = f" on a background of {', '.join(background)}" if background else ""
    severity = _SEVERITY_ADJECTIVE.get(facts.severity, facts.severity.lower())
    return f"{diagnosis}, {severity} presentation{comorbidity}. {clinical_reasoning(template, facts.severe)}."


_COUNTED_DURATION = re.compile(r"^(\d|a |an |one |two |three |at least )", re.I)


def duration_phrase(duration: str) -> str:
    """How a medication's duration reads after its frequency in a plan.

    Args:
        duration: The medication record's duration, e.g. '5 days' or 'long-term'.

    Returns:
        " for 5 days" for a counted course, otherwise ", long-term" style.
    """
    return f" for {duration}" if _COUNTED_DURATION.match(duration) else f", {duration}"


def _plan_text(template: ClinicalTemplate, medications: Sequence[Dict[str, Any]], severe: bool) -> str:
    steps = []
    investigations = [panel.panel_name for panel in template.labs] + [study.study_name for study in template.imaging]
    if investigations:
        steps.append(f"Investigations: {', '.join(investigations)}")
    for medication in medications:
        steps.append(f"{medication['drug_name']} {medication['dosage']:g} {medication['dosage_unit']} {medication['route']} "
                     f"{medication['frequency']}{duration_phrase(medication['duration'])}")
    steps.append(template.severe_plan if severe and template.severe_plan else template.plan)
    steps.append(template.safety_net)
    return " ".join(f"{number}. {step}." for number, step in enumerate(steps, start=1))


def soap_note(template: ClinicalTemplate, facts: "EncounterFacts") -> Dict[str, str]:
    """Write an outpatient or emergency SOAP note.

    Args:
        template: The condition's clinical template.
        facts: The encounter's resolved facts.

    Returns:
        A `SOAP`-shaped dict.
    """
    return {
        "subjective": _history_sentence(template, facts),
        "objective": _objective_sentence(facts),
        "assessment": _assessment_sentence(template, facts),
        "plan": _plan_text(template, facts.medications, facts.severe),
    }


# A discharge summary records how the patient left the ward. For someone whose legs are paralysed,
# "mobilising independently" is not recovery but a contradiction: they leave as they arrived, moving
# themselves in the wheelchair they came in.
_USES_A_WHEELCHAIR = re.compile(r"spinal cord injury|parapleg|quadripleg|tetrapleg", re.I)
_WALKED_OUT = re.compile(r"(?:mobilising|ambulating|walking) independently", re.I)
_WHEELED_OUT = "transferring independently in the wheelchair"


def discharge_condition_for(template: ClinicalTemplate, visit: VisitPatient) -> str:
    """How the patient left the ward, told truthfully for one who cannot walk.

    Args:
        template: The condition's clinical template.
        visit: The patient as of the encounter date, which carries their standing problems.

    Returns:
        The discharge condition to record.
    """
    if not _USES_A_WHEELCHAIR.search(" ; ".join(visit.background)):
        return template.discharge_condition
    return _WALKED_OUT.sub(_WHEELED_OUT, template.discharge_condition)


def discharge_note(template: ClinicalTemplate, facts: "EncounterFacts") -> Dict[str, str]:
    """Write a hospital discharge summary for a ward admission.

    Args:
        template: The condition's clinical template.
        facts: The encounter's resolved facts.

    Returns:
        A `Discharge`-shaped dict.
    """
    drugs = ", ".join(f"{medication['drug_name']} {medication['dosage']:g} {medication['dosage_unit']}" for medication in facts.medications)
    return {
        "admission_diagnosis": f"{diagnosis_entry(template, facts.severe)[0]} ({_SEVERITY_ADJECTIVE[facts.severity]})",
        "discharge_diagnosis": diagnosis_entry(template, facts.severe)[0],
        "hospital_course_narrative": (f"{_history_sentence(template, facts)} On admission: "
                                      f"{_objective_sentence(facts)} {clinical_reasoning(template, facts.severe)}. "
                                      f"Treated with {drugs or 'supportive care'}; {template.hospital_course}."),
        "discharge_condition": discharge_condition_for(template, facts.visit),
        "post_discharge_plan": f"{template.plan}. {template.safety_net}.",
    }


def critical_care_note(template: ClinicalTemplate, facts: "EncounterFacts") -> Dict[str, Optional[str]]:
    """Write an ICU progress note or a surgical/operative note.

    Args:
        template: The condition's clinical template.
        facts: The encounter's resolved facts.

    Returns:
        An `Inpatient_ICU`-shaped dict.
    """
    drugs = "; ".join(f"{medication['drug_name']} {medication['dosage']:g} {medication['dosage_unit']} {medication['route']} "
                      f"{medication['frequency']}" for medication in facts.medications)
    return {
        "reason": f"{diagnosis_entry(template, facts.severe)[0]}, {_SEVERITY_ADJECTIVE[facts.severity]}: {template.severe_plan or template.plan}",
        "daily_notes": f"Day 1: {_history_sentence(template, facts)} {facts.exam}. "
                       f"Started {drugs or 'supportive management'}. Day 2-3: {template.hospital_course}.",
        "assessment": _assessment_sentence(template, facts),
        "operative_log": template.operative_log if facts.setting == CareSetting.SURGICAL.value else None,
        "observations": (f"Admission vitals BP {facts.vitals['BP']} mmHg, PR {facts.vitals['PR']} bpm, RR {facts.vitals['RR']}/min, "
                         f"SpO2 {facts.vitals['oxygen_saturation_pct']}%, Temp {facts.vitals['Temp_celsius']}°C; "
                         "hourly observations and fluid balance charted, trending toward normal by day 3."),
    }


_NOTE_WRITERS = {
    NoteType.SOAP.value: soap_note,
    NoteType.DISCHARGE_SUMMARY.value: discharge_note,
    NoteType.ICU.value: critical_care_note,
    NoteType.SURGICAL_OPERATIVE.value: critical_care_note,
}


# ==========================================================================
# CLINICIANS
# ==========================================================================

GENERALIST_SPECIALTIES = frozenset({"Family Medicine", "General Practitioner / Family Medicine", "General Clinical Officer",
                                    "Physician Associate", "Internal Medicine"})
_SPECIALTIES_BY_ICD_CHAPTER: Tuple[Tuple[str, str, FrozenSet[str]], ...] = (
    ("A00", "B99", frozenset({"Infectious Disease"})),
    ("C00", "D49", frozenset({"General Surgery", "Oncology Nurse"})),
    ("E00", "E89", frozenset({"Endocrinology"})),
    ("F01", "F99", frozenset({"Psychiatry", "Psychiatric/Mental Health Nurse"})),
    ("G00", "G99", frozenset({"Neurology", "Neurological Rehabilitation"})),
    ("H00", "H59", frozenset({"Ophthalmology"})),
    ("H60", "H95", frozenset({"ENT Surgery (Otolaryngology)"})),
    ("I00", "I99", frozenset({"Cardiology", "Cardiopulmonary"})),
    ("J00", "J99", frozenset({"Cardiopulmonary"})),
    ("K00", "K95", frozenset({"General Surgery"})),
    ("L00", "L99", frozenset({"Dermatology"})),
    ("M00", "M99", frozenset({"Orthopedic"})),
    ("N00", "N39", frozenset({"Nephrology"})),
    ("N40", "N53", frozenset({"General Surgery"})),
    ("N60", "N98", frozenset({"Obstetrics & Gynecology"})),
    ("O00", "O9A", frozenset({"Obstetrics & Gynecology", "Midwifery / Nursing"})),
    ("P00", "Q99", frozenset({"Pediatrics", "Pediatric", "Clinical Officer - Pediatrics & Child Health"})),
    ("S00", "Y99", frozenset({"Emergency Medicine", "Orthopedic", "General Surgery"})),
)
_PEDIATRIC_SPECIALTIES = frozenset({"Pediatrics", "Pediatric", "Clinical Officer - Pediatrics & Child Health", "Pediatric/Malnutrition Specialist"})
_GERIATRIC_SPECIALTIES = frozenset({"Geriatric Medicine", "Geriatric Rehabilitation"})
_ADULT_ONLY_SPECIALTIES = _GERIATRIC_SPECIALTIES | {"Internal Medicine", "Obstetrics & Gynecology"}
_ACUTE_CARE_SPECIALTIES = frozenset({"Emergency Medicine"})
_GERIATRIC_MIN_AGE = 65
_HOSPITAL_ONLY_SETTINGS = frozenset({CareSetting.ICU.value, CareSetting.SURGICAL.value})
_COMMUNITY_TIERS = frozenset({"Primary Health Centre", "Private Clinic"})
_MID_LEVEL_SPECIALTIES = frozenset({"General Clinical Officer", "Physician Associate", "General/Staff Nurse"})
_SURGICAL_SPECIALTIES = frozenset({"General Surgery", "Orthopedic", "ENT Surgery (Otolaryngology)", "Obstetrics & Gynecology"})
_DEFAULT_SURGICAL_SPECIALTY = "General Surgery"


@dataclass(frozen=True)
class ClinicianRequest:
    """Who could plausibly have written a note: where the patient lives, the care setting, and the fitting specialties."""

    nationality: str
    setting: str
    specialties: FrozenSet[str]


def clinician_request(template: ClinicalTemplate, setting: str, visit: VisitPatient) -> ClinicianRequest:
    """The specialties that could author a note for this condition, setting and patient age.

    Args:
        template: The condition's clinical template (its ICD-10 chapter names the specialty).
        setting: The encounter's care setting.
        visit: The patient on the encounter date.

    Returns:
        The clinician request.
    """
    code = template.icd10[:3]
    chapter_specialties = set().union(*(names for first, last, names in _SPECIALTIES_BY_ICD_CHAPTER if first <= code <= last))
    if setting == CareSetting.ICU.value:
        chapter_specialties = set()
    elif setting == CareSetting.SURGICAL.value:
        chapter_specialties = (chapter_specialties & _SURGICAL_SPECIALTIES) or {_DEFAULT_SURGICAL_SPECIALTY}
    specialties = set(GENERALIST_SPECIALTIES) | chapter_specialties
    if setting != CareSetting.OUTPATIENT.value:
        specialties |= _ACUTE_CARE_SPECIALTIES
    if visit.age < _PEDIATRIC_MAX_AGE:
        specialties = (specialties - _ADULT_ONLY_SPECIALTIES) | _PEDIATRIC_SPECIALTIES
    elif visit.age >= _GERIATRIC_MIN_AGE:
        specialties |= _GERIATRIC_SPECIALTIES
    return ClinicianRequest(nationality=visit.nationality, setting=setting, specialties=frozenset(specialties))


class ClinicianRoster:
    """Clinicians already recorded in a cohort's genuine encounters, grouped by the nationality of their patients."""

    def __init__(self, emr: Dict[str, List[Dict[str, Any]]], nationality_by_mrn: Dict[str, str]):
        self._by_nationality: Dict[str, List[Dict[str, Any]]] = {}
        for mrn, events in emr.items():
            for event in events:
                if is_template_encounter(event) or event.get("metadata", {}).get("placeholder"):
                    continue
                clinicians = self._by_nationality.setdefault(nationality_by_mrn.get(mrn, ""), [])
                if event["note"]["author_role"] not in clinicians:
                    clinicians.append(event["note"]["author_role"])

    def author(self, request: ClinicianRequest, key: str) -> Dict[str, Any]:
        """A clinician practising in the patient's country whose specialty and facility fit the encounter.

        An operation is written up by a surgeon of the fitting specialty when the country has one. Otherwise the choice
        falls back to the country's generalists, then to any clinician in that country, then to Nigeria's.

        Args:
            request: The nationality, setting and fitting specialties.
            key: Identifies the encounter so the choice is reproducible.

        Returns:
            An `author_role` dict.
        """
        local = self._by_nationality.get(request.nationality) or self._by_nationality["Nigerian"]
        at_facility = [clinician for clinician in local if _works_in_setting(clinician, request.setting)] or local
        if request.setting in _HOSPITAL_ONLY_SETTINGS:
            at_facility = [clinician for clinician in at_facility if clinician.get("specialty") not in _MID_LEVEL_SPECIALTIES] or at_facility
        surgeons = [clinician for clinician in at_facility if clinician.get("specialty") in _SURGICAL_SPECIALTIES & request.specialties]
        pool = ((surgeons if request.setting == CareSetting.SURGICAL.value else [])
                or [clinician for clinician in at_facility if clinician.get("specialty") in request.specialties]
                or [clinician for clinician in at_facility if clinician.get("specialty") in GENERALIST_SPECIALTIES]
                or at_facility)
        return dict(pool[_stable_index(len(pool), key)])


def _works_in_setting(clinician: Dict[str, Any], setting: str) -> bool:
    return setting not in _HOSPITAL_ONLY_SETTINGS or clinician.get("facility_tier") not in _COMMUNITY_TIERS


# ==========================================================================
# ENCOUNTER ASSEMBLY
# ==========================================================================

@dataclass(frozen=True)
class EncounterFacts:
    """Everything decided about one encounter before its note is written."""

    key: str
    visit: VisitPatient
    severity: str
    setting: str
    severe: bool
    vitals: Dict[str, Any]
    medications: List[Dict[str, Any]]
    exam: str


_ACUITY_BY_KIND = {
    ConditionKind.CHRONIC: AcuityLevel.CHRONIC_STABLE.value,
    ConditionKind.CONGENITAL: AcuityLevel.CHRONIC_STABLE.value,
    ConditionKind.VISIT: AcuityLevel.CHRONIC_STABLE.value,
    ConditionKind.CONCERN: AcuityLevel.SUBACUTE.value,
}


def encounter_acuity(kind: ConditionKind, severity: str) -> str:
    """The acuity of a recorded visit: a long-term condition that was severe was decompensating.

    Args:
        kind: The condition's kind.
        severity: The encounter severity.

    Returns:
        An `AcuityLevel` value.
    """
    if kind in (ConditionKind.CHRONIC, ConditionKind.CONGENITAL) and severity_rank(severity) >= severity_rank("Moderate"):
        return AcuityLevel.CHRONIC_DECOMPENSATED.value
    return _ACUITY_BY_KIND.get(kind, AcuityLevel.ACUTE_NEW.value)


def build_encounter(metadata: Dict[str, Any], record: PatientRecord, roster: ClinicianRoster) -> Dict[str, Any]:
    """Build a complete encounter (EMR event with its plan item attached) from resolved metadata.

    Args:
        metadata: At least `event_index`, `date_offset`, `severity`, and `linked_condition`.
        record: The patient's biodata and measured weights.
        roster: Clinicians available in this cohort.

    Returns:
        An `EMRTimelineEvent` dict carrying its `EncounterPlanItem` under `_plan_item`.
    """
    condition, severity = metadata["linked_condition"], metadata["severity"]
    profile = profile_for(condition)
    mrn = record.patient["mrn_no"]
    key = f"{mrn}|{metadata['event_index']}|{metadata['date_offset']}|{condition}"
    visit = visit_patient(record, parse_date_offset_days_ago(metadata["date_offset"]) or 0.0)
    template = template_for_patient(template_for(condition), visit.age, str(record.patient.get("sex") or ""))
    setting = care_setting_for(template, severity, profile.kind)
    severe = severity_rank(severity) >= severity_rank(SeverityLevel.SEVERE.value)
    medications = medication_records(template.severe_drugs if severe and template.severe_drugs else template.drugs, visit)
    vitals_request = VitalsRequest(pattern=template.vitals, severity=severity, exam=exam_text(template, severe), key=key)
    facts = EncounterFacts(key=key, visit=visit, severity=severity, setting=setting, severe=severe,
                           vitals=vitals_record(vital_signs(vitals_request, visit.age), visit), medications=medications,
                           exam=measured_exam(template, severe, visit))
    note_type = _NOTE_TYPE_BY_SETTING[setting]
    event = {
        "metadata": {"mrn_no": mrn, "event_index": metadata["event_index"], "date_offset": metadata["date_offset"],
                     "setting": setting, "severity": severity, "acuity": encounter_acuity(profile.kind, severity),
                     "is_condition_related": True, "linked_condition": condition,
                     "diagnoses": [dict(zip(("name", "icd10_code"), diagnosis_entry(template, severe)))] + comorbid_diagnoses(metadata, visit)},
        "vitals": facts.vitals,
        "note": {"note_type": note_type, "author_role": roster.author(clinician_request(template, setting, visit), key),
                 "note": _NOTE_WRITERS[note_type](template, facts)},
        "lab_results": lab_reports(template.labs, severe),
        "imaging_results": [study.report(severe) for study in template.imaging if severe or not study.only_when_severe],
        "medications": medications,
    }
    event["_plan_item"] = plan_item_for(event, template, facts)
    return event


def comorbid_diagnoses(metadata: Dict[str, Any], visit: VisitPatient) -> List[Dict[str, str]]:
    """Secondary diagnoses worth keeping when an encounter is rebuilt: the patient's known conditions it already recorded.

    Diagnoses of the encounter's own condition are replaced by the template's, and anything that is not a recorded
    background condition (a renamed or replaced diagnosis) is dropped.

    Args:
        metadata: The encounter metadata being rebuilt.
        visit: The patient on the encounter date.

    Returns:
        `DiagnosisEntry`-shaped dicts.
    """
    kept: List[Dict[str, str]] = []
    for diagnosis in metadata.get("diagnoses", []):
        name = diagnosis["name"]
        is_own_condition = same_condition(name, metadata["linked_condition"])
        is_background = any(same_condition(name, background) for background in visit.background)
        if is_background and not is_own_condition and all(entry["name"] != name for entry in kept):
            kept.append({"name": name, "icd10_code": diagnosis["icd10_code"]})
    return kept


def plan_item_for(event: Dict[str, Any], template: ClinicalTemplate, facts: EncounterFacts) -> Dict[str, Any]:
    """The `EncounterPlanItem` summarising a built encounter.

    Args:
        event: The built EMR event.
        template: The condition's clinical template.
        facts: The encounter's resolved facts.

    Returns:
        An `EncounterPlanItem` dict.
    """
    metadata = event["metadata"]
    setting_phrase = {CareSetting.OUTPATIENT.value: "was seen in clinic", CareSetting.EMERGENCY.value: "was brought to the emergency department",
                      CareSetting.INPATIENT.value: "was admitted to the ward", CareSetting.ICU.value: "was admitted to intensive care",
                      CareSetting.SURGICAL.value: "was admitted for surgery"}[facts.setting]
    plan = template.severe_plan if facts.severe and template.severe_plan else template.plan
    summary = (f"{facts.visit.first_name} {setting_phrase} with {_presenting_history(template, facts)}. "
               f"{facts.exam}. "
               f"Diagnosed with {diagnosis_entry(template, facts.severe)[0]}; {_sentence_continuation(plan)}.")
    return {
        "event_index": metadata["event_index"], "planned_date_offset": metadata["date_offset"], "care_setting": facts.setting,
        "severity": metadata["severity"], "acuity": metadata["acuity"], "is_condition_related": True,
        "linked_condition": metadata["linked_condition"], "encounter_summary": summary,
        "key_highlights": {
            "diagnosis_highlights": [diagnosis_entry(template, facts.severe)[0]],
            "vitals_highlights": vitals_highlights(facts.exam),
            "lab_highlights": [panel.highlight(facts.severe) for panel in template.labs],
            "imaging_highlights": [study.highlight() for study in template.imaging if facts.severe or not study.only_when_severe],
            "medication_highlights": [f"{medication['drug_name']} {medication['dosage']:g} {medication['dosage_unit']} {medication['frequency']}"
                                      for medication in facts.medications],
            "note_highlights": [facts.exam],
        },
    }


class EncounterBuilder:
    """Tracks which encounters need building and builds them once a patient's segments are settled."""

    def __init__(self, roster: Optional[ClinicianRoster] = None):
        self.roster = roster
        self._marked: Dict[str, Set[int]] = {}

    def mark_for_rebuild(self, mrn: str, event_index: int) -> None:
        """Queue an existing encounter for rebuilding."""
        self._marked.setdefault(mrn, set()).add(event_index)

    def queued_for_rebuild(self, mrn: str) -> FrozenSet[int]:
        """Event indices of one patient waiting to be rebuilt."""
        return frozenset(self._marked.get(mrn, set()))

    def remap(self, mrn: str, mapping: Dict[int, int]) -> None:
        """Follow a timeline re-indexing."""
        self._marked[mrn] = {mapping.get(index, index) for index in self._marked.get(mrn, set())}

    def build_all(self, state: Any, record: Dict[str, Any]) -> None:
        """Build every placeholder and queued encounter of one patient in place.

        Args:
            state: The patient's `PatientState`.
            record: The patient's session-seed record (unused beyond keeping a stable signature for callers).
        """
        marked = self._marked.get(state.patient["mrn_no"], set())
        patient_record = PatientRecord(patient=state.patient, weights=tuple(recorded_weights(state.events)))
        for position, event in enumerate(state.events):
            metadata = event["metadata"]
            if metadata.get("placeholder") or metadata["event_index"] in marked:
                state.events[position] = build_encounter(metadata, patient_record, self.roster)
        self._marked.pop(state.patient["mrn_no"], None)
