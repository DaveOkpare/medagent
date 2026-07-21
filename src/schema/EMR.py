from enum import Enum
from typing import List, Dict, Optional, Union
from pydantic import BaseModel, Field
from schema.profession import *
from schema.base import AcuityLevel, SeverityLevel

class VitalSigns(BaseModel):
    BP: Optional[str] = Field(None, description=" mmHg")
    PR: Optional[int] = Field(None)
    Temp_celsius: Optional[float] = Field(None)
    RR: Optional[int] = Field(None)
    oxygen_saturation_pct: Optional[int] = Field(None)
    weight_kg: Optional[float] = Field(None)
    muac_cm: Optional[float] = Field(None, description="Mid-Upper Arm Circumference")
    head_cm: Optional[float] = Field(None, description="Head circumference")
    height_cm: Optional[float] = Field(None, description= "Height")

class SpecimenType(str, Enum):
    BLOOD = "Whole Blood / Serum"
    URINE = "Random Urine / 24hr Urine"
    SPUTUM = "Sputum Culture"
    STOOL = "Stool Specimen"
    CSF = "Cerebrospinal Fluid"

class ImagingModality(str, Enum):
    XRAY = "Digital Radiography (X-Ray)"
    ULTRASOUND = "Ultrasonography (US)"
    CT = "Computed Tomography (CT)"
    MRI = "Magnetic Resonance Imaging (MRI)"

class CareSetting(str, Enum):
    OUTPATIENT = "Outpatient Clinic"
    INPATIENT = "Inpatient Ward"
    ICU = "ICU / Intensive Care"
    EMERGENCY = "Emergency Department"
    SURGICAL = "Surgical Inpatient Ward / Operating Room"

class SOAP(BaseModel):
    subjective: str = Field(..., description="Chief complaint and history of present illness")
    objective: str = Field(..., description="Physical exam findings and vitals validation")
    assessment: str = Field(..., description="Clinical differential diagnosis reasoning")
    plan: str = Field(..., description="Diagnostics ordered, referrals, and education plans")

class NoteType(str, Enum):
    SOAP = "Outpatient SOAP Note (Fresh/Outpatient visits)"
    INPATIENT = "Inpatient Note"
    ICU = "ICU Daily Progress Note"
    SURGICAL_OPERATIVE = "Surgical / Operative Procedure Note"
    DISCHARGE_SUMMARY = "Hospital Discharge Summary"

class Inpatient_ICU(BaseModel):
    reason: str = Field(..., description="Indication for ward or ICU bed assignment")
    daily_notes: str = Field(..., description="System-by-system longitudinal updates")
    assessment: str = Field(..., description="Clinical differential diagnosis reasoning")
    operative_log: Optional[str] = Field(None, description="Operative procedure metadata logs")
    observations: str = Field(..., description="Fluid balance charts and intensive vitals tracking")

class Discharge(BaseModel):
    admission_diagnosis: str = Field(..., description="Primary clinical index state at entry")
    discharge_diagnosis: str = Field(..., description="Final established diagnosis upon clearance")
    hospital_course_narrative: str = Field(..., description="Chronological synthesis of care updates")
    discharge_condition: str = Field(..., description="Functional discharge baseline status")
    post_discharge_plan: str = Field(..., description="Red-flag warnings and mandatory clinic returns")

class ClinicalNoteRecord(BaseModel):
    note_type: NoteType
    author_role: AnyHealthProfessional = Field(..., description="Cadre that authored this note; sample per CareSetting/facility_tier -- e.g. CommunityHealthWorker/ClinicalOfficer are common at Outpatient PHC level, Doctor/Nurse more common at Inpatient/ICU/Emergency")
    note: Union[SOAP, Inpatient_ICU, Discharge] = Field(..., description="The actual clinical note content; shape must match note_type (SOAP note_type -> SOAP object, Inpatient/ICU note_type -> Inpatient_ICU object, Discharge Summary note_type -> Discharge object). Always required -- never omit or null this.")

# ==========================================
# 3. Lab, Diagnostics, and Pharmacy Formats
# ==========================================
class LabMetric(BaseModel):
    name: str = Field(..., description="e.g., 'Hemoglobin (Hb)', 'Malaria Smear'")
    observed_value: str = Field(..., description="Quantitative or qualitative output text value")
    reference_range: str = Field(..., description="Standard clinical baseline boundaries")
    is_abnormal: bool = Field(..., description="Boolean flag for automated reward mapping")

class LabInvestigationReport(BaseModel):
    specimen: SpecimenType
    panel_name: str = Field(..., description="Standardized (name in full) e.g., 'Full Blood Count', 'Renal Panel'")
    metrics: List[LabMetric] = Field(default_factory=list)

class ImagingInvestigationReport(BaseModel):
    modality: ImagingModality
    anatomical_site: str = Field(..., description="e.g., 'Chest', 'Abdomen'")
    view: str = Field(..., description= "e.g AP, PA")
    description: str = Field(..., description="Narrative structural assessment text")
    clinical_impression: str = Field(..., description="Final radiologic interpretive conclusion")

class Route(str, Enum):
    ORAL = "oral"
    IV = "intravenous"
    IM = "intramuscular"
    SC = "subcutaneous"
    TOPICAL = "topical"
    INHALED = "inhalation"
    RECTAL = "rectal"
    INTRANASAL = "intranasal"
    OPHTHALMIC = "ophthalmic"
    TRANSDERMAL = "transdermal"

class Frequency(str, Enum):
    ONCE_DAILY = "once daily"
    TWICE_DAILY = "twice daily"
    THREE_TIMES_DAILY = "three times daily"
    FOUR_TIMES_DAILY = "four times daily"
    EVERY_6_HOURS = "every 6 hours"
    EVERY_8_HOURS = "every 8 hours"
    EVERY_12_HOURS = "every 12 hours"
    EVERY_24_HOURS = "every 24 hours"
    AS_NEEDED = "as needed"
    ONCE_WEEKLY = "once weekly"
    ONCE_MONTHLY = "once monthly"

class DosageUnit(str, Enum):
    MG = "mg"
    MCG = "mcg"
    G = "g"
    ML = "mL"
    UNITS = "units"
    IU = "IU"
    PERCENT = "%"
    GRAIN = "grain"

class MedicationRecord(BaseModel):
    drug_name: str = Field(..., description="RxNorm standardized drug name e.g omeprazole, lisinopril, amoxicillin")
    dosage: float = Field(..., description="Numeric dosage amount")
    dosage_unit: DosageUnit = Field(..., description="Unit of measurement")
    route: Route = Field(..., description="Route of administration")
    frequency: Frequency = Field(..., description="Frequency of administration")
    duration: str = Field(..., description="e.g., '7 days', '2 weeks', 'indefinite'")
    adherence_status_verified: bool = Field(True)

class MetadataEvent(BaseModel):
    """NOT generated by the event_timeline model call -- every field here except
    diagnoses_icd10 is already known from the matching EncounterPlanItem (Stage 1) and the
    request's own custom_id, so event_timeline/parse_batch_output.py assembles this
    programmatically (assemble_timeline_event) rather than asking the model to restate
    values it can only ever copy or accidentally drift from. See GeneratedEncounterNote for
    what the model actually produces."""
    mrn_no: str
    event_index: int = Field(ge=1, le=25, description="Event number for patient encounter")
    date_offset: str = Field(..., description="Can scale dynamically from '-20 years' to '-2 days'")
    setting: CareSetting = Field(..., description="Care setting.")
    severity: SeverityLevel
    acuity: AcuityLevel
    is_condition_related: bool
    linked_condition: Optional[str] = Field(None, description="None iff is_condition_related is False.")
    diagnoses_icd10: List[str] = Field(default_factory=list, description="Standardized ICD-10 clinical diagnoses codes -- the one MetadataEvent field the model DOES generate (via GeneratedEncounterNote), since Stage 1 never assigned ICD-10 codes.")


class GeneratedEncounterNote(BaseModel):
    """What the event_timeline model call actually produces for one encounter: everything
    about it that ISN'T already decided by Stage 1's EncounterPlanItem. event_index,
    date_offset, care_setting, severity, acuity, is_condition_related, and linked_condition
    are all already known (they're given to the model as input context, not asked for as
    output) and get merged into the final MetadataEvent programmatically -- see
    event_timeline/parse_batch_output.py:assemble_timeline_event. This keeps the model's
    job to purely new clinical content (diagnoses, vitals, note, labs, imaging, meds) and
    makes drift from the plan structurally impossible rather than something to catch after
    the fact."""
    diagnoses_icd10: List[str] = Field(default_factory=list, description="Standardized ICD-10 clinical diagnoses codes")
    vitals: Optional[VitalSigns] = Field(None)
    note: ClinicalNoteRecord
    lab_results: List[LabInvestigationReport] = Field(default_factory=list)
    imaging_results: List[ImagingInvestigationReport] = Field(default_factory=list)
    medications: List[MedicationRecord] = Field(default_factory=list)


class EMRTimelineEvent(BaseModel):
    """The final, stored shape (data/emr.json) -- metadata assembled programmatically plus
    the model's GeneratedEncounterNote fields. Never produced directly by a model call."""
    metadata: MetadataEvent
    vitals: Optional[VitalSigns] = Field(None)
    note: ClinicalNoteRecord
    lab_results: List[LabInvestigationReport] = Field(default_factory=list)
    imaging_results: List[ImagingInvestigationReport] = Field(default_factory=list)
    medications: List[MedicationRecord] = Field(default_factory=list)


# ==========================================================================
# ENCOUNTER PLANNING (patient-first generation)
#
# Generation order is: PatientBiodata (incl. this plan) -> EMRTimelineEvent[]
# expanded one-for-one from `expected_event_timeline` -> chat sessions grounded
# in the resulting EMR. Planning the encounter sequence as a compact outline
# *before* any full clinical note is written keeps a 20-encounter, 20-year
# history internally coherent (consistent medication continuity, monotonic
# labs/diagnoses) instead of drifting when generated encounter-by-encounter
# with no forward plan. See README.md ("Patient-first generation architecture").
# ==========================================================================

class EncounterPlanItem(BaseModel):
    """One planned row of a patient's EMR timeline, expanded later into a full EMRTimelineEvent."""
    event_index: int = Field(ge=1, le=25, description="Matches the eventual MetadataEvent.event_index")
    planned_date_offset: str = Field(..., description="e.g. '-20 years', '-6 months', '-2 days'; must be monotonically increasing (older to most recent) across the timeline")
    care_setting: CareSetting
    severity: SeverityLevel = Field(..., description="How sick the patient is AT this encounter -- the primary justification for care_setting (e.g. ICU/Emergency should essentially only pair with SEVERE/LIFE_THREATENING; STABLE/MILD should essentially only pair with Outpatient Clinic). Independent of acuity: acuity says what kind of presentation this is, severity says how sick it is.")
    acuity: AcuityLevel = Field(..., description="Acuity of THIS encounter; combined with the patient's baseline_comorbidity_burden via base.derive_complexity_tier() to get the encounter's effective ComplexityTier")
    is_condition_related: bool = Field(..., description="False for encounters unrelated to any known condition, e.g. a routine antenatal visit or an unrelated minor injury")
    linked_condition: Optional[str] = Field(None, description="When is_condition_related is True: either an exact match against PatientBiodata.medical_conditions, or a genuine standard clinical diagnosis name selected by clinical judgment (not required to match any fixed catalog, since the generating model has no catalog access). None iff is_condition_related is False.")
    encounter_summary: str = Field(..., description="two-to-five descriptive (progresssive scenario description) sentence plan of what happens at this encounter -- the seed the EMR-note generation prompt expands into a full ClinicalNoteRecord")
