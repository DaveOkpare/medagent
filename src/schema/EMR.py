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

class ObservationRound(BaseModel):
    """One set of observations taken at one time, as a ward or ICU chart records them.

    A single `VitalSigns` snapshot answers "how was the patient on arrival". An admission is a
    sequence of rounds, and it is the sequence that shows whether the patient turned the corner.
    """

    day: int = Field(..., ge=1, description="Day of admission, day 1 being the day of arrival")
    clock_time: str = Field(..., description="24-hour ward-clock time, e.g. '06:00', '14:30'")
    vitals: "VitalSigns"
    pain_score: Optional[int] = Field(None, ge=0, le=10, description="0-10 where the patient can report it")
    consciousness: Optional[str] = Field(None, description="AVPU or GCS as the chart records it, e.g. 'Alert', 'GCS 11'")
    early_warning_score: Optional[int] = Field(None, ge=0, description="NEWS/PEWS total, where the facility uses one")
    nursing_note: Optional[str] = Field(None, description="What the nurse recorded at this round, one or two lines")


class FluidBalance(BaseModel):
    """One day's intake and output, the other half of a nursing chart."""

    day: int = Field(..., ge=1)
    oral_intake_ml: Optional[int] = Field(None)
    intravenous_intake_ml: Optional[int] = Field(None)
    urine_output_ml: Optional[int] = Field(None)
    other_losses_ml: Optional[int] = Field(None, description="Vomit, drains, stool losses, insensible where charted")
    balance_ml: Optional[int] = Field(None, description="Intake minus output for the day")
    notes: Optional[str] = Field(None, description="e.g. 'catheterised', 'nasogastric aspirate 300 mL'")


class SpecimenType(str, Enum):
    BLOOD = "Whole Blood / Serum"
    URINE = "Random Urine / 24hr Urine"
    SPUTUM = "Sputum Culture"
    STOOL = "Stool Specimen"
    CSF = "Cerebrospinal Fluid"
    # A gas is drawn from an artery, and a tap takes fluid from a cavity; neither is serum.
    ARTERIAL_BLOOD = "Arterial Blood"
    ASCITIC_FLUID = "Ascitic Fluid"
    PLEURAL_FLUID = "Pleural Fluid"
    SYNOVIAL_FLUID = "Synovial Fluid"
    SWAB = "Swab"

class ImagingModality(str, Enum):
    XRAY = "Digital Radiography (X-Ray)"
    ULTRASOUND = "Ultrasonography (US)"
    CT = "Computed Tomography (CT)"
    MRI = "Magnetic Resonance Imaging (MRI)"
    # A direct look inside is reported the same way a scan is -- a described appearance and an
    # interpretive conclusion -- and the corpus records upper gastrointestinal studies this way.
    ENDOSCOPY = "Endoscopy"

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
    # Without this, the same panel drawn on day 1 and day 3 is two indistinguishable entries and the
    # trend the clinician acted on cannot be read back.
    # Day zero is the day of arrival, which is where a resuscitation's first samples are drawn.
    day: Optional[int] = Field(None, ge=0, description="Day of admission the specimen was taken, where this is an inpatient stay")
    clock_time: Optional[str] = Field(None, description="24-hour time of the draw, where the day alone is not enough")
    indication: Optional[str] = Field(None, description="Why this was repeated, e.g. 'recheck after 2 units transfused'")

class ImagingInvestigationReport(BaseModel):
    modality: ImagingModality
    anatomical_site: str = Field(..., description="e.g., 'Chest', 'Abdomen'")
    view: str = Field(..., description= "e.g AP, PA")
    description: str = Field(..., description="Narrative structural assessment text")
    clinical_impression: str = Field(..., description="Final radiologic interpretive conclusion")
    day: Optional[int] = Field(None, ge=0, description="Day of admission the study was done, where this is an inpatient stay")
    indication: Optional[str] = Field(None, description="Why this study was requested, or repeated")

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
    # Glyceryl trinitrate for chest pain is given this way and no other, so a chest-pain
    # encounter cannot be recorded without it.
    SUBLINGUAL = "sublingual"

class Frequency(str, Enum):
    ONCE_DAILY = "once daily"
    TWICE_DAILY = "twice daily"
    THREE_TIMES_DAILY = "three times daily"
    FOUR_TIMES_DAILY = "four times daily"
    # An emergency titrates on the clock rather than round the day: nebulised salbutamol every twenty
    # minutes, a pressure rechecked every fifteen, an infusion stepped hourly.
    EVERY_5_MINUTES = "every 5 minutes"
    EVERY_15_MINUTES = "every 15 minutes"
    EVERY_20_MINUTES = "every 20 minutes"
    EVERY_30_MINUTES = "every 30 minutes"
    EVERY_HOUR = "every hour"
    EVERY_2_HOURS = "every 2 hours"
    EVERY_4_HOURS = "every 4 hours"
    EVERY_6_HOURS = "every 6 hours"
    EVERY_8_HOURS = "every 8 hours"
    EVERY_12_HOURS = "every 12 hours"
    EVERY_24_HOURS = "every 24 hours"
    AS_NEEDED = "as needed"
    # A single dose given once and not repeated, which is neither a schedule nor "as needed".
    ONCE_ONLY = "once only"
    # A drug run continuously at a rate, where the dose is titrated rather than repeated.
    CONTINUOUS_INFUSION = "continuous infusion"
    # A course of individually dated doses -- a vaccine series, a vitamin A regimen -- where the days
    # are named in the duration rather than separated by one repeating interval.
    ON_SCHEDULED_DAYS = "on scheduled days"
    ONCE_WEEKLY = "once weekly"
    ONCE_MONTHLY = "once monthly"

class DosageUnit(str, Enum):
    MG = "mg"
    MCG = "mcg"
    G = "g"
    ML = "mL"
    UNITS = "units"
    # An infusion is prescribed as a rate; charting it as a plain dose leaves "over what period?" unanswered.
    UNITS_PER_HOUR = "units/hour"
    UNITS_PER_KG_PER_HOUR = "units/kg/hour"
    MG_PER_HOUR = "mg/hour"
    MG_PER_MIN = "mg/min"
    MCG_PER_MIN = "mcg/min"
    MCG_PER_KG_PER_MIN = "mcg/kg/min"
    # The rates the rest of the infusions here are prescribed at: an octreotide by the microgram an
    # hour, a magnesium by the gram, a potassium by the millimole.
    MCG_PER_HOUR = "mcg/hour"
    G_PER_HOUR = "g/hour"
    MMOL_PER_HOUR = "mmol/hour"
    # A dose worked out from the patient's weight, charted as the figure it was worked out from.
    MG_PER_KG = "mg/kg"
    ML_PER_KG = "mL/kg"
    # Electrolyte replacement is ordered by the amount of substance, not its mass.
    MMOL = "mmol"
    MEQ = "mEq"
    # Oxygen is prescribed as a flow.
    LITRES_PER_MIN = "L/min"
    IU = "IU"
    PERCENT = "%"
    GRAIN = "grain"
    # Where the form is counted rather than weighed, the unit is the thing the patient is handed.
    TABLET = "tablet"
    CAPSULE = "capsule"
    PUFF = "puff"
    DROP = "drop"
    SPRAY = "spray"
    SACHET = "sachet"
    VIAL = "vial"

class MedicationRecord(BaseModel):
    drug_name: str = Field(..., description="RxNorm standardized drug name e.g omeprazole, lisinopril, amoxicillin")
    dosage: float = Field(..., description="Numeric dosage amount")
    dosage_unit: DosageUnit = Field(..., description="Unit of measurement")
    route: Route = Field(..., description="Route of administration")
    frequency: Frequency = Field(..., description="Frequency of administration")
    duration: str = Field(..., description="e.g., '7 days', '2 weeks', 'indefinite'")
    adherence_status_verified: bool = Field(True)

class DiagnosisEntry(BaseModel):
    """A diagnosis in plain clinical language, name-first -- icd10_code is carried alongside
    for standardized lookups/billing-style use cases, not as the primary human-facing value."""
    name: str = Field(..., description="Diagnosis name in plain clinical language, e.g. 'Uncomplicated Malaria', 'Essential (Primary) Hypertension', 'Type 2 Diabetes Mellitus'")
    icd10_code: str = Field(..., description="Corresponding standardized ICD-10 code, e.g. 'B50.9', 'I10', 'E11.9'. Use the category-level code rather than fabricating a plausible-looking but wrong specific one if genuinely uncertain.")


# How many visits one patient's record can hold. Raised from 25, then to 32, and then to 33, because a
# monitored patient with several long-term conditions and the emergencies to match runs past it, and a
# record that cannot record an admission is worse than a long one. An ambulance called between two
# recorded visits should leave a visit behind even in the fullest record, and two patients whose
# records were already full had exactly that gap. Raised again, to 34, for a patient who brings
# Parkinson's disease as a new problem in four separate conversations and has no visit diagnosing it:
# the diagnosis has to live somewhere, and his record was full.
MAX_EVENT_INDEX = 34


class MetadataEvent(BaseModel):
    """NOT generated by the event_timeline model call -- every field here except
    diagnoses is already known from the matching EncounterPlanItem (Stage 1) and the
    request's own custom_id, so event_timeline/parse_batch_output.py assembles this
    programmatically (assemble_timeline_event) rather than asking the model to restate
    values it can only ever copy or accidentally drift from. See GeneratedEncounterNote for
    what the model actually produces."""
    mrn_no: str
    event_index: int = Field(ge=1, le=MAX_EVENT_INDEX, description="Event number for patient encounter")
    date_offset: str = Field(..., description="Can scale dynamically from '-20 years' to '-2 days'")
    setting: CareSetting = Field(..., description="Care setting.")
    severity: SeverityLevel
    acuity: AcuityLevel
    is_condition_related: bool
    linked_condition: Optional[str] = Field(None, description="None iff is_condition_related is False.")
    diagnoses: List[DiagnosisEntry] = Field(default_factory=list, description="Diagnoses for this encounter, name-first with ICD-10 code alongside -- the one MetadataEvent field the model DOES generate (via GeneratedEncounterNote), since Stage 1 never assigned diagnoses.")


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
    diagnoses: List[DiagnosisEntry] = Field(default_factory=list, description="Diagnoses for this encounter, name-first with ICD-10 code alongside (see DiagnosisEntry)")
    vitals: Optional[VitalSigns] = Field(None)
    note: ClinicalNoteRecord
    lab_results: List[LabInvestigationReport] = Field(default_factory=list)
    imaging_results: List[ImagingInvestigationReport] = Field(default_factory=list)
    medications: List[MedicationRecord] = Field(default_factory=list)


class EMRTimelineEvent(BaseModel):
    """The final, stored shape (data/emr.json) -- metadata assembled programmatically plus
    the model's GeneratedEncounterNote fields. Never produced directly by a model call."""
    metadata: MetadataEvent
    vitals: Optional[VitalSigns] = Field(None, description="Observations on arrival; `observation_chart` carries the rest of the stay")
    note: ClinicalNoteRecord
    lab_results: List[LabInvestigationReport] = Field(default_factory=list)
    imaging_results: List[ImagingInvestigationReport] = Field(default_factory=list)
    medications: List[MedicationRecord] = Field(default_factory=list)
    # An admission is a period, not an instant. These are empty for an outpatient visit and populated
    # for a ward, ICU or surgical stay, where the chart is most of what the record is for.
    length_of_stay_days: Optional[int] = Field(None, ge=1, description="Nights in the bed, for an admission")
    observation_chart: List[ObservationRound] = Field(default_factory=list, description="Every set of observations taken through the stay, in order")
    fluid_balance: List[FluidBalance] = Field(default_factory=list, description="Daily intake and output, where it was charted")
    # An outpatient visit with no laboratory panels carries nothing else that would show the
    # refinement stage had been over it, so it says so itself.
    is_refined: bool = Field(False, description="Whether the refinement stage has already deepened this encounter")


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

class EncounterKeyHighlights(BaseModel):
    """
    The decisive facts this encounter's structured output MUST contain, one list per
    GeneratedEncounterNote output category -- named clinical patterns/results, NOT narrative
    prose and NOT exact numeric values (that precision is left to the event_timeline model;
    see EMR_ENCOUNTER_NOTE_PROMPT). This is what lets an independent, per-encounter model call
    stay clinically consistent with the rest of the patient's plan without needing to see any
    other encounter's actual generated output: the decisive facts are pinned down here, at
    planning time, instead of being freshly improvised (and risking drift/omission) at
    generation time. Every list may be empty ONLY when genuinely nothing is clinically
    indicated for that category at this encounter (e.g. imaging_highlights empty for a case
    needing no imaging) -- it is not a way to skip specificity that should be there.
    """
    diagnosis_highlights: List[str] = Field(default_factory=list, description="Expected diagnosis name(s)/pattern(s) this encounter should confirm, e.g. 'Uncomplicated Malaria (P. falciparum)', 'Community-Acquired Pneumonia'")
    vitals_highlights: List[str] = Field(default_factory=list, description="Vitals that should be notably abnormal or clinically decisive for this encounter, e.g. 'Fever ~38.5C', 'Tachycardia', 'Hypotension consistent with early shock' -- empty if vitals are expected to be unremarkable")
    lab_highlights: List[str] = Field(default_factory=list, description="Expected lab test(s) and their key result pattern -- even routine/confirmatory acute-illness testing counts (e.g. 'Malaria RDT/blood smear: positive', 'Urinalysis: positive leukocyte esterase and nitrites', 'Serum creatinine and BUN: markedly elevated, consistent with azotemia'). Empty only when no lab testing is clinically indicated (e.g. a straightforward contact dermatitis)."
        )
    imaging_highlights: List[str] = Field(default_factory=list, description="Expected imaging study and finding, e.g. 'Chest X-ray: right lower lobe consolidation'. Empty when no imaging is clinically indicated (the common case for routine PHC visits).")
    medication_highlights: List[str] = Field(default_factory=list, description="Expected medication class/choice (drug class or first-line agent per standard guideline, not necessarily the exact brand), e.g. 'Artemether-lumefantrine (first-line ACT)', 'Continue/uptitrate antihypertensive'. Empty only if no medication is indicated.")
    note_highlights: List[str] = Field(default_factory=list, description="Other clinically decisive exam/history findings that should appear in the note but don't fit the categories above, e.g. 'Tender hepatomegaly on exam', 'Reduced air entry bilateral bases'")


class EncounterPlanItem(BaseModel):
    """One planned row of a patient's EMR timeline, expanded later into a full EMRTimelineEvent."""
    event_index: int = Field(ge=1, le=MAX_EVENT_INDEX, description="Matches the eventual MetadataEvent.event_index")
    planned_date_offset: str = Field(..., description="e.g. '-20 years', '-6 months', '-2 days'; must be monotonically increasing (older to most recent) across the timeline")
    care_setting: CareSetting
    severity: SeverityLevel = Field(..., description="How sick the patient is AT this encounter -- the primary justification for care_setting (e.g. ICU/Emergency should essentially only pair with SEVERE/LIFE_THREATENING; STABLE/MILD should essentially only pair with Outpatient Clinic). Independent of acuity: acuity says what kind of presentation this is, severity says how sick it is.")
    acuity: AcuityLevel = Field(..., description="Acuity of THIS encounter; combined with the patient's baseline_comorbidity_burden via base.derive_complexity_tier() to get the encounter's effective ComplexityTier")
    is_condition_related: bool = Field(..., description="False for encounters unrelated to any known condition, e.g. a routine antenatal visit or an unrelated minor injury")
    linked_condition: Optional[str] = Field(None, description="When is_condition_related is True: either an exact match against PatientBiodata.medical_conditions, or a genuine standard clinical diagnosis name selected by clinical judgment (not required to match any fixed catalog, since the generating model has no catalog access). None iff is_condition_related is False.")
    encounter_summary: str = Field(..., description="two-to-five descriptive (progresssive scenario description) sentence plan of what happens at this encounter -- the seed the EMR-note generation prompt expands into a full ClinicalNoteRecord")
    key_highlights: EncounterKeyHighlights = Field(default_factory=EncounterKeyHighlights, description="The decisive diagnosis/vitals/lab/imaging/medication/note facts this encounter's GeneratedEncounterNote MUST render -- see EncounterKeyHighlights. This is what the event_timeline model fills out with precise specificity (exact values, exact prose), not something it invents independently.")
