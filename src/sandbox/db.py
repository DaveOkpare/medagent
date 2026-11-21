"""
SQLModel storage for the train and eval cohorts: data/patients.json and emr.json, patient_eval.json and
emr_eval.json.

schema/patients.py and schema/EMR.py stay the validation source of truth: rows are
built from validated Pydantic objects, since SQLModel does not validate table=True
models. Nullability mirrors their Optional[...] markers.

  PatientBiodata -> Patient
    sociocultural           -> Sociocultural (1:1, digital_access flattened in)
    medical_conditions      -> Condition + PatientCondition
    expected_event_timeline -> EncounterPlan + EncounterHighlight
  EMRTimelineEvent -> EMRTimelineEvent (MetadataEvent flattened in)
    vitals          -> VitalSigns
    note            -> ClinicalNoteRecord + Practitioner
    diagnoses       -> DiagnosisEntry
    lab_results     -> LabInvestigationReport -> LabMetric
    imaging_results -> ImagingInvestigationReport
    medications     -> MedicationRecord

EncounterPlan and EMRTimelineEvent are 1:1 on (patient_id, event_index).

Build the database, from src/:  uv run python -m sandbox.db
"""

import pathlib
import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from enum import Enum
from typing import List, Optional, get_args

from sqlalchemy import JSON, Column, UniqueConstraint, func
from sqlmodel import Field, Relationship, Session, SQLModel, create_engine, select

from data import emr_store, media_findings_store, past_session_summaries_store, patients_store
from data.corpus_files import DATA_DIR, read
from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    ComplexityTier,
    ConsultationType,
    NaturalDisposition,
    SeverityLevel,
)
from schema.EMR import (
    CareSetting,
    Discharge,
    DosageUnit,
    EMRTimelineEvent as EMRTimelineEventModel,
    EncounterKeyHighlights,
    Frequency,
    ImagingModality,
    Inpatient_ICU,
    NoteType,
    Route,
    SOAP,
    SpecimenType,
)
from schema.patients import (
    EducationLevel,
    HealthDecisionMaker,
    HealthLiteracy,
    Language,
    PatientBiodata,
    ResidenceType,
    SocioeconomicStatus,
    TraditionalMedicineUse,
)
from schema.profession import AnyHealthProfessional, HealthWorkforceCadre

DB_PATH = pathlib.Path(__file__).resolve().parent / "medagent.db"
engine = create_engine(f"sqlite:///{DB_PATH}")


def get_session() -> Iterator[Session]:
    """One session per caller, closed on exit. Works as-is as a FastAPI
    dependency: `session: Session = Depends(get_session)`."""
    with Session(engine) as session:
        yield session

# Bare Literals upstream; SQLModel cannot map a Literal to a column.
class Sex(str, Enum):
    MALE = "M"
    FEMALE = "F"


class DeviceType(str, Enum):
    SMARTPHONE = "Smartphone"
    BASIC_PHONE = "Basic/Feature Phone"
    SHARED_HOUSEHOLD_PHONE = "Shared Household Phone"
    PUBLIC_ACCESS = "Public/Cybercafe Access"


class ConnectivityQuality(str, Enum):
    RELIABLE = "Reliable"
    INTERMITTENT = "Intermittent"
    VERY_LIMITED = "Very Limited / Data-Constrained"


class HighlightKind(str, Enum):
    DIAGNOSIS = "diagnosis"
    VITALS = "vitals"
    LAB = "lab"
    IMAGING = "imaging"
    MEDICATION = "medication"
    NOTE = "note"


class NoteBody(str, Enum):
    """Which Union member backs the note. Not derivable from note_type: the union
    is undiscriminated, so the two can and do disagree."""
    SOAP = "SOAP"
    INPATIENT_ICU = "Inpatient_ICU"
    DISCHARGE = "Discharge"


# --------------------------------------------------------------------------
# Date offsets
# --------------------------------------------------------------------------

# The dataset's "now" -- encounters date backwards from here. Fixed rather than
# datetime.now() so reloading the same JSON is reproducible.
ANCHOR = datetime(2025, 12, 31)


def resolve_date_offset(offset: str, anchor: datetime = ANCHOR) -> datetime:
    """Resolve an offset such as '-14 months' to the datetime that far from `anchor`.

    The length of a month and a year is the corpus's own (`jobs.common.date_offsets`, 30 and 365
    days), the convention every pass and viewer that sorts or moves a visit's date already uses.
    Calendar months date "-4 months" 120 to 123 days back, which can put a visit before one written
    '-121 days' against the order the record was written in.

    Args:
        offset: An amount and a unit; a leading minus counts back from `anchor`, otherwise forward.
        anchor: The moment the offset counts from.

    Returns:
        The datetime `anchor` shifted by the offset.

    Raises:
        ValueError: If the offset is not an amount and a unit.
    """
    days = parse_date_offset_days_ago(offset)
    if days is None:
        msg = f"unparseable date offset: {offset!r}"
        raise ValueError(msg)
    return anchor - timedelta(days=days) if offset.strip().startswith("-") else anchor + timedelta(days=days)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

_ORPHAN = "all, delete-orphan"


def _children(order_by: str) -> dict:
    return {"cascade": _ORPHAN, "order_by": order_by}


_ONE = {"uselist": False, "cascade": _ORPHAN}


class PatientCondition(SQLModel, table=True):
    __tablename__ = "patient_condition"

    patient_id: Optional[int] = Field(default=None, foreign_key="patient.id", primary_key=True)
    condition_id: Optional[int] = Field(default=None, foreign_key="condition.id", primary_key=True)


class Condition(SQLModel, table=True):
    """Deduplicated catalog, so "patients carrying X" is a join, not a LIKE."""
    __tablename__ = "condition"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(unique=True, index=True)

    patients: List["Patient"] = Relationship(back_populates="conditions", link_model=PatientCondition)


class Patient(SQLModel, table=True):
    __tablename__ = "patient"

    id: Optional[int] = Field(default=None, primary_key=True)
    mrn_no: str = Field(unique=True, index=True)  # natural key

    sex: Sex
    nationality: str
    # Every language the patient speaks, their own first. A list, so it is one column rather than a
    # first and a second that have to be kept in step. Typed as plain strings because a JSON column
    # holds what JSON holds: the enum belongs to schema.patients, which validates what goes in.
    language: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    name: str = Field(index=True)
    age: float
    occupation: str
    address: str
    marital_status: str
    has_insurance: bool
    health_literacy: HealthLiteracy
    tier: ComplexityTier
    disposition: NaturalDisposition
    consultation_type: ConsultationType
    proxy_details: Optional[str] = None
    baseline_comorbidity_burden: ComorbidityBurden
    has_disability: bool
    has_clinical_notes: bool
    expected_num_encounters: int

    sociocultural: Optional["Sociocultural"] = Relationship(
        back_populates="patient", sa_relationship_kwargs=_ONE
    )
    conditions: List[Condition] = Relationship(back_populates="patients", link_model=PatientCondition)
    timeline: List["EncounterPlan"] = Relationship(
        back_populates="patient", sa_relationship_kwargs=_children("EncounterPlan.event_index")
    )
    emr: List["EMRTimelineEvent"] = Relationship(
        back_populates="patient", sa_relationship_kwargs=_children("EMRTimelineEvent.event_index")
    )
    media: List["PatientMedia"] = Relationship(back_populates="patient")
    past_sessions: List["PastSessionSummary"] = Relationship(back_populates="patient")


class Sociocultural(SQLModel, table=True):
    """1:1 with Patient; DigitalAccessProfile flattened into the last three columns."""
    __tablename__ = "sociocultural"

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", unique=True, index=True)

    ethnicity: Optional[str] = None
    religion: Optional[str] = None
    education_level: EducationLevel
    socioeconomic_status: SocioeconomicStatus
    residence_type: ResidenceType
    distance_to_nearest_facility_km: Optional[float] = None
    household_structure: str
    health_decision_maker: HealthDecisionMaker
    traditional_medicine_use: TraditionalMedicineUse
    stigma_sensitivity: Optional[str] = None
    displacement_status: Optional[str] = None
    device_type: DeviceType
    connectivity_quality: ConnectivityQuality
    data_cost_sensitivity: bool

    patient: Optional[Patient] = Relationship(back_populates="sociocultural")


class EncounterPlan(SQLModel, table=True):
    """One EncounterPlanItem."""
    __tablename__ = "encounter_plan"
    __table_args__ = (UniqueConstraint("patient_id", "event_index"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)

    event_index: int
    planned_date_offset: str
    planned_at: datetime = Field(index=True)  # resolved from planned_date_offset
    care_setting: CareSetting
    severity: SeverityLevel
    acuity: AcuityLevel
    is_condition_related: bool
    linked_condition: Optional[str] = None  # free text, not an FK: no fixed catalog
    encounter_summary: str

    patient: Optional[Patient] = Relationship(back_populates="timeline")
    highlights: List["EncounterHighlight"] = Relationship(
        back_populates="encounter", sa_relationship_kwargs=_children("EncounterHighlight.position")
    )


class EncounterHighlight(SQLModel, table=True):
    """EncounterKeyHighlights' six string lists, unpivoted into (kind, position, text)."""
    __tablename__ = "encounter_highlight"

    id: Optional[int] = Field(default=None, primary_key=True)
    encounter_plan_id: int = Field(foreign_key="encounter_plan.id", index=True)
    kind: HighlightKind = Field(index=True)
    position: int
    text: str

    encounter: Optional[EncounterPlan] = Relationship(back_populates="highlights")


class EMRTimelineEvent(SQLModel, table=True):
    """MetadataEvent is flattened in; its mrn_no is dropped since patient_id carries it."""
    __tablename__ = "emr_timeline_event"
    __table_args__ = (UniqueConstraint("patient_id", "event_index"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)

    event_index: int
    date_offset: str
    occurred_at: datetime = Field(index=True)  # resolved from date_offset
    setting: CareSetting
    severity: SeverityLevel
    acuity: AcuityLevel
    is_condition_related: bool
    linked_condition: Optional[str] = None

    patient: Optional[Patient] = Relationship(back_populates="emr")
    vitals: Optional["VitalSigns"] = Relationship(back_populates="event", sa_relationship_kwargs=_ONE)
    note: Optional["ClinicalNoteRecord"] = Relationship(back_populates="event", sa_relationship_kwargs=_ONE)
    diagnoses: List["DiagnosisEntry"] = Relationship(
        back_populates="event", sa_relationship_kwargs=_children("DiagnosisEntry.position")
    )
    lab_results: List["LabInvestigationReport"] = Relationship(
        back_populates="event", sa_relationship_kwargs=_children("LabInvestigationReport.position")
    )
    imaging_results: List["ImagingInvestigationReport"] = Relationship(
        back_populates="event", sa_relationship_kwargs=_children("ImagingInvestigationReport.position")
    )
    medications: List["MedicationRecord"] = Relationship(
        back_populates="event", sa_relationship_kwargs=_children("MedicationRecord.position")
    )


class VitalSigns(SQLModel, table=True):
    """Own table because vitals are Optional: absent means no row."""
    __tablename__ = "vital_signs"

    id: Optional[int] = Field(default=None, primary_key=True)
    event_id: int = Field(foreign_key="emr_timeline_event.id", unique=True, index=True)

    BP: Optional[str] = None
    PR: Optional[int] = None
    Temp_celsius: Optional[float] = None
    RR: Optional[int] = None
    oxygen_saturation_pct: Optional[int] = None
    weight_kg: Optional[float] = None
    muac_cm: Optional[float] = None
    head_cm: Optional[float] = None
    height_cm: Optional[float] = None

    event: Optional[EMRTimelineEvent] = Relationship(back_populates="vitals")


class Practitioner(SQLModel, table=True):
    """Deduplicated roster for the inline author_role object. The AnyHealthProfessional
    members share only name/sex; `cadre` records which one this row is, and the columns
    after it are the union of every member-specific field."""
    __tablename__ = "practitioner"

    id: Optional[int] = Field(default=None, primary_key=True)
    cadre: HealthWorkforceCadre = Field(index=True)
    name: str = Field(index=True)
    sex: Sex

    cadre_name: Optional[str] = None
    certification_level: Optional[str] = None
    credential: Optional[str] = None
    facility_tier: Optional[str] = None
    focus_area: Optional[str] = None
    is_formally_trained: Optional[bool] = None
    modality_specialty: Optional[str] = None
    role: Optional[str] = None
    specialty: Optional[str] = None

    notes: List["ClinicalNoteRecord"] = Relationship(back_populates="author")


class ClinicalNoteRecord(SQLModel, table=True):
    """The Union[SOAP, Inpatient_ICU, Discharge] body as nullable columns on one table.
    Read note_body, not note_type, to know which are populated."""
    __tablename__ = "clinical_note_record"

    id: Optional[int] = Field(default=None, primary_key=True)
    event_id: int = Field(foreign_key="emr_timeline_event.id", unique=True, index=True)
    practitioner_id: int = Field(foreign_key="practitioner.id", index=True)

    note_type: NoteType
    note_body: NoteBody

    assessment: Optional[str] = None                    # SOAP + Inpatient_ICU
    subjective: Optional[str] = None                    # SOAP
    objective: Optional[str] = None
    plan: Optional[str] = None
    reason: Optional[str] = None                        # Inpatient_ICU
    daily_notes: Optional[str] = None
    operative_log: Optional[str] = None
    observations: Optional[str] = None
    admission_diagnosis: Optional[str] = None           # Discharge
    discharge_diagnosis: Optional[str] = None
    hospital_course_narrative: Optional[str] = None
    discharge_condition: Optional[str] = None
    post_discharge_plan: Optional[str] = None

    event: Optional[EMRTimelineEvent] = Relationship(back_populates="note")
    author: Optional[Practitioner] = Relationship(back_populates="notes")


class DiagnosisEntry(SQLModel, table=True):
    """Not deduplicated: the name isn't a stable key, it maps to several ICD-10 codes."""
    __tablename__ = "diagnosis_entry"

    id: Optional[int] = Field(default=None, primary_key=True)
    event_id: int = Field(foreign_key="emr_timeline_event.id", index=True)
    position: int
    name: str = Field(index=True)
    icd10_code: str = Field(index=True)

    event: Optional[EMRTimelineEvent] = Relationship(back_populates="diagnoses")


class LabInvestigationReport(SQLModel, table=True):
    __tablename__ = "lab_investigation_report"

    id: Optional[int] = Field(default=None, primary_key=True)
    event_id: int = Field(foreign_key="emr_timeline_event.id", index=True)
    position: int
    specimen: SpecimenType
    panel_name: str = Field(index=True)

    event: Optional[EMRTimelineEvent] = Relationship(back_populates="lab_results")
    metrics: List["LabMetric"] = Relationship(
        back_populates="report", sa_relationship_kwargs=_children("LabMetric.position")
    )


class LabMetric(SQLModel, table=True):
    __tablename__ = "lab_metric"

    id: Optional[int] = Field(default=None, primary_key=True)
    report_id: int = Field(foreign_key="lab_investigation_report.id", index=True)
    position: int
    name: str = Field(index=True)
    observed_value: str
    reference_range: str
    is_abnormal: bool = Field(index=True)

    report: Optional[LabInvestigationReport] = Relationship(back_populates="metrics")


class ImagingInvestigationReport(SQLModel, table=True):
    __tablename__ = "imaging_investigation_report"

    id: Optional[int] = Field(default=None, primary_key=True)
    event_id: int = Field(foreign_key="emr_timeline_event.id", index=True)
    position: int
    modality: ImagingModality
    anatomical_site: str
    view: str
    description: str
    clinical_impression: str

    event: Optional[EMRTimelineEvent] = Relationship(back_populates="imaging_results")


class MedicationRecord(SQLModel, table=True):
    __tablename__ = "medication_record"

    id: Optional[int] = Field(default=None, primary_key=True)
    event_id: int = Field(foreign_key="emr_timeline_event.id", index=True)
    position: int
    drug_name: str = Field(index=True)
    dosage: float
    dosage_unit: DosageUnit
    route: Route
    frequency: Frequency
    duration: str
    adherence_status_verified: bool

    event: Optional[EMRTimelineEvent] = Relationship(back_populates="medications")


class PatientMedia(SQLModel, table=True):
    """A photo the patient can share mid-conversation (see clinical.tools.
    analyze_image) -- scoped to the patient directly, not a specific
    encounter, since it's offered live in a chat session rather than
    belonging to an already-recorded visit."""
    __tablename__ = "patient_media"
    __table_args__ = (UniqueConstraint("patient_id", "filename"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    filename: str = Field(index=True)
    patient_facing_description: str
    image_analysis: str

    patient: Optional[Patient] = Relationship(back_populates="media")


class PastSessionSummary(SQLModel, table=True):
    """One prior chat session this patient had with the assistant (see
    clinical.tools.recall_past_conversations) -- distinct from emr_timeline_event
    (a clinical visit record) and from patient_media (a photo offered mid-chat).
    `topics` is a simple comma-joined string rather than a child table, matching
    this sandbox's lightweight-completeness goal for a field the live tool only
    ever reads back whole, never queries by individual topic."""
    __tablename__ = "past_session_summary"
    __table_args__ = (UniqueConstraint("patient_id", "session_id"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    session_id: str = Field(index=True)
    date_offset: str
    topics: str
    outcome: str
    disposition_observed: Optional[str] = None

    patient: Optional[Patient] = Relationship(back_populates="past_sessions")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

# Derived from the Pydantic models rather than hand-listed, so a field or cadre
# added upstream shows up here instead of being silently dropped.
_PROFESSIONS = get_args(AnyHealthProfessional)
_CADRE_BY_CLASS = {
    cls.__name__: HealthWorkforceCadre[re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).upper()]
    for cls in _PROFESSIONS
}
_PRACTITIONER_FIELDS = sorted(set().union(*(cls.model_fields for cls in _PROFESSIONS)) - {"name", "sex"})
_HIGHLIGHT_FIELDS = [(HighlightKind(f.removesuffix("_highlights")), f) for f in EncounterKeyHighlights.model_fields]
_NOTE_BODY = {SOAP: NoteBody.SOAP, Inpatient_ICU: NoteBody.INPATIENT_ICU, Discharge: NoteBody.DISCHARGE}


def _positioned(items, cls, **exclude):
    """Child rows carrying their list index, so order survives the round trip."""
    return [cls(position=i, **item.model_dump(exclude=set(exclude))) for i, item in enumerate(items)]


def _patient_row(bio: PatientBiodata, conditions: dict, anchor: datetime) -> Patient:
    sc = bio.sociocultural
    patient = Patient(
        **bio.model_dump(exclude={"sex", "sociocultural", "medical_conditions", "expected_event_timeline"}),
        sex=Sex(bio.sex),
        sociocultural=Sociocultural(
            **sc.model_dump(exclude={"digital_access"}),
            device_type=DeviceType(sc.digital_access.device_type),
            connectivity_quality=ConnectivityQuality(sc.digital_access.connectivity_quality),
            data_cost_sensitivity=sc.digital_access.data_cost_sensitivity,
        ),
    )
    for name in bio.medical_conditions:
        patient.conditions.append(conditions.setdefault(name, Condition(name=name)))
    for item in bio.expected_event_timeline:
        patient.timeline.append(EncounterPlan(
            **item.model_dump(exclude={"key_highlights"}),
            planned_at=resolve_date_offset(item.planned_date_offset, anchor),
            highlights=[
                EncounterHighlight(kind=kind, position=i, text=text)
                for kind, attr in _HIGHLIGHT_FIELDS
                for i, text in enumerate(getattr(item.key_highlights, attr))
            ],
        ))
    return patient


def _practitioner(author, cache: dict) -> Practitioner:
    values = {f: getattr(author, f, None) for f in _PRACTITIONER_FIELDS}
    key = (type(author).__name__, author.name, author.sex, *values.values())
    if key not in cache:
        cache[key] = Practitioner(
            cadre=_CADRE_BY_CLASS[type(author).__name__],
            name=author.name,
            sex=Sex(author.sex),
            **values,
        )
    return cache[key]


def _emr_row(event: EMRTimelineEventModel, patient: Patient, cache: dict, anchor: datetime) -> EMRTimelineEvent:
    meta = event.metadata
    row = EMRTimelineEvent(
        patient=patient,
        **meta.model_dump(exclude={"mrn_no", "diagnoses"}),
        occurred_at=resolve_date_offset(meta.date_offset, anchor),
        note=ClinicalNoteRecord(
            note_type=event.note.note_type,
            note_body=_NOTE_BODY[type(event.note.note)],
            author=_practitioner(event.note.author_role, cache),
            **event.note.note.model_dump(),
        ),
        diagnoses=_positioned(meta.diagnoses, DiagnosisEntry),
        imaging_results=_positioned(event.imaging_results, ImagingInvestigationReport),
        medications=_positioned(event.medications, MedicationRecord),
        lab_results=[
            LabInvestigationReport(
                position=i,
                **report.model_dump(exclude={"metrics"}),
                metrics=_positioned(report.metrics, LabMetric),
            )
            for i, report in enumerate(event.lab_results)
        ],
    )
    if event.vitals is not None:
        row.vitals = VitalSigns(**event.vitals.model_dump())
    return row


EVAL_PATIENTS_FILE, EVAL_EMR_FILE = "patient_eval.json", "emr_eval.json"


def _every_patient() -> list:
    """Both cohorts' patients: the held-out cohort's tools reach this service as well as the train one's."""
    return patients_store.load_patients() + read(DATA_DIR / EVAL_PATIENTS_FILE)


def _every_chart() -> dict:
    """Both cohorts' records, by record number."""
    return {**emr_store.load_emr(), **read(DATA_DIR / EVAL_EMR_FILE)}


def load_patients(session: Session, anchor: datetime = ANCHOR) -> int:
    """Validates against PatientBiodata, then inserts both cohorts. Returns rows read."""
    raw = _every_patient()
    conditions: dict = {}
    for record in raw:
        session.add(_patient_row(PatientBiodata.model_validate(record), conditions, anchor))
    session.commit()
    return len(raw)


def load_emr(session: Session, anchor: datetime = ANCHOR) -> int:
    """Validates against EMRTimelineEvent, then inserts. Patients must be loaded first,
    with the same anchor, or a patient's plan and EMR will disagree on dates."""
    patients = {p.mrn_no: p for p in session.exec(select(Patient)).all()}
    cache: dict = {}
    count = 0
    for mrn_no, events in _every_chart().items():
        for event in events:
            session.add(_emr_row(EMRTimelineEventModel.model_validate(event), patients[mrn_no], cache, anchor))
            count += 1
    session.commit()
    return count


def load_media(session: Session) -> int:
    """Inserts every patient_media row from data/media_findings.json. Patients
    must be loaded first."""
    patients = {p.mrn_no: p for p in session.exec(select(Patient)).all()}
    count = 0
    for mrn_no, photos in media_findings_store.load_media_findings().items():
        patient = patients.get(mrn_no)
        if patient is None:
            continue
        for photo in photos:
            session.add(PatientMedia(
                patient_id=patient.id,
                filename=photo["filename"],
                patient_facing_description=photo["patient_facing_description"],
                image_analysis=photo["image_analysis"],
            ))
            count += 1
    session.commit()
    return count


def load_past_sessions(session: Session) -> int:
    """Inserts every past_session_summary row from data/past_session_summaries.json.
    Patients must be loaded first."""
    patients = {p.mrn_no: p for p in session.exec(select(Patient)).all()}
    count = 0
    for mrn_no, summaries in past_session_summaries_store.load_past_session_summaries().items():
        patient = patients.get(mrn_no)
        if patient is None:
            continue
        for summary in summaries:
            session.add(PastSessionSummary(
                patient_id=patient.id,
                session_id=summary["session_id"],
                date_offset=summary["date_offset"],
                topics=", ".join(summary["topics"]),
                outcome=summary["outcome"],
                disposition_observed=summary["disposition_observed"],
            ))
            count += 1
    session.commit()
    return count


_TABLES = [
    Condition, EncounterPlan, EncounterHighlight, VitalSigns, ClinicalNoteRecord,
    Practitioner, DiagnosisEntry, LabInvestigationReport, LabMetric,
    ImagingInvestigationReport, MedicationRecord, PatientMedia, PastSessionSummary,
]


def main() -> None:
    DB_PATH.unlink(missing_ok=True)
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        print(f"patient                      {load_patients(session)}")
        print(f"emr_timeline_event           {load_emr(session)}")
        print(f"patient_media                {load_media(session)}")
        print(f"past_session_summary         {load_past_sessions(session)}")
        for model in _TABLES:
            print(f"  {model.__tablename__:26} {session.exec(select(func.count()).select_from(model)).one()}")

        patient = session.exec(select(Patient).where(Patient.mrn_no == "PT000001")).one()
        print(f"\n{patient.name} ({patient.mrn_no}), {patient.age:g}y {patient.sex.value}")
        for event in patient.emr:
            print(f"  {event.occurred_at:%Y-%m-%d} [{event.date_offset:>10}] {event.note.author.name}"
                  f" -- {', '.join(d.name for d in event.diagnoses)}")


if __name__ == "__main__":
    main()
