"""
Health workforce cadres that can author an EMR clinical note or appear as a
referral/escalation target in a conversation. Deliberately broader than
"physician" -- most real-world PHC contact in Africa is with non-physician
cadres (CHEWs, clinical officers, nurses, midwives), so EMR.ClinicalNoteRecord
should be able to reflect that task-shifted reality rather than assuming every
note was written by a doctor.
"""

from pydantic import BaseModel, Field
from typing import Optional, Literal, List, Union
from enum import Enum


class HealthWorkforceCadre(str, Enum):
    """High-level cadre tag, useful for sampling "who plausibly authored/handled this encounter" by CareSetting/facility tier."""
    COMMUNITY_HEALTH_WORKER = "Community Health Worker"
    CLINICAL_OFFICER = "Clinical Officer / Physician Associate"
    NURSE = "Nurse"
    MIDWIFE = "Midwife"
    DOCTOR = "Doctor / Physician"
    PHARMACIST = "Pharmacist"
    PHARMACY_TECHNICIAN = "Pharmacy Technician"
    LABORATORY_SCIENTIST = "Laboratory Scientist / Technician"
    NUTRITIONIST = "Nutritionist / Dietitian"
    MENTAL_HEALTH_COUNSELOR = "Mental Health Counselor / Clinical Psychologist"
    PHYSIOTHERAPIST = "Physiotherapist"
    DENTAL_PROFESSIONAL = "Dentist / Dental Therapist"
    EYE_CARE_PROFESSIONAL = "Optometrist / Ophthalmic Nurse"
    RADIOGRAPHER = "Radiographer"
    SOCIAL_WORKER = "Medical Social Worker"
    PUBLIC_HEALTH_OFFICER = "Public Health Officer / Epidemiologist"
    PARAMEDIC = "Paramedic / Emergency Medical Technician"
    TRADITIONAL_BIRTH_ATTENDANT = "Traditional Birth Attendant (informal, non-regulated)"


class Doctor(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal[
        'General Practitioner / Family Medicine',
        'Internal Medicine',
        'Pediatrics',
        'Obstetrics & Gynecology',
        'General Surgery',
        'Orthopedic Surgery',
        'Psychiatry',
        'Public Health Medicine',
        'Dermatology',
        'ENT Surgery (Otolaryngology)',
        'Ophthalmology',
        'Infectious Disease',
        'Emergency Medicine',
        'Nephrology',
        'Endocrinology',
        'Neurology',
        'Oncology',
        'Anesthesiology',
        'Cardiology',
        'Radiology',
        'Pathology',
        'Geriatric Medicine',
        'Palliative Medicine',
    ]
    facility_tier: Literal['Primary Health Centre', 'District/General Hospital', 'Tertiary/Teaching Hospital', 'Private Clinic']


class ClinicalOfficer(BaseModel):
    """Mid-level, non-physician clinician cadre (e.g. Kenya/Tanzania/Malawi/Zambia Clinical Officers, Nigeria/Ghana Physician Associates) who independently diagnose and treat at PHC/district level."""
    name: str
    sex: Literal['M', 'F']
    specialty: Literal[
        'General Clinical Officer',
        'Clinical Officer - Anaesthesia',
        'Clinical Officer - Surgery',
        'Clinical Officer - Reproductive Health',
        'Clinical Officer - Pediatrics & Child Health',
        'Physician Associate',
    ]


class CommunityHealthWorker(BaseModel):
    """First point of contact in many PHC systems; conducts home visits, basic screening, referral, and health education."""
    name: str
    sex: Literal['M', 'F']
    cadre_name: Literal[
        'Community Health Extension Worker (CHEW)',
        'Community Health Volunteer (CHV)',
        'Health Extension Worker (HEW)',
        'Village Health Worker',
        'Community Health Officer',
    ]
    focus_area: Optional[str] = Field(None, description="e.g. 'Maternal & child health', 'TB/HIV community follow-up', 'Malaria case management'")


class Nurse(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal[
        'General/Staff Nurse',
        'Public Health Nurse',
        'Pediatric Nurse',
        'Psychiatric/Mental Health Nurse',
        'ICU/Critical Care Nurse',
        'Nurse Anesthetist',
        'Nurse-Midwife',
        'Community Health Nurse',
        'Ophthalmic Nurse',
        'Oncology Nurse',
    ]


class Midwife(BaseModel):
    """Registered/certified midwifery cadre distinct from nurse-midwife, common in African maternal health systems."""
    name: str
    sex: Literal['M', 'F']
    credential: Literal['Registered Midwife', 'Certified Midwife', 'Enrolled/Auxiliary Midwife']


class Pharmacist(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Community Pharmacy', 'Hospital Pharmacy', 'Clinical Pharmacology', 'Pharmacovigilance']


class PharmacyTechnician(BaseModel):
    name: str
    sex: Literal['M', 'F']


class LaboratoryScientist(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Medical Microbiology', 'Hematology', 'Clinical Chemistry', 'Histopathology', 'Blood Bank/Transfusion', 'General Laboratory Technician']


class Nutritionist(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Clinical Dietitian', 'Public Health Nutritionist', 'Pediatric/Malnutrition Specialist']


class MentalHealthCounselor(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Clinical Psychologist', 'Psychiatric Counselor', 'Substance Use Counselor', 'Lay Counselor (Task-Shifted Mental Health)']


class Physiotherapist(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Orthopedic', 'Neurological Rehabilitation', 'Pediatric', 'Cardiopulmonary', 'Sports Medicine', 'Geriatric Rehabilitation']


class DentalProfessional(BaseModel):
    name: str
    sex: Literal['M', 'F']
    role: Literal['Dentist', 'Dental Therapist', 'Dental Hygienist']


class EyeCareProfessional(BaseModel):
    name: str
    sex: Literal['M', 'F']
    role: Literal['Optometrist', 'Ophthalmic Nurse', 'Ophthalmic Clinical Officer']


class Radiographer(BaseModel):
    name: str
    sex: Literal['M', 'F']
    modality_specialty: Optional[str] = Field(None, description="e.g. 'Ultrasound', 'X-Ray', 'CT'")


class SocialWorker(BaseModel):
    name: str
    sex: Literal['M', 'F']
    focus_area: Optional[str] = Field(None, description="e.g. 'Gender-based violence support', 'Chronic disease adherence support'")


class PublicHealthOfficer(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Epidemiologist', 'Disease Surveillance Officer', 'Health Promotion Officer', 'Environmental Health Officer']


class Paramedic(BaseModel):
    name: str
    sex: Literal['M', 'F']
    certification_level: Literal['Basic Life Support (BLS)', 'Advanced Life Support (ALS)', 'Emergency Medical Technician (EMT)']


class TraditionalBirthAttendant(BaseModel):
    """Informal, non-regulated cadre still commonly encountered in patient history/referral narratives in many PHC settings."""
    name: str
    sex: Literal['M', 'F']
    is_formally_trained: bool = Field(..., description="Whether this TBA has received any formal safe-delivery training/linkage program")


AnyHealthProfessional = Union[
    Doctor,
    ClinicalOfficer,
    CommunityHealthWorker,
    Nurse,
    Midwife,
    Pharmacist,
    PharmacyTechnician,
    LaboratoryScientist,
    Nutritionist,
    MentalHealthCounselor,
    Physiotherapist,
    DentalProfessional,
    EyeCareProfessional,
    Radiographer,
    SocialWorker,
    PublicHealthOfficer,
    Paramedic,
    TraditionalBirthAttendant,
]
