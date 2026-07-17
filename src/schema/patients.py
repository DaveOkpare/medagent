from pydantic import BaseModel, Field
from typing import Optional, Literal, List
from enum import Enum
from schema.base import ComplexityTier

class HealthLiteracy(str, Enum):
    LOW = "Low Health Literacy (Relies on descriptive/colloquial terms)"
    MEDIUM = "Medium Health Literacy"
    HIGH = "High Health Literacy (Familiar with clinical concepts)"

class NaturalDisposition(str, Enum):
    IMPATIENT = "Impatient"
    ANXIOUS = "Anxious"
    APATHETIC = "Apathetic"
    CALM= "Calm"
    AGGRESSIVE = "Aggressive / Demanding"
    SKEPTICAL = "Skeptical / Distrustful"
    COOPERATIVE = "Cooperative"
    TERRIFIED = "Terrified of Financial Cost"

class ConsultationType(str, Enum):
    SELF = "Patient querying for self"
    PROXY_MOTHER_CHILD = "Mother / Father querying for her child"
    PROXY_ADULT_PARENT = "Adult child querying for an elderly parent"
    PROXY_FRIEND_NEIGHBOR = "Friend or neighbor acting as a proxy"

class Language(str, Enum):
    PIDGIN = "Pidgin"
    ENGLISH = "English"
    # YORUBA = "yoruba"
    # HAUSA = "Hausa"
    # IGBO = "Igbo"
    # FRENCH = "French"    
    # SWAHILI = "Swahili"
    # ZULU = "Zulu"
    # ARABIC = "Arabic"
    # NORTHERN_SOTHO = "Northern Sotho"
    # SOUTHERN_SOTHO = "Southern Sotho"
    # TWI = "Twi"
    # FON = "Fon"
    # SPANISH = "Spanish"
    # PORTUGESE = "Portugese"
    # ITALIAN = "Italian"

class PatientBiodata(BaseModel):
    language: Optional[Language] = Field(None, description="Sub-national cultural or linguistic grouping, e.g., 'Yoruba', 'Kikuyu'")
    name: str = Field(..., description='Name of the patient')
    age: int = Field(..., description="Age in years (or months if pediatric)")
    sex: Literal['M', 'F']
    occupation: str
    address: str
    marital_status: str
    nationality: str = Field(..., description="Country of citizenship/residence, e.g., 'Nigerian', 'Kenyan'")
    has_insurance: bool = Field(..., description="Whether the patient is covered under private or national health insurance schemes")
    health_literacy: HealthLiteracy
    disposition: NaturalDisposition
    consultation_type: ConsultationType
    proxy_details: Optional[str] = Field(None, description="Context of who the proxy is, e.g., 'Mother presenting history for an 18-month-old infant'")
    mrn_no: str = Field(..., description="Unique patient identification code e.g PT000001, PT000002 etc")
    medical_conditions: List[str]
    tier: ComplexityTier


