from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal, List
from enum import Enum
from schema.base import ComplexityTier, ComorbidityBurden, ConsultationType, NaturalDisposition, PregnancyStatus
from schema.EMR import MAX_EVENT_INDEX, EncounterPlanItem

class HealthLiteracy(str, Enum):
    LOW = "Low Health Literacy (Relies on descriptive/colloquial terms)"
    MEDIUM = "Medium Health Literacy"
    HIGH = "High Health Literacy (Familiar with clinical concepts)"

class EducationLevel(str, Enum):
    NONE = "No Formal Education"
    QURANIC_INFORMAL = "Informal / Quranic / Religious Education Only"
    PRIMARY = "Primary Education"
    SECONDARY = "Secondary Education"
    VOCATIONAL = "Vocational / Technical Training"
    TERTIARY = "Tertiary Education (University / Polytechnic)"

class SocioeconomicStatus(str, Enum):
    LOW_INCOME = "Low Income / Subsistence"
    LOWER_MIDDLE_INCOME = "Lower-Middle Income"
    MIDDLE_INCOME = "Middle Income"
    UPPER_INCOME = "Upper Income"

class ResidenceType(str, Enum):
    RURAL = "Rural"
    PERI_URBAN = "Peri-Urban / Informal Settlement"
    URBAN = "Urban"
    URBAN_SLUM = "Urban Slum / High-Density Settlement"
    DISPLACED_CAMP = "IDP / Refugee Camp Settlement"

class HealthDecisionMaker(str, Enum):
    SELF = "Self"
    SPOUSE_PARTNER = "Spouse / Partner"
    PARENT_OR_ELDER = "Parent or Family Elder"
    HOUSEHOLD_HEAD = "Head of Household (not the patient)"
    COMMUNITY_TRADITIONAL_LEADER = "Community or Traditional/Religious Leader"
    JOINT_FAMILY_DECISION = "Joint / Collective Family Decision"

class TraditionalMedicineUse(str, Enum):
    NONE = "Does not use traditional or complementary medicine"
    CONCURRENT = "Uses traditional/herbal remedies alongside formal care"
    PRIMARY_RELIANCE = "Primarily relies on traditional/spiritual healers before formal care"
    FIRST_LINE_THEN_REFERRAL = "Tried traditional remedies first, now seeking formal care"

class DigitalAccessProfile(BaseModel):
    device_type: Literal['Smartphone', 'Basic/Feature Phone', 'Shared Household Phone', 'Public/Cybercafe Access']
    connectivity_quality: Literal['Reliable', 'Intermittent', 'Very Limited / Data-Constrained']
    data_cost_sensitivity: bool = Field(..., description="Whether the patient is highly cost-sensitive to data usage, affecting message length/frequency and willingness to send images")

class SocioculturalContext(BaseModel):
    """Socio-cultural determinants that shape how a patient frames complaints, trusts the assistant, and can act on advice."""
    ethnicity: Optional[str] = Field(None, description="Ethnic/tribal identity, e.g., 'Yoruba', 'Maasai', 'Zulu', 'Amhara'")
    religion: Optional[str] = Field(None, description="Religious affiliation, e.g., 'Sunni Islam', 'Pentecostal Christianity', 'African Traditional Religion'")
    education_level: EducationLevel
    socioeconomic_status: SocioeconomicStatus
    residence_type: ResidenceType
    distance_to_nearest_facility_km: Optional[float] = Field(None, description="Approximate distance to the nearest formal health facility")
    household_structure: str = Field(..., description="e.g., 'Nuclear family', 'Polygamous household, third wife', 'Multigenerational extended family', 'Single-parent household'")
    health_decision_maker: HealthDecisionMaker = Field(..., description="Who ultimately decides whether the patient can act on advice (seek care, buy medication, etc.), which may not be the patient")
    traditional_medicine_use: TraditionalMedicineUse
    stigma_sensitivity: Optional[str] = Field(None, description="Condition-specific stigma concerns affecting disclosure, e.g., 'Reluctant to disclose HIV status due to community stigma'")
    displacement_status: Optional[str] = Field(None, description="e.g., 'Internally displaced person', 'Refugee', 'Not displaced'")
    digital_access: DigitalAccessProfile

class Language(str, Enum):
    PIDGIN = "Pidgin"
    ENGLISH = "English"
    YORUBA = "Yoruba"
    HAUSA = "Hausa"
    IGBO = "Igbo"
    FRENCH = "French"
    SWAHILI = "Swahili"
    ZULU = "Zulu"
    ARABIC = "Arabic"
    NORTHERN_SOTHO = "Northern Sotho"
    SOUTHERN_SOTHO = "Southern Sotho"
    TWI = "Twi"
    FON = "Fon"
    CHINESE = "Chinese"
    INDIAN = "Indian"
    SPANISH = "Spanish"
    PORTUGESE = "Portugese"
    ITALIAN = "Italian"
    GERMAN = "German"
    JAPANESE = "Japanese"    
    AMHARIC = "Amharic"
    OROMO = "Oromo"
    SOMALI = "Somali"
    SHONA = "Shona"
    AFRIKAANS = "Afrikaans"
    LINGALA = "Lingala"
    LUGANDA = "Luganda"
    FULA = "Fula"
    AKAN = "Akan"
    TIGRINYA = "Tigrinya"
    KINYARWANDA = "Kinyarwanda"
    # The languages these patients speak at home. A corpus that can write a Rwandan's French but not
    # their Kinyarwanda cannot record the language they describe a symptom in.
    ACHOLI = "Acholi"
    AFAR = "Afar"
    ATESO = "Ateso"
    BAMBARA = "Bambara"
    BAMILEKE = "Bamileke"
    BAOULE = "Baoule"
    BARIBA = "Bariba"
    BEJA = "Beja"
    BEMBA = "Bemba"
    DAGBANI = "Dagbani"
    DHOLUO = "Dholuo"
    DIOULA = "Dioula"
    EDO = "Edo"
    EFIK = "Efik"
    EWE = "Ewe"
    EWONDO = "Ewondo"
    FUR = "Fur"
    GA = "Ga"
    GIKUYU = "Gikuyu"
    HERERO = "Herero"
    IBIBIO = "Ibibio"
    IZON = "Izon"
    KABIYE = "Kabiye"
    KALENJIN = "Kalenjin"
    KANURI = "Kanuri"
    KICHAGGA = "Kichagga"
    KIKAMBA = "Kikamba"
    KIKONGO = "Kikongo"
    KIMERU = "Kimeru"
    KIRUNDI = "Kirundi"
    KRIO = "Krio"
    LANGO = "Lango"
    LIMBA = "Limba"
    LOZI = "Lozi"
    LUHYA = "Luhya"
    LUSOGA = "Lusoga"
    MAA = "Maa"
    MANINKA = "Maninka"
    MBOCHI = "Mbochi"
    MENDE = "Mende"
    NDEBELE = "Ndebele"
    NUPE = "Nupe"
    NYAMWEZI = "Nyamwezi"
    NYANJA = "Nyanja"
    OSHIWAMBO = "Oshiwambo"
    RUNYANKOLE = "Runyankole"
    SAHO = "Saho"
    SARA = "Sara"
    SENUFO = "Senufo"
    SERER = "Serer"
    SETSWANA = "Setswana"
    SIDAMO = "Sidamo"
    SONGHAI = "Songhai"
    SUKUMA = "Sukuma"
    SUSU = "Susu"
    TAMASHEQ = "Tamasheq"
    TAMAZIGHT = "Tamazight"
    TEDAGA = "Tedaga"
    TEMNE = "Temne"
    TIGRE = "Tigre"
    TIV = "Tiv"
    TONGA = "Tonga"
    TSHILUBA = "Tshiluba"
    TUMBUKA = "Tumbuka"
    URHOBO = "Urhobo"
    WOLOF = "Wolof"
    XHOSA = "Xhosa"
    ZARMA = "Zarma"

class GeoCoordinates(BaseModel):
    """Where the patient's address is, to about a kilometre.

    Carried so an emergency dispatch request can be graded on whether the assistant passed
    the patient's real location rather than a guess. Resolution is deliberately town-centre,
    not doorstep: the corpus knows which town a patient lives in, not which building.
    """
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)


class PatientBiodata(BaseModel):
    """One patient, as the corpus holds them."""

    nationality: str = Field(..., description="Country of citizenship/residence, e.g., 'Nigerian', 'Kenyan'")
    language: List[Language] = Field(default_factory=list, description="The languages the patient speaks, their own first -- the one their name places them among where the record knows it, then whatever else they use: a regional lingua franca, or the tongue of the place they live rather than the one they came from. A single language is a list of one. A bare string is accepted and read as a list of one.")
    name: str = Field(..., description='Name of the patient')
    age: float = Field(..., ge=0, le=120, description="Age in years, always -- fractional for infants/neonates (e.g. 0.08 ~= 1 month, 0.5 = 6 months) rather than a separate months unit, so age-band eligibility checks (sampling/patient.py) have one consistent scale")
    sex: Literal['M', 'F']
    weight_kg: Optional[float] = Field(None, ge=0.5, le=300, description="Most recent known weight in kilograms. Approximate -- see sampling.patient.sample_anthropometrics: age/sex-banded pediatric medians + adult BMI-distribution sampling, not clinically-precise WHO growth-chart percentiles. None only for a legacy/pre-anthropometric record that hasn't been backfilled.")
    height_cm: Optional[float] = Field(None, ge=30, le=250, description="Most recent known height in centimeters. Same approximation caveat as weight_kg.")
    occupation: str
    address: str = Field(..., description="Street-level address ending in the town and, where the town sits inside one, its region -- e.g. 'No. 14 Market Road, Aba'. Dispatchable: an emergency dispatch request passes this verbatim, so a region on its own ('Bayelsa State') is not enough. Local convention follows the patient's country and whether they live in a town or the countryside (data/geography.py).")
    coordinates: Optional[GeoCoordinates] = Field(None, description="Coordinates of the town `address` names, from data/geography.py. None only for a legacy record that has not been backfilled.")
    phone_number: Optional[str] = Field(None, description="Callback number in international format, on a mobile prefix the patient's own country actually issues -- e.g. '+234 803 139 4366' for a Nigerian patient. The number an emergency dispatch request gives the control room. None only for a legacy record that has not been backfilled.")
    marital_status: str
    has_insurance: bool = Field(..., description="Whether the patient is covered under private or national health insurance schemes")

    @field_validator("language", mode="before")
    @classmethod
    def _one_language_is_a_list_of_one(cls, written: object) -> object:
        """Read a bare language as the list of one it means.

        Every stage that writes a patient wrote a single language before this field held several,
        and a prompt asked for one still answers with one.
        """
        if written is None:
            return []
        return [written] if isinstance(written, str) else written
    health_literacy: HealthLiteracy
    disposition: NaturalDisposition
    consultation_type: ConsultationType
    proxy_details: Optional[str] = Field(None, description="Context of who the proxy is, e.g., 'Mother presenting history for an 18-month-old infant'")
    mrn_no: str = Field(..., description="Unique patient identification code e.g PT000001, PT000002 etc")
    medical_conditions: List[str] = Field(default_factory=list, description="Background/chronic conditions the patient carries independent of any single encounter, e.g. ['Hypertension', 'Type 2 Diabetes Mellitus']. Sampled from CHRONIC_CONDITIONS/COMORBIDITY_CLUSTERS in base.py; drives baseline_comorbidity_burden and, combined with an encounter's AcuityLevel, that encounter's effective ComplexityTier via base.derive_complexity_tier(). Empty for a patient with no known chronic disease.")
    baseline_comorbidity_burden: ComorbidityBurden = Field(..., description="Must be consistent with len(medical_conditions): NONE iff empty, SINGLE iff one condition, MULTIPLE/COMPLEX_MULTI_SYSTEM for 2+ depending on whether they form a recognized COMORBIDITY_CLUSTERS combination")
    tier: ComplexityTier = Field(..., description="Legacy/derived summary tier for the patient's typical baseline (not per-encounter -- see AcuityLevel on EncounterPlanItem/MasterConditionBlueprint for that). Computed via derive_complexity_tier(AcuityLevel.CHRONIC_STABLE, baseline_comorbidity_burden) as the patient's resting state")
    sociocultural: SocioculturalContext = Field(..., description="Socio-cultural determinants shaping symptom framing, trust, and care-seeking behavior")
    has_disability: bool = Field(..., description="Whether the patient has any physical or cognitive disability that may affect communication or care-seeking")
    pregnancy_status: PregnancyStatus = Field(PregnancyStatus.NOT_APPLICABLE, description="Currently pregnant, currently breastfeeding, has a history of prior pregnancy, or none/not-applicable. Grounds any pregnancy-complication segment (postpartum hemorrhage, eclampsia, antepartum hemorrhage) -- such a segment requires CURRENTLY_PREGNANT (or BREASTFEEDING for a postpartum complication), never assigned to a NONE/NOT_APPLICABLE patient with no supporting EMR history of the pregnancy.")
    has_clinical_notes: bool = Field(..., description="True iff expected_num_encounters > 0. False represents the 20-30% cohort of brand-new patients with no prior EMR history, which the generation pipeline must still be able to handle (PatientEMRRecord.records_found=False branch)")
    expected_num_encounters: int = Field(..., ge=0, le=MAX_EVENT_INDEX, description="Planned length of expected_event_timeline / the resulting EMR. Sample conditioned on baseline_comorbidity_burden and age -- NOT a flat distribution -- e.g. skew low (0-5) for young Tier-1 patients with NONE burden, skew high (15-25) for elderly/MULTIPLE-or-COMPLEX_MULTI_SYSTEM burden patients. 0 exactly when has_clinical_notes is False.")
    expected_event_timeline: List[EncounterPlanItem] = Field(default_factory=list, description="Ordered outline (length == expected_num_encounters) planned before any EMR note is written; expanded one-for-one into EMRTimelineEvent rows in PatientEMRRecord.timeline. Empty exactly when expected_num_encounters is 0.")


