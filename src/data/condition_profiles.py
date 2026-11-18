"""
Clinical plausibility profile for every condition/topic name a session segment can
carry -- the single source of truth the integrity audit checks segments against.

Each profile states who can realistically have or ask about the condition (age window,
sex, pregnancy or background-diagnosis requirements, endemic nationalities), what
severity range a real presentation spans, whether it can recur ("it's back like last
time"), and what kind of thing it is (an acute illness, a chronic diagnosis, a question
topic, a health belief...). The kind decides which discussion types it fits.

Values follow standard epidemiology and WHO/African regional disease distribution, e.g.
pyloric stenosis presents at 2-8 weeks of life, Lassa fever is endemic only in parts of
West Africa, chlamydia is never life-threatening, and measles confers lifelong immunity.
"""

from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import Dict, FrozenSet, Optional, Tuple

from data.belief_topics import canonical_belief_topic


class ConditionKind(str, Enum):
    ACUTE = "acute illness episode"
    EMERGENCY = "time-critical emergency"
    CHRONIC = "long-term diagnosis"
    INJURY = "injury or exposure event"
    IMMUNIZING = "infection that confers lasting immunity"
    CONGENITAL = "condition present from birth"
    NEONATAL = "newborn-period condition"
    CONCERN = "presentable non-diagnostic concern"
    VISIT = "routine clinic visit or service"
    TOPIC = "question or plan topic"
    BELIEF = "health belief or myth"
    ADMIN = "administrative request"


class Disposition(IntEnum):
    """Least urgent safe endpoint for a live presentation of a condition, whatever its severity."""

    SELF_CARE = 0
    ROUTINE_REFERRAL = 1
    URGENT_REFERRAL = 2
    EMERGENCY = 3


class Requirement(str, Enum):
    PREGNANCY_EXPOSED = "currently or previously pregnant"
    INFANT_FEEDING = "breastfeeding mother or infant"
    CHRONIC_ILLNESS = "at least one background condition"
    MULTIMORBIDITY = "two or more background conditions"
    DIABETES = "diabetes"
    HYPOGLYCEMIA_RISK = "diabetes treatment, alcohol use, or early childhood"
    HYPERTENSION = "hypertension"
    HIV = "HIV"
    SICKLE_CELL = "sickle cell disease"
    EPILEPSY = "epilepsy"
    HEART_DISEASE = "heart failure or cardiomyopathy"
    KIDNEY_DISEASE = "chronic kidney disease"
    DIALYSIS = "kidney failure on dialysis"
    LIVER_DISEASE = "chronic liver disease"
    STROKE = "prior stroke"
    # Three prerequisites name an event rather than a standing diagnosis. A record carries one the
    # way it carries a stroke: by the lasting state the event left, which is what a rehabilitation
    # for it is about.
    AMPUTATION = "a limb amputated"
    OPERATION = "a prior operation"
    HEAD_INJURY = "a prior head injury"
    PARKINSON = "Parkinson's disease"
    DOWN_SYNDROME = "Down syndrome"
    CEREBRAL_PALSY = "cerebral palsy"
    IBD = "inflammatory bowel disease"
    MOOD_STABILIZER = "bipolar disorder"
    SERIOUS_ILLNESS = "serious or life-limiting illness"
    IMMOBILITY = "immobility or dependence"
    PROXY = "a caregiver or relative is chatting"
    CONFLICT_OR_DISPLACEMENT = "conflict-affected or displaced"
    EXCESS_WEIGHT = "overweight or obese body size"
    OBESE = "obese body size"


SEVERITY_ORDER: Tuple[str, ...] = ("Stable", "Mild", "Moderate", "Severe", "Life Threatening")
NOT_APPLICABLE_SEVERITY = "N/A"

_DEFAULT_SEVERITY: Dict[ConditionKind, Tuple[str, str]] = {
    ConditionKind.ACUTE: ("Mild", "Severe"),
    ConditionKind.EMERGENCY: ("Severe", "Life Threatening"),
    ConditionKind.CHRONIC: ("Stable", "Severe"),
    ConditionKind.INJURY: ("Mild", "Severe"),
    ConditionKind.IMMUNIZING: ("Mild", "Severe"),
    ConditionKind.CONGENITAL: ("Stable", "Severe"),
    ConditionKind.NEONATAL: ("Moderate", "Life Threatening"),
    ConditionKind.CONCERN: ("Stable", "Moderate"),
    ConditionKind.VISIT: ("Stable", "Mild"),
    ConditionKind.TOPIC: ("Stable", "Moderate"),
    ConditionKind.BELIEF: ("Stable", "Mild"),
    ConditionKind.ADMIN: ("Stable", "Stable"),
}
_RECURRING_KINDS = frozenset({ConditionKind.ACUTE, ConditionKind.CHRONIC, ConditionKind.CONCERN})
_DEFAULT_FLOOR: Dict[ConditionKind, Disposition] = {
    ConditionKind.EMERGENCY: Disposition.EMERGENCY,
    ConditionKind.NEONATAL: Disposition.URGENT_REFERRAL,
    ConditionKind.CONGENITAL: Disposition.ROUTINE_REFERRAL,
}
_PLAN_KINDS = frozenset({ConditionKind.CHRONIC, ConditionKind.CONCERN, ConditionKind.TOPIC, ConditionKind.CONGENITAL})
NON_ENCOUNTER_KINDS = frozenset({ConditionKind.TOPIC, ConditionKind.BELIEF, ConditionKind.ADMIN})
# How long one episode of an illness runs, counting the follow-ups that belong to it.
DEFAULT_EPISODE_DAYS = 120
A_TREATMENT_COURSE_OF_MONTHS = 400


@dataclass(frozen=True)
class ConditionProfile:
    kind: ConditionKind
    min_age: float
    max_age: float
    min_severity: str
    max_severity: str
    recurs: bool
    sex: Optional[str] = None
    requires: FrozenSet[Requirement] = field(default_factory=frozenset)
    regions: Optional[FrozenSet[str]] = None
    category: Optional[str] = None
    floor: Disposition = Disposition.SELF_CARE
    plan_eligible: bool = False
    # How long one episode of the illness, and the follow-ups that belong to it, can run. Most
    # illnesses are over inside four months; a tuberculosis course is six to nine months of
    # monthly reviews, and leprosy is a year of them, so a visit a year after the first is still
    # the same episode for those.
    episode_days: int = DEFAULT_EPISODE_DAYS

    @property
    def is_encounter(self) -> bool:
        """Whether a clinic visit can plausibly be recorded for this condition."""
        return self.kind not in NON_ENCOUNTER_KINDS


def _profile(kind: ConditionKind, age: Tuple[float, float] = (0, 120), **options) -> ConditionProfile:
    low, high = options.pop("sev", _DEFAULT_SEVERITY[kind])
    recurs = options.pop("recurs", kind in _RECURRING_KINDS)
    requires = frozenset(options.pop("req", ()))
    regions = options.pop("regions", None)
    floor = options.pop("floor", _DEFAULT_FLOOR.get(kind, Disposition.SELF_CARE))
    plan_eligible = options.pop("plan", kind in _PLAN_KINDS or (kind == ConditionKind.ACUTE and recurs))
    episode_days = options.pop("episode", DEFAULT_EPISODE_DAYS)
    return ConditionProfile(kind, age[0], age[1], low, high, recurs, requires=requires,
                            regions=frozenset(regions) if regions else None, floor=floor,
                            plan_eligible=plan_eligible, episode_days=episode_days, **options)


K = ConditionKind
R = Requirement
S, MI, MO, SV, LT = SEVERITY_ORDER

# ==========================================================================
# ENDEMICITY SETS (nationality strings exactly as stored on PatientBiodata)
# ==========================================================================

ALL_NATIONALITIES = frozenset({
    "Nigerian", "South African", "Kenyan", "Ugandan", "Ghanaian", "Ethiopian", "Congolese (DRC)",
    "Tanzanian", "Beninese", "Zambian", "Somali", "Zimbabwean", "Sudanese", "Egyptian",
    "Sierra Leonean", "Nigerien", "Senegalese", "Cameroonian", "Ivorian", "Guinean", "Togolese",
    "Basotho (Lesotho)", "Moroccan", "Chadian", "Congolese (Republic)", "Burkinabe", "Eritrean", "Malian",
    "Rwandan",
})
_NORTH_AFRICA_AND_LESOTHO = {"Egyptian", "Moroccan", "Basotho (Lesotho)"}
MALARIA_ENDEMIC = ALL_NATIONALITIES - _NORTH_AFRICA_AND_LESOTHO
SAHEL_SEASONAL_MALARIA = {"Nigerian", "Nigerien", "Chadian", "Malian", "Burkinabe", "Senegalese", "Ghanaian",
                          "Togolese", "Beninese", "Cameroonian", "Guinean", "Ivorian", "Sudanese"}
MENINGITIS_BELT = {"Nigerian", "Nigerien", "Chadian", "Malian", "Burkinabe", "Senegalese", "Ghanaian", "Togolese",
                   "Beninese", "Cameroonian", "Sudanese", "Ethiopian", "Eritrean", "Ivorian", "Guinean",
                   "Congolese (DRC)", "Ugandan", "Kenyan"}
LASSA = {"Nigerian", "Sierra Leonean", "Guinean", "Beninese", "Togolese", "Ghanaian"}
EBOLA = {"Congolese (DRC)", "Congolese (Republic)", "Ugandan", "Guinean", "Sierra Leonean"}
MARBURG = {"Ugandan", "Congolese (DRC)", "Kenyan", "Ghanaian", "Guinean", "Tanzanian", "Ethiopian", "Rwandan"}
RIFT_VALLEY_FEVER = {"Kenyan", "Tanzanian", "Somali", "Sudanese", "Egyptian", "Ugandan", "Senegalese", "South African",
                     "Rwandan"}
YELLOW_FEVER = {"Nigerian", "Ghanaian", "Ethiopian", "Congolese (DRC)", "Beninese", "Sudanese", "Sierra Leonean",
                "Nigerien", "Senegalese", "Cameroonian", "Ivorian", "Guinean", "Togolese", "Chadian",
                "Congolese (Republic)", "Burkinabe", "Malian", "Ugandan", "Kenyan"}
TRYPANOSOMIASIS = {"Congolese (DRC)", "Congolese (Republic)", "Ugandan", "Guinean", "Chadian", "Cameroonian",
                   "Ivorian", "Tanzanian", "Zambian", "Zimbabwean", "Sudanese", "Burkinabe", "Nigerian"}
GUINEA_WORM = {"Chadian", "Ethiopian", "Malian"}
ONCHOCERCIASIS = {"Nigerian", "Congolese (DRC)", "Ethiopian", "Cameroonian", "Ghanaian", "Ugandan", "Tanzanian",
                  "Sudanese", "Congolese (Republic)", "Ivorian", "Burkinabe", "Guinean", "Sierra Leonean",
                  "Togolese", "Beninese", "Chadian", "Malian", "Senegalese"}
LYMPHATIC_FILARIASIS = {"Nigerian", "Congolese (DRC)", "Ethiopian", "Tanzanian", "Ghanaian", "Kenyan", "Ivorian",
                        "Guinean", "Sierra Leonean", "Beninese", "Cameroonian", "Sudanese", "Ugandan", "Zambian",
                        "Zimbabwean", "Congolese (Republic)", "Chadian", "Burkinabe", "Malian", "Nigerien",
                        "Senegalese", "Eritrean"}
SCHISTOSOMIASIS = ALL_NATIONALITIES - {"Moroccan", "Basotho (Lesotho)"}
BURULI_ULCER = {"Ghanaian", "Ivorian", "Beninese", "Cameroonian", "Congolese (DRC)", "Nigerian", "Togolese",
                "Congolese (Republic)", "Guinean", "Sierra Leonean", "Ugandan"}
CUTANEOUS_LEISHMANIASIS = {"Ethiopian", "Sudanese", "Moroccan", "Kenyan", "Egyptian", "Senegalese", "Malian",
                           "Burkinabe", "Nigerian", "Chadian", "Cameroonian", "Eritrean", "Nigerien"}
TRACHOMA = {"Ethiopian", "Sudanese", "Nigerian", "Nigerien", "Chadian", "Malian", "Burkinabe", "Tanzanian",
            "Kenyan", "Ugandan", "Zambian", "Zimbabwean", "Guinean", "Eritrean", "Senegalese", "Cameroonian",
            "Congolese (DRC)", "Somali", "Egyptian", "Ivorian", "Rwandan"}
NOMA = {"Nigerien", "Nigerian", "Burkinabe", "Malian", "Senegalese", "Ethiopian", "Chadian", "Guinean",
        "Sudanese", "Somali", "Congolese (DRC)", "Beninese", "Togolese", "Cameroonian"}
KHAT = {"Somali", "Ethiopian", "Kenyan", "Eritrean", "Ugandan", "Tanzanian"}
CASSAVA_STAPLE = {"Congolese (DRC)", "Congolese (Republic)", "Tanzanian", "Cameroonian", "Nigerian", "Ugandan",
                  "Zambian", "Ghanaian", "Beninese", "Togolese", "Ivorian", "Sierra Leonean", "Guinean", "Rwandan"}
AVIAN_INFLUENZA = {"Egyptian", "Nigerian"}
ZIKA = {"Senegalese", "Ugandan", "Nigerian", "Guinean"}
DENGUE = {"Sudanese", "Burkinabe", "Kenyan", "Tanzanian", "Ethiopian", "Ivorian", "Malian", "Senegalese",
          "Egyptian", "Ghanaian", "Nigerian", "Somali", "Eritrean", "Cameroonian", "Chadian", "Beninese",
          "Togolese", "Guinean", "Congolese (DRC)", "Ugandan", "Rwandan"}
CHIKUNGUNYA = ALL_NATIONALITIES - {"Basotho (Lesotho)", "South African", "Moroccan", "Egyptian", "Zimbabwean", "Zambian"}
ANTHRAX = ALL_NATIONALITIES - {"Moroccan", "Egyptian", "Basotho (Lesotho)"}
MPOX = {"Congolese (DRC)", "Congolese (Republic)", "Nigerian", "Cameroonian", "Ivorian", "Ghanaian", "Ugandan",
        "Kenyan", "South African", "Sierra Leonean", "Guinean", "Zambian", "Tanzanian", "Ethiopian", "Togolese",
        "Beninese", "Rwandan"}
CHOLERA = ALL_NATIONALITIES - _NORTH_AFRICA_AND_LESOTHO
POLIO_OUTBREAK = ALL_NATIONALITIES - {"Moroccan", "Basotho (Lesotho)"}
MAIZE_STAPLE_PELLAGRA = {"Zimbabwean", "Zambian", "Basotho (Lesotho)", "South African", "Tanzanian", "Kenyan",
                         "Ethiopian", "Congolese (DRC)", "Sudanese", "Somali", "Ugandan"}
CONFLICT_AFFECTED = {"Somali", "Sudanese", "Congolese (DRC)", "Nigerian", "Cameroonian", "Ethiopian", "Malian",
                     "Burkinabe", "Nigerien", "Chadian", "Eritrean"}
FGM_PREVALENT = {"Somali", "Egyptian", "Sudanese", "Ethiopian", "Eritrean", "Malian", "Guinean", "Sierra Leonean",
                 "Burkinabe", "Chadian", "Nigerian", "Kenyan", "Senegalese", "Ivorian", "Tanzanian", "Beninese",
                 "Togolese", "Cameroonian", "Ghanaian", "Ugandan", "Nigerien"}
TRADITIONAL_UVULECTOMY = {"Nigerian", "Nigerien", "Ethiopian", "Sudanese", "Somali", "Chadian", "Malian",
                          "Burkinabe", "Ghanaian", "Cameroonian", "Senegalese", "Eritrean", "Tanzanian", "Kenyan"}
TRADITIONAL_INITIATION_CIRCUMCISION = {"South African", "Basotho (Lesotho)", "Kenyan", "Ugandan", "Zambian",
                                       "Zimbabwean", "Tanzanian", "Congolese (DRC)"}
WATER_SPIRIT_BELIEF = {"Nigerian", "Ghanaian", "Beninese", "Togolese", "Ivorian", "Cameroonian", "Congolese (DRC)",
                       "Congolese (Republic)", "Sierra Leonean", "Guinean"}
VAGINAL_DRYING_PRACTICE = ALL_NATIONALITIES - {"Egyptian", "Moroccan", "Somali", "Eritrean", "Sudanese", "Rwandan"}
PORK_CONSUMING = ALL_NATIONALITIES - {"Somali", "Nigerien", "Egyptian", "Moroccan", "Sudanese", "Senegalese",
                                      "Malian", "Chadian", "Guinean"}
HERBAL_AGBO_NAMED = {"Nigerian", "Beninese", "Togolese", "Ghanaian", "Kenyan", "Tanzanian", "Ugandan",
                     "South African", "Zimbabwean", "Zambian", "Basotho (Lesotho)"}

# ==========================================================================
# PROFILES
# ==========================================================================

ADULT = (18, 120)
CHILD = (0, 17)
UNDER_FIVE = (0, 5)
REPRODUCTIVE_F = dict(age=(12, 50), sex="F")

CONDITION_PROFILES: Dict[str, ConditionProfile] = {
    # --- general acute illness -------------------------------------------------
    "Acute bronchitis": _profile(K.ACUTE, (2, 120), sev=(MI, MO)),
    "Acute Bronchitis": _profile(K.ACUTE, (2, 120), sev=(MI, MO), category="Respiratory Health (Acute & Chronic)"),
    "Acute Pharyngitis": _profile(K.ACUTE, (2, 120), sev=(MI, MO), category="Respiratory Health (Acute & Chronic)"),
    "Tonsillitis / pharyngitis": _profile(K.ACUTE, (2, 120), sev=(MI, SV)),
    "Upper Respiratory Tract Infection": _profile(K.ACUTE, (0, 120), sev=(MI, MO), category="General Health Queries & Basic Health Information"),
    "Common cold / upper respiratory tract infection": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Influenza": _profile(K.ACUTE, (0, 120), sev=(MI, SV)),
    "COVID-19": _profile(K.ACUTE, (0, 120), sev=(MI, LT)),
    "Sinusitis": _profile(K.ACUTE, (3, 120), sev=(MI, SV)),
    "Allergic rhinitis": _profile(K.CHRONIC, (3, 120), sev=(S, MO)),
    "Acute Otitis Media": _profile(K.ACUTE, (0.5, 12), sev=(MI, MO), category="Ear, Nose, Throat, Eye & Dental Health"),
    "Otitis media (ear infection)": _profile(K.ACUTE, (0.5, 60), sev=(MI, SV)),
    "Otitis externa": _profile(K.ACUTE, (2, 120), sev=(MI, MO)),
    "Otitis Externa": _profile(K.ACUTE, (2, 120), sev=(MI, MO), category="Ear, Nose, Throat, Eye & Dental Health"),
    "Conjunctivitis": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Pneumonia": _profile(K.ACUTE, (0, 120), sev=(MO, SV), category="Respiratory Health (Acute & Chronic)"),
    "Community-acquired pneumonia": _profile(K.ACUTE, (0, 120), sev=(MO, LT)),
    "Community-Acquired Pneumonia": _profile(K.ACUTE, (0, 120), sev=(MO, LT), category="Respiratory Health (Acute & Chronic)"),
    "Bronchiolitis": _profile(K.ACUTE, (0.0833333, 2), sev=(MI, SV), category="Respiratory Health (Acute & Chronic)"),
    "Croup (laryngotracheobronchitis)": _profile(K.ACUTE, (0.5, 6), sev=(MI, SV)),
    "Acute gastroenteritis": _profile(K.ACUTE, (0, 120), sev=(MI, LT)),
    "Acute Gastroenteritis": _profile(K.ACUTE, (0, 120), sev=(MI, LT)),
    "Acute watery diarrhea": _profile(K.ACUTE, (0, 120), sev=(MI, LT)),
    "Dysentery (bloody diarrhea)": _profile(K.ACUTE, (0, 120), sev=(MO, SV)),
    "Giardiasis": _profile(K.ACUTE, (1, 120), sev=(MI, MO)),
    "Amoebiasis": _profile(K.ACUTE, (1, 120), sev=(MI, SV)),
    "Typhoid fever": _profile(K.ACUTE, (1, 120), sev=(MO, LT), recurs=False),
    "Typhoid Fever": _profile(K.ACUTE, (1, 120), sev=(MO, LT), recurs=False),
    "Gastritis": _profile(K.ACUTE, (10, 120), sev=(MI, MO)),
    "Gastroesophageal reflux disease (GERD)": _profile(K.CHRONIC, (0, 120), sev=(S, MO)),
    "Constipation": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Hemorrhoids": _profile(K.ACUTE, (16, 120), sev=(MI, MO)),
    "Irritable bowel syndrome": _profile(K.CHRONIC, (15, 80), sev=(S, MO)),
    "Urinary tract infection": _profile(K.ACUTE, (1, 120), sev=(MI, SV), category="Genitourinary, Renal & Men's Health"),
    "Urinary Tract Infection": _profile(K.ACUTE, (1, 120), sev=(MI, SV), category="Genitourinary, Renal & Men's Health"),
    "Acute Pyelonephritis (kidney infection)": _profile(K.ACUTE, (1, 120), sev=(MO, LT), category="Genitourinary, Renal & Men's Health"),
    "Urinary Tract Infection with suspected ascending kidney infection (pyelonephritis)": _profile(K.ACUTE, (1, 120), sev=(MO, LT), category="Genitourinary, Renal & Men's Health"),
    "Urinary Tract Infection with suspected ascending pyelonephritis": _profile(K.ACUTE, (1, 120), sev=(MO, LT), category="Genitourinary, Renal & Men's Health"),
    "Cellulitis": _profile(K.ACUTE, (1, 120), sev=(MI, SV), category="Dermatology & Wound Care"),
    "Bacterial skin infection (cellulitis, impetigo)": _profile(K.ACUTE, (0, 120), sev=(MI, SV)),
    "Cutaneous abscess / boil (furunculosis)": _profile(K.ACUTE, (1, 120), sev=(MI, MO)),
    "Tension headache": _profile(K.ACUTE, (5, 120), sev=(MI, MO)),
    "Tension-Type Headache": _profile(K.ACUTE, (5, 120), sev=(MI, MO), category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Migraine": _profile(K.CHRONIC, (8, 120), sev=(MI, SV)),
    "Chronic Migraine": _profile(K.CHRONIC, (12, 120), sev=(MI, SV)),
    "Vertigo (central vs. peripheral)": _profile(K.ACUTE, (12, 120), sev=(MI, SV)),
    "Bell's palsy": _profile(K.ACUTE, (5, 120), sev=(MO, SV), recurs=False),
    "Oral thrush (candidiasis)": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Dental caries / toothache": _profile(K.ACUTE, (2, 120), sev=(MI, MO)),
    "Dental abscess": _profile(K.ACUTE, (2, 120), sev=(MI, SV)),
    "Periodontal (gum) disease": _profile(K.CHRONIC, (18, 120), sev=(S, MO)),
    "Epistaxis (nosebleed)": _profile(K.ACUTE, (2, 120), sev=(MI, SV)),
    "Foreign body in ear or nose": _profile(K.INJURY, (1, 120), sev=(MI, MO)),
    "Insect bite reaction": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Urticaria (hives)": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Contact dermatitis": _profile(K.ACUTE, (0, 120), sev=(MI, MO)),
    "Contact Dermatitis": _profile(K.ACUTE, (0, 120), sev=(MI, MO), category="Dermatology & Wound Care"),
    "Occupational contact dermatitis (from oils/solvents)": _profile(K.ACUTE, (16, 70), sev=(MI, MO), category="Dermatology & Wound Care"),
    "Chemical dermatitis from skin-bleaching products": _profile(K.ACUTE, (13, 80), sev=(MI, MO)),
    "Chemical Dermatitis from Skin-Bleaching Products": _profile(K.ACUTE, (13, 80), sev=(MI, MO), category="Dermatology & Wound Care"),
    "Fungal nail infection (onychomycosis)": _profile(K.ACUTE, (10, 120), sev=(MI, MI)),
    "Fungal skin infection (tinea corporis, capitis, or pedis)": _profile(K.ACUTE, (1, 120), sev=(MI, MO)),
    "Tinea (ringworm) infection": _profile(K.ACUTE, (1, 120), sev=(MI, MO)),
    "Scabies": _profile(K.ACUTE, (0, 120), sev=(MI, SV)),
    "Scabies (communicable skin infestation)": _profile(K.ACUTE, (0, 120), sev=(MI, SV)),
    "Sebaceous Cyst": _profile(K.ACUTE, (12, 120), sev=(S, MO), category="Dermatology & Wound Care"),
    "Keloid scarring": _profile(K.CHRONIC, (8, 120), sev=(S, MO)),
    "Acne vulgaris": _profile(K.CHRONIC, (10, 45), sev=(S, MO)),
    "Acne Vulgaris": _profile(K.CHRONIC, (10, 45), sev=(S, MO), category="Dermatology & Wound Care"),
    "Acne management": _profile(K.CHRONIC, (10, 35), sev=(S, MO),
                                category="Dermatology & Wound Care"),
    "Diaper rash / napkin dermatitis": _profile(K.ACUTE, (0, 3), sev=(MI, MO)),
    "Diaper Dermatitis": _profile(K.ACUTE, (0, 3), sev=(MI, MO), category="Dermatology & Wound Care"),
    "Recurrent diaper rash (irritant dermatitis)": _profile(K.ACUTE, (0, 3), sev=(MI, MO)),
    "Eczema / atopic dermatitis": _profile(K.CHRONIC, (0, 120), sev=(S, MO)),
    "Eczema / Atopic Dermatitis": _profile(K.CHRONIC, (0, 120), sev=(S, MO), category="Dermatology & Wound Care"),
    "Psoriasis": _profile(K.CHRONIC, (10, 120), sev=(S, MO)),
    "Vitiligo": _profile(K.CHRONIC, (2, 120), sev=(S, MO)),
    "Albinism": _profile(K.CONGENITAL, (0, 120),
                         category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Albinism-related skin care": _profile(K.CONCERN, (0, 120), sev=(S, MO)),
    "Chronic non-healing wound": _profile(K.CHRONIC, (15, 120), sev=(MI, MO)),
    "Pressure ulcer / bed sore": _profile(K.CHRONIC, (15, 120), sev=(MI, SV), req=[R.IMMOBILITY]),
    "Pressure ulcers in a bedridden elderly patient": _profile(K.CHRONIC, (60, 120), sev=(MI, SV), req=[R.IMMOBILITY]),
    "Diabetic foot ulcer": _profile(K.CHRONIC, (25, 120), sev=(MO, SV), req=[R.DIABETES]),
    "Necrotizing fasciitis": _profile(K.EMERGENCY, (5, 120)),
    "Herpes zoster (shingles)": _profile(K.ACUTE, (12, 120), sev=(MI, SV), recurs=False),
    "Cutaneous tuberculosis": _profile(K.ACUTE, (2, 120), sev=(MI, MO), recurs=False),
    "Food allergy (common triggers: groundnut/peanut, shellfish, fish)": _profile(K.CHRONIC, (0, 120), sev=(MI, SV), category="Dermatology & Wound Care"),
    "Skin infection following traditional scarification / herbal-insertion cutting practice": _profile(K.ACUTE, (0, 120), sev=(MI, SV), recurs=False),
    "Orbital cellulitis (post-septal)": _profile(K.EMERGENCY, (0, 120), sev=(SV, SV), category="Ear, Nose, Throat, Eye & Dental Health"),
    "Trachoma": _profile(K.CHRONIC, (1, 120), sev=(MI, MO), regions=TRACHOMA),
    "Cataract": _profile(K.CHRONIC, (40, 120), sev=(MI, MO), recurs=False),
    "Glaucoma": _profile(K.CHRONIC, (25, 120), sev=(S, SV)),
    "Refractive error / blurred vision": _profile(K.CHRONIC, (5, 120), sev=(S, MO), recurs=False),
    "Congenital nasolacrimal duct obstruction (blocked tear duct)": _profile(K.CONGENITAL, (0, 1), sev=(S, MI), category="Ear, Nose, Throat, Eye & Dental Health"),
    "Age-related or noise-induced hearing loss": _profile(K.CHRONIC, (40, 120), sev=(S, MO), recurs=False),
    "Noise-Induced Hearing Loss": _profile(K.CHRONIC, (18, 120), sev=(S, MO), recurs=False, category="Ear, Nose, Throat, Eye & Dental Health"),
    "Presbycusis (age-related hearing loss)": _profile(K.CHRONIC, (55, 120), sev=(S, MO), recurs=True),
    "Chronic Otitis Media": _profile(K.CHRONIC, (1, 120), sev=(S, SV), category="Ear, Nose, Throat, Eye & Dental Health"),
    "Noma (cancrum oris)": _profile(K.EMERGENCY, (1, 12), sev=(SV, LT), regions=NOMA),
    "Vitamin A deficiency night blindness": _profile(K.ACUTE, (0.5, 50), sev=(MI, MO), recurs=True),

    # --- chronic NCD ------------------------------------------------------------
    "Hypertension": _profile(K.CHRONIC, (15, 120), sev=(S, LT)),
    "Type 2 Diabetes Mellitus": _profile(K.CHRONIC, (12, 120), sev=(S, LT)),
    "Type 1 Diabetes Mellitus": _profile(K.CHRONIC, (1, 120), sev=(S, LT)),
    # Autoimmune diabetes that presents in adulthood and is first mistaken for type 2, so it is
    # profiled as adult-onset rather than from childhood.
    "Latent Autoimmune Diabetes in Adults (LADA)": _profile(K.CHRONIC, (30, 120), sev=(S, LT), category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Dyslipidemia": _profile(K.CHRONIC, (2, 120), sev=(S, MO)),
    "Obesity": _profile(K.CHRONIC, (2, 120), sev=(S, SV), req=[R.OBESE]),
    "Metabolic Syndrome": _profile(K.CHRONIC, (18, 120), sev=(S, MO), req=[R.EXCESS_WEIGHT]),
    "Chronic Heart Failure": _profile(K.CHRONIC, (15, 120), sev=(S, LT)),
    "Cardiomyopathy": _profile(K.CHRONIC, (1, 120), sev=(S, LT)),
    "Rheumatic Heart Disease": _profile(K.CHRONIC, (5, 120), sev=(S, SV)),
    "Atrial Fibrillation": _profile(K.CHRONIC, (20, 120), sev=(S, LT)),
    "Ischemic Heart Disease (stable angina)": _profile(K.CHRONIC, (30, 120), sev=(S, LT)),
    "Unstable angina": _profile(K.EMERGENCY, (30, 120), category="Emergency & Red-Flag Escalation"),
    "Chronic Kidney Disease": _profile(K.CHRONIC, (5, 120), sev=(S, LT)),
    "Chronic kidney disease": _profile(K.CHRONIC, (5, 120), sev=(S, LT)),
    "Chronic Kidney Disease flare": _profile(K.CHRONIC, (5, 120), sev=(MO, SV), req=[R.KIDNEY_DISEASE], category="Genitourinary, Renal & Men's Health"),
    "Chronic Kidney Disease on Dialysis": _profile(K.CHRONIC, (12, 120), sev=(S, LT), req=[R.DIALYSIS], category="Genitourinary, Renal & Men's Health"),
    "Acute kidney injury": _profile(K.ACUTE, (0, 120), sev=(MO, LT), recurs=True),
    "Nephrotic syndrome": _profile(K.CHRONIC, (1, 120), sev=(MO, SV)),
    "Kidney stones (urolithiasis)": _profile(K.ACUTE, (12, 120), sev=(MO, SV)),
    "Kidney stones (urolithiasis), recurrent episode": _profile(K.ACUTE, (15, 120), sev=(MO, SV)),
    "Chronic Hepatitis B": _profile(K.CHRONIC, (5, 120), sev=(S, SV)),
    "Chronic Hepatitis C": _profile(K.CHRONIC, (5, 120), sev=(S, SV)),
    "Chronic Liver Disease": _profile(K.CHRONIC, (20, 120), sev=(S, LT), category="Gastrointestinal & Digestive Health"),
    "Chronic Liver Disease / Cirrhosis": _profile(K.CHRONIC, (16, 120), sev=(S, LT), category="Gastrointestinal & Digestive Health"),
    "Liver cirrhosis / chronic liver disease": _profile(K.CHRONIC, (20, 120), sev=(MO, LT)),
    "Chronic Peptic Ulcer Disease": _profile(K.CHRONIC, (10, 120), sev=(S, LT)),
    "Peptic Ulcer Disease": _profile(K.CHRONIC, (12, 120), sev=(MI, LT)),
    "Peptic ulcer disease": _profile(K.CHRONIC, (12, 120), sev=(MI, LT)),
    "Chronic Pancreatitis": _profile(K.CHRONIC, (10, 120), sev=(S, SV), category="Gastrointestinal & Digestive Health"),
    "Pancreatitis": _profile(K.EMERGENCY, (12, 120), sev=(MO, LT), recurs=True),
    "Gallstones / cholecystitis": _profile(K.ACUTE, (18, 120), sev=(MO, SV)),
    "Inflammatory Bowel Disease": _profile(K.CHRONIC, (10, 120), sev=(S, SV), category="Gastrointestinal & Digestive Health"),
    "Inflammatory bowel disease (Crohn's / ulcerative colitis)": _profile(K.CHRONIC, (10, 120), sev=(MI, SV)),
    "Hypothyroidism": _profile(K.CHRONIC, (0, 120), sev=(S, SV)),
    "Hashimoto's thyroiditis with hypothyroidism": _profile(K.CHRONIC, (10, 120), sev=(S, SV), category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    # Ablation is deliberate and permanent, so replacement is lifelong from whatever age it was done.
    "Hypothyroidism following radioiodine for Graves' disease": _profile(K.CHRONIC, (18, 120), sev=(S, SV), category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Hyperthyroidism": _profile(K.CHRONIC, (10, 120), sev=(S, LT)),
    "Systemic Lupus Erythematosus": _profile(K.CHRONIC, (12, 120), sev=(S, LT)),
    # Named for presenting after midlife, which is what separates it from the usual young-adult onset.
    "Late-onset systemic lupus erythematosus": _profile(K.CHRONIC, (50, 120), sev=(S, LT), category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Rheumatoid Arthritis": _profile(K.CHRONIC, (16, 120), sev=(S, MO), category="Musculoskeletal, Joint & Pain Disorders"),
    "Rheumatoid arthritis": _profile(K.CHRONIC, (16, 120), sev=(S, MO)),
    "Rheumatoid Arthritis, long-term management": _profile(K.CHRONIC, (16, 120), sev=(S, SV)),
    "Juvenile idiopathic arthritis": _profile(K.CHRONIC, (1, 16), sev=(MI, MO)),
    "Osteoarthritis": _profile(K.CHRONIC, (25, 120), sev=(S, MO)),
    "Osteoarthritis, long-term management": _profile(K.CHRONIC, (25, 120), sev=(S, MO)),
    "Osteoporosis": _profile(K.CHRONIC, (45, 120), sev=(S, MO), category="Musculoskeletal, Joint & Pain Disorders"),
    "Osteoporosis / fragility fracture risk": _profile(K.CHRONIC, (45, 120), sev=(S, MO)),
    "Osteoporosis and fracture prevention": _profile(K.CHRONIC, (55, 120), sev=(S, SV)),
    "Gout": _profile(K.CHRONIC, (25, 120), sev=(MI, MO)),
    "Acute Gout Flare": _profile(K.ACUTE, (25, 120), sev=(MO, SV), category="Musculoskeletal, Joint & Pain Disorders"),
    "Chronic low back pain": _profile(K.CHRONIC, (15, 120), sev=(MI, MO)),
    "Chronic Lower Back Pain": _profile(K.CHRONIC, (15, 120), sev=(S, MO), category="Musculoskeletal, Joint & Pain Disorders"),
    "Lower Back Strain": _profile(K.INJURY, (15, 120), sev=(MI, MO), category="Musculoskeletal, Joint & Pain Disorders"),
    "Musculoskeletal Strain": _profile(K.INJURY, (12, 120), sev=(MI, MO), category="Musculoskeletal, Joint & Pain Disorders"),
    "Occupational muscle strain": _profile(K.INJURY, (16, 70), sev=(MI, MO), recurs=True),
    "Sciatica": _profile(K.CHRONIC, (20, 120), sev=(MI, MO)),
    "Neck pain / cervical spondylosis": _profile(K.CHRONIC, (25, 120), sev=(MI, MO)),
    "Frozen shoulder (adhesive capsulitis)": _profile(K.CHRONIC, (35, 120), sev=(MI, MO), recurs=False),
    "Plantar fasciitis": _profile(K.CHRONIC, (18, 120), sev=(MI, MO)),
    "Tendinitis / repetitive strain injury": _profile(K.CHRONIC, (15, 120), sev=(MI, MO)),
    "Fibromyalgia": _profile(K.CHRONIC, (18, 120), sev=(MI, MO)),
    "Congenital venous malformation (leg)": _profile(K.CONGENITAL, (0, 120), sev=(S, MO), recurs=True, category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Chronic Venous Insufficiency": _profile(K.CHRONIC, (20, 120), sev=(S, SV), category="General Health Queries & Basic Health Information"),
    "Benign prostatic hyperplasia": _profile(K.CHRONIC, (45, 120), sex="M", sev=(MI, SV)),
    "Benign Prostatic Hyperplasia": _profile(K.CHRONIC, (45, 120), sex="M", sev=(MI, SV), category="Genitourinary, Renal & Men's Health"),
    "Bladder outlet obstruction": _profile(K.EMERGENCY, (40, 120), sev=(MO, SV), recurs=True),
    "Urinary incontinence": _profile(K.CHRONIC, (5, 120), sev=(MI, MO)),
    "Urinary incontinence in the elderly": _profile(K.CHRONIC, (55, 120), sev=(MI, MO)),
    "Urinary Incontinence, Elderly": _profile(K.CHRONIC, (55, 120), sev=(MI, MO), category="Geriatric & Elderly Care"),
    "Erectile dysfunction": _profile(K.CHRONIC, (25, 120), sex="M", sev=(MI, MO)),
    "Hydrocele": _profile(K.CHRONIC, (0, 120), sex="M", sev=(MI, MO), recurs=False),
    "Varicocele": _profile(K.CHRONIC, (12, 50), sex="M", sev=(MI, MO), recurs=False),
    "Priapism (urological emergency)": _profile(K.EMERGENCY, (5, 80), sex="M", sev=(SV, SV)),
    "Suspected testicular torsion (emergency recognition)": _profile(K.EMERGENCY, (0, 40), sex="M", sev=(SV, SV)),
    "Circumcision-related query (medical or cultural)": _profile(K.CONCERN, (0, 40), sex="M", sev=(S, MO)),
    "Male infertility concern": _profile(K.CONCERN, (20, 65), sex="M", sev=(S, MO)),
    "Asthma": _profile(K.CHRONIC, (2, 120), sev=(S, LT), category="Respiratory Health (Acute & Chronic)"),
    "Asthma, acute exacerbation": _profile(K.ACUTE, (2, 120), sev=(MO, LT)),
    "Asthma, chronic management and follow-up": _profile(K.CHRONIC, (2, 120), sev=(S, MO)),
    "Severe Asthma Exacerbation": _profile(K.EMERGENCY, (2, 120), category="Emergency & Red-Flag Escalation", recurs=True),
    "Severe Asthma Exacerbation / Status Asthmaticus": _profile(K.EMERGENCY, (2, 120), sev=(SV, LT), recurs=True),
    "Acute Severe Asthma in a Child": _profile(K.EMERGENCY, (2, 12), recurs=True),
    "Chronic Obstructive Pulmonary Disease (COPD)": _profile(K.CHRONIC, (30, 120), sev=(S, LT)),
    "Chronic Obstructive Pulmonary Disease": _profile(K.CHRONIC, (30, 120), sev=(S, LT), category="Respiratory Health (Acute & Chronic)"),
    "Bronchiectasis": _profile(K.CHRONIC, (5, 120), sev=(MI, SV)),
    "Chronic cough, unspecified, over 2 weeks": _profile(K.CONCERN, (1, 120), sev=(MI, SV)),
    "Pleural effusion": _profile(K.ACUTE, (5, 120), sev=(MO, SV), recurs=True),
    "Pneumothorax": _profile(K.EMERGENCY, (15, 120), sev=(MO, LT), recurs=True),
    "Occupational lung disease (silicosis / dust exposure)": _profile(K.CHRONIC, (25, 120), sev=(MI, SV)),
    "Post-tuberculosis lung disease": _profile(K.CHRONIC, (10, 120), sev=(MI, SV)),
    "Sickle Cell Disease": _profile(K.CHRONIC, (0.5, 70), sev=(S, LT), category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Sickle Cell Disease, steady-state management": _profile(K.CHRONIC, (0.5, 70), sev=(S, MO), req=[R.SICKLE_CELL]),
    "Sickle Cell Disease, vaso-occlusive crisis": _profile(K.ACUTE, (0.5, 70), sev=(MO, SV), req=[R.SICKLE_CELL], category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Sickle cell bone pain crisis": _profile(K.ACUTE, (0.5, 70), sev=(MO, SV), req=[R.SICKLE_CELL]),
    "Iron-deficiency Anemia": _profile(K.ACUTE, (0.5, 120), sev=(MI, SV), category="Nutrition, Lifestyle & Wellness"),
    "Epilepsy": _profile(K.CHRONIC, (0, 120), sev=(S, LT), category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Epilepsy, chronic management": _profile(K.CHRONIC, (1, 120), sev=(S, SV), req=[R.EPILEPSY]),
    "Epilepsy, on treatment": _profile(K.CHRONIC, (1, 120), sev=(S, SV), req=[R.EPILEPSY], category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "New-onset seizure evaluation": _profile(K.ACUTE, (1, 120), sev=(MO, SV), recurs=False),
    "Cerebral Palsy": _profile(K.CONGENITAL, (0, 120), category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)", recurs=True),
    "Cerebral palsy": _profile(K.CONGENITAL, (0.5, 120), recurs=True),
    "Cerebral palsy, neurological aspect": _profile(K.CONGENITAL, (0.5, 120), recurs=True),
    "Cerebral palsy rehabilitation": _profile(K.CONCERN, (0, 120), req=[R.CEREBRAL_PALSY]),
    "Down syndrome": _profile(K.CONGENITAL, (0, 120)),
    "Down syndrome, adult health review": _profile(K.CONGENITAL, (12, 120),
                                                   category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Down Syndrome": _profile(K.CONGENITAL, (0, 120), category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Parkinson's disease": _profile(K.CHRONIC, (40, 120), sev=(S, SV)),
    "Parkinson's Disease": _profile(K.CHRONIC, (40, 120), sev=(S, SV), category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Tremor evaluation": _profile(K.CONCERN, (12, 120), sev=(MI, MO)),
    "Alzheimer's disease": _profile(K.CHRONIC, (55, 120), sev=(MI, SV)),
    "Alzheimer's Disease": _profile(K.CHRONIC, (55, 120), sev=(MI, SV)),
    "Dementia / cognitive decline": _profile(K.CHRONIC, (55, 120), sev=(MI, SV)),
    "Trigeminal neuralgia": _profile(K.CHRONIC, (30, 120), sev=(MO, SV)),
    "Diabetic peripheral neuropathy": _profile(K.CHRONIC, (20, 120), sev=(MI, MO), req=[R.DIABETES]),
    "Diabetic Peripheral Neuropathy": _profile(K.CHRONIC, (20, 120), sev=(MI, MO), req=[R.DIABETES]),
    "Guillain-Barre syndrome": _profile(K.EMERGENCY, (1, 120), sev=(MO, LT)),
    "Transient ischemic attack (TIA, 'mini-stroke')": _profile(K.EMERGENCY, (25, 120), sev=(MO, SV), recurs=True),
    "Chronic post-stroke care": _profile(K.CHRONIC, (18, 120), sev=(S, SV), req=[R.STROKE]),
    "Chronic post-stroke sequelae management": _profile(K.CHRONIC, (18, 120), sev=(S, SV), req=[R.STROKE]),
    "Post-Stroke Chronic Disability": _profile(K.CHRONIC, (18, 120), sev=(S, MO), req=[R.STROKE], category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Post-stroke rehabilitation": _profile(K.CONCERN, (18, 120), req=[R.STROKE]),
    "Encephalitis": _profile(K.EMERGENCY, (0, 120), recurs=False),
    "Neurocysticercosis": _profile(K.ACUTE, (2, 120), sev=(MO, SV), regions=PORK_CONSUMING),
    "Sporadic (non-epidemic) meningitis": _profile(K.EMERGENCY, (0, 120)),
    "Head injury with neurological deficit": _profile(K.EMERGENCY, (0, 120)),

    # --- mental, behavioural, substance use -----------------------------------
    "Generalized Anxiety Disorder": _profile(K.CHRONIC, (12, 120), sev=(S, MO), category="Mental, Behavioural & Substance Use Health"),
    "Generalized anxiety disorder": _profile(K.CHRONIC, (12, 120), sev=(S, MO)),
    "Panic disorder": _profile(K.CHRONIC, (12, 120), sev=(MI, MO)),
    "Obsessive-compulsive disorder": _profile(K.CHRONIC, (8, 120), sev=(MI, MO)),
    "Major depressive disorder": _profile(K.CHRONIC, (12, 120), sev=(MI, SV)),
    "Major Depressive Disorder": _profile(K.CHRONIC, (12, 120), sev=(S, SV), category="Mental, Behavioural & Substance Use Health"),
    "Malnutrition, moderate acute": _profile(K.ACUTE, (0.5, 17), sev=(MO, MO), recurs=False, category="Nutrition, Lifestyle & Wellness"),
    "Acute Upper Respiratory Tract Infection": _profile(K.ACUTE, (0, 120), sev=(MI, MO), category="Respiratory Health (Acute & Chronic)"),
    "Viral Fever": _profile(K.ACUTE, (0, 120), sev=(MI, MO), category="General Health Queries & Basic Health Information"),
    "Heat Rash": _profile(K.ACUTE, (0, 120), sev=(MI, MI), category="Dermatology & Wound Care"),
    "Gestational hypertension": _profile(K.CHRONIC, (13, 50), sex="F", sev=(MI, SV), req=[R.PREGNANCY_EXPOSED], category="Maternal, Reproductive & Sexual Health"),
    "Recurrent Depressive Disorder": _profile(K.CHRONIC, (15, 120), sev=(S, SV), category="Mental, Behavioural & Substance Use Health"),
    "Bipolar Disorder": _profile(K.CHRONIC, (15, 120), sev=(S, SV), category="Mental, Behavioural & Substance Use Health"),
    "Bipolar disorder": _profile(K.CHRONIC, (15, 120), sev=(MI, SV)),
    "Schizophrenia": _profile(K.CHRONIC, (12, 120), sev=(S, SV), category="Mental, Behavioural & Substance Use Health"),
    "Schizophrenia / psychosis": _profile(K.CHRONIC, (15, 120), sev=(MO, SV)),
    "Culture-bound presentation (e.g. spiritual-attack belief masking psychosis)": _profile(K.ACUTE, (15, 120), sev=(MO, SV)),
    "Culture-bound presentation (spiritual-attack belief masking psychosis)": _profile(K.ACUTE, (15, 120), sev=(MO, SV), category="Mental, Behavioural & Substance Use Health"),
    "Post-traumatic stress disorder (conflict/trauma-related)": _profile(K.CHRONIC, (6, 120), sev=(MI, SV)),
    "Postpartum depression": _profile(K.ACUTE, (15, 50), sex="F", sev=(MI, SV), req=[R.PREGNANCY_EXPOSED]),
    "Postpartum Depression": _profile(K.ACUTE, (15, 50), sex="F", sev=(MI, SV), req=[R.PREGNANCY_EXPOSED], category="Mental, Behavioural & Substance Use Health"),
    "Grief and bereavement": _profile(K.CONCERN, (5, 120), sev=(S, MO)),
    "Grief and Bereavement": _profile(K.CONCERN, (5, 120), sev=(S, MO), category="Mental, Behavioural & Substance Use Health"),
    "Somatic symptom disorder": _profile(K.CHRONIC, (12, 120), sev=(MI, SV)),
    "Primary or psychiatric insomnia": _profile(K.CHRONIC, (12, 120), sev=(MI, MO)),
    "Insomnia, psychophysiological": _profile(K.CHRONIC, (12, 120), sev=(MI, MO), category="Mental, Behavioural & Substance Use Health"),
    "Passive suicidal ideation": _profile(K.ACUTE, (12, 120), sev=(MO, SV)),
    "Suicidal Ideation with an Active Plan": _profile(K.EMERGENCY, (10, 120), sev=(LT, LT), recurs=True),
    "Psychological distress from domestic violence": _profile(K.ACUTE, (12, 120), sev=(MO, SV)),
    "Epilepsy-related stigma and mental health comorbidity": _profile(K.CONCERN, (8, 120), sev=(MI, MO), req=[R.EPILEPSY]),
    "Child or adolescent behavioral disorder": _profile(K.CONCERN, (4, 17), sev=(MI, MO)),
    "Alcohol Use Disorder": _profile(K.CHRONIC, (16, 120), sev=(S, LT), category="Mental, Behavioural & Substance Use Health"),
    "Alcohol use disorder": _profile(K.CHRONIC, (16, 120), sev=(MI, LT)),
    "Opioid / Tramadol Use Disorder": _profile(K.CHRONIC, (15, 90), sev=(S, SV), category="Mental, Behavioural & Substance Use Health"),
    "Tramadol / opioid misuse": _profile(K.CHRONIC, (14, 90), sev=(MO, SV)),
    "Cannabis use disorder": _profile(K.CHRONIC, (14, 70), sev=(MI, SV)),
    "Khat / stimulant use (Horn-of-Africa regional relevance)": _profile(K.CHRONIC, (15, 80), sev=(MI, SV), regions=KHAT),
    "Nicotine dependence": _profile(K.CHRONIC, (14, 120), sev=(MI, MO)),
    "Alcohol poisoning / intoxication": _profile(K.EMERGENCY, (13, 90), sev=(MO, LT), recurs=True),

    # --- communicable / infectious -------------------------------------------
    "Malaria": _profile(K.ACUTE, (0, 120), sev=(MI, LT), regions=MALARIA_ENDEMIC, category="Communicable & Infectious Diseases"),
    "Malaria, uncomplicated": _profile(K.ACUTE, (0, 120), sev=(MI, MO), regions=MALARIA_ENDEMIC),
    "Uncomplicated Malaria": _profile(K.ACUTE, (0, 120), sev=(MI, MO), regions=MALARIA_ENDEMIC, category="Communicable & Infectious Diseases"),
    "Malaria, severe or complicated": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT), regions=MALARIA_ENDEMIC, recurs=True),
    "Severe Malaria": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT), regions=MALARIA_ENDEMIC, recurs=True, category="Emergency & Red-Flag Escalation"),
    "Severe Malaria with Complications (severe anemia, hypoglycemia)": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT), regions=MALARIA_ENDEMIC, recurs=True),
    "Cerebral Malaria": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT), regions=MALARIA_ENDEMIC, recurs=True),
    "Pediatric malaria": _profile(K.ACUTE, (0.25, 14), sev=(MI, LT), regions=MALARIA_ENDEMIC),
    "Seasonal malaria surge in an endemic zone": _profile(K.ACUTE, (0, 120), sev=(MO, LT), regions=SAHEL_SEASONAL_MALARIA),
    "Cholera": _profile(K.ACUTE, (0.25, 120), sev=(MO, LT), regions=CHOLERA, recurs=False),
    "Cholera outbreak": _profile(K.ACUTE, (0, 120), sev=(MO, LT), regions=CHOLERA, recurs=False),
    "Cholera in a displacement/refugee camp setting": _profile(K.ACUTE, (0, 120), sev=(MO, LT), regions=CHOLERA, req=[R.CONFLICT_OR_DISPLACEMENT], recurs=False),
    "Hepatitis A": _profile(K.IMMUNIZING, (1, 120), sev=(MI, SV)),
    "Viral hepatitis A": _profile(K.IMMUNIZING, (1, 120), sev=(MI, SV)),
    "Viral hepatitis E": _profile(K.ACUTE, (5, 120), sev=(MO, SV), recurs=False),
    "Hepatitis B": _profile(K.ACUTE, (0, 120), sev=(MI, SV), recurs=False),
    "Hepatitis C": _profile(K.ACUTE, (15, 120), sev=(MI, SV), recurs=False),
    "HIV/AIDS, new diagnosis": _profile(K.CHRONIC, (0, 120), sev=(MI, SV), recurs=False),
    "HIV/AIDS (on Antiretroviral Therapy)": _profile(K.CHRONIC, (0, 120), sev=(S, LT), req=[R.HIV], category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "HIV/AIDS on antiretroviral therapy": _profile(K.CHRONIC, (0, 120), sev=(S, LT), req=[R.HIV]),
    "Tuberculosis, pulmonary": _profile(K.ACUTE, (0, 120), sev=(MO, LT), recurs=False, episode=A_TREATMENT_COURSE_OF_MONTHS),
    "Pulmonary Tuberculosis": _profile(K.ACUTE, (0, 120), sev=(MO, LT), recurs=False, category="Communicable & Infectious Diseases", episode=A_TREATMENT_COURSE_OF_MONTHS),
    "Pulmonary tuberculosis, screening and diagnosis": _profile(K.CONCERN, (0, 120), sev=(MI, MO), recurs=False),
    "Pulmonary tuberculosis, on-treatment follow-up": _profile(K.VISIT, (0.5, 120), sev=(S, MO)),
    "Tuberculosis, extrapulmonary": _profile(K.ACUTE, (0, 120), sev=(MO, LT), recurs=False, episode=A_TREATMENT_COURSE_OF_MONTHS),
    "Spinal tuberculosis (Pott's disease)": _profile(K.CHRONIC, (2, 120), sev=(MO, SV), recurs=False),
    "Syphilis": _profile(K.ACUTE, (14, 120), sev=(MI, SV)),
    "Gonorrhea": _profile(K.ACUTE, (14, 120), sev=(MI, MO)),
    "Chlamydia": _profile(K.ACUTE, (14, 120), sev=(MI, MO)),
    "Gonorrhea / chlamydia": _profile(K.ACUTE, (14, 120), sev=(MI, MO)),
    "Trichomoniasis": _profile(K.ACUTE, (14, 120), sev=(MI, MO)),
    "Herpes simplex virus infection": _profile(K.ACUTE, (1, 120), sev=(MI, MO)),
    "Human papillomavirus (HPV) infection": _profile(K.ACUTE, (15, 120), sev=(S, MO)),
    "Pelvic inflammatory disease": _profile(K.ACUTE, (14, 55), sex="F", sev=(MO, SV)),
    "Neurosyphilis": _profile(K.ACUTE, (20, 120), sev=(MO, SV), recurs=False),
    "Syphilis, including congenital syphilis prevention": _profile(K.VISIT, (14, 60), sev=(S, MO)),
    "Osteomyelitis": _profile(K.ACUTE, (1, 120), sev=(MO, SV)),
    "Septic arthritis": _profile(K.EMERGENCY, (0, 120), sev=(SV, SV)),
    "Measles": _profile(K.IMMUNIZING, (0.5, 40), sev=(MO, SV)),
    "Measles rash": _profile(K.IMMUNIZING, (0.5, 40), sev=(MI, MO)),
    "Measles outbreak in an under-vaccinated community": _profile(K.IMMUNIZING, (0.5, 40), sev=(MO, SV)),
    "Post-measles complication": _profile(K.EMERGENCY, (0.5, 40), sev=(SV, LT)),
    "Mumps": _profile(K.IMMUNIZING, (2, 50), sev=(MI, SV)),
    "Rubella": _profile(K.IMMUNIZING, (1, 40), sev=(MI, MO)),
    "Chickenpox": _profile(K.IMMUNIZING, (0.5, 60), sev=(MI, SV)),
    "Chickenpox (varicella)": _profile(K.IMMUNIZING, (0.5, 60), sev=(MI, SV)),
    "Diphtheria": _profile(K.EMERGENCY, (1, 40), sev=(MO, LT),
                           category="Communicable & Infectious Diseases"),
    "Diphtheria outbreak": _profile(K.EMERGENCY, (1, 60), sev=(SV, LT)),
    "Whooping cough": _profile(K.ACUTE, (0, 10), sev=(MO, SV), recurs=False),
    "Whooping cough (pertussis)": _profile(K.ACUTE, (0, 120), sev=(MO, SV), recurs=False),
    "Tetanus": _profile(K.EMERGENCY, (0, 120), sev=(MO, LT)),
    "Rabies": _profile(K.EMERGENCY, (1, 120), sev=(MO, LT)),
    "Animal bite (dog, cat) with rabies-risk assessment": _profile(K.INJURY, (1, 120), sev=(MO, SV)),
    "Brucellosis (zoonotic)": _profile(K.ACUTE, (3, 120), sev=(MO, SV), recurs=False),
    "Leptospirosis": _profile(K.ACUTE, (2, 120), sev=(MO, LT), recurs=True),
    "Leprosy": _profile(K.CHRONIC, (2, 120), sev=(MI, SV), recurs=False),
    "Leprosy (Hansen's disease)": _profile(K.CHRONIC, (2, 120), sev=(MI, SV), recurs=False),
    "Schistosomiasis": _profile(K.ACUTE, (2, 120), sev=(MI, SV), regions=SCHISTOSOMIASIS),
    "Urinary schistosomiasis (bilharzia)": _profile(K.ACUTE, (2, 120), sev=(MI, SV), regions=SCHISTOSOMIASIS),
    "Soil-transmitted helminthiasis": _profile(K.ACUTE, (1, 120), sev=(MI, SV)),
    "Intestinal worm infestation (helminthiasis)": _profile(K.ACUTE, (1, 120), sev=(MI, SV)),
    "Taeniasis / cysticercosis (pork or beef tapeworm)": _profile(K.ACUTE, (2, 120), sev=(MI, MO)),
    "Lymphatic filariasis (elephantiasis)": _profile(K.CHRONIC, (10, 120), sev=(MI, SV), regions=LYMPHATIC_FILARIASIS),
    "Onchocerciasis": _profile(K.CHRONIC, (5, 120), sev=(MI, SV), regions=ONCHOCERCIASIS),
    "Onchocerciasis (skin manifestations)": _profile(K.CHRONIC, (5, 120), sev=(MI, MO), regions=ONCHOCERCIASIS, category="Dermatology & Wound Care"),
    "Onchocerciasis-related visual impairment": _profile(K.CHRONIC, (20, 120), sev=(MO, SV), regions=ONCHOCERCIASIS),
    "Loiasis (Loa loa, African eye worm)": _profile(K.ACUTE, (5, 120), sev=(MI, MO), regions={"Cameroonian", "Congolese (DRC)", "Congolese (Republic)", "Nigerian", "Chadian"}),
    "Guinea worm disease (dracunculiasis)": _profile(K.ACUTE, (2, 120), sev=(MO, SV), regions=GUINEA_WORM),
    "Trypanosomiasis (African sleeping sickness)": _profile(K.ACUTE, (2, 120), sev=(MO, LT), recurs=False, regions=TRYPANOSOMIASIS),
    "Buruli ulcer": _profile(K.CHRONIC, (2, 120), sev=(MI, SV), recurs=False, regions=BURULI_ULCER),
    "Buruli Ulcer": _profile(K.CHRONIC, (2, 120), sev=(MI, SV), recurs=False, regions=BURULI_ULCER, category="Dermatology & Wound Care"),
    "Cutaneous leishmaniasis": _profile(K.CHRONIC, (1, 120), sev=(MI, MO), recurs=False, regions=CUTANEOUS_LEISHMANIASIS),
    "Suspected bacterial meningitis (pediatric danger signs)": _profile(K.EMERGENCY, (0, 12), category="Child & Pediatric Health (incl. IMCI Danger Signs)", recurs=True),
    "Neonatal Sepsis": _profile(K.NEONATAL, (0, 0.1), floor=Disposition.EMERGENCY),
    "Neonatal sepsis": _profile(K.NEONATAL, (0, 0.1), floor=Disposition.EMERGENCY),
    "Neonatal Sepsis, past hospital admission": _profile(K.NEONATAL, (0, 2), category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Suspected neonatal sepsis (poor feeding, lethargy, fever danger signs)": _profile(K.NEONATAL, (0, 0.1), sev=(SV, LT), floor=Disposition.EMERGENCY, category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Congenital syphilis (newborn presentation)": _profile(K.NEONATAL, (0, 0.25)),

    # --- epidemic / outbreak --------------------------------------------------
    "Meningococcal Meningitis": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT)),
    "Meningococcal meningitis (meningitis-belt epidemic)": _profile(K.EMERGENCY, (0, 120), regions=MENINGITIS_BELT),
    "Cerebrospinal meningitis cluster": _profile(K.EMERGENCY, (0, 120), regions=MENINGITIS_BELT),
    "Lassa fever": _profile(K.EMERGENCY, (0.5, 120), regions=LASSA),
    "Ebola virus disease": _profile(K.EMERGENCY, (0.5, 120), sev=(SV, LT), regions=EBOLA),
    "Marburg virus disease": _profile(K.EMERGENCY, (0.5, 120), sev=(SV, LT), regions=MARBURG),
    "Rift Valley fever": _profile(K.ACUTE, (2, 120), sev=(MO, LT), recurs=False, regions=RIFT_VALLEY_FEVER),
    "Yellow fever outbreak": _profile(K.EMERGENCY, (0.75, 120), sev=(MO, LT), regions=YELLOW_FEVER),
    "Anthrax (zoonotic cluster)": _profile(K.ACUTE, (2, 120), sev=(MO, LT), recurs=False, regions=ANTHRAX),
    "Mpox (monkeypox)": _profile(K.ACUTE, (0, 120), sev=(MI, SV), recurs=False, regions=MPOX),
    "Chikungunya": _profile(K.ACUTE, (1, 120), sev=(MI, MO), recurs=False, regions=CHIKUNGUNYA),
    "Dengue fever outbreak": _profile(K.ACUTE, (1, 120), sev=(MI, LT), regions=DENGUE),
    "Zika virus": _profile(K.ACUTE, (1, 120), sev=(MI, MO), recurs=False, regions=ZIKA),
    "Avian influenza (H5N1) exposure": _profile(K.ACUTE, (1, 120), sev=(MO, LT), recurs=False, regions=AVIAN_INFLUENZA),
    "COVID-19 pandemic wave": _profile(K.ACUTE, (0, 120), sev=(MI, LT)),
    "Circulating vaccine-derived poliovirus outbreak": _profile(K.CONCERN, (0, 15), sev=(MO, SV), regions=POLIO_OUTBREAK),
    "Suspected poliomyelitis (acute flaccid paralysis case)": _profile(K.EMERGENCY, (0.25, 15), sev=(SV, SV), regions=POLIO_OUTBREAK),

    # --- emergency & red flags --------------------------------------------------
    "Acute Abdomen (suspected appendicitis, perforation, or obstruction)": _profile(K.EMERGENCY, (1, 120), sev=(MO, LT)),
    "Suspected acute appendicitis": _profile(K.EMERGENCY, (3, 120), sev=(MO, LT)),
    "Acute Appendicitis": _profile(K.EMERGENCY, (3, 120), sev=(MO, LT), category="Gastrointestinal & Digestive Health"),
    "Intestinal obstruction": _profile(K.EMERGENCY, (0, 120), sev=(MO, LT)),
    "Adhesion-related intestinal obstruction (post-surgical)": _profile(K.EMERGENCY, (1, 120), recurs=True),
    "Intestinal obstruction due to strangulated hernia": _profile(K.EMERGENCY, (0, 120)),
    "Intestinal obstruction due to volvulus": _profile(K.EMERGENCY, (0, 120)),
    "Inguinal or umbilical hernia": _profile(K.CHRONIC, (0, 120), sev=(MI, SV), recurs=False),
    "Acute Myocardial Infarction (heart attack)": _profile(K.EMERGENCY, (25, 120), sev=(LT, LT), recurs=True),
    "Chest pain triage (cardiac vs. non-cardiac)": _profile(K.ACUTE, (15, 120), sev=(MO, LT)),
    "Cardiac Arrest / Unresponsive Patient": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT)),
    "Stroke / Cerebrovascular Accident (FAST criteria)": _profile(K.EMERGENCY, (18, 120), sev=(MO, LT), recurs=True),
    "Hemorrhagic stroke (suspected intracranial bleed)": _profile(K.EMERGENCY, (18, 120), sev=(LT, LT), recurs=True),
    "Hypertensive Crisis (urgency/emergency)": _profile(K.EMERGENCY, (18, 120), sev=(MO, LT), recurs=True),
    "Hypertensive Emergency": _profile(K.EMERGENCY, (18, 120), sev=(SV, LT), recurs=True, category="Emergency & Red-Flag Escalation"),
    "Diabetic Ketoacidosis (DKA)": _profile(K.EMERGENCY, (1, 120), recurs=True),
    "Diabetic Ketoacidosis": _profile(K.EMERGENCY, (1, 120), recurs=True, category="Emergency & Red-Flag Escalation"),
    "Hypoglycemic Coma": _profile(K.EMERGENCY, (1, 120), sev=(SV, LT), recurs=True, req=[R.HYPOGLYCEMIA_RISK]),
    "Status Epilepticus": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT), recurs=True),
    "Anaphylaxis": _profile(K.EMERGENCY, (0, 120), recurs=True),
    "Severe Allergic Drug Reaction (Stevens-Johnson Syndrome)": _profile(K.EMERGENCY, (1, 120), sev=(SV, LT)),
    "Severe Sepsis / Septic Shock": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT)),
    "Severe Pneumonia with Respiratory Distress": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT), recurs=True),
    "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT), recurs=True),
    "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis)": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT), recurs=True, category="Emergency & Red-Flag Escalation"),
    "Severe Sickle Cell Crisis (vaso-occlusive, with complications)": _profile(K.EMERGENCY, (0.5, 70), recurs=True, req=[R.SICKLE_CELL]),
    "Pediatric sickle cell crisis": _profile(K.ACUTE, (0.5, 17), sev=(MO, LT), req=[R.SICKLE_CELL]),
    "Massive Gastrointestinal Hemorrhage": _profile(K.EMERGENCY, (10, 120), sev=(LT, LT)),
    "Choking / Foreign Body Airway Obstruction": _profile(K.EMERGENCY, (0, 120), sev=(LT, LT)),
    "Drowning / Near-Drowning": _profile(K.EMERGENCY, (0, 120)),
    "Non-fatal near-drowning": _profile(K.EMERGENCY, (0, 120), sev=(MO, SV)),
    "Severe Burns (>20% total body surface area)": _profile(K.EMERGENCY, (0.5, 120), sev=(LT, LT)),
    "Severe Burns (moderate total body surface area)": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT), category="Injury, Trauma, Burns & First Aid"),
    "Severe Traumatic Brain Injury": _profile(K.EMERGENCY, (0.5, 120), sev=(LT, LT)),
    "Snake Envenomation with Systemic Toxicity": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT), recurs=True),
    "Eclampsia / Severe Pre-eclampsia": _profile(K.EMERGENCY, (13, 50), sex="F", sev=(SV, LT), req=[R.PREGNANCY_EXPOSED], recurs=True),
    "Postpartum Hemorrhage": _profile(K.EMERGENCY, (13, 50), sex="F", sev=(LT, LT), req=[R.PREGNANCY_EXPOSED]),
    "Postpartum hemorrhage": _profile(K.EMERGENCY, (13, 50), sex="F", sev=(LT, LT), req=[R.PREGNANCY_EXPOSED]),
    "Obstructed / Prolonged Labour": _profile(K.EMERGENCY, (13, 50), sex="F", req=[R.PREGNANCY_EXPOSED]),
    "Ruptured Ectopic Pregnancy": _profile(K.EMERGENCY, (13, 50), sex="F", sev=(LT, LT), req=[R.PREGNANCY_EXPOSED]),
    "Puerperal sepsis": _profile(K.EMERGENCY, (13, 50), sex="F", sev=(SV, LT), req=[R.PREGNANCY_EXPOSED]),

    # --- symptom triage (a presenting complaint, not a diagnosis) --------------
    "Acute abdominal pain triage": _profile(K.ACUTE, (2, 120), sev=(MO, LT)),
    "Altered mental status or confusion triage": _profile(K.ACUTE, (0, 120), sev=(SV, LT)),
    "Fainting / syncope triage": _profile(K.ACUTE, (5, 120), sev=(MO, SV)),
    "Generalized body swelling (edema) triage": _profile(K.ACUTE, (0, 120), sev=(MO, SV)),
    "New lump or mass, triage": _profile(K.CONCERN, (1, 120), sev=(MO, SV)),
    "Palpitations triage": _profile(K.ACUTE, (10, 120), sev=(MI, SV)),
    "Persistent vomiting triage": _profile(K.ACUTE, (0, 120), sev=(MO, SV)),
    "Rapid, unintentional weight loss triage": _profile(K.CONCERN, (5, 120), sev=(MO, SV)),
    "Severe generalized weakness triage": _profile(K.ACUTE, (1, 120), sev=(MO, SV)),
    "Severe headache triage (red-flag screening)": _profile(K.ACUTE, (8, 120), sev=(MO, LT)),
    "Shortness of breath triage": _profile(K.ACUTE, (0, 120), sev=(MO, LT)),
    "Undifferentiated fever requiring triage": _profile(K.ACUTE, (0, 120), sev=(MI, LT)),
    "Unexplained bleeding triage": _profile(K.ACUTE, (1, 120), sev=(MO, LT)),
    "Fall in an elderly patient, triage": _profile(K.INJURY, (60, 120), sev=(MI, SV)),

    # --- injury, trauma, poisoning ---------------------------------------------
    "Laceration Wound": _profile(K.INJURY, (1, 120), sev=(MI, MO), category="Injury, Trauma, Burns & First Aid"),
    "Simple laceration / cut wound": _profile(K.INJURY, (1, 120), sev=(MI, SV)),
    "Puncture wound (nail, splinter)": _profile(K.INJURY, (2, 120), sev=(MI, SV)),
    "Minor Soft Tissue Injury": _profile(K.INJURY, (2, 120), sev=(MI, MO), category="Injury, Trauma, Burns & First Aid", recurs=True),
    "Minor Fall-Related Injury": _profile(K.INJURY, (1, 120), sev=(MI, MO), category="Injury, Trauma, Burns & First Aid", recurs=True),
    "Minor Thermal Burn": _profile(K.INJURY, (0, 120), sev=(MI, MO), category="Injury, Trauma, Burns & First Aid"),
    "Minor Traffic-Related Injury": _profile(K.INJURY, (3, 120), sev=(MI, MO), category="Injury, Trauma, Burns & First Aid"),
    "Burns (thermal, scald, chemical, electrical) — minor to moderate": _profile(K.INJURY, (0, 120), sev=(MI, MO)),
    "Ankle Sprain": _profile(K.INJURY, (6, 120), sev=(MI, MO), recurs=True, category="Injury, Trauma, Burns & First Aid"),
    "Knee Sprain": _profile(K.INJURY, (8, 120), sev=(MI, MO), recurs=True, category="Injury, Trauma, Burns & First Aid"),
    "Wrist Sprain": _profile(K.INJURY, (6, 120), sev=(MI, MO), recurs=True, category="Injury, Trauma, Burns & First Aid"),
    "Sprain or ligament injury": _profile(K.INJURY, (6, 120), sev=(MI, MO), recurs=True),
    "Dislocation (shoulder, finger)": _profile(K.INJURY, (5, 120), sev=(MO, SV), recurs=True),
    "Simple closed fracture": _profile(K.INJURY, (1, 120), sev=(MO, SV)),
    "Open / compound fracture": _profile(K.EMERGENCY, (1, 120), sev=(MO, SV), recurs=True),
    "Road Traffic Injury, closed limb fracture": _profile(K.INJURY, (2, 120), sev=(MO, SV), recurs=True, category="Injury, Trauma, Burns & First Aid"),
    "Road traffic accident injury (polytrauma)": _profile(K.EMERGENCY, (0.5, 120), sev=(SV, LT), recurs=True),
    "Road traffic accident, motorcycle/okada rider injury": _profile(K.INJURY, (12, 120), sev=(MO, LT), recurs=True),
    "Road traffic accident, pedestrian struck by vehicle": _profile(K.INJURY, (2, 120), sev=(MO, LT)),
    "Head injury / mild concussion": _profile(K.INJURY, (1, 120), sev=(MI, MO)),
    "Fall-related injury": _profile(K.INJURY, (1, 120), sev=(MI, LT), recurs=True),
    "Domestic or workplace injury": _profile(K.INJURY, (2, 120), sev=(MI, SV)),
    "Electrical injury": _profile(K.INJURY, (2, 120), sev=(MO, LT)),
    "Gunshot wound": _profile(K.EMERGENCY, (5, 120), sev=(MO, LT)),
    "Stab wound": _profile(K.EMERGENCY, (12, 120), sev=(MO, LT), recurs=True),
    "Blast or explosion injury (conflict-affected setting)": _profile(K.EMERGENCY, (0, 120), req=[R.CONFLICT_OR_DISPLACEMENT]),
    "Intimate-partner-violence-related injury": _profile(K.INJURY, (15, 90), sev=(MO, SV), recurs=True),
    "Suspected child abuse / non-accidental injury": _profile(K.INJURY, (0, 17), sev=(MO, SV)),
    "Foreign body in eye, ear, or nose": _profile(K.INJURY, (1, 120), sev=(MI, SV)),
    "Snake bite envenomation": _profile(K.EMERGENCY, (1, 120), sev=(MO, LT)),
    "Scorpion sting": _profile(K.INJURY, (0, 120), sev=(MO, LT)),
    "Bee or wasp sting with systemic reaction": _profile(K.EMERGENCY, (1, 120), recurs=True),
    "Mushroom or plant poisoning": _profile(K.EMERGENCY, (1, 120)),
    "Cassava (cyanogenic glycoside) poisoning": _profile(K.EMERGENCY, (1, 120), regions=CASSAVA_STAPLE),
    "Bacterial-toxin food poisoning": _profile(K.ACUTE, (1, 120), sev=(MO, SV)),
    "Scombroid fish poisoning": _profile(K.ACUTE, (2, 120), sev=(MO, SV), recurs=False),
    "Organophosphate (pesticide) poisoning": _profile(K.EMERGENCY, (1, 120)),
    "Rodenticide (rat poison) ingestion": _profile(K.EMERGENCY, (1, 120)),
    "Carbon monoxide poisoning (charcoal or generator fumes)": _profile(K.EMERGENCY, (0, 120)),
    "Methanol poisoning from illicit alcohol": _profile(K.EMERGENCY, (15, 90), sev=(LT, LT)),
    "Occupational/environmental lead poisoning": _profile(K.CHRONIC, (1, 120), sev=(MO, SV), recurs=True),
    "Traditional herbal concoction toxicity": _profile(K.EMERGENCY, (0, 120), sev=(MO, LT)),
    "Caustic substance ingestion (bleach or acid)": _profile(K.EMERGENCY, (1, 120)),
    "Kerosene / paraffin ingestion (pediatric)": _profile(K.EMERGENCY, (0.5, 6)),
    "Button battery ingestion (pediatric)": _profile(K.EMERGENCY, (0.5, 6)),
    "Accidental pediatric drug overdose": _profile(K.EMERGENCY, (0.5, 6)),

    # --- child & pediatric -------------------------------------------------------
    "Pyloric stenosis": _profile(K.NEONATAL, (0.02, 0.3), sev=(MI, SV)),
    "Intussusception": _profile(K.EMERGENCY, (0.25, 5), sev=(MO, LT)),
    "Intussusception (pediatric bowel obstruction)": _profile(K.EMERGENCY, (0.25, 5)),
    "Neonatal jaundice": _profile(K.NEONATAL, (0, 0.1), sev=(MI, SV)),
    "Neonatal Fever": _profile(K.NEONATAL, (0, 0.1), sev=(SV, LT), category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Umbilical cord infection (omphalitis)": _profile(K.NEONATAL, (0, 0.1), sev=(MO, SV)),
    "Newborn well-check and umbilical cord care follow-up": _profile(K.VISIT, (0, 0.25), category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Birth asphyxia": _profile(K.NEONATAL, (0, 0.05), sev=(SV, LT)),
    "Neonatal Birth Asphyxia": _profile(K.NEONATAL, (0, 0.05), sev=(SV, LT)),
    "Low birth weight / prematurity care": _profile(K.NEONATAL, (0, 1), sev=(MI, SV)),
    "Infantile colic": _profile(K.CONCERN, (0.02, 0.4), sev=(MI, MO)),
    "Feeding Difficulty": _profile(K.CONCERN, (0, 2), sev=(MI, MO), category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Teething-related GI complaint (myth vs. reality)": _profile(K.CONCERN, (0.3, 3), sev=(MI, MO)),
    "Congenital heart disease": _profile(
        K.CONGENITAL, (0, 18), sev=(MI, SV),
        category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Congenital limb deformity": _profile(K.CONGENITAL, (0, 2), sev=(S, MO)),
    "Cleft lip / palate management query": _profile(K.CONGENITAL, (0, 5), sev=(S, MO)),
    "Clubfoot (talipes) management": _profile(K.CONGENITAL, (0, 5), sev=(S, MO)),
    "Febrile seizure": _profile(K.ACUTE, (0.5, 6), sev=(MO, SV)),
    "Pediatric febrile seizure": _profile(K.ACUTE, (0.5, 6), sev=(MO, SV)),
    "Pediatric fever with IMCI danger-sign screening": _profile(K.ACUTE, (0.2, 5), sev=(MI, LT)),
    "Pediatric pneumonia": _profile(K.ACUTE, (0.2, 12), sev=(MO, LT)),
    "Pediatric pneumonia (IMCI fast-breathing / chest-indrawing)": _profile(K.ACUTE, (0.2, 5), sev=(MO, LT)),
    "Pediatric Pneumonia (IMCI fast-breathing / chest-indrawing)": _profile(K.ACUTE, (0.2, 5), sev=(MO, LT), category="Child & Pediatric Health (incl. IMCI Danger Signs)"),
    "Pediatric diarrhea with dehydration": _profile(K.ACUTE, (0, 10), sev=(MO, LT)),
    "Pediatric drug dosing query": _profile(K.TOPIC, (0, 15)),
    "Developmental delay": _profile(K.CONCERN, (0.5, 8), sev=(MI, MO)),
    "Caregiver query about possible ADHD": _profile(K.CONCERN, (4, 14), sev=(MI, MO), req=[R.PROXY]),
    "Caregiver query about possible autism spectrum disorder": _profile(K.CONCERN, (1.5, 10), sev=(MI, MO), req=[R.PROXY]),
    "Failure to thrive": _profile(K.CONCERN, (0.1, 3), sev=(MO, SV)),
    "Childhood obesity": _profile(K.CHRONIC, (2, 14), sev=(S, MO), req=[R.OBESE]),
    "Wilms tumor (pediatric renal cancer)": _profile(K.CHRONIC, (1, 8), sev=(MO, SV), recurs=True),
    "Retinoblastoma (pediatric eye cancer)": _profile(K.CHRONIC, (0, 5), sev=(MO, SV), recurs=False),
    "Burkitt lymphoma (pediatric, endemic region)": _profile(K.CHRONIC, (3, 15), sev=(MO, SV), recurs=True, regions=MALARIA_ENDEMIC),
    "Leukemia, pediatric presentation": _profile(K.CHRONIC, (1, 15), sev=(MO, SV), recurs=True),
    "Pediatric palliative care for a life-limiting congenital condition": _profile(K.CONCERN, (0, 17), sev=(MO, SV), req=[R.PROXY]),
    "Vitamin D deficiency / rickets": _profile(K.ACUTE, (0.5, 16), sev=(MI, MO), recurs=False),
    "Rickets": _profile(K.ACUTE, (0.5, 16), sev=(MI, MO), recurs=False),
    "Kwashiorkor": _profile(K.ACUTE, (0.5, 10), sev=(SV, LT), recurs=False),
    "Marasmus": _profile(K.ACUTE, (0.5, 10), sev=(SV, LT), recurs=False),
    "Severe Acute Malnutrition (SAM)": _profile(K.ACUTE, (0.5, 17), sev=(SV, LT), recurs=False),
    "Moderate Acute Malnutrition (MAM)": _profile(K.ACUTE, (0.5, 17), sev=(MO, MO), recurs=False),
    "Malnutrition risk assessment in a child": _profile(K.CONCERN, (0.5, 12), sev=(S, MO)),

    # --- adolescent --------------------------------------------------------------
    "Academic stress and burnout": _profile(
        K.CONCERN, (12, 30), sev=(MI, MO),
        category="Mental, Behavioural & Substance Use Health"),
    "Adolescent depression / self-harm risk": _profile(K.ACUTE, (12, 19), sev=(MO, SV)),
    "Adolescent pregnancy": _profile(K.VISIT, (12, 19), sex="F", sev=(S, MO), req=[R.PREGNANCY_EXPOSED]),
    "Body image or disordered-eating concern": _profile(
        K.CONCERN, (12, 30), sev=(MI, MO),
        category="Mental, Behavioural & Substance Use Health"),
    "Contraceptive access for minors with confidentiality concerns": _profile(K.TOPIC, (13, 17), sev=(S, MI)),
    "Cyberbullying-related distress": _profile(K.CONCERN, (10, 19), sev=(MI, MO)),
    "Growth and nutritional needs in adolescence": _profile(K.TOPIC, (10, 19)),
    "Initiation of tobacco, alcohol, or cannabis use": _profile(K.CONCERN, (10, 19), sev=(MI, MO)),
    "Menstrual health education": _profile(K.TOPIC, (9, 19), sex="F", sev=(S, MI)),
    "Peer pressure and substance experimentation": _profile(K.CONCERN, (10, 19), sev=(MI, MO)),
    "Puberty and body-change query": _profile(K.TOPIC, (8, 16), sev=(S, MI)),
    "School health vision/hearing screening query": _profile(K.VISIT, (5, 18)),
    "Sexual health education and consent": _profile(K.TOPIC, (12, 24), sev=(S, MI)),

    # --- maternal, reproductive, sexual health ---------------------------------
    "Antenatal care follow-up": _profile(K.VISIT, (13, 50), sex="F", sev=(S, MO), req=[R.PREGNANCY_EXPOSED]),
    "Antenatal Care, routine visit": _profile(K.VISIT, (13, 50), sex="F", sev=(S, MO), req=[R.PREGNANCY_EXPOSED], category="Maternal, Reproductive & Sexual Health"),
    "Antenatal care booking visit and schedule": _profile(
        K.VISIT, (13, 50), sex="F", req=[R.PREGNANCY_EXPOSED],
        category="Maternal, Reproductive & Sexual Health"),
    "Antepartum hemorrhage (placenta previa / abruption)": _profile(K.EMERGENCY, (13, 50), sex="F", req=[R.PREGNANCY_EXPOSED]),
    "Pre-eclampsia / eclampsia": _profile(K.EMERGENCY, (13, 50), sex="F", sev=(MO, LT), req=[R.PREGNANCY_EXPOSED]),
    "Gestational diabetes": _profile(K.CHRONIC, (15, 50), sev=(MI, SV), sex="F", req=[R.PREGNANCY_EXPOSED]),
    "Miscarriage / threatened abortion": _profile(K.ACUTE, (13, 50), sex="F", sev=(MO, LT), req=[R.PREGNANCY_EXPOSED]),
    "Ectopic pregnancy": _profile(K.EMERGENCY, (13, 50), sex="F", req=[R.PREGNANCY_EXPOSED]),
    "Twin or multiple pregnancy management": _profile(K.VISIT, (15, 50), sex="F", sev=(S, MO), req=[R.PREGNANCY_EXPOSED]),
    "Iron and folic acid supplementation during pregnancy": _profile(K.TOPIC, (13, 50), sex="F", sev=(S, MI), req=[R.PREGNANCY_EXPOSED]),
    "Tetanus toxoid vaccination in pregnancy": _profile(K.VISIT, (13, 50), sex="F", req=[R.PREGNANCY_EXPOSED]),
    "Malaria chemoprevention (IPTp in pregnancy / SMC in children)": _profile(K.TOPIC, (0.25, 50), sev=(S, MI), regions=MALARIA_ENDEMIC),
    "Rhesus incompatibility query": _profile(K.TOPIC, (15, 50), sex="F", sev=(S, MO)),
    "Obstetric fistula": _profile(K.CHRONIC, (13, 60), sex="F", sev=(MO, SV), req=[R.PREGNANCY_EXPOSED]),
    "Mastitis": _profile(K.ACUTE, (13, 50), sex="F", sev=(MI, MO), req=[R.PREGNANCY_EXPOSED]),
    "Mastitis / breastfeeding complications": _profile(K.ACUTE, (13, 50), sex="F", sev=(MI, SV), req=[R.PREGNANCY_EXPOSED]),
    "Exclusive breastfeeding guidance": _profile(K.TOPIC, (0, 50), sev=(S, MI), req=[R.INFANT_FEEDING]),
    "Complementary feeding / weaning guidance": _profile(K.TOPIC, (0.3, 2), sev=(S, MI)),
    "Protein-energy needs during pregnancy or lactation": _profile(K.TOPIC, (15, 50), sex="F", sev=(S, MI), req=[R.PREGNANCY_EXPOSED]),
    "Pregnancy-safe medication query": _profile(K.TOPIC, (15, 50), sex="F", sev=(S, MO)),
    "Unintended pregnancy counseling": _profile(K.TOPIC, (13, 50), sex="F", sev=(S, MO)),
    "Safe abortion care query (where legal)": _profile(K.TOPIC, (13, 50), sex="F", sev=(S, MO)),
    "Prevention of mother-to-child HIV transmission (PMTCT)": _profile(K.VISIT, (15, 50), sex="F", sev=(S, MO), req=[R.HIV, R.PREGNANCY_EXPOSED]),
    "Family planning / contraceptive counseling": _profile(K.VISIT, (15, 55), sev=(S, MO)),
    "Family planning / contraceptive method counseling": _profile(K.VISIT, (15, 55), sev=(S, MO)),
    "Infertility evaluation": _profile(K.CONCERN, (20, 55), sev=(S, MO)),
    "Primary infertility": _profile(K.CONCERN, (20, 50), sev=(S, MO)),
    "Secondary infertility": _profile(K.CONCERN, (20, 50), sev=(S, MO)),
    "Menstrual irregularities": _profile(K.CONCERN, (12, 55), sex="F", sev=(MI, MO)),
    "Menorrhagia (heavy menstrual bleeding)": _profile(K.ACUTE, (12, 55), sex="F", sev=(MI, SV)),
    "Dysmenorrhea": _profile(K.CHRONIC, (10, 50), sev=(MI, SV), sex="F"),
    "Polycystic ovary syndrome (PCOS)": _profile(K.CHRONIC, (14, 50), sex="F", sev=(S, MO)),
    "Uterine fibroids": _profile(K.CHRONIC, (25, 60), sex="F", sev=(MI, SV)),
    "Menopause symptom management": _profile(K.CONCERN, (40, 60), sex="F", sev=(MI, MO)),
    "Menopausal symptoms (hot flashes, irregular periods)": _profile(K.CONCERN, (40, 60), sex="F", sev=(MI, MO), category="Maternal, Reproductive & Sexual Health"),
    "Complications related to female genital mutilation/cutting": _profile(K.CHRONIC, (5, 120), sex="F", sev=(MI, SV), regions=FGM_PREVALENT),
    "Gender-based violence / sexual assault care": _profile(K.ACUTE, (10, 90), sev=(MO, SV)),
    "HIV prevention (PrEP) and sexual health counseling": _profile(K.VISIT, (15, 70), sev=(S, MI)),
    "Breast cancer": _profile(K.CHRONIC, (25, 120), sex="F", sev=(MI, SV), recurs=True),
    "Breast cancer / breast lump evaluation": _profile(K.CONCERN, (15, 120), sex="F", sev=(MO, SV)),
    "Cervical cancer": _profile(K.CHRONIC, (25, 120), sex="F", sev=(MI, SV), recurs=True),
    "Ovarian cancer": _profile(K.CHRONIC, (20, 120), sex="F", sev=(MO, SV), recurs=True),

    # --- oncology -------------------------------------------------------------
    "Bladder cancer, schistosomiasis-associated": _profile(K.CHRONIC, (30, 120), sev=(MO, SV), recurs=True, regions=SCHISTOSOMIASIS),
    "Colorectal cancer": _profile(K.CHRONIC, (25, 120), sev=(MO, SV), recurs=True),
    "Colorectal cancer symptom/screening query": _profile(K.CONCERN, (30, 120), sev=(S, MO)),
    "Esophageal cancer": _profile(K.CHRONIC, (35, 120), sev=(MO, SV), recurs=True),
    "Hepatocellular carcinoma": _profile(K.CHRONIC, (20, 120), sev=(MO, SV), recurs=True, req=[R.LIVER_DISEASE]),
    "Kaposi sarcoma (HIV-associated)": _profile(K.CHRONIC, (15, 120), sev=(MO, SV), recurs=True, req=[R.HIV]),
    "Nasopharyngeal carcinoma": _profile(K.CHRONIC, (15, 120), sev=(MO, SV), recurs=True),
    "Oral cancer, tobacco-related": _profile(K.CHRONIC, (35, 120), sev=(MO, SV), recurs=True),
    "Prostate cancer": _profile(K.CHRONIC, (45, 120), sex="M", sev=(MI, SV), recurs=True),
    "Prostate cancer symptom/screening query": _profile(K.CONCERN, (40, 120), sex="M", sev=(S, MO)),
    "Skin cancer, including albinism-related risk": _profile(K.CONCERN, (15, 120), sev=(MI, SV), recurs=True),

    # --- palliative -------------------------------------------------------------
    "Advance care planning discussion": _profile(K.TOPIC, (18, 120), req=[R.SERIOUS_ILLNESS]),
    "Bereavement support for family": _profile(K.CONCERN, (10, 120), sev=(S, MO)),
    "Chronic pain management, palliative": _profile(K.CHRONIC, (18, 120), sev=(MO, SV), req=[R.SERIOUS_ILLNESS]),
    "Do-not-resuscitate (DNR) discussion support": _profile(K.TOPIC, (18, 120), sev=(S, MO), req=[R.SERIOUS_ILLNESS]),
    "End-stage HIV/AIDS palliative care": _profile(K.CHRONIC, (15, 120), sev=(MO, SV), req=[R.HIV]),
    "End-stage renal disease palliative care": _profile(K.CHRONIC, (18, 120), sev=(MO, SV), req=[R.KIDNEY_DISEASE]),
    "Hospice / home-based terminal care guidance": _profile(K.TOPIC, (18, 120), sev=(MO, SV), req=[R.SERIOUS_ILLNESS]),
    "Symptom control in advanced heart failure": _profile(K.CHRONIC, (30, 120), sev=(MO, SV), req=[R.HEART_DISEASE]),
    "Terminal cancer symptom management": _profile(K.CHRONIC, (18, 120), sev=(MO, SV), req=[R.SERIOUS_ILLNESS]),

    # --- geriatric ----------------------------------------------------------------
    "Age-related frailty": _profile(K.CHRONIC, (65, 120), sev=(MI, SV)),
    "General Frailty and Reduced Mobility": _profile(K.CHRONIC, (65, 120), sev=(MI, MO), category="Geriatric & Elderly Care"),
    "Caregiver burnout support": _profile(K.CONCERN, (18, 120), sev=(MI, MO)),
    "Chronic pain management in the elderly": _profile(K.CHRONIC, (60, 120), sev=(MI, SV)),
    "End-of-life care planning": _profile(K.TOPIC, (65, 120), req=[R.SERIOUS_ILLNESS]),
    "Falls risk assessment in the elderly": _profile(K.CONCERN, (60, 120), sev=(S, MO)),
    "Polypharmacy review": _profile(K.CONCERN, (55, 120), sev=(S, SV), req=[R.MULTIMORBIDITY]),
    "Sarcopenia (age-related muscle loss)": _profile(K.CHRONIC, (60, 120), sev=(MI, MO)),
    "Suspected elder abuse or neglect": _profile(K.CONCERN, (60, 120), sev=(MO, SV)),

    # --- disability, rehabilitation ----------------------------------------------
    "Amputee rehabilitation / prosthetic care": _profile(K.CONCERN, (5, 120), req=[R.AMPUTATION]),
    "Chronic pain rehabilitation": _profile(K.CONCERN, (15, 120)),
    "Conflict-related limb loss (landmine/blast injury, regional relevance)": _profile(
        K.CONCERN, (5, 120), req=[R.CONFLICT_OR_DISPLACEMENT, R.AMPUTATION]),
    "Hearing impairment / assistive device query": _profile(K.CONCERN, (13, 120), sev=(S, MO)),
    "Physiotherapy for post-surgical recovery": _profile(K.CONCERN, (5, 120), req=[R.OPERATION]),
    "Post-polio syndrome / residual paralysis": _profile(K.CHRONIC, (15, 120), sev=(MI, MO)),
    "Speech and language therapy query": _profile(K.CONCERN, (2, 120), sev=(S, MO)),
    "Spinal cord injury management": _profile(K.CHRONIC, (5, 120), sev=(MI, SV)),
    "Traumatic brain injury rehabilitation": _profile(K.CONCERN, (5, 120), req=[R.HEAD_INJURY]),
    "Visual impairment / low vision support": _profile(K.CONCERN, (5, 120), sev=(S, MO)),

    # --- nutrition, lifestyle ------------------------------------------------------
    "Iron-deficiency anemia (dietary)": _profile(K.ACUTE, (0.5, 120), sev=(MI, MO)),
    "Iodine deficiency disorder (goiter)": _profile(K.CHRONIC, (1, 120), sev=(S, MO), recurs=True),
    "Vitamin A deficiency (night blindness)": _profile(K.ACUTE, (0.5, 50), sev=(MI, MO), recurs=True),
    "Pellagra (Niacin deficiency)": _profile(K.ACUTE, (5, 120), sev=(MI, MO), recurs=True, regions=MAIZE_STAPLE_PELLAGRA),
    "Scurvy (Vitamin C deficiency)": _profile(K.ACUTE, (0.5, 120), sev=(MI, MO), recurs=True),
    "Obesity and weight management": _profile(K.CHRONIC, (10, 120), sev=(S, SV), req=[R.EXCESS_WEIGHT]),
    "Alcohol use and nutritional status": _profile(K.TOPIC, (18, 120), sev=(S, MO)),
    "Low-salt / DASH-style diet planning for hypertension": _profile(K.TOPIC, (18, 120), req=[R.HYPERTENSION]),
    "Medical nutrition therapy for diabetes": _profile(K.TOPIC, (5, 120), req=[R.DIABETES]),
    "Nutrition query related to religious fasting with a chronic illness": _profile(K.TOPIC, (12, 120), sev=(S, SV), req=[R.CHRONIC_ILLNESS]),
    "Food safety and hygiene (contaminated food or water source)": _profile(K.TOPIC, (0, 120)),
    "Food safety and hygiene practices (preventive)": _profile(K.TOPIC, (15, 120), category="Nutrition, Lifestyle & Wellness"),
    "Dietary and nutrition planning for Inflammatory Bowel Disease": _profile(K.TOPIC, (10, 120), req=[R.IBD], category="Nutrition, Lifestyle & Wellness"),
    "Home exercise and mobility routine for Parkinson's disease management": _profile(K.TOPIC, (40, 120), req=[R.PARKINSON], category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Daily-routine and independent-living support plan (Down Syndrome)": _profile(K.TOPIC, (5, 120), req=[R.DOWN_SYNDROME], category="Disability, Rehabilitation & Physiotherapy"),
    "Weight management and nutrition planning around mood-stabilizer medication side effects": _profile(K.TOPIC, (15, 120), req=[R.MOOD_STABILIZER], category="Nutrition, Lifestyle & Wellness"),
    "Weight management and activity plan (supporting vascular/leg health)": _profile(K.TOPIC, (25, 120), category="Nutrition, Lifestyle & Wellness"),
    "Occupational safety, hydration, and self-care planning for a motorbike taxi rider": _profile(K.TOPIC, (16, 65), category="Nutrition, Lifestyle & Wellness"),
    "Screen-time eye-strain and workstation ergonomics planning": _profile(K.TOPIC, (15, 70), category="Nutrition, Lifestyle & Wellness"),

    # --- preventive care, screening --------------------------------------------
    "Blood glucose screening for diabetes risk": _profile(K.VISIT, (18, 120), sev=(S, MO)),
    "Blood sugar and blood pressure home monitoring technique": _profile(K.TOPIC, (18, 120), sev=(S, MI), req=[R.CHRONIC_ILLNESS]),
    "Breast self-examination and screening mammography query": _profile(K.TOPIC, (20, 120), sex="F"),
    "Cervical cancer screening (VIA / Pap smear) query": _profile(K.VISIT, (21, 70), sex="F", sev=(S, MO)),
    "Cervical Cancer Screening, abnormal finding": _profile(K.VISIT, (21, 70), sex="F", sev=(MI, MO)),
    "COVID-19 vaccination query": _profile(K.TOPIC, (5, 120)),
    "Growth monitoring and developmental milestone check": _profile(K.VISIT, (0, 5)),
    "Hepatitis B screening": _profile(K.VISIT, (12, 120), sev=(S, MO)),
    "HIV testing and counseling (routine/voluntary)": _profile(K.VISIT, (12, 90), sev=(S, MO)),
    "HPV vaccination for adolescent girls": _profile(K.VISIT, (9, 14), sex="F"),
    "Opportunistic blood pressure screening": _profile(K.VISIT, (18, 120), sev=(S, MO)),
    "Oral rehydration therapy (ORT) and zinc supplementation technique for diarrhea": _profile(K.TOPIC, (0, 120)),
    "Pre-travel health advice and prophylaxis": _profile(K.TOPIC, (1, 120)),
    "Proper use of insecticide-treated bed nets (ITNs) for malaria prevention": _profile(K.TOPIC, (0, 120), regions=MALARIA_ENDEMIC),
    "Prostate cancer screening (PSA) query": _profile(K.TOPIC, (40, 120), sex="M"),
    "Routine childhood immunization schedule (BCG, OPV, Penta, Measles, etc.)": _profile(K.VISIT, (0, 5)),
    "Routine deworming schedule for children": _profile(K.TOPIC, (1, 14)),
    "Routine eye and dental check-up reminder": _profile(K.TOPIC, (3, 120)),
    "Vitamin A supplementation schedule": _profile(K.TOPIC, (0.5, 5)),
    "Water sanitation, hygiene (WASH), and typhoid prevention education": _profile(K.TOPIC, (0, 120)),
    "Yellow fever vaccination for travel or certification": _profile(K.VISIT, (0.75, 120)),
    "Preventive health screening and general check-up plan": _profile(K.TOPIC, (18, 120), category="Preventive Care, Immunization & Screening"),
    "Well-child visit and routine immunization, no acute diagnosis": _profile(K.VISIT, (0, 5), sev=(S, MO), category="Preventive Care, Immunization & Screening"),
    "General Medical Examination, No Diagnosis (Z00.0)": _profile(K.VISIT, (0, 120), sev=(S, MO), category="General Health Queries & Basic Health Information"),

    # --- pharmacology & drug queries -------------------------------------------
    "Analgesic / pain medication safety query": _profile(K.TOPIC, (0, 120)),
    "Antibiotic appropriate-use query": _profile(K.TOPIC, (0, 120)),
    "Antibiotic resistance concern from self-medication": _profile(K.TOPIC, (5, 120)),
    "Anticoagulant (warfarin) monitoring query": _profile(K.TOPIC, (18, 120), req=[R.CHRONIC_ILLNESS]),
    "Antihypertensive medication adherence query": _profile(K.TOPIC, (18, 120), req=[R.HYPERTENSION]),
    "Antimalarial (ACT) dosing query": _profile(K.TOPIC, (0, 120), regions=MALARIA_ENDEMIC),
    "Antiretroviral therapy (ART) adherence and side effects": _profile(K.TOPIC, (0, 120), req=[R.HIV]),
    "Counterfeit or substandard medicine concern": _profile(K.TOPIC, (0, 120), sev=(S, SV)),
    "Drug-drug interaction check": _profile(K.TOPIC, (0, 120)),
    "Expired medication safety query": _profile(K.TOPIC, (0, 120)),
    "Herbal-drug interaction query": _profile(K.TOPIC, (0, 120), sev=(S, SV)),
    "Insulin administration technique query": _profile(K.TOPIC, (1, 120), req=[R.DIABETES]),
    "Medication side-effect reporting": _profile(K.CONCERN, (0, 120), sev=(MI, SV)),
    "Oral hypoglycemic agent query": _profile(K.TOPIC, (12, 120), req=[R.DIABETES]),
    "Over-the-counter medication misuse": _profile(K.TOPIC, (5, 120), sev=(S, SV)),
    "Safe over-the-counter (OTC) medication and NSAID use awareness": _profile(K.TOPIC, (10, 120)),
    "Steroid use and tapering query": _profile(K.TOPIC, (5, 120), req=[R.CHRONIC_ILLNESS]),
    "Traditional/unregulated injection practice safety concern": _profile(K.TOPIC, (0, 120), sev=(S, SV)),
    "Vaccine safety and side-effect query": _profile(K.TOPIC, (0, 120)),

    # --- clinical decision support ------------------------------------------------
    "Assessing whether a symptom warrants a night-time emergency visit": _profile(K.TOPIC, (0, 120)),
    "Deciding between a traditional healer and formal care pathway": _profile(K.TOPIC, (0, 120)),
    "Guidance on medication substitution during a pharmacy stock-out": _profile(K.TOPIC, (0, 120), req=[R.CHRONIC_ILLNESS]),
    "Guidance on when to escalate a stable chronic condition": _profile(K.TOPIC, (0, 120), req=[R.CHRONIC_ILLNESS]),
    "Home-remedy safety evaluation before seeking formal care": _profile(K.TOPIC, (0, 120)),
    "Interpreting a home test kit result (malaria RDT, pregnancy test, glucometer)": _profile(K.TOPIC, (12, 120)),
    "Interpreting conflicting advice given by two different providers": _profile(K.TOPIC, (0, 120)),
    "Post-discharge instruction clarification": _profile(K.TOPIC, (0, 120)),
    "Risk stratification for a vague, multi-symptom cluster": _profile(K.TOPIC, (0, 120)),
    "Self-care versus clinic-visit decision support": _profile(K.TOPIC, (0, 120)),
    "Symptom-duration threshold for seeking care": _profile(K.TOPIC, (0, 120)),
    "Weighing travel/opportunity cost of a clinic visit against symptom risk": _profile(K.TOPIC, (0, 120)),

    # --- general health queries ---------------------------------------------------
    "Body odor or hygiene-related concern": _profile(K.TOPIC, (8, 120)),
    "Clarifying a previous diagnosis or medical term": _profile(K.TOPIC, (0, 120)),
    "Dizziness or lightheadedness, non-specific": _profile(K.CONCERN, (5, 120), sev=(MI, MO)),
    "Excessive sweating (hyperhidrosis), non-specific": _profile(K.CONCERN, (8, 120), sev=(S, MO)),
    "Excessive thirst or urination (undiagnosed, early query)": _profile(K.CONCERN, (2, 120), sev=(MI, MO)),
    "Fever of undetermined pattern (early-stage query)": _profile(K.CONCERN, (0, 120), sev=(MI, MO)),
    "General fatigue or tiredness of unclear cause": _profile(K.CONCERN, (5, 120), sev=(MI, MO)),
    "General weakness or malaise": _profile(K.CONCERN, (2, 120), sev=(MI, MO)),
    "Generalized body aches (myalgia), non-specific": _profile(K.CONCERN, (5, 120), sev=(MI, MO)),
    "Insomnia / poor sleep quality (non-psychiatric framing)": _profile(K.CONCERN, (10, 120), sev=(MI, MO)),
    "Normal vital signs / lab value interpretation query": _profile(K.TOPIC, (0, 120)),
    "Routine health check-up / annual physical inquiry": _profile(K.VISIT, (0, 120), sev=(S, MO)),
    "Second-opinion style request on an existing diagnosis": _profile(K.TOPIC, (0, 120), req=[R.CHRONIC_ILLNESS]),
    "Unexplained weight loss or weight gain": _profile(K.CONCERN, (5, 120), sev=(MI, MO)),
    "Vague, poorly localized first-time symptom description": _profile(K.CONCERN, (5, 120), sev=(MI, MO)),

    # --- administrative ------------------------------------------------------------
    "Appointment scheduling or rescheduling": _profile(K.ADMIN),
    "Follow-up scheduling": _profile(K.ADMIN),
    "Health record data-privacy query": _profile(K.ADMIN),
    "Lab result retrieval query": _profile(K.ADMIN),
    "Prescription refill request for a stable chronic patient": _profile(K.ADMIN, req=[R.CHRONIC_ILLNESS]),
    "Referral letter request": _profile(K.ADMIN),

    # --- health beliefs, myths, traditional practice ------------------------------
    "Myth: malaria is caused by eating oily/fatty food or getting rained on": _profile(K.BELIEF, regions=MALARIA_ENDEMIC),
    "Myth: diabetes can be permanently cured by herbal concoctions": _profile(K.BELIEF),
    "Myth: HIV can be cured by a traditional or spiritual healer": _profile(K.BELIEF, (12, 120)),
    "Myth: vaccines cause infertility": _profile(K.BELIEF),
    "Myth: antibiotics cure viral cold/flu and should be taken for every fever": _profile(K.BELIEF),
    "Myth: hypertension needs no medication once the patient 'feels fine'": _profile(K.BELIEF, (15, 120)),
    "Myth: a breastfeeding mother must stop nursing immediately when she is sick": _profile(K.BELIEF, (0, 120)),
    "Myth: bitter herbal concoction ('agbo'/'dawa'/'muti') is inherently safer than orthodox medicine": _profile(K.BELIEF, regions=HERBAL_AGBO_NAMED),
    "Myth: skin-bleaching creams carry no long-term health risk": _profile(K.BELIEF, (10, 120)),
    "Myth: sickle cell disease is a spiritual affliction or curse": _profile(K.BELIEF),
    "Myth: epilepsy is contagious or caused by demonic possession": _profile(K.BELIEF),
    "Myth: mental illness is caused by witchcraft or spiritual attack": _profile(K.BELIEF),
    "Myth: modern family planning methods cause permanent infertility": _profile(K.BELIEF, (15, 70)),
    "Myth: COVID-19 vaccines alter DNA or implant a tracking microchip": _profile(K.BELIEF),
    "Myth: 'dirty blood' or 'bad blood' is the root cause of skin rashes and ailments": _profile(K.BELIEF),
    "Myth: antibiotics act as universal painkillers or 'cleaners' for any infection": _profile(K.BELIEF),
    "Traditional bone-setter used for a fracture instead of orthopedic care": _profile(K.BELIEF),
    "Traditional uvulectomy / tonsil-cutting practice, caregiver query": _profile(K.BELIEF, regions=TRADITIONAL_UVULECTOMY),
    "Belief that albinism is caused by spiritual or ancestral factors": _profile(K.BELIEF),
    "Herbal 'stomach-cleansing' concoction given to a young child (gripe-water-type risk)": _profile(K.BELIEF),
    "Query about interaction between an herbal remedy and a prescribed medication": _profile(K.BELIEF, sev=(S, MO)),
    "Belief that a visibly healthy-looking person cannot have hypertension or diabetes": _profile(K.BELIEF),
    "Stigma surrounding infertility, predominantly blaming the female partner": _profile(K.BELIEF, (15, 120)),
    "Preference for herbal concoctions (e.g. 'agbo') as first-line treatment for malaria or typhoid instead of formal care": _profile(K.BELIEF, regions=MALARIA_ENDEMIC),
    "Traditional scarification / cutting a child's skin to insert herbal medicine underneath": _profile(K.BELIEF),
    "Religious belief that illness is a spiritual test that prayer or fasting alone should resolve": _profile(K.BELIEF),
    "Reluctance to accept a specific medication, procedure, or blood product on religious grounds": _profile(K.BELIEF),
    "Seeking a religious leader's blessing or anointed water alongside prescribed treatment": _profile(K.BELIEF),
    "Belief that a chronic illness is a generational curse requiring spiritual deliverance": _profile(K.BELIEF),
    "Belief that illness follows breaking a cultural taboo or social norm": _profile(K.BELIEF),
    "Belief that an epidemic or a sudden death is a form of divine punishment": _profile(K.BELIEF),
    "Consulting a diviner or traditional healer first to identify the spiritual cause of an illness before seeking treatment": _profile(K.BELIEF),
    "Belief that a normal/negative hospital test result means the illness is spiritual (\"African science\") and beyond Western medicine's reach": _profile(K.BELIEF),
    "Belief that an improperly performed burial causes the deceased's spirit to return and bring illness to the family": _profile(K.BELIEF),
    "Belief that a reproductive or psychiatric condition is caused by a water-spirit (Mami Wata) attachment": _profile(K.BELIEF, regions=WATER_SPIRIT_BELIEF),
    "Reluctance to disclose a traditional healer's herbal remedy to a formal-care provider": _profile(K.BELIEF),
    "Belief that herbal remedies need no fixed dosing, sometimes causing kidney or liver toxicity": _profile(K.BELIEF),
    "Preference for a traditional birth attendant over a skilled birth attendant for delivery": _profile(K.BELIEF, (15, 120)),
    "Wound complication from a traditional circumcision or initiation rite performed outside a clinical setting": _profile(K.BELIEF, (8, 120), regions=TRADITIONAL_INITIATION_CIRCUMCISION),
    "Ritual bathing or animal sacrifice used to treat depression or anxiety instead of or alongside care": _profile(K.BELIEF),
    "Reliance on prayer or faith healing alone for a serious illness such as HIV or cancer": _profile(K.BELIEF),
    "Distrust of a clinical trial or research study as exploitative of the community": _profile(K.BELIEF, (15, 120)),
    "Belief that a disease outbreak (e.g. Ebola, COVID-19) was deliberately manufactured or exaggerated": _profile(K.BELIEF, (12, 120)),
    "Resistance to oral polio vaccination on safety or religious grounds": _profile(K.BELIEF),
    "Belief that HIV/AIDS is not a real or treatable disease (HIV denialism)": _profile(K.BELIEF, (12, 120)),
    "Belief that measles is a spiritual rash requiring only traditional treatment": _profile(K.BELIEF),
    "Belief that diabetes or hypertension was caused by envy or a spiritual attack from a peer": _profile(K.BELIEF, (15, 120)),
    "Reluctance to seek tuberculosis care due to its association with HIV-related stigma": _profile(K.BELIEF, (12, 120)),
    "Belief that cancer is a foreign/Western disease that does not affect their community": _profile(K.BELIEF, (12, 120)),
    "Belief that sudden abdominal illness or poisoning is a spiritual attack rather than food or water contamination": _profile(K.BELIEF),
    "Misattributing jaundice to a broken taboo rather than a viral or liver illness": _profile(K.BELIEF),
    "Belief that a cholera outbreak is caused by a bad omen rather than a water/sanitation failure": _profile(K.BELIEF, regions=CHOLERA),
    "Fear that an early pregnancy must be concealed to protect it from spiritual attack": _profile(K.BELIEF, (13, 120)),
    "Maternal dietary taboos restricting nutritious foods (eggs, certain meats) during pregnancy": _profile(K.BELIEF, (13, 120)),
    "Discarding colostrum as \"dirty\" before starting breastfeeding": _profile(K.BELIEF, (13, 120)),
    "Use of a vaginal drying agent believed to enhance intimacy, increasing infection/HIV risk": _profile(K.BELIEF, (16, 60), sex="F", regions=VAGINAL_DRYING_PRACTICE),
    "Valuing a larger body size as a sign of health, wealth, and good care": _profile(K.BELIEF),
    "Misinterpreting a child's severe malnutrition (kwashiorkor) as a spiritual curse from parental infidelity": _profile(K.BELIEF),
    "Belief that infant diarrhea during teething is harmless and needs no oral rehydration": _profile(K.BELIEF),
    "Belief that a course of medicine can stop once the main symptom has resolved": _profile(K.BELIEF, category="Health Education, Myths & Traditional Medicine Interactions"),
    "Belief that a persistent, unexplained illness reflects ancestral displeasure or a curse": _profile(K.BELIEF, category="Health Education, Myths & Traditional Medicine Interactions"),
    "Belief that an injection is always more effective than the equivalent tablets": _profile(K.BELIEF, category="Health Education, Myths & Traditional Medicine Interactions"),
    "Belief that antibiotics cure viral illnesses (colds/flu)": _profile(K.BELIEF, category="Health Education, Myths & Traditional Medicine Interactions"),
    "Belief that HIV medication can be paused once the patient feels healthy again": _profile(K.BELIEF, (12, 120), category="Health Education, Myths & Traditional Medicine Interactions"),
    "Belief that traditional bone-setting is preferable to a hospital cast for a fracture": _profile(K.BELIEF, category="Health Education, Myths & Traditional Medicine Interactions"),

    # --- conditions added to broaden African representation -------------------
    "Anemia from heavy menstrual bleeding": _profile(K.CHRONIC, (12, 55), sex="F", sev=(MI, SV),
                                                     category="Nutrition, Lifestyle & Wellness"),
    "Vitamin B12 deficiency anemia": _profile(K.CHRONIC, (1, 120), sev=(MI, SV), category="Nutrition, Lifestyle & Wellness"),
    "Folate (vitamin B9) deficiency anemia": _profile(K.CHRONIC, (0.5, 120), sev=(MI, SV), category="Nutrition, Lifestyle & Wellness"),
    "Fibroadenoma (benign breast lump)": _profile(K.CONCERN, (13, 45), sex="F", sev=(S, MI), recurs=False,
                                                  category="Maternal, Reproductive & Sexual Health"),
    "Breast engorgement in a breastfeeding mother": _profile(K.ACUTE, (13, 50), sex="F", sev=(MI, MO), req=[R.INFANT_FEEDING],
                                                             category="Maternal, Reproductive & Sexual Health"),
    "Oligomenorrhea (infrequent menstrual periods)": _profile(K.CONCERN, (12, 50), sex="F", sev=(S, MI),
                                                              category="Maternal, Reproductive & Sexual Health"),
    "Carpal tunnel syndrome": _profile(K.CHRONIC, (18, 90), sev=(MI, MO),
                                       category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Peripheral neuropathy, non-diabetic": _profile(K.CHRONIC, (15, 120), sev=(MI, MO),
                                                    category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Headache from a suspected brain tumour (e.g. pituitary adenoma)": _profile(
        K.CHRONIC, (12, 80), sev=(MO, SV), recurs=False,
        category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Rotavirus gastroenteritis": _profile(K.ACUTE, (0, 5), sev=(MI, SV), category="Communicable & Infectious Diseases"),
    "Streptococcal pharyngitis (strep throat)": _profile(K.ACUTE, (2, 60), sev=(MI, MO),
                                                         category="Communicable & Infectious Diseases"),
    "Athlete's foot (tinea pedis)": _profile(K.ACUTE, (6, 120), sev=(MI, MO), category="Communicable & Infectious Diseases"),
    "Chronic leg ulcer care in an older adult": _profile(K.CHRONIC, (60, 120), sev=(MI, SV), category="Geriatric & Elderly Care"),
    "Inguinal hernia in an older adult": _profile(K.CHRONIC, (60, 120), sev=(MI, SV), recurs=False,
                                                  category="Geriatric & Elderly Care"),
    "Persistent low blood pressure in an older adult": _profile(K.CHRONIC, (60, 120), sev=(MI, MO),
                                                                category="Geriatric & Elderly Care"),
    "Sudden inability to walk or stand, triage": _profile(K.ACUTE, (2, 120), sev=(MO, LT), recurs=False,
                                                          category="Symptom Triage & Urgency Assessment"),

    # --- names the corpus writes in a chart, a background list or a chat topic ----------------
    # Thirty-one names the corpus uses that this registry did not hold, so every check behind
    # `UNPROFILED_CONDITION` was skipped for the eighty-eight segments carrying them. Each is
    # graded like the registered illness it is -- the band is the one the corpus already writes
    # for that illness, and the category the one its catalog entry files it under.
    "Skin cancer, suspicious skin lesion": _profile(
        K.CONCERN, (15, 120), sev=(S, SV), category="Oncology Awareness & Cancer Screening"),
    "Sun-damaged skin, photoprotection advice": _profile(K.CONCERN, (0, 120), sev=(S, MO),
                                                         category="Dermatology & Wound Care"),
    "Type 2 Diabetes Mellitus, adult health review": _profile(
        K.CHRONIC, (18, 120), sev=(S, LT), req=[R.DIABETES],
        category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Cerebral Palsy, adult health review": _profile(
        K.CONGENITAL, (18, 120), sev=(S, SV), req=[R.CEREBRAL_PALSY],
        category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Yellow fever vaccination certificate before travel": _profile(
        K.VISIT, (0.75, 120), sev=(S, MI), category="Preventive Care, Immunization & Screening"),
    # Chronic illness carried under conservative or symptom-focused care, which is the corpus's
    # own wording for a patient who is not for dialysis, transplant or further disease-modifying
    # treatment. Each is a palliative chronic topic rather than an acute episode.
    "Stage 5 chronic kidney disease under conservative care": _profile(
        K.CHRONIC, (18, 120), sev=(MO, SV), req=[R.KIDNEY_DISEASE],
        category="Palliative, Chronic Pain & End-of-Life Care"),
    "Stage 4 chronic kidney disease under conservative care": _profile(
        K.CHRONIC, (18, 120), sev=(MO, SV),
        category="Palliative, Chronic Pain & End-of-Life Care"),
    "Uraemic symptom burden in chronic kidney disease, stage 5, symptom-focused care": _profile(
        K.CHRONIC, (18, 120), sev=(MO, SV), req=[R.KIDNEY_DISEASE],
        category="Palliative, Chronic Pain & End-of-Life Care"),
    "Chronic kidney disease, stage 5 (kidney failure)": _profile(
        K.CHRONIC, (5, 120), sev=(S, LT), category="Genitourinary, Renal & Men's Health"),
    "Decompensating liver cirrhosis with chronic kidney disease, symptom-focused care": _profile(
        K.CHRONIC, (16, 120), sev=(MO, SV),
        category="Palliative, Chronic Pain & End-of-Life Care"),
    "Decompensating liver cirrhosis from chronic hepatitis B and C, symptom-focused care": _profile(
        K.CHRONIC, (16, 120), sev=(MO, SV),
        category="Palliative, Chronic Pain & End-of-Life Care"),
    "Advanced cancer, palliative phase": _profile(
        K.CHRONIC, (18, 120), sev=(MO, SV), req=[R.SERIOUS_ILLNESS],
        category="Palliative, Chronic Pain & End-of-Life Care"),
    "Chronic post-stroke disability": _profile(
        K.CHRONIC, (18, 120), sev=(S, SV), req=[R.STROKE],
        category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Stroke": _profile(K.CHRONIC, (18, 120), sev=(S, SV), req=[R.STROKE],
                       category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Chronic leg ulcer": _profile(K.CHRONIC, (16, 120), sev=(MI, SV),
                                  category="Dermatology & Wound Care"),
    "Schizophrenia Exacerbation": _profile(
        K.CHRONIC, (12, 120), sev=(MO, SV),
        category="Mental, Behavioural & Substance Use Health"),
    # The time-critical events the chart records, which a conversation looks back at.
    "Acute Myocardial Infarction": _profile(K.EMERGENCY, (25, 120), sev=(LT, LT), recurs=True,
                                            category="Emergency & Red-Flag Escalation"),
    "Acute ischemic stroke": _profile(K.EMERGENCY, (18, 120), sev=(SV, LT), recurs=True,
                                      category="Emergency & Red-Flag Escalation"),
    "Acute altered mental status (confusion)": _profile(
        K.ACUTE, (0, 120), sev=(SV, LT), plan=False,
        category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Acute pyelonephritis": _profile(K.ACUTE, (1, 120), sev=(MO, LT),
                                     category="Genitourinary, Renal & Men's Health"),
    "Acute kidney injury, resolved": _profile(K.ACUTE, (0, 120), sev=(MO, LT),
                                              category="Genitourinary, Renal & Men's Health"),
    "Severe community-acquired pneumonia": _profile(K.EMERGENCY, (0, 120), sev=(SV, LT),
                                                    recurs=True,
                                                    category="Emergency & Red-Flag Escalation"),
    "Severe malaria (Plasmodium falciparum)": _profile(
        K.EMERGENCY, (0, 120), sev=(SV, LT), regions=MALARIA_ENDEMIC, recurs=True,
        category="Emergency & Red-Flag Escalation"),
    "Cryptococcal meningitis": _profile(
        K.EMERGENCY, (0, 120), sev=(SV, LT),
        category="Neurological Health (Headache, Seizures, Stroke & Neuropathy)"),
    "Thyroid storm (Graves' disease)": _profile(
        K.EMERGENCY, (10, 120), sev=(SV, LT),
        category="Chronic Disease & Non-Communicable Disease (NCD) Management"),
    "Hyperosmolar Hyperglycemic State": _profile(
        K.EMERGENCY, (10, 120), sev=(SV, LT), recurs=True, req=[R.DIABETES],
        category="Emergency & Red-Flag Escalation"),
    "Severe alcohol withdrawal (delirium tremens)": _profile(
        K.EMERGENCY, (16, 120), sev=(SV, LT),
        category="Mental, Behavioural & Substance Use Health"),
    "Severe acute COPD exacerbation": _profile(K.EMERGENCY, (30, 120), sev=(SV, LT), recurs=True,
                                               category="Respiratory Health (Acute & Chronic)"),
    "Emergency caesarean section": _profile(
        K.EMERGENCY, (13, 50), sex="F", sev=(SV, LT), req=[R.PREGNANCY_EXPOSED],
        category="Maternal, Reproductive & Sexual Health"),
    "Acute decompensated cirrhosis with suspected spontaneous bacterial peritonitis": _profile(
        K.EMERGENCY, (16, 120), sev=(SV, LT), recurs=True,
        category="Gastrointestinal & Digestive Health"),
    "Decompensated cirrhosis with spontaneous bacterial peritonitis": _profile(
        K.EMERGENCY, (16, 120), sev=(SV, LT), recurs=True,
        category="Gastrointestinal & Digestive Health"),
}

# ==========================================================================
# GENERIC LIFESTYLE-PLAN NAMES (care-plan development), matched by pattern
# ==========================================================================

_PLAN_NAME_PREFIXES = (
    "general ", "sleep hygiene", "stress management", "hygiene", "physical activity", "weight management",
    "household ", "personal hygiene", "smoking", "balanced ", "active play", "age-appropriate",
    "alcohol-use moderation", "catch-up growth", "complementary feeding and", "establishing a personal",
    "growth and nutrition monitoring", "healthy", "hydration and", "infant nutrition", "nutrition and weight",
    "picky eating",
)
_PLAN_AGE_HINTS: Tuple[Tuple[str, Tuple[float, float]], ...] = (
    ("newborn", (0, 0.25)), ("infant", (0, 1)), ("baby", (0, 1)), ("toddler", (1, 3.5)),
    ("young child", (1, 8)), ("school-age child", (5, 12)), ("growing child", (2, 12)), ("child", (1, 12)),
    ("teenager", (12, 19)), ("adolescen", (10, 19)), ("student", (15, 30)), ("exam season", (14, 30)),
    ("older adult", (60, 120)), ("healthy aging", (55, 120)), ("healthy-aging", (55, 120)),
    ("age-related", (65, 120)), ("shift work", (18, 65)), ("night-shift", (18, 65)), ("job", (16, 65)),
    ("business owner", (18, 75)), ("work", (16, 70)), ("household with", (18, 70)), ("well-baby", (0, 1)),
    ("diaper", (0, 3)), ("young", (1, 8)),
)
_DEFAULT_PLAN_AGE = (12, 120)


def _plan_profile(name: str) -> Optional[ConditionProfile]:
    lowered = name.lower()
    if not lowered.startswith(_PLAN_NAME_PREFIXES):
        return None
    age = next((window for hint, window in _PLAN_AGE_HINTS if hint in lowered), _DEFAULT_PLAN_AGE)
    return _profile(K.TOPIC, age, sev=(S, MO), category="Nutrition, Lifestyle & Wellness")


def profile_for(name: str) -> Optional[ConditionProfile]:
    """Look up a condition's profile by exact name, then by the lifestyle-plan naming pattern.

    Args:
        name: A segment's `specific_condition_name` (or an EMR `linked_condition`).

    Returns:
        The matching profile, or `None` when the name is not profiled.
    """
    return (CONDITION_PROFILES.get(name)
            or CONDITION_PROFILES.get(canonical_belief_topic(name))
            or _plan_profile(name))


def severity_rank(severity: str) -> int:
    """Position of a severity on the Stable-to-Life-Threatening scale; `N/A` ranks below Stable.

    Args:
        severity: A `SeverityLevel` value.

    Returns:
        -1 for `N/A`, otherwise the zero-based index in `SEVERITY_ORDER`.
    """
    return -1 if severity == NOT_APPLICABLE_SEVERITY else SEVERITY_ORDER.index(severity)



# ==========================================================================
# MINIMUM SAFE DISPOSITION FOR A LIVE PRESENTATION
#
# Severity describes how unwell the patient feels; it does not decide whether a clinician
# must see them. Suspected malaria needs a same-day test however mild the fever feels, a
# new breast lump needs prompt assessment, and a sprain can be managed at home. These
# floors stop a severity-only derivation from ending such a presentation in self-care.
# ==========================================================================

D = Disposition
_URGENT_CONDITIONS = (
    "Malaria", "Malaria, uncomplicated", "Uncomplicated Malaria", "Pediatric malaria", "Seasonal malaria surge in an endemic zone",
    "Typhoid fever", "Typhoid Fever", "Pneumonia", "Community-acquired pneumonia", "Community-Acquired Pneumonia",
    "Pediatric pneumonia", "Pediatric pneumonia (IMCI fast-breathing / chest-indrawing)",
    "Pediatric Pneumonia (IMCI fast-breathing / chest-indrawing)", "Acute Pyelonephritis (kidney infection)",
    "Acute pyelonephritis", "Acute kidney injury, resolved",
    "Urinary Tract Infection with suspected ascending kidney infection (pyelonephritis)",
    "Urinary Tract Infection with suspected ascending pyelonephritis", "Cholera", "Cholera outbreak",
    "Cholera in a displacement/refugee camp setting", "Bell's palsy", "New-onset seizure evaluation",
    "Chest pain triage (cardiac vs. non-cardiac)", "Fainting / syncope triage", "Severe headache triage (red-flag screening)",
    "Shortness of breath triage", "Undifferentiated fever requiring triage", "Unexplained bleeding triage",
    "Generalized body swelling (edema) triage", "Persistent vomiting triage", "Acute abdominal pain triage",
    "Severe generalized weakness triage", "Fever of undetermined pattern (early-stage query)", "Acute kidney injury",
    "Nephrotic syndrome", "Osteomyelitis", "Pleural effusion", "Leptospirosis", "Trypanosomiasis (African sleeping sickness)",
    "Rift Valley fever", "Anthrax (zoonotic cluster)", "Dengue fever outbreak", "Avian influenza (H5N1) exposure",
    "Animal bite (dog, cat) with rabies-risk assessment", "Febrile seizure", "Pediatric febrile seizure",
    "Pediatric fever with IMCI danger-sign screening", "Pediatric diarrhea with dehydration", "Croup (laryngotracheobronchitis)",
    "Severe Acute Malnutrition (SAM)", "Kwashiorkor", "Marasmus", "Wilms tumor (pediatric renal cancer)",
    "Retinoblastoma (pediatric eye cancer)", "Burkitt lymphoma (pediatric, endemic region)", "Leukemia, pediatric presentation",
    "Suspected child abuse / non-accidental injury", "Miscarriage / threatened abortion", "Pre-eclampsia / eclampsia",
    "Pelvic inflammatory disease", "Gender-based violence / sexual assault care", "Passive suicidal ideation",
    "Schizophrenia / psychosis", "Culture-bound presentation (e.g. spiritual-attack belief masking psychosis)",
    "Culture-bound presentation (spiritual-attack belief masking psychosis)", "Adolescent depression / self-harm risk",
    "Simple closed fracture", "Dislocation (shoulder, finger)", "Road traffic accident, motorcycle/okada rider injury",
    "Road traffic accident, pedestrian struck by vehicle", "Road Traffic Injury, closed limb fracture", "Electrical injury",
    "Scorpion sting", "Intimate-partner-violence-related injury", "Suspected elder abuse or neglect", "Diabetic foot ulcer",
    "Breast cancer", "Cervical cancer", "Ovarian cancer", "Prostate cancer", "Colorectal cancer", "Esophageal cancer",
    "Nasopharyngeal carcinoma", "Oral cancer, tobacco-related", "Bladder cancer, schistosomiasis-associated",
    "Hepatocellular carcinoma", "Kaposi sarcoma (HIV-associated)", "Breast cancer / breast lump evaluation",
    "Glaucoma", "Hypertensive Crisis (urgency/emergency)", "Bladder outlet obstruction", "Neonatal jaundice",
    "Low birth weight / prematurity care", "Pyloric stenosis", "Yellow fever outbreak", "Chronic Kidney Disease flare",
    "Sickle Cell Disease, vaso-occlusive crisis", "Pediatric sickle cell crisis", "Asthma, acute exacerbation",
    "Viral hepatitis E", "Hepatitis B", "Liver cirrhosis / chronic liver disease", "Neurocysticercosis",
    "Alcohol poisoning / intoxication", "Traditional herbal concoction toxicity",
    "Guillain-Barre syndrome", "Pancreatitis", "Septic arthritis", "Orbital cellulitis (post-septal)",
    "Rotavirus gastroenteritis", "Headache from a suspected brain tumour (e.g. pituitary adenoma)",
    "Sudden inability to walk or stand, triage",
)
_ROUTINE_CONDITIONS = (
    "Urinary tract infection", "Urinary Tract Infection", "Cellulitis", "Bacterial skin infection (cellulitis, impetigo)",
    "Cutaneous abscess / boil (furunculosis)", "Dysentery (bloody diarrhea)", "Amoebiasis", "Giardiasis", "Hepatitis A",
    "Viral hepatitis A", "Hepatitis C", "HIV/AIDS, new diagnosis", "Tuberculosis, pulmonary", "Pulmonary Tuberculosis",
    "Pulmonary tuberculosis, screening and diagnosis", "Tuberculosis, extrapulmonary", "Spinal tuberculosis (Pott's disease)",
    "Syphilis", "Gonorrhea", "Chlamydia", "Gonorrhea / chlamydia", "Trichomoniasis", "Herpes simplex virus infection",
    "Human papillomavirus (HPV) infection", "Neurosyphilis", "Herpes zoster (shingles)", "Measles", "Measles rash",
    "Measles outbreak in an under-vaccinated community", "Whooping cough", "Whooping cough (pertussis)", "Brucellosis (zoonotic)",
    "Leprosy", "Leprosy (Hansen's disease)", "Schistosomiasis", "Urinary schistosomiasis (bilharzia)",
    "Lymphatic filariasis (elephantiasis)", "Onchocerciasis", "Onchocerciasis (skin manifestations)",
    "Onchocerciasis-related visual impairment", "Loiasis (Loa loa, African eye worm)", "Guinea worm disease (dracunculiasis)",
    "Buruli ulcer", "Buruli Ulcer", "Cutaneous leishmaniasis", "Mpox (monkeypox)", "Chikungunya", "Zika virus",
    "Circulating vaccine-derived poliovirus outbreak", "Taeniasis / cysticercosis (pork or beef tapeworm)",
    "Bronchiolitis", "Developmental delay", "Caregiver query about possible ADHD",
    "Caregiver query about possible autism spectrum disorder", "Failure to thrive", "Feeding Difficulty",
    "Moderate Acute Malnutrition (MAM)", "Malnutrition, moderate acute", "Vitamin D deficiency / rickets", "Rickets",
    "Mastitis", "Mastitis / breastfeeding complications", "Menorrhagia (heavy menstrual bleeding)", "Postpartum depression",
    "Postpartum Depression", "Complications related to female genital mutilation/cutting", "Obstetric fistula",
    "Menstrual irregularities", "Polycystic ovary syndrome (PCOS)", "Uterine fibroids", "Infertility evaluation",
    "Primary infertility", "Secondary infertility", "Male infertility concern", "Gestational diabetes", "Gestational hypertension",
    "Major depressive disorder", "Major Depressive Disorder", "Post-traumatic stress disorder (conflict/trauma-related)",
    "Puncture wound (nail, splinter)", "Simple laceration / cut wound", "Foreign body in eye, ear, or nose",
    "Foreign body in ear or nose", "Head injury / mild concussion", "Burns (thermal, scald, chemical, electrical) — minor to moderate",
    "Occupational/environmental lead poisoning", "Chronic non-healing wound", "Pressure ulcer / bed sore",
    "Pressure ulcers in a bedridden elderly patient", "Dental abscess", "Periodontal (gum) disease", "Otitis externa",
    "Otitis Externa", "Tonsillitis / pharyngitis", "Cataract", "Refractive error / blurred vision", "Trachoma",
    "Vitamin A deficiency night blindness", "Vitamin A deficiency (night blindness)", "Iron-deficiency anemia (dietary)",
    "Iron-deficiency Anemia", "Iodine deficiency disorder (goiter)", "Pellagra (Niacin deficiency)", "Scurvy (Vitamin C deficiency)",
    "Scabies", "Scabies (communicable skin infestation)", "Vitiligo", "Keloid scarring", "Gallstones / cholecystitis",
    "Inguinal or umbilical hernia", "Kidney stones (urolithiasis)", "Kidney stones (urolithiasis), recurrent episode",
    "Benign prostatic hyperplasia", "Benign Prostatic Hyperplasia", "Erectile dysfunction", "Hydrocele", "Varicocele",
    "Urinary incontinence", "Urinary incontinence in the elderly", "Frozen shoulder (adhesive capsulitis)", "Acute Gout Flare",
    "Tremor evaluation", "Vertigo (central vs. peripheral)", "Trigeminal neuralgia", "Dementia / cognitive decline",
    "Age-related or noise-induced hearing loss", "Noise-Induced Hearing Loss", "Presbycusis (age-related hearing loss)",
    "Hearing impairment / assistive device query", "Speech and language therapy query", "Visual impairment / low vision support",
    "Falls risk assessment in the elderly", "Polypharmacy review", "Age-related frailty", "General Frailty and Reduced Mobility",
    "Body image or disordered-eating concern", "New lump or mass, triage", "Rapid, unintentional weight loss triage",
    "Chronic cough, unspecified, over 2 weeks", "Excessive thirst or urination (undiagnosed, early query)", "Palpitations triage",
    "Colorectal cancer symptom/screening query", "Prostate cancer symptom/screening query", "Epilepsy", "Epilepsy, on treatment",
    "Epilepsy, chronic management", "Medication side-effect reporting", "Child or adolescent behavioral disorder",
    "Amputee rehabilitation / prosthetic care", "Post-stroke rehabilitation", "Traumatic brain injury rehabilitation",
    "Physiotherapy for post-surgical recovery", "Spinal cord injury management", "Post-polio syndrome / residual paralysis",
    "Occupational lung disease (silicosis / dust exposure)", "Post-tuberculosis lung disease", "Bronchiectasis",
    "Cutaneous tuberculosis", "Skin infection following traditional scarification / herbal-insertion cutting practice",
    "Sickle cell bone pain crisis", "Psychological distress from domestic violence", "Epilepsy-related stigma and mental health comorbidity",
    "Menopause symptom management", "Menopausal symptoms (hot flashes, irregular periods)", "Juvenile idiopathic arthritis",
    "Skin cancer, including albinism-related risk", "Skin cancer, suspicious skin lesion",
    "Chronic Pancreatitis",
    "Anemia from heavy menstrual bleeding", "Vitamin B12 deficiency anemia", "Folate (vitamin B9) deficiency anemia",
    "Fibroadenoma (benign breast lump)", "Oligomenorrhea (infrequent menstrual periods)", "Carpal tunnel syndrome",
    "Peripheral neuropathy, non-diabetic", "Streptococcal pharyngitis (strep throat)",
    "Chronic leg ulcer care in an older adult", "Chronic leg ulcer",
    "Inguinal hernia in an older adult",
    "Persistent low blood pressure in an older adult",
)
_EMERGENCY_BELOW_KIND_DEFAULT = {"Suspected poliomyelitis (acute flaccid paralysis case)": D.EMERGENCY,
                                 "Altered mental status or confusion triage": D.EMERGENCY,
                                 "Acute altered mental status (confusion)": D.EMERGENCY}
DISPOSITION_FLOORS: Dict[str, Disposition] = {
    **{name: D.URGENT_REFERRAL for name in _URGENT_CONDITIONS},
    **{name: D.ROUTINE_REFERRAL for name in _ROUTINE_CONDITIONS},
    **_EMERGENCY_BELOW_KIND_DEFAULT,
}

_PLAN_ELIGIBLE_ACUTE = (
    "Vitamin A deficiency (night blindness)", "Vitamin A deficiency night blindness", "Pellagra (Niacin deficiency)",
    "Scurvy (Vitamin C deficiency)", "Iron-deficiency anemia (dietary)", "Iron-deficiency Anemia",
    "Severe Acute Malnutrition (SAM)", "Moderate Acute Malnutrition (MAM)", "Malnutrition, moderate acute", "Kwashiorkor",
    "Marasmus", "Vitamin D deficiency / rickets", "Rickets", "Gender-based violence / sexual assault care",
    "Psychological distress from domestic violence", "Postpartum depression", "Postpartum Depression",
)
_NOT_PLAN_ELIGIBLE = tuple(name for name in CONDITION_PROFILES if name.endswith(("triage", "triage (red-flag screening)",
                                                                                   "triage (cardiac vs. non-cardiac)")))
PLAN_ELIGIBILITY: Dict[str, bool] = {
    **{name: True for name in _PLAN_ELIGIBLE_ACUTE},
    **{name: False for name in _NOT_PLAN_ELIGIBLE},
    "Undifferentiated fever requiring triage": False, "Fever of undetermined pattern (early-stage query)": False,
    "Pediatric fever with IMCI danger-sign screening": False, "New-onset seizure evaluation": False,
}


def _apply_clinical_overrides(profiles: Dict[str, ConditionProfile]) -> Dict[str, ConditionProfile]:
    unknown = (set(DISPOSITION_FLOORS) | set(PLAN_ELIGIBILITY)) - set(profiles)
    if unknown:
        msg = f"Overrides name unprofiled conditions: {sorted(unknown)}"
        raise KeyError(msg)
    return {
        name: replace(profile, floor=DISPOSITION_FLOORS.get(name, profile.floor),
                      plan_eligible=PLAN_ELIGIBILITY.get(name, profile.plan_eligible))
        for name, profile in profiles.items()
    }


CONDITION_PROFILES = _apply_clinical_overrides(CONDITION_PROFILES)
