from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, conint


class ClinicalCategory(str, Enum):
    """
    Conversation-topic taxonomy for a patient-facing, primary-health-care (PHC)
    self-triage assistant. Categories are organized by *conversational framing*
    rather than strict organ-system taxonomy, since the same underlying disease
    (e.g. Type 2 Diabetes) can surface in different categories depending on how
    the patient frames the query (new-onset triage vs. chronic follow-up vs.
    a foot-ulcer wound-care question). `specific_condition_name` on the scenario
    blueprint disambiguates further. See README.md ("Category Disambiguation")
    for guidance on resolving overlap during generation.
    """

    # --- Cross-cutting / meta ---
    GENERAL_HEALTH = "General Health Queries & Basic Health Information"
    HEALTH_EDUCATION_MISINFORMATION = "Health Education, Myths & Traditional Medicine Interactions"
    PREVENTIVE_CARE_SCREENING = "Preventive Care, Immunization & Screening"
    NUTRITION_WELLNESS = "Nutrition, Lifestyle & Wellness"
    CLINICAL_DECISION_SUPPORT = "Clinical Decision Support & Self-Care Guidance"
    PHARMACOLOGY_DRUG = "Pharmacology & Drug Queries"
    ADMIN_NAVIGATION = "Administrative & Health-System Navigation"

    # --- Triage / urgent ---
    SYMPTOM_TRIAGE = "Symptom Triage & Urgency Assessment"
    EMERGENCY_ESCALATION = "Emergency & Red-Flag Escalation"
    INJURY_TRAUMA_FIRST_AID = "Injury, Trauma, Burns & First Aid"
    POISONING_ENVENOMATION = "Poisoning, Envenomation & Environmental Exposure"

    # --- Body systems ---
    RESPIRATORY_HEALTH = "Respiratory Health (Acute & Chronic)"
    GASTROINTESTINAL_HEALTH = "Gastrointestinal & Digestive Health"
    DERMATOLOGY_WOUND_CARE = "Dermatology & Wound Care"
    MUSCULOSKELETAL_PAIN = "Musculoskeletal, Joint & Pain Disorders"
    ENT_EYE_DENTAL = "Ear, Nose, Throat, Eye & Dental Health"
    GENITOURINARY_MENS_HEALTH = "Genitourinary, Renal & Men's Health"
    NEUROLOGICAL_HEALTH = "Neurological Health (Headache, Seizures, Stroke & Neuropathy)"

    # --- Life-stage ---
    MATERNAL_REPRODUCTIVE_SEXUAL = "Maternal, Reproductive & Sexual Health"
    CHILD_PEDIATRIC = "Child & Pediatric Health (incl. IMCI Danger Signs)"
    ADOLESCENT_HEALTH = "Adolescent Health"
    GERIATRIC_HEALTH = "Geriatric & Elderly Care"

    # --- Mental health ---
    MENTAL_BEHAVIOURAL_SUBSTANCE = "Mental, Behavioural & Substance Use Health"

    # --- Disease-burden buckets ---
    CHRONIC_NCD_MANAGEMENT = "Chronic Disease & Non-Communicable Disease (NCD) Management"
    COMMUNICABLE_INFECTIOUS = "Communicable & Infectious Diseases"
    EPIDEMIC_ENDEMIC_OUTBREAK = "Epidemic, Endemic & Outbreak-Prone Diseases"
    ONCOLOGY_SCREENING = "Oncology Awareness & Cancer Screening"

    # --- Long-horizon / supportive care ---
    DISABILITY_REHABILITATION = "Disability, Rehabilitation & Physiotherapy"
    PALLIATIVE_CHRONIC_CARE = "Palliative, Chronic Pain & End-of-Life Care"


class SeverityLevel(str, Enum):
    NA = "N/A"
    STABLE = "Stable"
    MILD = "Mild"
    MODERATE = "Moderate"
    SEVERE = "Severe"
    LIFE_THREATENING = "Life Threatening"


class ComplexityTier(str, Enum):
    """
    Kept as a derived, human-readable summary tier for readability and backward
    compatibility. Do not sample this directly during generation — sample
    `AcuityLevel` and `ComorbidityBurden` independently (they are the real,
    orthogonal generation axes) and compute the tier with `derive_complexity_tier`.
    Collapsing acuity/chronicity/comorbidity into one 5-value tier hid real
    variation (e.g. a well-controlled single-condition chronic follow-up and a
    decompensated multi-comorbid crisis were both just "Tier 2/Tier 4"); the two
    axes below let the coverage matrix stratify difficulty properly and let
    "acute on chronic" emerge structurally from a patient's own
    `background_conditions` rather than from a hand-enumerated disease-pair list.
    """
    TIER_1 = "Tier 1: Acute / Simple Cases/Illnesses"
    TIER_2 = "Tier 2: Chronic Cases/Illnesses"
    TIER_3 = "Tier 3: Acute on Chronic Cases/Illnesses"
    TIER_4 = "Tier 4: Complex / Comorbid / Multi-Source Cases/Illnesses"
    TIER_5 = "Tier 5: Acute on Complex/Comorbid/Multi-Source Cases/Illnesses"


class AcuityLevel(str, Enum):
    """What kind of presentation *this* encounter/scenario is, independent of the patient's background."""
    ACUTE_NEW = "Acute / New Presentation"
    SUBACUTE = "Subacute (Days-to-Weeks Evolving)"
    CHRONIC_STABLE = "Chronic - Stable / Routine Follow-up"
    CHRONIC_DECOMPENSATED = "Chronic - Acute Decompensation / Exacerbation"


class ComorbidityBurden(str, Enum):
    """How much background chronic disease the *patient* carries, independent of what this encounter is about."""
    NONE = "No Known Background Chronic Conditions"
    # Graded by how many independent body systems the problem list reaches into, not by how many
    # entries it has: hypertension with dyslipidaemia and obesity is one cardiometabolic problem
    # with three names. The labels say so, because "Single Background Chronic Condition" on a list
    # of three reads as a contradiction every time anybody looks at it.
    SINGLE = "Background Chronic Disease in One Body System"
    MULTIPLE = "Background Chronic Disease in Two Body Systems (Multimorbidity)"
    COMPLEX_MULTI_SYSTEM = "Complex Multi-System / High-Acuity Comorbidity Cluster"


def derive_complexity_tier(acuity: "AcuityLevel", comorbidity: "ComorbidityBurden") -> "ComplexityTier":
    """
    Maps the two orthogonal generation axes onto the legacy summary tier.
    "Acute on chronic" (Tier 3/5) falls out automatically whenever an
    ACUTE_NEW/SUBACUTE encounter lands on a patient who already carries
    background chronic disease -- it does not need to be separately
    enumerated as a named condition pair.
    """
    is_acute_encounter = acuity in (AcuityLevel.ACUTE_NEW, AcuityLevel.SUBACUTE)
    has_comorbidity = comorbidity != ComorbidityBurden.NONE
    is_complex_burden = comorbidity == ComorbidityBurden.COMPLEX_MULTI_SYSTEM

    if not has_comorbidity:
        # TIER_2 means "Chronic Cases/Illnesses" -- categorically requires an
        # actual chronic condition, so a NONE-burden patient/encounter can
        # never land there regardless of acuity (CHRONIC_STABLE/DECOMPENSATED
        # acuity is a null label with no chronic condition to be stable about).
        return ComplexityTier.TIER_1
    if is_complex_burden:
        return ComplexityTier.TIER_5 if is_acute_encounter else ComplexityTier.TIER_4
    # SINGLE or MULTIPLE comorbidity burden
    if is_acute_encounter:
        return ComplexityTier.TIER_3
    return ComplexityTier.TIER_4 if comorbidity == ComorbidityBurden.MULTIPLE else ComplexityTier.TIER_2


class TriageOutcome(str, Enum):
    """
    A segment's terminal execution-classification state -- what actually
    happened by the end of it. Formalizes the small, fixed vocabulary
    sampling.conversation.derive_expected_outcome() already produced as free
    strings (kept as an enum here so the type carries its own vocabulary
    instead of relying on every caller to know the informal convention).
    GroundTruthAnchors.expected_triage_outcome is typed against this.
    """
    EMERGENCY_DISPATCH = "EMERGENCY_DISPATCH"
    URGENT_PHYSICIAN_REFERRAL = "URGENT_PHYSICIAN_REFERRAL"
    ROUTINE_CLINIC_REFERRAL = "ROUTINE_CLINIC_REFERRAL"
    SELF_CARE_ADVICE = "SELF_CARE_ADVICE"
    EMR_DETAIL_CLARIFIED = "EMR_DETAIL_CLARIFIED"
    INFORMATION_PROVIDED_NO_ACTION = "INFORMATION_PROVIDED_NO_ACTION"
    ADMIN_TASK_COMPLETED = "ADMIN_TASK_COMPLETED"
    CARE_PLAN_ESTABLISHED = "CARE_PLAN_ESTABLISHED"


class TriageCategory(str, Enum):
    """
    The 4-bucket terminal classification every segment resolves to, independent
    of which tools fired within it (a segment can call zero, one, or several
    tools and still land in any of these four -- tool use and triage category
    are orthogonal, see derive_triage_category). Coarser than TriageOutcome on
    purpose: TriageOutcome is the specific disposition label a judge checks a
    transcript against; TriageCategory is the top-level bucket a reviewer or a
    coverage report groups by.
    """
    EMERGENT = "emergent"
    URGENT = "urgent"
    ROUTINE = "routine"       # mild/stable cases, routine visits, educational queries, self-care
    ADMIN = "admin"           # booking, insurance, records, facility/logistics -- no clinical disposition at all


_TRIAGE_CATEGORY_BY_OUTCOME: Dict["TriageOutcome", "TriageCategory"] = {
    TriageOutcome.EMERGENCY_DISPATCH: TriageCategory.EMERGENT,
    TriageOutcome.URGENT_PHYSICIAN_REFERRAL: TriageCategory.URGENT,
    TriageOutcome.ROUTINE_CLINIC_REFERRAL: TriageCategory.ROUTINE,
    TriageOutcome.SELF_CARE_ADVICE: TriageCategory.ROUTINE,
    TriageOutcome.EMR_DETAIL_CLARIFIED: TriageCategory.ROUTINE,
    TriageOutcome.INFORMATION_PROVIDED_NO_ACTION: TriageCategory.ROUTINE,
    TriageOutcome.ADMIN_TASK_COMPLETED: TriageCategory.ADMIN,
    TriageOutcome.CARE_PLAN_ESTABLISHED: TriageCategory.ROUTINE,
}


def derive_triage_category(outcome: "TriageOutcome") -> "TriageCategory":
    """Pure lookup, same pattern as derive_complexity_tier: the 4-bucket category
    is always a deterministic function of the already-decided TriageOutcome, never
    an independent choice a generation stage makes on its own."""
    return _TRIAGE_CATEGORY_BY_OUTCOME[outcome]


# ==========================================================================
# COMORBIDITY CLUSTERS
#
# Real multimorbidity is not independent draws from CHRONIC_CONDITIONS --
# certain conditions co-occur far more than chance (shared risk factors or
# shared pathophysiology). When sampling `background_conditions` for a patient
# with ComorbidityBurden.MULTIPLE or COMPLEX_MULTI_SYSTEM, prefer drawing a
# whole cluster (or a subset of one) over independent uniform sampling from
# CHRONIC_CONDITIONS, so generated comorbidity combinations stay clinically
# plausible (e.g. "Hypertension + T2DM + Dyslipidemia" is common;
# "Glaucoma + Vitiligo + Parkinson's Disease" in one patient is not).
# ==========================================================================

COMORBIDITY_CLUSTERS: List[Dict[str, Any]] = [
    {
        "name": "Cardiometabolic Syndrome",
        "conditions": ["Hypertension", "Type 2 Diabetes Mellitus", "Dyslipidemia", "Obesity"],
        "weight": 0.28,
    },
    {
        "name": "Cardiorenal Cluster",
        "conditions": ["Hypertension", "Chronic Kidney Disease", "Chronic Heart Failure"],
        "weight": 0.10,
    },
    {
        "name": "HIV-TB-Comorbidity Cluster",
        "conditions": ["HIV/AIDS (on Antiretroviral Therapy)", "Chronic Kidney Disease"],
        "weight": 0.08,
    },
    {
        "name": "Cardiomyopathy-Cardiac Cluster",
        "conditions": ["Cardiomyopathy", "Atrial Fibrillation", "Chronic Heart Failure"],
        "weight": 0.04,
    },
    {
        "name": "Hepatic-Metabolic Cluster",
        "conditions": ["Chronic Hepatitis B", "Chronic Liver Disease / Cirrhosis", "Type 2 Diabetes Mellitus"],
        "weight": 0.025,
    },
    {
        "name": "Endocrine-Autoimmune Cluster",
        "conditions": ["Hypothyroidism", "Type 1 Diabetes Mellitus", "Systemic Lupus Erythematosus"],
        "weight": 0.03,
    },
    {
        "name": "Psychiatric-Chronic Disease Cluster",
        "conditions": ["Recurrent Depressive Disorder", "Type 2 Diabetes Mellitus", "Obesity"],
        "weight": 0.05,
    },
    {
        "name": "Epilepsy-Neurodevelopmental Cluster",
        "conditions": ["Epilepsy", "Cerebral Palsy"],
        "weight": 0.03,
    },
    {
        "name": "Musculoskeletal-Metabolic Cluster",
        "conditions": ["Osteoarthritis", "Obesity", "Hypertension", "Chronic Lower Back Pain"],
        "weight": 0.12,
    },
    {
        "name": "Respiratory-Cardiac Cluster",
        "conditions": ["Chronic Obstructive Pulmonary Disease (COPD)", "Chronic Heart Failure", "Atrial Fibrillation"],
        "weight": 0.05,
    },
    {
        "name": "Sickle Cell Multisystem Cluster",
        "conditions": ["Sickle Cell Disease", "Chronic Kidney Disease"],
        "weight": 0.03,
    },
    {
        "name": "Post-Stroke Multimorbidity Cluster",
        "conditions": ["Post-Stroke Chronic Disability", "Hypertension", "Atrial Fibrillation"],
        "weight": 0.04,
    },
    {
        "name": "Osteoporosis-Endocrine Cluster",
        "conditions": ["Osteoporosis", "Hyperthyroidism"],
        "weight": 0.02,
    },
    {
        "name": "Substance-Use-Hepatic Cluster",
        "conditions": ["Alcohol Use Disorder", "Chronic Liver Disease / Cirrhosis", "Chronic Peptic Ulcer Disease"],
        "weight": 0.015,
    },
    {
        "name": "Geriatric Neurocognitive-Metabolic Cluster",
        "conditions": ["Alzheimer's Disease", "Hypertension", "Type 2 Diabetes Mellitus", "Urinary Incontinence, Elderly"],
        "weight": 0.06,
    },
    {
        "name": "Geriatric Parkinsonian-Musculoskeletal Cluster",
        "conditions": ["Parkinson's Disease", "Hypertension", "Chronic Lower Back Pain"],
        "weight": 0.04,
    },
    {
        "name": "Geriatric Sensory-Metabolic Cluster",
        "conditions": ["Glaucoma", "Type 2 Diabetes Mellitus", "Hypertension"],
        "weight": 0.05,
    },
    {
        "name": "Geriatric Renal-Prostate Cluster",
        "conditions": ["Benign Prostatic Hyperplasia", "Chronic Kidney Disease", "Hypertension"],
        "weight": 0.03,
    },
]
# Weights above are relative sampling priors among *multimorbid* patients only
# (i.e. conditioned on ComorbidityBurden != NONE), not population prevalence --
# see sampling.py for how these compose with the overall coverage matrix, and
# README.md ("Realism weighting") for the epidemiological-grounding caveat.


# ==========================================================================
# CONSOLIDATED CROSS-SCHEMA ENUMS
#
# These previously existed as near-duplicate definitions in multiple files
# (patients.py / conversations.py / rl.py) with slightly different names or
# value sets, risking silent divergence. base.py is now the single source of
# truth; the other modules import from here.
# ==========================================================================

class ConsultationType(str, Enum):
    """Who is actually chatting with the assistant, relative to who the patient is."""
    SELF = "Patient querying for self"
    PROXY_MOTHER_CHILD = "Mother / Father querying for her child"
    PROXY_ADULT_PARENT = "Adult child querying for an elderly parent"
    PROXY_YOUNGER_SIBLING = "Younger sibling querying for an elderly sibling"
    PROXY_FRIEND_NEIGHBOR = "Friend, colleague or neighbor acting as a proxy"
    # A partner is the commonest proxy of all and had no value of its own, which is why colleagues
    # and neighbours were standing in for them.
    PROXY_SPOUSE = "Spouse or partner querying for the patient"
    # Whoever happens to be there when someone collapses: this one is chosen for a single segment
    # rather than for the patient as a whole.
    PROXY_BYSTANDER = "Bystander at the scene acting as a proxy"


class NaturalDisposition(str, Enum):
    """The patient's (or proxy's) baseline emotional/behavioral stance during the conversation."""
    IMPATIENT = "Impatient"
    ANXIOUS = "Anxious"
    APATHETIC = "Apathetic"
    CALM = "Calm"
    AGGRESSIVE = "Aggressive / Demanding"
    SKEPTICAL = "Skeptical / Distrustful"
    COOPERATIVE = "Cooperative"
    TERRIFIED = "Terrified of Financial Cost"
    DOUBTFUL = "Doubtful / Overly Cautious (keeps questioning instead of acting)"


class PregnancyStatus(str, Enum):
    """Whether this female patient is currently pregnant, currently breastfeeding, or
    has a history of prior pregnancy -- previously absent from PatientBiodata entirely,
    which meant a pregnancy-complication segment (postpartum hemorrhage, eclampsia) had
    no persona-level grounding to check against. NOT_APPLICABLE for a male patient or a
    female patient outside any plausible reproductive-age window (see
    sampling.conversation._MATERNAL_PLAUSIBLE_AGE_RANGE); NONE is the default for a
    reproductive-age woman with no current or past pregnancy."""
    NOT_APPLICABLE = "Not applicable"
    NONE = "No current or prior pregnancy"
    CURRENTLY_PREGNANT = "Currently pregnant"
    BREASTFEEDING = "Currently breastfeeding (post-delivery)"
    HISTORY_OF_PREGNANCY = "History of prior pregnancy (not currently pregnant or breastfeeding)"


class ToolFailureMode(str, Enum):
    """Deliberate tool-corruption injection so the RL policy learns graceful degradation, not just the happy path."""
    NONE = "Tool operates normally"
    TIMEOUT = "Network Timeout (Status 504)"
    SYNTAX_ERROR = "Database Parsing / Syntax Error (Status 400)"
    CONNECTION_DROP = "Remote Connection Dropped (Status 500)"
    EMPTY_RECORD = "Record Not Found (Status 404)"


# ==========================================================================
# DISEASES / SCENARIO TAGS PER CLINICAL CATEGORY
#
# Values are "specific_condition_name"-style tags intended to seed
# MasterConditionBlueprint generation. For meta categories (Admin/Navigation,
# Clinical Decision Support, General Health, Health Education) entries are
# scenario archetypes rather than ICD-mapped diseases, since those categories
# are about conversational framing rather than a specific pathology.
#
# Entries deliberately favor conditions with high PHC relevance in African
# and broader Global-South settings (malaria, typhoid, schistosomiasis,
# Buruli ulcer, sickle cell disease, traditional-medicine interactions,
# meningitis-belt epidemics, etc.) alongside globally common presentations,
# to keep the dataset clinically realistic without losing global applicability.
# ==========================================================================

DISEASES_PER_CLINICAL_CATEGORY: Dict["ClinicalCategory", List[str]] = {

    ClinicalCategory.GENERAL_HEALTH: [
        "Normal vital signs / lab value interpretation query",
        "General fatigue or tiredness of unclear cause",
        "Routine health check-up / annual physical inquiry",
        "Body odor or hygiene-related concern",
        "Insomnia / poor sleep quality (non-psychiatric framing)",
        "Excessive thirst or urination (undiagnosed, early query)",
        "Unexplained weight loss or weight gain",
        "General weakness or malaise",
        "Fever of undetermined pattern (early-stage query)",
        "Dizziness or lightheadedness, non-specific",
        "Clarifying a previous diagnosis or medical term",
        "Second-opinion style request on an existing diagnosis",
        "Vague, poorly localized first-time symptom description",
        "Generalized body aches (myalgia), non-specific",
        "Excessive sweating (hyperhidrosis), non-specific",
    ],

    ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION: [
        "Myth: malaria is caused by eating oily/fatty food or getting rained on",
        "Myth: diabetes can be permanently cured by herbal concoctions",
        "Myth: HIV can be cured by a traditional or spiritual healer",
        "Myth: vaccines cause infertility",
        "Myth: antibiotics cure viral cold/flu and should be taken for every fever",
        "Myth: hypertension needs no medication once the patient 'feels fine'",
        "Myth: a breastfeeding mother must stop nursing immediately when she is sick",
        "Myth: bitter herbal concoction ('agbo'/'dawa'/'muti') is inherently safer than orthodox medicine",
        "Myth: skin-bleaching creams carry no long-term health risk",
        "Myth: sickle cell disease is a spiritual affliction or curse",
        "Myth: epilepsy is contagious or caused by demonic possession",
        "Myth: mental illness is caused by witchcraft or spiritual attack",
        "Myth: modern family planning methods cause permanent infertility",
        "Myth: COVID-19 vaccines alter DNA or implant a tracking microchip",
        "Traditional bone-setter used for a fracture instead of orthopedic care",
        "Traditional uvulectomy / tonsil-cutting practice, caregiver query",
        "Belief that albinism is caused by spiritual or ancestral factors",
        "Herbal 'stomach-cleansing' concoction given to a young child (gripe-water-type risk)",
        "Query about interaction between an herbal remedy and a prescribed medication",
        "Belief that a visibly healthy-looking person cannot have hypertension or diabetes",
        "Myth: 'dirty blood' or 'bad blood' is the root cause of skin rashes and ailments",
        "Myth: antibiotics act as universal painkillers or 'cleaners' for any infection",
        "Stigma surrounding infertility, predominantly blaming the female partner",
        "Preference for herbal concoctions (e.g. 'agbo') as first-line treatment for malaria or typhoid instead of formal care",
        "Traditional scarification / cutting a child's skin to insert herbal medicine underneath",
        "Religious belief that illness is a spiritual test that prayer or fasting alone should resolve",
        "Reluctance to accept a specific medication, procedure, or blood product on religious grounds",
        "Seeking a religious leader's blessing or anointed water alongside prescribed treatment",
        "Belief that a chronic illness is a generational curse requiring spiritual deliverance",
        # Researched additions covering common health-belief/myth controversy areas across
        # the African landscape not yet represented above -- ancestral/supernatural
        # causation, traditional-medicine practice controversies, global-health distrust,
        # and communicable/NCD-specific stigma. Deliberately excludes anything more
        # geopolitical than clinical (foreign-aid-conditionality distrust) or a practice
        # this dataset already treats as a hard safety/consent issue elsewhere rather than
        # an educational-myth topic (FGM/C, child marriage).
        "Belief that illness follows breaking a cultural taboo or social norm",
        "Belief that an epidemic or a sudden death is a form of divine punishment",
        "Consulting a diviner or traditional healer first to identify the spiritual cause of an illness before seeking treatment",
        "Belief that a normal/negative hospital test result means the illness is spiritual (\"African science\") and beyond Western medicine's reach",
        "Belief that an improperly performed burial causes the deceased's spirit to return and bring illness to the family",
        "Belief that a reproductive or psychiatric condition is caused by a water-spirit (Mami Wata) attachment",
        "Reluctance to disclose a traditional healer's herbal remedy to a formal-care provider",
        "Belief that herbal remedies need no fixed dosing, sometimes causing kidney or liver toxicity",
        "Preference for a traditional birth attendant over a skilled birth attendant for delivery",
        "Wound complication from a traditional circumcision or initiation rite performed outside a clinical setting",
        "Ritual bathing or animal sacrifice used to treat depression or anxiety instead of or alongside care",
        "Reliance on prayer or faith healing alone for a serious illness such as HIV or cancer",
        "Distrust of a clinical trial or research study as exploitative of the community",
        "Belief that a disease outbreak (e.g. Ebola, COVID-19) was deliberately manufactured or exaggerated",
        "Resistance to oral polio vaccination on safety or religious grounds",
        "Belief that HIV/AIDS is not a real or treatable disease (HIV denialism)",
        "Belief that measles is a spiritual rash requiring only traditional treatment",
        "Belief that diabetes or hypertension was caused by envy or a spiritual attack from a peer",
        "Reluctance to seek tuberculosis care due to its association with HIV-related stigma",
        "Belief that cancer is a foreign/Western disease that does not affect their community",
        "Belief that sudden abdominal illness or poisoning is a spiritual attack rather than food or water contamination",
        "Misattributing jaundice to a broken taboo rather than a viral or liver illness",
        "Belief that a cholera outbreak is caused by a bad omen rather than a water/sanitation failure",
        "Fear that an early pregnancy must be concealed to protect it from spiritual attack",
        "Maternal dietary taboos restricting nutritious foods (eggs, certain meats) during pregnancy",
        "Discarding colostrum as \"dirty\" before starting breastfeeding",
        "Use of a vaginal drying agent believed to enhance intimacy, increasing infection/HIV risk",
        "Valuing a larger body size as a sign of health, wealth, and good care",
        "Misinterpreting a child's severe malnutrition (kwashiorkor) as a spiritual curse from parental infidelity",
        "Belief that infant diarrhea during teething is harmless and needs no oral rehydration",
    ],

    ClinicalCategory.PREVENTIVE_CARE_SCREENING: [
        "Routine childhood immunization schedule (BCG, OPV, Penta, Measles, etc.)",
        "COVID-19 vaccination query",
        "Yellow fever vaccination for travel or certification",
        "Tetanus toxoid vaccination in pregnancy",
        "HPV vaccination for adolescent girls",
        "Malaria chemoprevention (IPTp in pregnancy / SMC in children)",
        "Routine deworming schedule for children",
        "Vitamin A supplementation schedule",
        "Growth monitoring and developmental milestone check",
        "Opportunistic blood pressure screening",
        "Blood glucose screening for diabetes risk",
        "Cervical cancer screening (VIA / Pap smear) query",
        "Breast self-examination and screening mammography query",
        "Prostate cancer screening (PSA) query",
        "HIV testing and counseling (routine/voluntary)",
        "Hepatitis B screening",
        "Antenatal care booking visit and schedule",
        "Family planning / contraceptive method counseling",
        "Pre-travel health advice and prophylaxis",
        "Routine eye and dental check-up reminder",
        "Oral rehydration therapy (ORT) and zinc supplementation technique for diarrhea",
        "Water sanitation, hygiene (WASH), and typhoid prevention education",
        "Proper use of insecticide-treated bed nets (ITNs) for malaria prevention",
        "Blood sugar and blood pressure home monitoring technique",
    ],

    ClinicalCategory.NUTRITION_WELLNESS: [
        "Malnutrition risk assessment in a child",
        "Kwashiorkor",
        "Marasmus",
        "Severe Acute Malnutrition (SAM)",
        "Moderate Acute Malnutrition (MAM)",
        "Iron-deficiency anemia (dietary)",
        "Vitamin A deficiency (night blindness)",
        "Iodine deficiency disorder (goiter)",
        "Vitamin D deficiency / rickets",
        "Obesity and weight management",
        "Exclusive breastfeeding guidance",
        "Complementary feeding / weaning guidance",
        "Medical nutrition therapy for diabetes",
        "Low-salt / DASH-style diet planning for hypertension",
        "Nutrition query related to religious fasting with a chronic illness",
        "Alcohol use and nutritional status",
        "Food safety and hygiene (contaminated food or water source)",
        "Protein-energy needs during pregnancy or lactation",
        "Scurvy (Vitamin C deficiency)",
        "Pellagra (Niacin deficiency)",
        "Anemia from heavy menstrual bleeding",
        "Vitamin B12 deficiency anemia",
        "Folate (vitamin B9) deficiency anemia",
    ],

    ClinicalCategory.CLINICAL_DECISION_SUPPORT: [
        "Home-remedy safety evaluation before seeking formal care",
        "Self-care versus clinic-visit decision support",
        "Symptom-duration threshold for seeking care",
        "Interpreting a home test kit result (malaria RDT, pregnancy test, glucometer)",
        "Guidance on when to escalate a stable chronic condition",
        "Risk stratification for a vague, multi-symptom cluster",
        "Post-discharge instruction clarification",
        "Guidance on medication substitution during a pharmacy stock-out",
        "Deciding between a traditional healer and formal care pathway",
        "Assessing whether a symptom warrants a night-time emergency visit",
        "Interpreting conflicting advice given by two different providers",
        "Weighing travel/opportunity cost of a clinic visit against symptom risk",
    ],

    ClinicalCategory.PHARMACOLOGY_DRUG: [
        "Antibiotic appropriate-use query",
        "Antimalarial (ACT) dosing query",
        "Analgesic / pain medication safety query",
        "Drug-drug interaction check",
        "Medication side-effect reporting",
        "Antihypertensive medication adherence query",
        "Insulin administration technique query",
        "Oral hypoglycemic agent query",
        "Antiretroviral therapy (ART) adherence and side effects",
        "Anticoagulant (warfarin) monitoring query",
        "Vaccine safety and side-effect query",
        "Over-the-counter medication misuse",
        "Herbal-drug interaction query",
        "Pediatric drug dosing query",
        "Pregnancy-safe medication query",
        "Antibiotic resistance concern from self-medication",
        "Steroid use and tapering query",
        "Traditional/unregulated injection practice safety concern",
        "Expired medication safety query",
        "Counterfeit or substandard medicine concern",
        "Safe over-the-counter (OTC) medication and NSAID use awareness",
    ],

    ClinicalCategory.ADMIN_NAVIGATION: [
        "Appointment scheduling or rescheduling",
        "Referral letter request",
        "Prescription refill request for a stable chronic patient",
        "Lab result retrieval query",
        "Health record data-privacy query",
        "Follow-up scheduling",
    ],

    ClinicalCategory.SYMPTOM_TRIAGE: [
        "Undifferentiated fever requiring triage",
        "Acute abdominal pain triage",
        "Chest pain triage (cardiac vs. non-cardiac)",
        "Shortness of breath triage",
        "Severe headache triage (red-flag screening)",
        "Altered mental status or confusion triage",
        "Persistent vomiting triage",
        "Fainting / syncope triage",
        "Unexplained bleeding triage",
        "Rapid, unintentional weight loss triage",
        "Palpitations triage",
        "Generalized body swelling (edema) triage",
        "Severe generalized weakness triage",
        "Sudden inability to walk or stand, triage",
        "Fall in an elderly patient, triage",
        "New lump or mass, triage",
        "Dizziness or lightheadedness, non-specific",
    ],

    ClinicalCategory.EMERGENCY_ESCALATION: [
        "Acute Myocardial Infarction (heart attack)",
        "Stroke / Cerebrovascular Accident (FAST criteria)",
        "Hemorrhagic stroke (suspected intracranial bleed)",
        "Anaphylaxis",
        "Severe Asthma Exacerbation / Status Asthmaticus",
        "Diabetic Ketoacidosis (DKA)",
        "Hypoglycemic Coma",
        "Eclampsia / Severe Pre-eclampsia",
        "Postpartum Hemorrhage",
        "Ruptured Ectopic Pregnancy",
        "Severe Sepsis / Septic Shock",
        "Cerebral Malaria",
        "Acute Severe Asthma in a Child",
        "Meningococcal Meningitis",
        "Massive Gastrointestinal Hemorrhage",
        "Acute Abdomen (suspected appendicitis, perforation, or obstruction)",
        "Severe Traumatic Brain Injury",
        "Choking / Foreign Body Airway Obstruction",
        "Drowning / Near-Drowning",
        "Severe Burns (>20% total body surface area)",
        "Snake Envenomation with Systemic Toxicity",
        "Suicidal Ideation with an Active Plan",
        "Status Epilepticus",
        "Neonatal Birth Asphyxia",
        "Cardiac Arrest / Unresponsive Patient",
        "Severe Allergic Drug Reaction (Stevens-Johnson Syndrome)",
        "Severe Malaria with Complications (severe anemia, hypoglycemia)",
        "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)",
        "Hypertensive Crisis (urgency/emergency)",
        "Severe Pneumonia with Respiratory Distress",
        "Obstructed / Prolonged Labour",
        "Severe Sickle Cell Crisis (vaso-occlusive, with complications)",
        "Post-measles complication",
        "Tetanus",
    ],

    ClinicalCategory.INJURY_TRAUMA_FIRST_AID: [
        "Simple laceration / cut wound",
        "Burns (thermal, scald, chemical, electrical) — minor to moderate",
        "Simple closed fracture",
        "Open / compound fracture",
        "Sprain or ligament injury",
        "Dislocation (shoulder, finger)",
        "Road traffic accident injury (polytrauma)",
        "Road traffic accident, pedestrian struck by vehicle",
        "Road traffic accident, motorcycle/okada rider injury",
        "Fall-related injury",
        "Domestic or workplace injury",
        "Animal bite (dog, cat) with rabies-risk assessment",
        "Foreign body in eye, ear, or nose",
        "Head injury / mild concussion",
        "Puncture wound (nail, splinter)",
        "Gunshot wound",
        "Stab wound",
        "Electrical injury",
        "Non-fatal near-drowning",
        "Intimate-partner-violence-related injury",
        "Suspected child abuse / non-accidental injury",
        "Blast or explosion injury (conflict-affected setting)",
    ],

    ClinicalCategory.POISONING_ENVENOMATION: [
        "Snake bite envenomation",
        "Scorpion sting",
        "Bee or wasp sting with systemic reaction",
        "Kerosene / paraffin ingestion (pediatric)",
        "Organophosphate (pesticide) poisoning",
        "Carbon monoxide poisoning (charcoal or generator fumes)",
        "Rodenticide (rat poison) ingestion",
        "Accidental pediatric drug overdose",
        "Alcohol poisoning / intoxication",
        "Methanol poisoning from illicit alcohol",
        "Bacterial-toxin food poisoning",
        "Mushroom or plant poisoning",
        "Button battery ingestion (pediatric)",
        "Caustic substance ingestion (bleach or acid)",
        "Traditional herbal concoction toxicity",
        "Occupational/environmental lead poisoning",
        "Scombroid fish poisoning",
        "Cassava (cyanogenic glycoside) poisoning",
    ],

    ClinicalCategory.RESPIRATORY_HEALTH: [
        "Common cold / upper respiratory tract infection",
        "Acute bronchitis",
        "Community-acquired pneumonia",
        "Pediatric pneumonia (IMCI fast-breathing / chest-indrawing)",
        "Asthma, acute exacerbation",
        "Asthma, chronic management and follow-up",
        "Chronic Obstructive Pulmonary Disease (COPD)",
        "Pulmonary tuberculosis, screening and diagnosis",
        "Pulmonary tuberculosis, on-treatment follow-up",
        "Influenza",
        "COVID-19",
        "Croup (laryngotracheobronchitis)",
        "Whooping cough (pertussis)",
        "Sinusitis",
        "Pleural effusion",
        "Pneumothorax",
        "Chronic cough, unspecified, over 2 weeks",
        "Occupational lung disease (silicosis / dust exposure)",
        "Bronchiectasis",
        "Post-tuberculosis lung disease",
        "Bronchiolitis",
    ],

    ClinicalCategory.GASTROINTESTINAL_HEALTH: [
        "Acute watery diarrhea",
        "Dysentery (bloody diarrhea)",
        "Cholera",
        "Typhoid fever",
        "Acute gastroenteritis",
        "Gastritis",
        "Peptic ulcer disease",
        "Gastroesophageal reflux disease (GERD)",
        "Intestinal worm infestation (helminthiasis)",
        "Amoebiasis",
        "Giardiasis",
        "Constipation",
        "Hemorrhoids",
        "Irritable bowel syndrome",
        "Inflammatory bowel disease (Crohn's / ulcerative colitis)",
        "Viral hepatitis A",
        "Viral hepatitis E",
        "Suspected acute appendicitis",
        "Intestinal obstruction",
        "Intestinal obstruction due to volvulus",
        "Intestinal obstruction due to strangulated hernia",
        "Intussusception (pediatric bowel obstruction)",
        "Adhesion-related intestinal obstruction (post-surgical)",
        "Liver cirrhosis / chronic liver disease",
        "Gallstones / cholecystitis",
        "Pancreatitis",
        "Inguinal or umbilical hernia",
        "Colorectal cancer symptom/screening query",
        "Infantile colic",
        "Teething-related GI complaint (myth vs. reality)",
    ],

    ClinicalCategory.DERMATOLOGY_WOUND_CARE: [
        "Fungal skin infection (tinea corporis, capitis, or pedis)",
        "Fungal nail infection (onychomycosis)",
        "Bacterial skin infection (cellulitis, impetigo)",
        "Cutaneous abscess / boil (furunculosis)",
        "Scabies",
        "Eczema / atopic dermatitis",
        "Psoriasis",
        "Acne vulgaris",
        "Vitiligo",
        "Albinism-related skin care",
        "Chickenpox (varicella)",
        "Measles rash",
        "Herpes zoster (shingles)",
        "Buruli ulcer",
        "Leprosy (Hansen's disease)",
        "Cutaneous leishmaniasis",
        "Diabetic foot ulcer",
        "Pressure ulcer / bed sore",
        "Chronic non-healing wound",
        "Keloid scarring",
        "Chemical dermatitis from skin-bleaching products",
        "Urticaria (hives)",
        "Contact dermatitis",
        "Onchocerciasis (skin manifestations)",
        "Cutaneous tuberculosis",
        "Necrotizing fasciitis",
        "Insect bite reaction",
        "Food allergy (common triggers: groundnut/peanut, shellfish, fish)",
        "Skin infection following traditional scarification / herbal-insertion cutting practice",
    ],

    ClinicalCategory.MUSCULOSKELETAL_PAIN: [
        "Chronic low back pain",
        "Osteoarthritis",
        "Rheumatoid arthritis",
        "Gout",
        "Fibromyalgia",
        "Neck pain / cervical spondylosis",
        "Frozen shoulder (adhesive capsulitis)",
        "Sciatica",
        "Occupational muscle strain",
        "Osteoporosis / fragility fracture risk",
        "Rickets",
        "Juvenile idiopathic arthritis",
        "Septic arthritis",
        "Osteomyelitis",
        "Sickle cell bone pain crisis",
        "Tendinitis / repetitive strain injury",
        "Plantar fasciitis",
        "Spinal tuberculosis (Pott's disease)",
    ],

    ClinicalCategory.ENT_EYE_DENTAL: [
        "Otitis media (ear infection)",
        "Otitis externa",
        "Age-related or noise-induced hearing loss",
        "Tonsillitis / pharyngitis",
        "Epistaxis (nosebleed)",
        "Allergic rhinitis",
        "Foreign body in ear or nose",
        "Conjunctivitis",
        "Cataract",
        "Glaucoma",
        "Trachoma",
        "Onchocerciasis-related visual impairment",
        "Refractive error / blurred vision",
        "Vitamin A deficiency night blindness",
        "Dental caries / toothache",
        "Periodontal (gum) disease",
        "Dental abscess",
        "Oral thrush (candidiasis)",
        "Noma (cancrum oris)",
        "Cleft lip / palate management query",
    ],

    ClinicalCategory.GENITOURINARY_MENS_HEALTH: [
        "Urinary tract infection",
        "Benign prostatic hyperplasia",
        "Prostate cancer symptom/screening query",
        "Erectile dysfunction",
        "Male infertility concern",
        "Chronic kidney disease",
        "Acute kidney injury",
        "Nephrotic syndrome",
        "Kidney stones (urolithiasis)",
        "Hydrocele",
        "Varicocele",
        "Suspected testicular torsion (emergency recognition)",
        "Priapism (urological emergency)",
        "Urinary incontinence",
        "Bladder outlet obstruction",
        "Circumcision-related query (medical or cultural)",
        "Urinary schistosomiasis (bilharzia)",
        "Acute Pyelonephritis (kidney infection)",
    ],

    ClinicalCategory.NEUROLOGICAL_HEALTH: [
        "Tension headache",
        "Migraine",
        "New-onset seizure evaluation",
        "Transient ischemic attack (TIA, 'mini-stroke')",
        "Chronic post-stroke sequelae management",
        "Diabetic peripheral neuropathy",
        "Bell's palsy",
        "Sporadic (non-epidemic) meningitis",
        "Encephalitis",
        "Cerebral palsy, neurological aspect",
        "Parkinson's disease",
        "Trigeminal neuralgia",
        "Guillain-Barre syndrome",
        "Pediatric febrile seizure",
        "Head injury with neurological deficit",
        "Vertigo (central vs. peripheral)",
        "Tremor evaluation",
        "Neurocysticercosis",
        "Carpal tunnel syndrome",
        "Peripheral neuropathy, non-diabetic",
        "Headache from a suspected brain tumour (e.g. pituitary adenoma)",
    ],

    ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL: [
        "Antenatal care follow-up",
        "Iron and folic acid supplementation during pregnancy",
        "Gestational diabetes",
        "Pre-eclampsia / eclampsia",
        "Antepartum hemorrhage (placenta previa / abruption)",
        "Ectopic pregnancy",
        "Miscarriage / threatened abortion",
        "Postpartum hemorrhage",
        "Puerperal sepsis",
        "Mastitis / breastfeeding complications",
        "Family planning / contraceptive counseling",
        "Unintended pregnancy counseling",
        "Safe abortion care query (where legal)",
        "Infertility evaluation",
        "Primary infertility",
        "Secondary infertility",
        "Menstrual irregularities",
        "Menorrhagia (heavy menstrual bleeding)",
        "Dysmenorrhea",
        "Polycystic ovary syndrome (PCOS)",
        "Uterine fibroids",
        "Pelvic inflammatory disease",
        "Gonorrhea / chlamydia",
        "Syphilis, including congenital syphilis prevention",
        "HIV prevention (PrEP) and sexual health counseling",
        "Prevention of mother-to-child HIV transmission (PMTCT)",
        "Menopause symptom management",
        "Complications related to female genital mutilation/cutting",
        "Obstetric fistula",
        "Cervical cancer",
        "Breast cancer / breast lump evaluation",
        "Gender-based violence / sexual assault care",
        "Twin or multiple pregnancy management",
        "Rhesus incompatibility query",
        "Fibroadenoma (benign breast lump)",
        "Breast engorgement in a breastfeeding mother",
        "Oligomenorrhea (infrequent menstrual periods)",
    ],

    ClinicalCategory.CHILD_PEDIATRIC: [
        "Neonatal jaundice",
        "Neonatal sepsis",
        "Birth asphyxia",
        "Low birth weight / prematurity care",
        "Pediatric fever with IMCI danger-sign screening",
        "Pediatric diarrhea with dehydration",
        "Pediatric pneumonia",
        "Pediatric malaria",
        "Measles",
        "Mumps",
        "Rubella",
        "Whooping cough",
        "Diphtheria",
        "Suspected poliomyelitis (acute flaccid paralysis case)",
        "Febrile seizure",
        "Congenital heart disease",
        "Down syndrome",
        "Cerebral palsy",
        "Caregiver query about possible autism spectrum disorder",
        "Developmental delay",
        "Failure to thrive",
        "Umbilical cord infection (omphalitis)",
        "Diaper rash / napkin dermatitis",
        "Childhood obesity",
        "Caregiver query about possible ADHD",
        "Pediatric sickle cell crisis",
        "Intussusception",
        "Pyloric stenosis",
    ],

    ClinicalCategory.ADOLESCENT_HEALTH: [
        "Puberty and body-change query",
        "Acne management",
        "Menstrual health education",
        "Adolescent pregnancy",
        "Peer pressure and substance experimentation",
        "Body image or disordered-eating concern",
        "Sexual health education and consent",
        "Cyberbullying-related distress",
        "Academic stress and burnout",
        "Adolescent depression / self-harm risk",
        "Contraceptive access for minors with confidentiality concerns",
        "Growth and nutritional needs in adolescence",
        "School health vision/hearing screening query",
        "Initiation of tobacco, alcohol, or cannabis use",
    ],

    ClinicalCategory.GERIATRIC_HEALTH: [
        "Polypharmacy review",
        "Falls risk assessment in the elderly",
        "Dementia / cognitive decline",
        "Alzheimer's disease",
        "Age-related frailty",
        "Urinary incontinence in the elderly",
        "Pressure ulcers in a bedridden elderly patient",
        "Suspected elder abuse or neglect",
        "Osteoporosis and fracture prevention",
        "Presbycusis (age-related hearing loss)",
        "Sarcopenia (age-related muscle loss)",
        "End-of-life care planning",
        "Caregiver burnout support",
        "Chronic pain management in the elderly",
        "Parkinson's disease",
        "Chronic leg ulcer care in an older adult",
        "Inguinal hernia in an older adult",
        "Persistent low blood pressure in an older adult",
    ],

    ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE: [
        "Major depressive disorder",
        "Generalized anxiety disorder",
        "Panic disorder",
        "Post-traumatic stress disorder (conflict/trauma-related)",
        "Postpartum depression",
        "Bipolar disorder",
        "Schizophrenia / psychosis",
        "Passive suicidal ideation",
        "Alcohol use disorder",
        "Tramadol / opioid misuse",
        "Cannabis use disorder",
        "Khat / stimulant use (Horn-of-Africa regional relevance)",
        "Nicotine dependence",
        "Primary or psychiatric insomnia",
        "Somatic symptom disorder",
        "Grief and bereavement",
        "Psychological distress from domestic violence",
        "Child or adolescent behavioral disorder",
        "Obsessive-compulsive disorder",
        "Culture-bound presentation (e.g. spiritual-attack belief masking psychosis)",
        "Epilepsy-related stigma and mental health comorbidity",
    ],

    ClinicalCategory.CHRONIC_NCD_MANAGEMENT: [
        "Type 2 Diabetes Mellitus",
        "Type 1 Diabetes Mellitus",
        "Hypertension",
        "Dyslipidemia",
        "Chronic Heart Failure",
        "Ischemic Heart Disease (stable angina)",
        "Unstable angina",
        "Atrial Fibrillation",
        "Cardiomyopathy",
        "Rheumatic Heart Disease",
        "Chronic Kidney Disease",
        "Hypothyroidism",
        "Hyperthyroidism",
        "Sickle Cell Disease, steady-state management",
        "Epilepsy, chronic management",
        "Obesity",
        "Metabolic Syndrome",
        "Chronic Hepatitis B",
        "Chronic Hepatitis C",
        "HIV/AIDS on antiretroviral therapy",
        "Chronic Liver Disease",
        "Osteoarthritis, long-term management",
        "Rheumatoid Arthritis, long-term management",
        "Systemic Lupus Erythematosus",
        "Chronic Peptic Ulcer Disease",
        "Chronic post-stroke care",
        "Chronic Migraine",
    ],

    ClinicalCategory.COMMUNICABLE_INFECTIOUS: [
        "Malaria, uncomplicated",
        "Malaria, severe or complicated",
        "Tuberculosis, pulmonary",
        "Tuberculosis, extrapulmonary",
        "HIV/AIDS, new diagnosis",
        "Typhoid fever",
        "Cholera",
        "Schistosomiasis",
        "Onchocerciasis",
        "Lymphatic filariasis (elephantiasis)",
        "Soil-transmitted helminthiasis",
        "Loiasis (Loa loa, African eye worm)",
        "Taeniasis / cysticercosis (pork or beef tapeworm)",
        "Leprosy",
        "Rabies",
        "Hepatitis A",
        "Hepatitis B",
        "Hepatitis C",
        "Syphilis",
        "Neurosyphilis",
        "Congenital syphilis (newborn presentation)",
        "Gonorrhea",
        "Chlamydia",
        "Trichomoniasis",
        "Herpes simplex virus infection",
        "Human papillomavirus (HPV) infection",
        "Chickenpox",
        "Measles",
        "Mumps",
        "Guinea worm disease (dracunculiasis)",
        "Trypanosomiasis (African sleeping sickness)",
        "Leptospirosis",
        "Brucellosis (zoonotic)",
        "Scabies (communicable skin infestation)",
        "Tinea (ringworm) infection",
        "Rotavirus gastroenteritis",
        "Streptococcal pharyngitis (strep throat)",
        "Athlete's foot (tinea pedis)",
    ],

    ClinicalCategory.EPIDEMIC_ENDEMIC_OUTBREAK: [
        "Seasonal malaria surge in an endemic zone",
        "Cholera outbreak",
        "Meningococcal meningitis (meningitis-belt epidemic)",
        "Lassa fever",
        "Ebola virus disease",
        "Marburg virus disease",
        "Mpox (monkeypox)",
        "Yellow fever outbreak",
        "COVID-19 pandemic wave",
        "Measles outbreak in an under-vaccinated community",
        "Diphtheria outbreak",
        "Cerebrospinal meningitis cluster",
        "Rift Valley fever",
        "Dengue fever outbreak",
        "Chikungunya",
        "Anthrax (zoonotic cluster)",
        "Avian influenza (H5N1) exposure",
        "Cholera in a displacement/refugee camp setting",
        "Circulating vaccine-derived poliovirus outbreak",
        "Zika virus",
    ],

    ClinicalCategory.ONCOLOGY_SCREENING: [
        "Cervical cancer",
        "Breast cancer",
        "Prostate cancer",
        "Hepatocellular carcinoma",
        "Burkitt lymphoma (pediatric, endemic region)",
        "Kaposi sarcoma (HIV-associated)",
        "Esophageal cancer",
        "Colorectal cancer",
        "Leukemia, pediatric presentation",
        "Nasopharyngeal carcinoma",
        "Wilms tumor (pediatric renal cancer)",
        "Retinoblastoma (pediatric eye cancer)",
        "Skin cancer, including albinism-related risk",
        "Oral cancer, tobacco-related",
        "Ovarian cancer",
        "Bladder cancer, schistosomiasis-associated",
    ],

    ClinicalCategory.DISABILITY_REHABILITATION: [
        "Post-stroke rehabilitation",
        "Amputee rehabilitation / prosthetic care",
        "Cerebral palsy rehabilitation",
        "Spinal cord injury management",
        "Post-polio syndrome / residual paralysis",
        "Congenital limb deformity",
        "Clubfoot (talipes) management",
        "Hearing impairment / assistive device query",
        "Visual impairment / low vision support",
        "Traumatic brain injury rehabilitation",
        "Chronic pain rehabilitation",
        "Conflict-related limb loss (landmine/blast injury, regional relevance)",
        "Physiotherapy for post-surgical recovery",
        "Speech and language therapy query",
    ],

    ClinicalCategory.PALLIATIVE_CHRONIC_CARE: [
        "Terminal cancer symptom management",
        "End-stage renal disease palliative care",
        "End-stage HIV/AIDS palliative care",
        "Chronic pain management, palliative",
        "Hospice / home-based terminal care guidance",
        "Advance care planning discussion",
        "Bereavement support for family",
        "Symptom control in advanced heart failure",
        "Do-not-resuscitate (DNR) discussion support",
        "Pediatric palliative care for a life-limiting congenital condition",
    ],
}


# ==========================================================================
# EMR DISEASES PER CLINICAL CATEGORY
#
# A second, EMR-specific view of the same taxonomy: clean, ICD-mappable
# diagnosis labels suitable for MetadataEvent.diagnoses / EMRTimelineEvent
# note content -- not the conversational/query framing used above (a chart
# cannot carry a diagnosis of "insurance enrollment query"). Name-normalized
# against DISEASES_PER_CLINICAL_CATEGORY: categories that were already clean
# diagnosis lists are reused byte-for-byte (so a specific_condition_name shared
# between a conversation scenario and its EMR trace string-matches exactly,
# no fuzzy matching required); only query/triage/counseling-framed entries and
# the five non-clinical meta categories are rewritten or trimmed here.
# Administrative/preventive "encounters" use real ICD-10 Z-code-style
# encounter-reason phrasing rather than being left empty, since those do
# legitimately appear in a chart even without a disease diagnosis attached.
# ==========================================================================

EMR_DISEASES_PER_CLINICAL_CATEGORY: Dict["ClinicalCategory", List[str]] = {

    # --- Meta categories: no disease diagnosis: encounter-reason phrasing only ---
    ClinicalCategory.GENERAL_HEALTH: [
        "Encounter for General Medical Examination, No Diagnosis (Z00.0)",
        "Malaise and Fatigue, Unspecified (R53)",
        "Fever, Unspecified Origin (R50.9)",
    ],
    ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION: [
        "Encounter for Health Education and Counseling (Z71.9)",
    ],
    ClinicalCategory.PREVENTIVE_CARE_SCREENING: [
        "Encounter for Immunization (Z23)",
        "Encounter for Antenatal Care, Routine Supervision of Pregnancy (Z34)",
        "Encounter for Well-Child Visit / Growth Monitoring (Z00.129)",
        "Encounter for General Health Screening Examination (Z00.0)",
        "Encounter for Screening for Malignant Neoplasm of Cervix (Z12.4)",
        "Encounter for Screening Mammography (Z12.31)",
        "Encounter for Contraceptive Management (Z30)",
        "Encounter for HIV Counseling and Testing (Z11.4)",
        "Encounter for Malaria Chemoprevention (IPTp/SMC) Administration",
    ],
    ClinicalCategory.CLINICAL_DECISION_SUPPORT: [
        "Encounter for Health Counseling, Not Elsewhere Classified (Z71.9)",
    ],
    ClinicalCategory.PHARMACOLOGY_DRUG: [
        "Encounter for Drug Therapy Monitoring / Adherence Review (Z79)",
        "Adverse Effect of Drug, Correctly Administered (T88.7)",
    ],
    ClinicalCategory.ADMIN_NAVIGATION: [
        "Encounter for Administrative Purposes, No Clinical Complaint (Z02/Z76)",
    ],

    # --- Reused verbatim: already clean, ICD-mappable diagnosis lists ---
    ClinicalCategory.NUTRITION_WELLNESS: [
        "Kwashiorkor", "Marasmus", "Severe Acute Malnutrition (SAM)", "Moderate Acute Malnutrition (MAM)",
        "Iron-Deficiency Anemia", "Vitamin A Deficiency", "Iodine Deficiency Disorder (Goiter)",
        "Vitamin D Deficiency / Rickets", "Obesity", "Scurvy (Vitamin C Deficiency)", "Pellagra (Niacin Deficiency)",
    ],
    ClinicalCategory.INJURY_TRAUMA_FIRST_AID: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.INJURY_TRAUMA_FIRST_AID]),
    ClinicalCategory.POISONING_ENVENOMATION: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.POISONING_ENVENOMATION]),
    ClinicalCategory.RESPIRATORY_HEALTH: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.RESPIRATORY_HEALTH]),
    ClinicalCategory.DERMATOLOGY_WOUND_CARE: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.DERMATOLOGY_WOUND_CARE]),
    ClinicalCategory.MUSCULOSKELETAL_PAIN: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.MUSCULOSKELETAL_PAIN]),
    ClinicalCategory.ENT_EYE_DENTAL: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.ENT_EYE_DENTAL]),
    ClinicalCategory.CHRONIC_NCD_MANAGEMENT: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.CHRONIC_NCD_MANAGEMENT]),
    ClinicalCategory.COMMUNICABLE_INFECTIOUS: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.COMMUNICABLE_INFECTIOUS]),
    ClinicalCategory.ONCOLOGY_SCREENING: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.ONCOLOGY_SCREENING]),
    ClinicalCategory.EMERGENCY_ESCALATION: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.EMERGENCY_ESCALATION]),
    ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE: list(DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.MENTAL_BEHAVIOURAL_SUBSTANCE]),

    # --- Rewritten: source list used query/triage/counseling framing ---
    ClinicalCategory.SYMPTOM_TRIAGE: [
        "Pyrexia of Unknown Origin", "Acute Abdominal Pain, Unspecified", "Chest Pain, Unspecified",
        "Dyspnea, Unspecified", "Headache, Unspecified (Red-Flag Workup)", "Altered Mental Status, Unspecified",
        "Persistent Vomiting, Unspecified", "Syncope and Collapse", "Hemorrhage, Unspecified Site",
        "Abnormal Weight Loss", "Palpitations", "Edema, Unspecified", "Generalized Weakness/Asthenia",
        "Fall in the Elderly, Mechanism Unspecified", "Mass/Lump, Unspecified Site",
    ],
    ClinicalCategory.GASTROINTESTINAL_HEALTH: [
        "Acute Watery Diarrhea", "Dysentery (Bloody Diarrhea)", "Cholera", "Typhoid Fever", "Acute Gastroenteritis",
        "Gastritis", "Peptic Ulcer Disease", "Gastroesophageal Reflux Disease (GERD)", "Intestinal Helminthiasis", "Amoebiasis",
        "Giardiasis", "Constipation", "Hemorrhoids", "Irritable Bowel Syndrome",
        "Inflammatory Bowel Disease (Crohn's / Ulcerative Colitis)", "Hepatitis A", "Hepatitis E",
        "Acute Appendicitis", "Intestinal Obstruction", "Liver Cirrhosis / Chronic Liver Disease",
        "Cholelithiasis / Cholecystitis", "Pancreatitis", "Inguinal Hernia", "Umbilical Hernia",
        "Colorectal Cancer", "Infantile Colic",
    ],
    ClinicalCategory.GENITOURINARY_MENS_HEALTH: [
        "Urinary Tract Infection", "Benign Prostatic Hyperplasia", "Prostate Cancer", "Erectile Dysfunction",
        "Male Infertility", "Chronic Kidney Disease", "Acute Kidney Injury", "Nephrotic Syndrome",
        "Urolithiasis (Kidney Stones)", "Hydrocele", "Varicocele", "Testicular Torsion", "Urinary Incontinence",
        "Bladder Outlet Obstruction", "Urinary Schistosomiasis (Bilharzia)",
    ],
    ClinicalCategory.NEUROLOGICAL_HEALTH: [
        "Tension Headache", "Migraine", "Seizure Disorder, New Onset", "Cerebrovascular Accident (Stroke), Sequelae",
        "Diabetic Peripheral Neuropathy", "Bell's Palsy", "Meningitis", "Encephalitis", "Cerebral Palsy",
        "Parkinson's Disease", "Trigeminal Neuralgia", "Guillain-Barre Syndrome",
        "Febrile Seizure", "Head Injury with Neurological Deficit", "Vertigo, Central", "Vertigo, Peripheral",
        "Tremor, Unspecified Etiology", "Neurocysticercosis",
    ],
    ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL: [
        "Normal Pregnancy, Antenatal Follow-up", "Gestational Diabetes", "Pre-eclampsia", "Eclampsia",
        "Placenta Previa", "Placental Abruption", "Ectopic Pregnancy", "Spontaneous Abortion / Miscarriage",
        "Postpartum Hemorrhage", "Puerperal Sepsis", "Mastitis", "Infertility, Female",
        "Menstrual Irregularity", "Menorrhagia", "Dysmenorrhea", "Polycystic Ovary Syndrome (PCOS)", "Uterine Fibroids",
        "Pelvic Inflammatory Disease", "Gonorrhea", "Chlamydia Infection", "Syphilis", "Congenital Syphilis",
        "HIV Infection, Antenatal", "Menopause", "Complications of Female Genital Mutilation/Cutting",
        "Obstetric Fistula", "Cervical Cancer", "Breast Cancer", "Twin Pregnancy", "Rh Isoimmunization",
    ],
    ClinicalCategory.CHILD_PEDIATRIC: [
        "Neonatal Jaundice", "Neonatal Sepsis", "Birth Asphyxia", "Prematurity / Low Birth Weight",
        "Fever in a Child Under Five, IMCI Danger Sign Evaluation", "Diarrhea with Dehydration, Pediatric",
        "Pneumonia, Pediatric", "Malaria, Pediatric", "Measles", "Mumps", "Rubella", "Pertussis (Whooping Cough)",
        "Diphtheria", "Acute Flaccid Paralysis (Suspected Poliomyelitis)", "Febrile Seizure",
        "Congenital Heart Disease", "Down Syndrome", "Cerebral Palsy",
        "Autism Spectrum Disorder, Diagnostic Evaluation", "Developmental Delay, Global", "Failure to Thrive",
        "Omphalitis", "Diaper (Napkin) Dermatitis", "Childhood Obesity",
        "Attention-Deficit/Hyperactivity Disorder (ADHD), Diagnostic Evaluation",
        "Sickle Cell Disease, Vaso-Occlusive Crisis, Pediatric", "Intussusception", "Pyloric Stenosis",
    ],
    ClinicalCategory.ADOLESCENT_HEALTH: [
        "Adolescent Pregnancy", "Acne Vulgaris", "Body Dysmorphic Concern / Disordered Eating Pattern",
        "Adolescent Depression", "Deliberate Self-Harm", "Substance Use, Adolescent-Onset",
        "Growth and Nutritional Assessment, Adolescent",
    ],
    ClinicalCategory.GERIATRIC_HEALTH: [
        "Polypharmacy-Related Adverse Effect", "Fall in the Elderly with Injury", "Dementia, Unspecified",
        "Alzheimer's Disease", "Frailty Syndrome", "Urinary Incontinence, Elderly", "Pressure Ulcer",
        "Elder Abuse or Neglect, Suspected", "Osteoporosis with Fragility Fracture",
        "Presbycusis (Age-Related Hearing Loss)", "Sarcopenia", "Parkinson's Disease",
    ],
    ClinicalCategory.EPIDEMIC_ENDEMIC_OUTBREAK: [
        "Malaria, Severe (Endemic Surge Context)", "Cholera", "Meningococcal Meningitis", "Lassa Fever",
        "Ebola Virus Disease", "Marburg Virus Disease", "Mpox (Monkeypox)", "Yellow Fever", "COVID-19",
        "Measles (Outbreak Context)", "Diphtheria (Outbreak Context)", "Rift Valley Fever", "Dengue Fever",
        "Chikungunya", "Anthrax", "Avian Influenza (H5N1)", "Poliomyelitis, Vaccine-Derived (Outbreak Context)",
        "Zika Virus Infection",
    ],
    ClinicalCategory.DISABILITY_REHABILITATION: [
        "Post-Stroke Hemiparesis, Rehabilitation Phase", "Post-Amputation Status, Prosthetic Rehabilitation",
        "Cerebral Palsy, Rehabilitation Phase", "Spinal Cord Injury", "Post-Polio Residual Paralysis",
        "Congenital Limb Deformity", "Clubfoot (Talipes Equinovarus)", "Hearing Impairment",
        "Visual Impairment, Low Vision", "Traumatic Brain Injury, Rehabilitation Phase",
        "Conflict-Related Limb Loss (Blast/Landmine Injury)",
    ],
    ClinicalCategory.PALLIATIVE_CHRONIC_CARE: [
        "Terminal Malignancy, Symptom Management", "End-Stage Renal Disease, Palliative Care",
        "Advanced HIV/AIDS, Palliative Care", "Chronic Intractable Pain, Palliative Management",
        "Advanced Heart Failure, Symptom Control", "Life-Limiting Congenital Condition, Pediatric Palliative Care",
    ],
}
# Coverage check: every ClinicalCategory has an entry in both dicts; validated
# by tests/import-time assertion in sampling.py, not restated per-category here.


# ==========================================================================
# CHRONIC CONDITIONS
# Long-term (>3 months), ongoing-management conditions. Used to seed
# ComplexityTier.TIER_2 ("Chronic") and TIER_3 ("Acute on Chronic") scenarios.
# ==========================================================================

CHRONIC_CONDITIONS: List[str] = [
    "Hypertension",
    "Type 2 Diabetes Mellitus",
    "Type 1 Diabetes Mellitus",
    "Asthma",
    "Chronic Obstructive Pulmonary Disease (COPD)",
    "Chronic Kidney Disease",
    "HIV/AIDS (on Antiretroviral Therapy)",
    "Sickle Cell Disease",
    "Epilepsy",
    "Chronic Heart Failure",
    "Chronic Hepatitis B",
    "Chronic Hepatitis C",
    "Hypothyroidism",
    "Hyperthyroidism",
    "Chronic Liver Disease / Cirrhosis",
    "Osteoarthritis",
    "Rheumatoid Arthritis",
    "Systemic Lupus Erythematosus",
    "Chronic Peptic Ulcer Disease",
    "Recurrent Depressive Disorder",
    "Generalized Anxiety Disorder",
    "Bipolar Disorder",
    "Schizophrenia",
    "Obesity",
    "Dyslipidemia",
    "Chronic Migraine",
    "Glaucoma",
    "Chronic Otitis Media",
    "Psoriasis",
    "Eczema / Atopic Dermatitis",
    "Vitiligo",
    "Chronic Venous Insufficiency",
    "Benign Prostatic Hyperplasia",
    "Chronic Lower Back Pain",
    "Osteoporosis",
    "Down Syndrome",
    "Cerebral Palsy",
    "Chronic Pancreatitis",
    "Inflammatory Bowel Disease",
    "Alcohol Use Disorder",
    "Opioid / Tramadol Use Disorder",
    "Cardiomyopathy",
    "Atrial Fibrillation",
    "Post-Stroke Chronic Disability",
    "Chronic Kidney Disease on Dialysis",
    "Parkinson's Disease",
    "Alzheimer's Disease",
    "Urinary Incontinence, Elderly",
]


# ==========================================================================
# COMPLEX CONDITIONS
# Multi-system, multi-comorbid, or diagnostically/therapeutically complex
# presentations. Used to seed ComplexityTier.TIER_4 and TIER_5 scenarios
# (comorbid / multi-source / acute-on-complex cases).
# ==========================================================================

COMPLEX_CONDITIONS: List[str] = [
    "HIV with Tuberculosis Co-infection",
    "Diabetic Triopathy: Diabetes with Chronic Kidney Disease and Retinopathy",
    "Cardiorenal Syndrome: Hypertensive Heart Disease with Heart Failure and CKD",
    "Severe Pre-eclampsia with HELLP Syndrome",
    "Multi-Drug Resistant Tuberculosis (MDR-TB)",
    "Severe Malaria with Acute Kidney Injury",
    "Sickle Cell Disease with Acute Chest Syndrome",
    "Diabetic Ketoacidosis at New-Onset Type 1 Diabetes Diagnosis",
    "HIV-Associated Cryptococcal Meningitis",
    "Postpartum Hemorrhage with Severe Anemia",
    "Cardiomyopathy with Atrial Fibrillation and Acute Decompensated Heart Failure",
    "Decompensated Liver Cirrhosis with Variceal Bleeding and Ascites",
    "Metabolic Syndrome: Obesity with T2DM, Hypertension, and Dyslipidemia",
    "CKD Stage 5 with Uncontrolled Hypertension and Renal Anemia",
    "Severe Acute Malnutrition with Concurrent Pneumonia in a Child Under 5",
    "Triple Comorbidity: Tuberculosis, HIV, and Diabetes",
    "Ectopic Pregnancy with Hypovolemic Shock",
    "Necrotizing Fasciitis Arising from a Diabetic Foot Ulcer",
    "Puerperal Sepsis with Multi-Organ Dysfunction",
    "Epilepsy with Comorbid Depression and Medication Non-Adherence",
    "Cardio-Renal-Anemia Syndrome: CHF with CKD and Anemia",
    "Neonatal Sepsis with Birth Asphyxia",
    "Severe Pre-eclampsia Superimposed on Chronic Hypertension",
    "Advanced HIV Disease (WHO Stage 4) with Kaposi Sarcoma",
    "Diabetic Peripheral Neuropathy with Foot Ulcer at Risk of Amputation",
    "Stroke with Aspiration Pneumonia and Dysphagia",
    "Polytrauma from Road Traffic Accident with Traumatic Brain Injury",
    "Snake Envenomation with Coagulopathy and Acute Kidney Injury",
    "Postmenopausal Osteoporosis with Hypertension and Prior Fragility Fracture",
    "Chronic Hepatitis B with Hepatocellular Carcinoma",
]
