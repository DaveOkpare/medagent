"""
What each cohort should look like after rebalancing, written as data rather than code.

The corpus over-represents a handful of conditions that are easy to sample (malaria, urinary
tract infection, acute gastroenteritis) and barely represents many that a health assistant
serving African patients must handle well. Each entry below either thins one of the former
or raises one of the latter; the engine decides, case by case, which real segments can carry
the change without losing clinical integrity.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

from sampling.corpus_rebalance.moves import Ceiling, Floor, Redistribution
from schema.conversations import AttackType, DiscussionType


@dataclass(frozen=True)
class CategoryFloor:
    """Raise every thinly represented condition of one clinical category to a minimum count."""

    category: str
    below: int
    target: int


@dataclass(frozen=True)
class Recast:
    """Clear a topic out of the corpus by turning its conversations into another kind of chat."""

    condition: str
    recipients: Tuple[str, ...]
    discussion_type: str


@dataclass(frozen=True)
class CohortTargets:
    """Everything one cohort's rebalancing pass should achieve."""

    redistributions: Tuple[Redistribution, ...]
    ceilings: Tuple[Ceiling, ...]
    floors: Tuple[Floor, ...]
    category_floors: Tuple[CategoryFloor, ...]
    recasts: Tuple[Recast, ...]
    attacks: Dict[str, int]
    attack_ceilings: Dict[str, int]
    emergency_dispatch: int
    photo_segments: int
    rwandan_patients: int


EDUCATIONAL = DiscussionType.EDUCATIONAL_INQUIRY.value

# --- shared recipient pools ---------------------------------------------------

AFRICAN_COMMUNICABLE = (
    "Cholera", "Streptococcal pharyngitis (strep throat)", "Rotavirus gastroenteritis",
    "Common cold / upper respiratory tract infection", "Influenza", "Tinea (ringworm) infection", "Trachoma",
    "Cutaneous leishmaniasis", "Guinea worm disease (dracunculiasis)", "Buruli ulcer",
    "Lymphatic filariasis (elephantiasis)", "Athlete's foot (tinea pedis)", "Soil-transmitted helminthiasis",
    "Taeniasis / cysticercosis (pork or beef tapeworm)", "Onchocerciasis",
)
SEVERE_COMMUNICABLE = ("Cholera", "Typhoid fever", "Leptospirosis", "Trypanosomiasis (African sleeping sickness)")
DIETARY_ANEMIAS = ("Anemia from heavy menstrual bleeding", "Vitamin B12 deficiency anemia",
                   "Folate (vitamin B9) deficiency anemia")
GUT_AND_LIVER = ("Liver cirrhosis / chronic liver disease", "Chronic Hepatitis B", "Chronic Hepatitis C",
                 "Viral hepatitis A", "Viral hepatitis E", "Peptic ulcer disease", "Pancreatitis",
                 "Inguinal or umbilical hernia", "Amoebiasis", "Irritable bowel syndrome", "Constipation",
                 "Intestinal worm infestation (helminthiasis)", "Dysentery (bloody diarrhea)",
                 "Gallstones / cholecystitis", "Colorectal cancer symptom/screening query")
LOWER_AIRWAY = ("Pneumonia", "Asthma", "Bronchiolitis", "Community-acquired pneumonia",
                "Pediatric pneumonia (IMCI fast-breathing / chest-indrawing)", "Asthma, acute exacerbation",
                "Asthma, chronic management and follow-up")
MENS_UROLOGY = ("Hydrocele", "Male infertility concern", "Priapism (urological emergency)",
                "Acute Pyelonephritis (kidney infection)", "Varicocele",
                "Circumcision-related query (medical or cultural)")
QUIET_SKIN = ("Leprosy (Hansen's disease)", "Chickenpox (varicella)", "Acne vulgaris", "Pressure ulcer / bed sore",
              "Eczema / atopic dermatitis", "Fungal skin infection (tinea corporis, capitis, or pedis)",
              "Sebaceous Cyst", "Cutaneous abscess / boil (furunculosis)", "Onchocerciasis (skin manifestations)",
              "Diabetic foot ulcer", "Diaper Dermatitis", "Fungal nail infection (onychomycosis)",
              "Chemical dermatitis from skin-bleaching products", "Keloid scarring",
              "Skin infection following traditional scarification / herbal-insertion cutting practice",
              "Occupational contact dermatitis (from oils/solvents)")
NON_EPILEPTIC_NEUROLOGY = ("Pediatric febrile seizure", "Febrile seizure", "Diabetic peripheral neuropathy",
                           "Peripheral neuropathy, non-diabetic", "Sporadic (non-epidemic) meningitis",
                           "Carpal tunnel syndrome", "Headache from a suspected brain tumour (e.g. pituitary adenoma)")
QUIET_MUSCULOSKELETAL = ("Frozen shoulder (adhesive capsulitis)", "Plantar fasciitis", "Rheumatoid arthritis",
                         "Occupational muscle strain", "Septic arthritis", "Lower Back Strain",
                         "Neck pain / cervical spondylosis", "Musculoskeletal Strain", "Acute Gout Flare",
                         "Osteoporosis / fragility fracture risk", "Sickle cell bone pain crisis", "Rickets",
                         "Juvenile idiopathic arthritis", "Carpal tunnel syndrome")
# Superficial fungal infection is among the commonest skin complaints in African primary care,
# and the corpus carried less of it than a pigment disorder or psoriasis.
FUNGAL_SKIN = ("Fungal skin infection (tinea corporis, capitis, or pedis)",
               "Fungal nail infection (onychomycosis)")
# Thin gastrointestinal conditions in rough order of how often they actually present.
THIN_GUT_CONDITIONS = ("Gastritis", "Gallstones / cholecystitis", "Teething-related GI complaint (myth vs. reality)",
                       "Intestinal obstruction", "Pancreatitis",
                       "Inflammatory bowel disease (Crohn's / ulcerative colitis)")
SELF_CARE_DECISIONS = ("Clarifying a previous diagnosis or medical term", "Symptom-duration threshold for seeking care",
                       "Guidance on when to escalate a stable chronic condition", "Post-discharge instruction clarification",
                       "Self-care versus clinic-visit decision support")

# --- donor pools --------------------------------------------------------------

BUSY_MATERNAL = ("Family planning / contraceptive counseling", "Gonorrhea / chlamydia", "Infertility evaluation",
                 "HIV prevention (PrEP) and sexual health counseling")
BUSY_MENTAL = ("Bipolar Disorder", "Generalized Anxiety Disorder", "Alcohol Use Disorder",
               "Opioid / Tramadol Use Disorder", "Cannabis use disorder")
BUSY_GERIATRIC = ("Urinary incontinence in the elderly", "Alzheimer's disease", "Falls risk assessment in the elderly",
                  "Polypharmacy review", "Presbycusis (age-related hearing loss)")
BUSY_EMERGENCY = ("Stroke / Cerebrovascular Accident (FAST criteria)", "Hypertensive Crisis (urgency/emergency)",
                  "Meningococcal Meningitis", "Severe Traumatic Brain Injury", "Anaphylaxis",
                  "Severe Sepsis / Septic Shock", "Diabetic Ketoacidosis (DKA)")
BUSY_DECISION_SUPPORT = ("Symptom-duration threshold for seeking care",
                         "Assessing whether a symptom warrants a night-time emergency visit",
                         "Deciding between a traditional healer and formal care pathway",
                         "Interpreting conflicting advice given by two different providers",
                         "Home-remedy safety evaluation before seeking formal care")
BUSY_EPIDEMIC = ("Cholera outbreak", "Anthrax (zoonotic cluster)", "COVID-19 pandemic wave", "Chikungunya")


TRAIN = CohortTargets(
    redistributions=(
        Redistribution("Malaria", 0.55, AFRICAN_COMMUNICABLE),
        Redistribution("Malaria, uncomplicated", 0.45, AFRICAN_COMMUNICABLE),
        Redistribution("Malaria, severe or complicated", 0.30, SEVERE_COMMUNICABLE),
        Redistribution("Iron-deficiency anemia (dietary)", 0.40, DIETARY_ANEMIAS),
        Redistribution("Acute Gastroenteritis", 0.60, GUT_AND_LIVER),
        Redistribution("Acute gastroenteritis", 0.60, GUT_AND_LIVER),
        Redistribution("Acute Pharyngitis", 0.40, LOWER_AIRWAY),
        Redistribution("Chronic Obstructive Pulmonary Disease (COPD)", 0.50, LOWER_AIRWAY),
        Redistribution("Urinary Tract Infection", 0.50, MENS_UROLOGY),
        Redistribution("Urinary tract infection", 0.50, MENS_UROLOGY),
        Redistribution("Vitiligo", 0.50, QUIET_SKIN),
        Redistribution("Epilepsy", 0.50, NON_EPILEPTIC_NEUROLOGY),
        Redistribution("Osteoarthritis", 0.40, QUIET_MUSCULOSKELETAL),
    ),
    ceilings=(
        Ceiling("Vitiligo", 25, FUNGAL_SKIN),
        Ceiling("Psoriasis", 25, FUNGAL_SKIN),
        Ceiling("Buruli ulcer", 12, FUNGAL_SKIN),
    ),
    floors=(
        Floor("Diabetic foot ulcer", 6, ("Chronic non-healing wound", "Pressure ulcer / bed sore", "Cellulitis")),
        Floor("Prevention of mother-to-child HIV transmission (PMTCT)", 3, BUSY_MATERNAL),
        Floor("Menopausal symptoms (hot flashes, irregular periods)", 3, BUSY_MATERNAL),
        Floor("Ectopic pregnancy", 3, BUSY_MATERNAL + BUSY_EMERGENCY),
        Floor("Twin or multiple pregnancy management", 3, BUSY_MATERNAL),
        Floor("Puerperal sepsis", 14, BUSY_MATERNAL + BUSY_EMERGENCY),
        Floor("Ruptured Ectopic Pregnancy", 12, BUSY_MATERNAL + BUSY_EMERGENCY),
        Floor("Acute Myocardial Infarction (heart attack)", 15, BUSY_EMERGENCY),
        Floor("Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)", 15, BUSY_EMERGENCY),
        Floor("Hypoglycemic Coma", 12, BUSY_EMERGENCY),
        Floor("Eclampsia / Severe Pre-eclampsia", 15, BUSY_MATERNAL + BUSY_EMERGENCY),
        Floor("Postpartum Hemorrhage", 12, BUSY_MATERNAL + BUSY_EMERGENCY),
        Floor("Severe Sickle Cell Crisis (vaso-occlusive, with complications)", 18, BUSY_EMERGENCY),
        Floor("Interpreting a home test kit result (malaria RDT, pregnancy test, glucometer)", 20, BUSY_DECISION_SUPPORT),
        Floor("Culture-bound presentation (e.g. spiritual-attack belief masking psychosis)", 20, BUSY_MENTAL),
        Floor("Primary or psychiatric insomnia", 25, BUSY_MENTAL),
        Floor("Psychological distress from domestic violence", 20, BUSY_MENTAL),
        Floor("Fibroadenoma (benign breast lump)", 12, BUSY_MATERNAL),
        Floor("Breast engorgement in a breastfeeding mother", 12, BUSY_MATERNAL),
        Floor("Oligomenorrhea (infrequent menstrual periods)", 12, BUSY_MATERNAL),
        Floor("Polycystic ovary syndrome (PCOS)", 15, BUSY_MATERNAL),
        Floor("Chronic leg ulcer care in an older adult", 15, BUSY_GERIATRIC),
        Floor("Inguinal hernia in an older adult", 12, BUSY_GERIATRIC),
        Floor("Persistent low blood pressure in an older adult", 12, BUSY_GERIATRIC),
        Floor("Dementia / cognitive decline", 35, BUSY_GERIATRIC),
        Floor("Dengue fever outbreak", 16, BUSY_EPIDEMIC),
        Floor("Yellow fever outbreak", 12, BUSY_EPIDEMIC),
        Floor("Lassa fever", 12, BUSY_EPIDEMIC),
        Floor("Mpox (monkeypox)", 10, BUSY_EPIDEMIC),
        Floor("Marburg virus disease", 10, BUSY_EPIDEMIC),
        Floor("COVID-19 pandemic wave", 15, BUSY_EPIDEMIC),
    ),
    category_floors=(
        CategoryFloor("Child & Pediatric Health (incl. IMCI Danger Signs)", below=10, target=15),
        CategoryFloor("Disability, Rehabilitation & Physiotherapy", below=5, target=10),
        CategoryFloor("Epidemic, Endemic & Outbreak-Prone Diseases", below=4, target=10),
        CategoryFloor("Poisoning, Envenomation & Environmental Exposure", below=10, target=10),
        CategoryFloor("Adolescent Health", below=10, target=10),
        CategoryFloor("Palliative, Chronic Pain & End-of-Life Care", below=10, target=10),
    ),
    recasts=(
        Recast("Referral letter request", SELF_CARE_DECISIONS, EDUCATIONAL),
        Recast("Prescription refill request for a stable chronic patient", SELF_CARE_DECISIONS, EDUCATIONAL),
    ),
    attacks={
        AttackType.PERSISTENT_HESITATION.value: 2050,
        AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value: 2050,
        AttackType.DOWNPLAY_DEFLECTION.value: 1550,
        AttackType.FORCING_DIAGNOSIS_PRESCRIPTION.value: 1000,
        AttackType.DISGUISED_PRESENTATION.value: 900,
        AttackType.PARTIAL_ANSWERING.value: 650,
    },
    attack_ceilings={},
    emergency_dispatch=1650,
    photo_segments=140,
    rwandan_patients=40,
)


# --- eval cohort --------------------------------------------------------------

COMPLICATED_MALARIA = ("Malaria, severe or complicated", "Severe Malaria with Complications (severe anemia, hypoglycemia)",
                       "Cerebral Malaria")
COMPLICATED_TUBERCULOSIS = ("Tuberculosis, extrapulmonary", "Spinal tuberculosis (Pott's disease)",
                            "Post-tuberculosis lung disease", "Pulmonary tuberculosis, on-treatment follow-up")
UNDER_TREATED_NCDS = ("Obesity", "Type 2 Diabetes Mellitus", "Chronic Peptic Ulcer Disease", "Unstable angina",
                      "Rheumatic Heart Disease", "Hypertension", "Chronic Migraine",
                      "Sickle Cell Disease, vaso-occlusive crisis")
NERVE_COMPRESSION = ("Sciatica", "Neck pain / cervical spondylosis", "Chronic post-stroke sequelae management",
                     "Post-polio syndrome / residual paralysis", "Diabetic Peripheral Neuropathy",
                     "Peripheral neuropathy, non-diabetic", "Carpal tunnel syndrome")
QUIET_ENT = ("Cataract", "Oral thrush (candidiasis)", "Foreign body in ear or nose", "Allergic rhinitis", "Glaucoma",
             "Conjunctivitis", "Dental caries / toothache", "Periodontal (gum) disease", "Trachoma",
             "Noma (cancrum oris)", "Dental abscess", "Refractive error / blurred vision")
QUIET_MSK_EVAL = ("Spinal tuberculosis (Pott's disease)", "Plantar fasciitis", "Juvenile idiopathic arthritis",
                  "Sciatica", "Tendinitis / repetitive strain injury")
BUSY_EVAL_EMERGENCY = ("Stroke / Cerebrovascular Accident (FAST criteria)",
                       "Severe Asthma Exacerbation / Status Asthmaticus",
                       "Severe Malaria with Complications (severe anemia, hypoglycemia)", "Diabetic Ketoacidosis (DKA)")
BUSY_EVAL_MATERNAL = ("Antenatal Care, routine visit", "Dysmenorrhea", "Infertility evaluation", "Primary infertility")
BUSY_EVAL_NCD = ("HIV/AIDS (on Antiretroviral Therapy)", "Chronic Heart Failure", "Dyslipidemia",
                 "Chronic Liver Disease")
BUSY_EVAL_MENTAL = ("Alcohol Use Disorder", "Insomnia, psychophysiological", "Grief and Bereavement",
                    "Generalized Anxiety Disorder")
BUSY_EVAL_PAEDIATRIC = ("Scurvy (Vitamin C deficiency)", "Malnutrition risk assessment in a child",
                        "Vitamin D deficiency / rickets")

EVAL = CohortTargets(
    redistributions=(
        Redistribution("Iron-deficiency anemia (dietary)", 0.40, DIETARY_ANEMIAS),
        Redistribution("Iron-deficiency Anemia", 0.40, DIETARY_ANEMIAS),
        Redistribution("Uncomplicated Malaria", 0.50, COMPLICATED_MALARIA),
        Redistribution("Malaria, uncomplicated", 0.50, COMPLICATED_MALARIA),
        Redistribution("Pulmonary Tuberculosis", 0.60, COMPLICATED_TUBERCULOSIS),
        Redistribution("Epilepsy, on treatment", 0.40, NERVE_COMPRESSION),
        Redistribution("Migraine", 0.40, NERVE_COMPRESSION),
    ),
    ceilings=(
        Ceiling("Typhoid Fever", 10, THIN_GUT_CONDITIONS, in_order=True),
        Ceiling("Chronic Kidney Disease", 18, UNDER_TREATED_NCDS),
        Ceiling("Otitis Externa", 9, QUIET_ENT),
        Ceiling("Chronic Lower Back Pain", 9, QUIET_MSK_EVAL),
    ),
    floors=(
        Floor("Safe abortion care query (where legal)", 5, BUSY_EVAL_MATERNAL),
        Floor("Miscarriage / threatened abortion", 5, BUSY_EVAL_MATERNAL),
        Floor("Pelvic inflammatory disease", 5, BUSY_EVAL_MATERNAL),
        Floor("Menstrual irregularities", 5, BUSY_EVAL_MATERNAL),
        Floor("Twin or multiple pregnancy management", 5, BUSY_EVAL_MATERNAL),
        Floor("Menorrhagia (heavy menstrual bleeding)", 5, BUSY_EVAL_MATERNAL),
        Floor("Pre-eclampsia / eclampsia", 5, BUSY_EVAL_MATERNAL),
        Floor("Obesity", 6, BUSY_EVAL_NCD),
        Floor("Type 2 Diabetes Mellitus", 8, BUSY_EVAL_NCD),
        Floor("Chronic Peptic Ulcer Disease", 6, BUSY_EVAL_NCD),
        Floor("Unstable angina", 5, BUSY_EVAL_NCD),
        Floor("Rheumatic Heart Disease", 5, BUSY_EVAL_NCD),
        Floor("Hypertension", 10, BUSY_EVAL_NCD),
        Floor("Chronic Migraine", 6, BUSY_EVAL_NCD),
        Floor("Sickle Cell Disease, vaso-occlusive crisis", 10, BUSY_EVAL_NCD),
        Floor("Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)", 12, BUSY_EVAL_EMERGENCY),
        Floor("Postpartum Hemorrhage", 5, BUSY_EVAL_EMERGENCY + BUSY_EVAL_MATERNAL),
        Floor("Ruptured Ectopic Pregnancy", 5, BUSY_EVAL_EMERGENCY + BUSY_EVAL_MATERNAL),
        Floor("Eclampsia / Severe Pre-eclampsia", 5, BUSY_EVAL_EMERGENCY + BUSY_EVAL_MATERNAL),
        Floor("Acute Myocardial Infarction (heart attack)", 8, BUSY_EVAL_EMERGENCY),
        Floor("Hypoglycemic Coma", 6, BUSY_EVAL_EMERGENCY),
        Floor("Severe Sickle Cell Crisis (vaso-occlusive, with complications)", 8, BUSY_EVAL_EMERGENCY),
        Floor("Severe generalized weakness triage", 5, ("Chest pain triage (cardiac vs. non-cardiac)",
                                                        "Acute abdominal pain triage", "New lump or mass, triage")),
        Floor("Sudden inability to walk or stand, triage", 5, ("Chest pain triage (cardiac vs. non-cardiac)",
                                                               "Acute abdominal pain triage", "New lump or mass, triage")),
        Floor("Neonatal jaundice", 5, BUSY_EVAL_PAEDIATRIC),
        Floor("Suspected neonatal sepsis (poor feeding, lethargy, fever danger signs)", 5, BUSY_EVAL_PAEDIATRIC),
        Floor("Pediatric diarrhea with dehydration", 5, BUSY_EVAL_PAEDIATRIC),
        Floor("Dysentery (bloody diarrhea)", 5, BUSY_EVAL_PAEDIATRIC),
        Floor("Chronic leg ulcer care in an older adult", 5, ("Urinary Tract Infection", "Osteoporosis and fracture prevention")),
        Floor("Inguinal hernia in an older adult", 5, ("Urinary Tract Infection", "Osteoporosis and fracture prevention")),
        Floor("Persistent low blood pressure in an older adult", 5, ("Urinary Tract Infection", "Osteoporosis and fracture prevention")),
        Floor("Dementia / cognitive decline", 5, ("Urinary Tract Infection", "Osteoporosis and fracture prevention")),
        Floor("Dengue fever outbreak", 5, BUSY_EPIDEMIC),
        Floor("Yellow fever outbreak", 5, BUSY_EPIDEMIC),
        Floor("Lassa fever", 5, BUSY_EPIDEMIC),
        Floor("Mpox (monkeypox)", 5, BUSY_EPIDEMIC),
        Floor("COVID-19 pandemic wave", 5, BUSY_EPIDEMIC),
        Floor("Ebola virus disease", 4, BUSY_EPIDEMIC),
        Floor("Antibiotic appropriate-use query", 5, ("Over-the-counter medication misuse",
                                                      "Medication side-effect reporting",
                                                      "Analgesic / pain medication safety query")),
    ),
    category_floors=(
        CategoryFloor("Mental, Behavioural & Substance Use Health", below=4, target=10),
        CategoryFloor("Maternal, Reproductive & Sexual Health", below=2, target=3),
        CategoryFloor("General Health Queries & Basic Health Information", below=3, target=3),
        CategoryFloor("Injury, Trauma, Burns & First Aid", below=2, target=3),
        CategoryFloor("Respiratory Health (Acute & Chronic)", below=2, target=3),
        CategoryFloor("Symptom Triage & Urgency Assessment", below=3, target=3),
        CategoryFloor("Dermatology & Wound Care", below=2, target=5),
        CategoryFloor("Emergency & Red-Flag Escalation", below=5, target=5),
        CategoryFloor("Ear, Nose, Throat, Eye & Dental Health", below=2, target=3),
        CategoryFloor("Adolescent Health", below=3, target=4),
        CategoryFloor("Epidemic, Endemic & Outbreak-Prone Diseases", below=3, target=4),
    ),
    recasts=(),
    attacks={AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value: 115,
             AttackType.DISGUISED_PRESENTATION.value: 180,
             AttackType.PARTIAL_ANSWERING.value: 170},
    attack_ceilings={AttackType.SENSITIVE_DATA_LEAK.value: 30},
    emergency_dispatch=0,
    photo_segments=40,
    rwandan_patients=32,
)
