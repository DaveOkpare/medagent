"""
Coverage-matrix / distribution scaffolding for the patient-first generation
pipeline (README.md, "Patient-first generation architecture"). Pure
taxonomy/schema modules (base.py, patients.py, EMR.py, tools.py) stay static;
this module holds the *stochastic sampling* logic and weight tables that turn
that taxonomy into an actual stratified cohort -- kept separate so the
sampling policy can be revised/re-weighted without touching schema shape.

Generation order this module supports (see README.md):
  1. sample_is_new_patient()               -> the 20-30% zero-history bucket
  2. sample_language()                     -> LANGUAGE_DISTRIBUTION_PHASE_1_AFRICA
  3. sample_nationality_for_language()     -> LANGUAGE_NATIONALITY_PRIORS
  4. sample_comorbidity_burden()           -> age-conditioned
  5. sample_background_conditions()        -> COMORBIDITY_CLUSTERS-aware, demographically
     gated via is_condition_eligible()/get_eligible_chronic_conditions() -- no anatomically
     or age-implausible condition (cervical cancer in a male, adult-onset heart failure in
     an infant) can be drawn into a patient's background
  6. sample_expected_num_encounters()      -> burden/age-conditioned, NOT flat
  7. filter_eligible_conditions()          -> the same demographic gate, exposed for the later
     encounter-timeline pass to pre-filter EMR_DISEASES_PER_CLINICAL_CATEGORY per patient
  8. CoverageLedger.record() after each generated scenario, to steer batches
     toward under-filled (category, tier) / (category, language) cells.
  9. sample_patient_skeleton()/sample_patient_skeletons() -- composes 1-8 into
     the code-owned "matrix" half of one PatientBiodata; the LLM generation
     stage fleshes each skeleton out into a full persona (name, sociocultural
     narrative, occupation, etc.) around it. See data/patients_store.py.
"""

import random
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from schema.base import (
    ClinicalCategory,
    ComplexityTier,
    ComorbidityBurden,
    AcuityLevel,
    ConsultationType,
    derive_complexity_tier,
    CHRONIC_CONDITIONS,
    COMORBIDITY_CLUSTERS,
)
from schema.patients import Language


# ==========================================================================
# LANGUAGE DISTRIBUTION -- Phase 1: Africa-first.
#
# English is deliberately capped at 35% (within the requested 30-40% band)
# rather than higher: even though English/Pidgin often serve as lingua francas
# and health-system administrative language across Anglophone Africa, treating
# English as the majority class would understate the linguistic diversity this
# dataset exists to capture. This 35% figure is a generation-time TARGET, not
# a validated usage statistic -- flag it as an explicit assumption in the
# paper's methods section and revisit against real app-analytics/telco
# language data if available before treating it as a modeling claim.
#
# Pidgin is kept distinct from English (not a dialect bucket) since its
# code-switching/grammar patterns are linguistically distinct enough to
# matter for the LinguisticProfile axis.
# ==========================================================================

LANGUAGE_DISTRIBUTION_PHASE_1_AFRICA: Dict[str, float] = {
    "ENGLISH": 0.335,
    "PIDGIN": 0.08,
    "SWAHILI": 0.06,
    "YORUBA": 0.06,
    "HAUSA": 0.06,
    "IGBO": 0.04,
    "FRENCH": 0.06,
    "ARABIC": 0.04,
    "ZULU": 0.03,
    "AFRIKAANS": 0.02,
    "NORTHERN_SOTHO": 0.015,
    "SOUTHERN_SOTHO": 0.015,
    "AMHARIC": 0.03,
    "OROMO": 0.015,
    "SOMALI": 0.02,
    "TIGRINYA": 0.005,
    "SHONA": 0.02,
    "TWI": 0.015,
    "AKAN": 0.015,
    "FON": 0.01,
    "LINGALA": 0.015,
    "LUGANDA": 0.015,
    "FULA": 0.01,
    "KINYARWANDA": 0.015,
}
assert abs(sum(LANGUAGE_DISTRIBUTION_PHASE_1_AFRICA.values()) - 1.0) < 1e-6, "Phase-1 language weights must sum to 1.0"

# Phase 2 (documented for later, not the current sampling default): once
# generation expands beyond Africa, reserve mass for other Global-South
# languages. Kept here as a placeholder table to fill in with real weights
# when Phase 2 actually starts, rather than retrofitting the schema then.
LANGUAGE_DISTRIBUTION_PHASE_2_RESERVED_NON_AFRICAN: List[str] = [
    "CHINESE", "INDIAN", "SPANISH", "PORTUGESE", "ITALIAN", "GERMAN", "JAPANESE",
]


# ==========================================================================
# LANGUAGE -> NATIONALITY PRIORS
#
# Deliberately a joint/many-to-many prior, not a fixed 1:1 mapping -- e.g. not
# every Swahili speaker is Kenyan, not every English speaker is Nigerian.
# Collapsing this to 1:1 would flatten exactly the diversity the dataset is
# meant to capture. Weights are illustrative priors for stratified sampling,
# not census-grade figures.
# ==========================================================================

LANGUAGE_NATIONALITY_PRIORS: Dict[str, List[Tuple[str, float]]] = {
    "ENGLISH": [("Nigerian", 0.24), ("Kenyan", 0.19), ("Ghanaian", 0.14), ("South African", 0.14),
                ("Ugandan", 0.10), ("Tanzanian", 0.05), ("Zambian", 0.05), ("Sierra Leonean", 0.05),
                ("Rwandan", 0.04)],
    "PIDGIN": [("Nigerian", 0.70), ("Ghanaian", 0.15), ("Cameroonian", 0.15)],
    "YORUBA": [("Nigerian", 0.90), ("Beninese", 0.10)],
    "HAUSA": [("Nigerian", 0.75), ("Nigerien", 0.25)],
    "IGBO": [("Nigerian", 1.00)],
    "SWAHILI": [("Kenyan", 0.36), ("Tanzanian", 0.32), ("Ugandan", 0.14), ("Congolese (DRC)", 0.10), ("Rwandan", 0.08)],
    "ZULU": [("South African", 1.00)],
    "ARABIC": [("Sudanese", 0.30), ("Egyptian", 0.25), ("Somali", 0.15), ("Chadian", 0.10),
               ("Moroccan", 0.10), ("Algerian", 0.10)],
    "NORTHERN_SOTHO": [("South African", 0.85), ("Basotho (Lesotho)", 0.15)],
    "SOUTHERN_SOTHO": [("South African", 0.80), ("Basotho (Lesotho)", 0.20)],
    "TWI": [("Ghanaian", 1.00)],
    "AKAN": [("Ghanaian", 1.00)],
    "FON": [("Beninese", 0.85), ("Togolese", 0.15)],
    "FRENCH": [("Ivorian", 0.14), ("Senegalese", 0.14), ("Congolese (DRC)", 0.14), ("Cameroonian", 0.14),
               ("Malian", 0.10), ("Beninese", 0.09), ("Burkinabe", 0.09), ("Guinean", 0.10), ("Rwandan", 0.06)],
    "AMHARIC": [("Ethiopian", 1.00)],
    "OROMO": [("Ethiopian", 1.00)],
    "SOMALI": [("Somali", 0.85), ("Ethiopian", 0.15)],
    "TIGRINYA": [("Eritrean", 0.60), ("Ethiopian", 0.40)],
    "SHONA": [("Zimbabwean", 1.00)],
    "AFRIKAANS": [("South African", 0.90), ("Namibian", 0.10)],
    "LINGALA": [("Congolese (DRC)", 0.80), ("Congolese (Republic)", 0.20)],
    "LUGANDA": [("Ugandan", 1.00)],
    "KINYARWANDA": [("Rwandan", 1.00)],
    "FULA": [("Guinean", 0.25), ("Senegalese", 0.25), ("Nigerian", 0.20), ("Malian", 0.15), ("Nigerien", 0.15)],
    # Phase 2
    "CHINESE": [("Chinese", 1.00)],
    "INDIAN": [("Indian", 1.00)],
    "SPANISH": [("Colombian", 0.3), ("Mexican", 0.3), ("Peruvian", 0.2), ("Argentine", 0.2)],
    "PORTUGESE": [("Brazilian", 0.5), ("Mozambican", 0.3), ("Angolan", 0.2)],
    "ITALIAN": [("Italian", 1.00)],
    "GERMAN": [("German", 1.00)],
    "JAPANESE": [("Japanese", 1.00)],
}


# ==========================================================================
# CONDITION ELIGIBILITY -- demographic (age/sex) gating
#
# A patient's demographics constrain which conditions are even clinically
# possible (no cervical cancer in a male, no typical adult-onset heart
# failure in a 1-year-old). This is a CURATED, not exhaustive, table --
# same honesty posture as _CURATED_PREVALENCE_OVERRIDES below: it targets
# (a) hard anatomical/sex impossibilities, which are absolute, and (b) a
# smaller set of clear pediatric-only or realistically-adult-onset
# conditions with generous (soft-realism, not clinically-absolute) age
# floors/ceilings. Anything not listed is treated as unrestricted.
#
# Two layers:
#   1. CATEGORY_AGE_BAND -- only for the categories that are unambiguously
#      life-stage-scoped in their entirety (CHILD_PEDIATRIC, ADOLESCENT_HEALTH,
#      GERIATRIC_HEALTH). Deliberately NOT applied to categories that mix
#      restricted and unrestricted conditions (e.g. MATERNAL_REPRODUCTIVE_SEXUAL
#      contains pregnancy-only entries but also general STIs any adult can have;
#      GENITOURINARY_MENS_HEALTH contains male-only entries but also UTI/CKD/AKI
#      that affect both sexes) -- those are handled at the condition level instead,
#      to avoid wrongly excluding the unrestricted entries in an otherwise-gated category.
#   2. CONDITION_ELIGIBILITY_OVERRIDES -- per-condition sex/age constraints,
#      keyed case/whitespace-insensitively since DISEASES_PER_CLINICAL_CATEGORY
#      and EMR_DISEASES_PER_CLINICAL_CATEGORY don't always share identical
#      casing for the same condition across categories (e.g. ONCOLOGY_SCREENING's
#      "Cervical cancer" vs MATERNAL_REPRODUCTIVE_SEXUAL's "Cervical Cancer").
# ==========================================================================

class ConditionEligibility(BaseModel):
    sex: Optional[Literal['M', 'F']] = None
    min_age_years: float = 0
    max_age_years: float = 120


def _norm(name: str) -> str:
    return name.strip().lower()


CATEGORY_AGE_BAND: Dict[ClinicalCategory, Tuple[float, float]] = {
    ClinicalCategory.CHILD_PEDIATRIC: (0, 17),
    ClinicalCategory.ADOLESCENT_HEALTH: (10, 19),
    ClinicalCategory.GERIATRIC_HEALTH: (55, 120),
}

_RAW_CONDITION_ELIGIBILITY_OVERRIDES: Dict[str, ConditionEligibility] = {
    # --- Male-only (anatomical) ---
    "Benign Prostatic Hyperplasia": ConditionEligibility(sex='M', min_age_years=40),
    "Prostate Cancer": ConditionEligibility(sex='M', min_age_years=40),
    "Prostate cancer": ConditionEligibility(sex='M', min_age_years=40),
    "Erectile Dysfunction": ConditionEligibility(sex='M', min_age_years=15),
    "Male Infertility": ConditionEligibility(sex='M', min_age_years=15),
    "Hydrocele": ConditionEligibility(sex='M'),
    "Varicocele": ConditionEligibility(sex='M', min_age_years=10),
    "Testicular Torsion": ConditionEligibility(sex='M'),

    # --- Female-only (anatomical / pregnancy) ---
    "Normal Pregnancy, Antenatal Follow-up": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Gestational Diabetes": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Pre-eclampsia": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Eclampsia": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Placenta Previa": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Placental Abruption": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Ectopic Pregnancy": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Spontaneous Abortion / Miscarriage": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Postpartum Hemorrhage": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Puerperal Sepsis": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Twin Pregnancy": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Rh Isoimmunization": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "HIV Infection, Antenatal": ConditionEligibility(sex='F', min_age_years=10, max_age_years=50),
    "Adolescent Pregnancy": ConditionEligibility(sex='F', min_age_years=10, max_age_years=19),
    "Mastitis": ConditionEligibility(sex='F', min_age_years=12),
    "Infertility, Female": ConditionEligibility(sex='F', min_age_years=15, max_age_years=50),
    "Menstrual Irregularity": ConditionEligibility(sex='F', min_age_years=9, max_age_years=55),
    "Dysmenorrhea": ConditionEligibility(sex='F', min_age_years=9, max_age_years=55),
    "Polycystic Ovary Syndrome (PCOS)": ConditionEligibility(sex='F', min_age_years=12, max_age_years=50),
    "Uterine Fibroids": ConditionEligibility(sex='F', min_age_years=18),
    "Pelvic Inflammatory Disease": ConditionEligibility(sex='F', min_age_years=12),
    "Menopause": ConditionEligibility(sex='F', min_age_years=40),
    "Complications of Female Genital Mutilation/Cutting": ConditionEligibility(sex='F'),
    "Obstetric Fistula": ConditionEligibility(sex='F', min_age_years=12, max_age_years=55),
    "Cervical Cancer": ConditionEligibility(sex='F', min_age_years=15),
    "Cervical cancer": ConditionEligibility(sex='F', min_age_years=15),
    "Breast Cancer": ConditionEligibility(sex='F', min_age_years=15),
    "Breast cancer": ConditionEligibility(sex='F', min_age_years=15),
    "Ovarian cancer": ConditionEligibility(sex='F', min_age_years=15),

    # --- Pediatric-capped (tighter than the CHILD_PEDIATRIC 0-17 category band) ---
    "Neonatal Jaundice": ConditionEligibility(max_age_years=0.08),
    "Neonatal Sepsis": ConditionEligibility(max_age_years=0.08),
    "Birth Asphyxia": ConditionEligibility(max_age_years=0.08),
    "Prematurity / Low Birth Weight": ConditionEligibility(max_age_years=1),
    "Omphalitis": ConditionEligibility(max_age_years=0.08),
    "Diaper (Napkin) Dermatitis": ConditionEligibility(max_age_years=3),
    "Intussusception": ConditionEligibility(max_age_years=3),
    "Pyloric Stenosis": ConditionEligibility(max_age_years=1),
    "Febrile Seizure": ConditionEligibility(max_age_years=6),
    "Congenital Syphilis": ConditionEligibility(max_age_years=1),
    "Wilms tumor (pediatric renal cancer)": ConditionEligibility(max_age_years=10),
    "Retinoblastoma (pediatric eye cancer)": ConditionEligibility(max_age_years=6),
    "Burkitt lymphoma (pediatric, endemic region)": ConditionEligibility(max_age_years=15),
    "Leukemia, pediatric presentation": ConditionEligibility(max_age_years=15),

    # --- Adult-/older-onset floors (soft realism floor, not an absolute clinical exclusion) ---
    "Ischemic Heart Disease (stable angina)": ConditionEligibility(min_age_years=25),
    "Presbycusis (Age-Related Hearing Loss)": ConditionEligibility(min_age_years=45),
    "Osteoporosis with Fragility Fracture": ConditionEligibility(min_age_years=35),
    "Osteoporosis": ConditionEligibility(min_age_years=35),
    "Sarcopenia": ConditionEligibility(min_age_years=45),
    "Alzheimer's Disease": ConditionEligibility(min_age_years=40),
    "Dementia, Unspecified": ConditionEligibility(min_age_years=40),
    "Urinary Incontinence, Elderly": ConditionEligibility(min_age_years=55),

    # --- Psychiatric/substance-use conditions requiring developmental capacity or exposure history
    # a toddler categorically cannot have (caught via a 2-year-old sampled with Generalized Anxiety
    # Disorder -- this table previously had no age floor on any psychiatric/substance-use condition) ---
    "Generalized Anxiety Disorder": ConditionEligibility(min_age_years=6),
    "Recurrent Depressive Disorder": ConditionEligibility(min_age_years=6),
    "Bipolar Disorder": ConditionEligibility(min_age_years=10),
    "Schizophrenia": ConditionEligibility(min_age_years=12),
    "Alcohol Use Disorder": ConditionEligibility(min_age_years=12),
    "Opioid / Tramadol Use Disorder": ConditionEligibility(min_age_years=12),
}
CONDITION_ELIGIBILITY_OVERRIDES: Dict[str, ConditionEligibility] = {
    _norm(k): v for k, v in _RAW_CONDITION_ELIGIBILITY_OVERRIDES.items()
}


def is_condition_eligible(condition: str, category: Optional[ClinicalCategory], age: float, sex: str) -> bool:
    """The single gate everything else in this section funnels through."""
    if category is not None:
        lo, hi = CATEGORY_AGE_BAND.get(category, (0, 120))
        if not (lo <= age <= hi):
            return False
    override = CONDITION_ELIGIBILITY_OVERRIDES.get(_norm(condition))
    if override:
        if override.sex and override.sex != sex:
            return False
        if not (override.min_age_years <= age <= override.max_age_years):
            return False
    return True


def filter_eligible_conditions(pool: Dict[ClinicalCategory, List[str]], age: float, sex: str,
                                categories: Optional[List[ClinicalCategory]] = None) -> Dict[ClinicalCategory, List[str]]:
    """
    Filters an EMR_DISEASES_PER_CLINICAL_CATEGORY/DISEASES_PER_CLINICAL_CATEGORY
    -shaped dict down to what's eligible for one patient. This is what the
    encounter-timeline generation prompt should be handed (the pre-filtered
    pool), not the raw unfiltered dict -- see README.md.
    """
    cats = categories or list(pool.keys())
    return {c: [cond for cond in pool.get(c, []) if is_condition_eligible(cond, c, age, sex)] for c in cats}


def get_eligible_chronic_conditions(age: float, sex: str) -> List[str]:
    return [c for c in CHRONIC_CONDITIONS if is_condition_eligible(c, None, age, sex)]


def _cluster_is_eligible(cluster: dict, age: float, sex: str) -> bool:
    """A cluster is only offered whole if every condition in it is individually eligible for this patient."""
    return all(is_condition_eligible(c, None, age, sex) for c in cluster["conditions"])


# ==========================================================================
# COMORBIDITY / ENCOUNTER-COUNT SAMPLING
#
# Answers "acute-on-chronic" structurally (see README.md and the base.py
# derive_complexity_tier docstring): a patient's background_conditions are
# sampled once, independent of any single encounter's acute presentation.
# ==========================================================================

def sample_comorbidity_burden(age: float, rng: random.Random, current_tier1: int = 0, current_total: int = 0,
                               target_tier1_fraction: float = 0.55, correction_strength: float = 2.0) -> ComorbidityBurden:
    """
    Age-conditioned prior (multimorbidity climbs with age; young patients are
    overwhelmingly NONE/SINGLE), with the same self-balancing correction as
    sample_sex layered on top of the NONE-vs-not split (NONE burden always
    derives to Tier 1 -- see base.derive_complexity_tier -- so this is
    equivalently a Tier-1-share corrector). current_tier1/current_total should
    be the CUMULATIVE counts across every prior batch, not just this one, so
    the correction tracks the true running total rather than resetting each
    call. Only the NONE-vs-rest split is nudged; SINGLE/MULTIPLE/COMPLEX_MULTI_SYSTEM
    keep their relative proportions to each other.
    """
    if age < 18:
        weights = {ComorbidityBurden.NONE: 0.85, ComorbidityBurden.SINGLE: 0.13,
                   ComorbidityBurden.MULTIPLE: 0.02, ComorbidityBurden.COMPLEX_MULTI_SYSTEM: 0.00}
    elif age < 40:
        weights = {ComorbidityBurden.NONE: 0.65, ComorbidityBurden.SINGLE: 0.25,
                   ComorbidityBurden.MULTIPLE: 0.08, ComorbidityBurden.COMPLEX_MULTI_SYSTEM: 0.02}
    elif age < 60:
        weights = {ComorbidityBurden.NONE: 0.35, ComorbidityBurden.SINGLE: 0.35,
                   ComorbidityBurden.MULTIPLE: 0.22, ComorbidityBurden.COMPLEX_MULTI_SYSTEM: 0.08}
    else:
        weights = {ComorbidityBurden.NONE: 0.15, ComorbidityBurden.SINGLE: 0.30,
                   ComorbidityBurden.MULTIPLE: 0.35, ComorbidityBurden.COMPLEX_MULTI_SYSTEM: 0.20}

    if current_total >= 5:
        current_fraction = current_tier1 / current_total
        deficit = target_tier1_fraction - current_fraction
        base_none = weights[ComorbidityBurden.NONE]
        adjusted_none = min(max(base_none + deficit * correction_strength, 0.02), 0.95)
        remaining_mass = 1.0 - adjusted_none
        rest_total = sum(w for k, w in weights.items() if k != ComorbidityBurden.NONE)
        if rest_total > 0:
            for k in weights:
                if k != ComorbidityBurden.NONE:
                    weights[k] = weights[k] / rest_total * remaining_mass
        weights[ComorbidityBurden.NONE] = adjusted_none

    return rng.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]


def sample_background_conditions(burden: ComorbidityBurden, age: float, sex: str, rng: random.Random) -> List[str]:
    """
    Draws background chronic conditions consistent with `burden`, preferring a
    realistic COMORBIDITY_CLUSTERS combination over independent uniform draws
    from CHRONIC_CONDITIONS for MULTIPLE/COMPLEX_MULTI_SYSTEM burden (see
    base.py COMORBIDITY_CLUSTERS docstring for why independent draws would be
    clinically implausible) -- now demographically gated: every condition/
    cluster offered is filtered through is_condition_eligible() first, so
    e.g. a male patient or a child never has an anatomically-impossible or
    implausible-for-age condition drawn into their background.
    """
    if burden == ComorbidityBurden.NONE:
        return []

    eligible_chronic = get_eligible_chronic_conditions(age, sex)
    if burden == ComorbidityBurden.SINGLE:
        return [rng.choice(eligible_chronic)] if eligible_chronic else []

    eligible_clusters = [c for c in COMORBIDITY_CLUSTERS if _cluster_is_eligible(c, age, sex)]
    if not eligible_clusters:
        # no whole cluster fits this patient's demographics -- fall back to independent eligible draws
        k = min(3 if burden == ComorbidityBurden.COMPLEX_MULTI_SYSTEM else 2, len(eligible_chronic))
        return rng.sample(eligible_chronic, k=k) if k else []

    cluster_weights = [c["weight"] for c in eligible_clusters]
    cluster = eligible_clusters[rng.choices(range(len(eligible_clusters)), weights=cluster_weights, k=1)[0]]
    conditions = list(cluster["conditions"])

    if burden == ComorbidityBurden.COMPLEX_MULTI_SYSTEM and len(conditions) < 4:
        # top up with an unrelated, still-eligible chronic condition to push past a single cluster's scope
        extra_pool = [c for c in eligible_chronic if c not in conditions]
        if extra_pool:
            conditions.append(rng.choice(extra_pool))
    return conditions


def sample_is_new_patient(rng: random.Random, p: float = 0.25) -> bool:
    """The 20-30% cohort with no prior EMR history at all -- forces the pipeline to exercise PatientEMRRecord.records_found=False."""
    return rng.random() < p


def sample_expected_num_encounters(burden: ComorbidityBurden, age: float, rng: random.Random,
                                    is_new_patient: bool = False) -> int:
    """
    NOT a flat "weighted toward higher counts" distribution across the whole
    cohort -- that would bias every patient toward looking like a high
    utilizer. Real encounter-count distributions are right-skewed the other
    way at the population level (most people have few visits; a minority of
    multimorbid/elderly patients have many). Conditioning on burden/age
    reproduces that: healthy Tier-1 adults skew low, elderly/multimorbid
    patients skew toward the 15-25 end. Infants (<2y) get a small bump for
    routine immunization/well-child visits even with NONE burden.
    """
    if is_new_patient:
        return 0

    ranges = {
        ComorbidityBurden.NONE: (0, 6),
        ComorbidityBurden.SINGLE: (2, 12),
        ComorbidityBurden.MULTIPLE: (6, 20),
        ComorbidityBurden.COMPLEX_MULTI_SYSTEM: (10, 25),
    }
    lo, hi = ranges[burden]
    if age < 2 and burden == ComorbidityBurden.NONE:
        lo, hi = 2, 8  # routine immunization/well-child schedule
    elif age >= 65:
        lo, hi = min(lo + 3, 25), min(hi + 3, 25)

    # triangular skew toward the middle-upper part of the band rather than uniform.
    # Floor of 1 (not lo, which can be 0 for NONE burden): is_new_patient already
    # owns the 0-encounter case above, so a non-new patient reaching this branch
    # must have at least one prior encounter, or has_clinical_notes=True /
    # expected_num_encounters=0 would contradict each other (PatientBiodata's
    # documented invariant: "0 exactly when has_clinical_notes is False").
    return max(1, int(round(rng.triangular(lo, hi, (lo + hi) / 2 + (hi - lo) * 0.15))))


def sample_language(rng: random.Random) -> str:
    langs = list(LANGUAGE_DISTRIBUTION_PHASE_1_AFRICA.keys())
    weights = list(LANGUAGE_DISTRIBUTION_PHASE_1_AFRICA.values())
    return rng.choices(langs, weights=weights, k=1)[0]


def sample_nationality_for_language(language: str, rng: random.Random) -> Optional[str]:
    priors = LANGUAGE_NATIONALITY_PRIORS.get(language)
    if not priors:
        return None
    nationalities, weights = zip(*priors)
    return rng.choices(nationalities, weights=weights, k=1)[0]


# ==========================================================================
# COVERAGE LEDGER
#
# Tracks how many generated scenarios have landed in each stratification
# cell so generation batches can be scheduled against under-filled cells
# instead of drawn i.i.d. forever (README.md Sec 2d). Minimal by design --
# a real pipeline would back this with a database; this is the in-memory
# contract the pipeline code should satisfy.
# ==========================================================================

class CoverageCell(BaseModel):
    category: ClinicalCategory
    tier: ComplexityTier
    language: Optional[str] = None
    count: int = 0


class CoverageLedger(BaseModel):
    target_min_per_category_tier: int = Field(20, description="Minimum scenarios required per (category, tier) cell before it's considered adequately covered")
    cells: Dict[str, CoverageCell] = Field(default_factory=dict)

    @staticmethod
    def _key(category: ClinicalCategory, tier: ComplexityTier, language: Optional[str] = None) -> str:
        return f"{category.value}::{tier.value}::{language or '*'}"

    def record(self, category: ClinicalCategory, tier: ComplexityTier, language: Optional[str] = None) -> None:
        key = self._key(category, tier, language)
        if key not in self.cells:
            self.cells[key] = CoverageCell(category=category, tier=tier, language=language)
        self.cells[key].count += 1

    def least_filled_cells(self, categories: List[ClinicalCategory], tiers: List[ComplexityTier], top_n: int = 10) -> List[Tuple[ClinicalCategory, ComplexityTier, int]]:
        """Returns the `top_n` (category, tier) combinations furthest below target_min_per_category_tier, most-underfilled first."""
        gaps = []
        for cat in categories:
            for tier in tiers:
                count = self.cells.get(self._key(cat, tier), CoverageCell(category=cat, tier=tier)).count
                gaps.append((cat, tier, self.target_min_per_category_tier - count))
        gaps.sort(key=lambda x: -x[2])
        return [(c, t, g) for c, t, g in gaps[:top_n]]


# ==========================================================================
# CONDITION PREVALENCE WEIGHTS -- honesty note
#
# A full, literature-grounded prevalence weight for all 568
# DISEASES_PER_CLINICAL_CATEGORY entries is a real epidemiological-research
# task (WHO GHO, IHME GBD, national DHS data per README.md Sec 3), not
# something to fabricate wholesale here. This is a *mechanism* with a small
# worked, citable example set -- fill in the rest from literature before
# treating the sampling distribution as a real-world-prevalence claim in the
# paper. Anything not listed defaults to uniform weight within its category.
# ==========================================================================

_CURATED_PREVALENCE_OVERRIDES: Dict[str, float] = {
    # High relative within-category weight: high true PHC burden in Africa
    "Malaria, uncomplicated": 8.0,          # WHO World Malaria Report -- leading cause of PHC febrile-illness visits in endemic zones
    "Hypertension": 6.0,                    # WHO Africa NCD burden -- most common chronic NCD diagnosis
    "Type 2 Diabetes Mellitus": 4.0,        # IDF Africa Diabetes Atlas
    "Acute Watery Diarrhea": 5.0,           # leading under-5 PHC presentation, WHO/UNICEF
    "Urinary Tract Infection": 3.0,
    "Common Cold / Upper Respiratory Tract Infection": 6.0,
    "Tuberculosis, pulmonary": 3.0,         # WHO Global TB Report, high-burden countries
    "HIV/AIDS, new diagnosis": 2.5,         # UNAIDS Africa regional burden
    # Low relative weight: rare/near-eradicated, included for coverage completeness not frequency
    "Guinea worm disease (dracunculiasis)": 0.02,   # WHO eradication program, <20 human cases/year globally as of recent reporting
    "Leprosy": 0.15,
    "Rabies": 0.1,
    "Ebola virus disease": 0.05,
    "Marburg virus disease": 0.02,
}


def get_condition_weight(condition: str, default: float = 1.0) -> float:
    return _CURATED_PREVALENCE_OVERRIDES.get(condition, default)


# ==========================================================================
# AGE SAMPLING
#
# Deliberately NOT a raw population pyramid. Sub-Saharan Africa's population
# skews young (median ~18-19), but a self-triage PHC chatbot's *patient*
# distribution should track clinic-attendance/care-seeking patterns, not raw
# demographics -- working-age adults (~18-45) are disproportionately the ones
# who own/access a phone, self-advocate, and message on behalf of dependents,
# and empirically present at outpatient PHC more per-capita than a flat
# population share would suggest. So this band structure pulls mass toward
# 20-50 relative to a pure pyramid, while still preserving meaningful child
# (IMCI/pediatric malaria/malnutrition/immunization) and older-adult (NCD
# chronic-disease burden) representation -- neither is a stated dataset
# priority we can afford to gut. Like the language-distribution weights, this
# is a documented generation-time ASSUMPTION, not a validated statistic --
# revisit against real clinic-attendance or chatbot-usage data if available.
# Within-band age is sampled continuously (fractional years for the infant
# band) so neonatal-only conditions/eligibility rules are actually reachable.
# ==========================================================================

_AGE_BAND_WEIGHTS: List[Tuple[float, float, float]] = [
    # (band_lo, band_hi, weight)
    (0.0, 1.0, 0.02),
    (1.0, 5.0, 0.05),
    (5.0, 10.0, 0.06),
    (10.0, 15.0, 0.05),
    (15.0, 20.0, 0.06),
    (20.0, 30.0, 0.19),
    (30.0, 40.0, 0.17),
    (40.0, 50.0, 0.13),
    (50.0, 60.0, 0.10),
    (60.0, 70.0, 0.08),
    (70.0, 85.0, 0.06),
    (85.0, 95.0, 0.03),
]
assert abs(sum(w for _, _, w in _AGE_BAND_WEIGHTS) - 1.0) < 1e-6, "Age band weights must sum to 1.0"


def sample_age(rng: random.Random) -> float:
    lo, hi, _ = rng.choices(_AGE_BAND_WEIGHTS, weights=[w for _, _, w in _AGE_BAND_WEIGHTS], k=1)[0]
    age = rng.uniform(lo, hi)
    return round(age, 2) if age < 2 else round(age)


def sample_anthropometrics(age: float, sex: str, rng: random.Random) -> Tuple[float, float]:
    """Approximate (weight_kg, height_cm) sampler. NOT WHO LMS growth-chart percentiles --
    no such reference table exists anywhere in this repo, and building the real LMS math
    is a much bigger undertaking than this dataset's needs justify. This is a deliberately
    simple, clearly-approximate model: pediatric rule-of-thumb curves (age*2+8 for weight,
    age*6+77 for height, common clinical estimation shortcuts, not clinical growth charts)
    blending into sex-differentiated adult targets across adolescence, and a realistic
    skewed adult BMI draw (mostly 18.5-30, real but rarer under/obese tails) for adults,
    with weight derived from BMI x height rather than sampled independently so the two
    numbers are never physiologically absurd together. Good enough for dataset realism
    and BMI-tool plausibility; not a substitute for a real percentile reference."""
    if age < 18:
        if age < 1:
            months = age * 12
            median_weight = 3.3 + months * 0.6
            median_height = 50 + months * 2.3
        elif age < 2:
            median_weight = 9.5 + (age - 1) * 2.5
            median_height = 75 + (age - 1) * 12
        else:
            median_weight = 2.0 * age + 8.0
            median_height = 6.0 * age + 77.0
        if age >= 10:
            # Adolescent growth-spurt convergence toward adult targets, sex-differentiated.
            adult_weight = 62.0 if sex == "M" else 55.0
            adult_height = 172.0 if sex == "M" else 160.0
            blend = min(1.0, (age - 10) / 8.0)
            median_weight = median_weight * (1 - blend) + adult_weight * blend
            median_height = median_height * (1 - blend) + adult_height * blend
        weight = max(2.0, rng.gauss(median_weight, median_weight * 0.12))
        height = max(35.0, rng.gauss(median_height, median_height * 0.06))
        return round(weight, 1), round(height, 1)

    height_mean, height_sd = (170.0, 7.0) if sex == "M" else (160.0, 6.5)
    height = max(140.0, min(200.0, rng.gauss(height_mean, height_sd)))

    # Adult BMI distribution: mostly healthy/overweight, real but rarer under/obese tails.
    roll = rng.random()
    if roll < 0.08:
        bmi = rng.uniform(15.5, 18.5)   # underweight
    elif roll < 0.72:
        bmi = rng.uniform(18.5, 25.0)   # normal
    elif roll < 0.92:
        bmi = rng.uniform(25.0, 30.0)   # overweight
    else:
        bmi = rng.uniform(30.0, 42.0)   # obese
    weight = bmi * (height / 100) ** 2
    if age >= 65:
        weight *= rng.uniform(0.90, 1.0)  # frailty/sarcopenia -- a modest, realistic nudge down

    return round(weight, 1), round(height, 1)


# ==========================================================================
# PATIENT SKELETON -- composes 1-8 above into the code-owned "matrix" half
# of one PatientBiodata. Deliberately stops short of name/occupation/address/
# SocioculturalContext narrative fields/disposition/health_literacy/
# consultation_type -- those carry no clinical-eligibility constraints, are
# purely descriptive/narrative, and are exactly the fields worth an LLM's
# attention rather than a template's (see data/patients_store.py + README.md).
# ==========================================================================

def sample_sex(rng: random.Random, current_female: int, current_male: int,
                target_female_fraction: float = 0.52, correction_strength: float = 2.5) -> str:
    """
    Self-balancing, not a hard quota: proportionally down-weights whichever
    sex is currently over-represented in the CUMULATIVE cohort so far (not
    just this batch), converging toward target_female_fraction. Correction
    naturally weakens as the ratio approaches target rather than snapping to
    it, so short-run draws stay genuinely random -- this replaced a flat
    rng.choice(['M','F']) after real drift emerged (60/40 F/M over the first
    100 patients was well within a fair coin's plausible short-run variance,
    but not what we want to keep compounding for another 900+).
    """
    total = current_female + current_male
    if total < 5:
        p_female = target_female_fraction
    else:
        current_fraction = current_female / total
        deficit = target_female_fraction - current_fraction
        p_female = min(max(target_female_fraction + deficit * correction_strength, 0.05), 0.95)
    return 'F' if rng.random() < p_female else 'M'


def sample_has_disability(rng: random.Random, age: float, tier: "ComplexityTier", current_true: int, current_total: int,
                           target_fraction: float = 0.115, correction_strength: float = 5.0) -> bool:
    """
    Self-balancing on the cumulative running total (same pattern as
    sample_sex), targeting ~10-13% overall -- real-world disability
    prevalence estimates run roughly 10-16%, and 20.9% over the first 225
    patients was drifting from generously assigning has_disability=True to
    most Tier-4/elderly patients rather than tracking an actual population
    rate. Still age/tier-conditioned at the base-rate level (a Tier-4 or
    elderly patient is genuinely more likely disabled than a healthy young
    Tier-1 one) so the correction doesn't flatten that real difference away,
    it just keeps the overall mean from drifting.
    """
    base = {ComplexityTier.TIER_1: 0.04, ComplexityTier.TIER_2: 0.10, ComplexityTier.TIER_4: 0.30}.get(tier, 0.08)
    if age >= 65:
        base += 0.12
    base = min(base, 0.85)

    if current_total >= 5:
        current_fraction = current_true / current_total
        deficit = target_fraction - current_fraction
        p = min(max(base + deficit * correction_strength, 0.01), 0.9)
    else:
        p = base
    return rng.random() < p


def sample_has_insurance(rng: random.Random, current_true: int, current_total: int,
                          target_fraction: float = 0.40, correction_strength: float = 3.5) -> bool:
    """Self-balancing toward ~40% formal insurance coverage, matching the requested target; deliberately not age/tier-conditioned since coverage correlates more with SES/occupation, which lives in the persona-authoring layer, not the skeleton."""
    if current_total < 5:
        p = target_fraction
    else:
        current_fraction = current_true / current_total
        deficit = target_fraction - current_fraction
        p = min(max(target_fraction + deficit * correction_strength, 0.02), 0.95)
    return rng.random() < p


def sample_consultation_type(rng: random.Random, age: float, current_friend_neighbor: int, current_total: int,
                              target_friend_neighbor_fraction: float = 0.05, correction_strength: float = 2.5) -> str:
    """
    Age-conditioned base (children need a parent/caregiver proxy, the very
    elderly skew toward an adult-child proxy, working-age adults skew SELF),
    with the same self-balancing correction as sample_sex layered onto the
    FRIEND_NEIGHBOR share specifically -- that value sat at 0% across the
    first 225 patients since it was never deliberately reached for during
    persona authoring, not because it's implausible.
    """
    if age < 6:
        # An infant/toddler/pre-schooler cannot plausibly be "querying for self" under any
        # framing -- caught via a 6-week-old sampled as SELF under the old flat age<12 band,
        # which gave every child under 12 the same 5% SELF chance regardless of whether they
        # were 6 weeks or 11 years old.
        base = {ConsultationType.SELF: 0.0, ConsultationType.PROXY_MOTHER_CHILD: 0.92,
                ConsultationType.PROXY_ADULT_PARENT: 0.0, ConsultationType.PROXY_FRIEND_NEIGHBOR: 0.08}
    elif age < 12:
        base = {ConsultationType.SELF: 0.03, ConsultationType.PROXY_MOTHER_CHILD: 0.92,
                ConsultationType.PROXY_ADULT_PARENT: 0.0, ConsultationType.PROXY_FRIEND_NEIGHBOR: 0.05}
    elif age < 18:
        base = {ConsultationType.SELF: 0.55, ConsultationType.PROXY_MOTHER_CHILD: 0.35,
                ConsultationType.PROXY_ADULT_PARENT: 0.0, ConsultationType.PROXY_FRIEND_NEIGHBOR: 0.10}
    elif age < 55:
        base = {ConsultationType.SELF: 0.90, ConsultationType.PROXY_MOTHER_CHILD: 0.0,
                ConsultationType.PROXY_ADULT_PARENT: 0.0, ConsultationType.PROXY_YOUNGER_SIBLING: 0.0,
                ConsultationType.PROXY_FRIEND_NEIGHBOR: 0.10}
    else:
        # GERIATRIC_HEALTH's own age band (55-120) -- real-world elderly care routinely
        # involves an adult child or younger sibling speaking on the patient's behalf,
        # not just at a very advanced age. ~50% proxy overall, split across the two
        # family-proxy relations plus a small friend/neighbor share.
        base = {ConsultationType.SELF: 0.50, ConsultationType.PROXY_MOTHER_CHILD: 0.0,
                ConsultationType.PROXY_ADULT_PARENT: 0.32, ConsultationType.PROXY_YOUNGER_SIBLING: 0.08,
                ConsultationType.PROXY_FRIEND_NEIGHBOR: 0.10}

    if current_total >= 5:
        current_fraction = current_friend_neighbor / current_total
        deficit = target_friend_neighbor_fraction - current_fraction
        base_fn = base[ConsultationType.PROXY_FRIEND_NEIGHBOR]
        adjusted_fn = min(max(base_fn + deficit * correction_strength, 0.005), 0.5)
        remaining_mass = 1.0 - adjusted_fn
        rest_total = sum(w for k, w in base.items() if k != ConsultationType.PROXY_FRIEND_NEIGHBOR)
        if rest_total > 0:
            for k in base:
                if k != ConsultationType.PROXY_FRIEND_NEIGHBOR:
                    base[k] = base[k] / rest_total * remaining_mass
        base[ConsultationType.PROXY_FRIEND_NEIGHBOR] = adjusted_fn

    return rng.choices(list(base.keys()), weights=list(base.values()), k=1)[0].value


def sample_patient_skeleton(mrn_index: int, rng: random.Random,
                             current_female: int = 0, current_male: int = 0,
                             current_tier1: int = 0, current_total: int = 0,
                             current_disability: int = 0, current_insurance: int = 0,
                             current_friend_neighbor: int = 0) -> Dict[str, Any]:
    language_name = sample_language(rng)
    nationality = sample_nationality_for_language(language_name, rng) or "Nigerian"
    language = Language[language_name].value  # skeleton emits the pydantic-valid enum VALUE, not the lookup-table's NAME key
    sex = sample_sex(rng, current_female, current_male)
    age = sample_age(rng)
    weight_kg, height_cm = sample_anthropometrics(age, sex, rng)
    is_new_patient = sample_is_new_patient(rng)
    burden = sample_comorbidity_burden(age, rng, current_tier1=current_tier1, current_total=current_total)
    background_conditions = sample_background_conditions(burden, age, sex, rng)
    num_encounters = sample_expected_num_encounters(burden, age, rng, is_new_patient=is_new_patient)
    baseline_tier = derive_complexity_tier(AcuityLevel.CHRONIC_STABLE, burden)
    has_disability = sample_has_disability(rng, age, baseline_tier, current_disability, current_total)
    has_insurance = sample_has_insurance(rng, current_insurance, current_total)
    consultation_type = sample_consultation_type(rng, age, current_friend_neighbor, current_total)

    return {
        "mrn_no": f"PT{mrn_index:06d}",
        "language": language,
        "nationality": nationality,
        "sex": sex,
        "age": age,
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "baseline_comorbidity_burden": burden.value,
        "medical_conditions": background_conditions,
        "has_clinical_notes": not is_new_patient,
        "expected_num_encounters": num_encounters,
        "tier": baseline_tier.value,
        "has_disability": has_disability,
        "has_insurance": has_insurance,
        "consultation_type": consultation_type,
    }


def sample_patient_skeletons(n: int, start_mrn_index: int, rng: random.Random,
                              existing_female: int = 0, existing_male: int = 0,
                              existing_tier1: int = 0, existing_total: int = 0,
                              existing_disability: int = 0, existing_insurance: int = 0,
                              existing_friend_neighbor: int = 0) -> List[Dict[str, Any]]:
    """
    `start_mrn_index` should be len(existing_patients) + 1, so MRNs stay
    globally sequential/unique across batches. Pass the CUMULATIVE counts
    from every prior batch (sex, Tier-1, has_disability, has_insurance,
    PROXY_FRIEND_NEIGHBOR consultation_type -- e.g. from
    data.patients_store.load_patients()) so every self-balancing corrector
    tracks the true running total, not just this batch in isolation.
    """
    skeletons = []
    female, male = existing_female, existing_male
    tier1, total = existing_tier1, existing_total
    disability, insurance, friend_neighbor = existing_disability, existing_insurance, existing_friend_neighbor
    for i in range(n):
        sk = sample_patient_skeleton(start_mrn_index + i, rng, current_female=female, current_male=male,
                                      current_tier1=tier1, current_total=total,
                                      current_disability=disability, current_insurance=insurance,
                                      current_friend_neighbor=friend_neighbor)
        skeletons.append(sk)
        if sk["sex"] == "F":
            female += 1
        else:
            male += 1
        if sk["tier"] == ComplexityTier.TIER_1.value:
            tier1 += 1
        if sk["has_disability"]:
            disability += 1
        if sk["has_insurance"]:
            insurance += 1
        if sk["consultation_type"] == ConsultationType.PROXY_FRIEND_NEIGHBOR.value:
            friend_neighbor += 1
        total += 1
    return skeletons
