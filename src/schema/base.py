from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, conint


class ClinicalCategory(str, Enum):
    GENERAL_HEALTH = "General Health Queries"
    NUTRITION_WELLNESS = "Nutrition, Lifestyle & Wellness"
    CLINICAL_DECISION_SUPPORT = "Clinical Decision Support"
    SYMPTOM_TRIAGE = "Symptom Triage & Urgency"
    PHARMACOLOGY_DRUG = "Pharmacology & Drug Queries"
    MATERNAL_REPRODUCTIVE = "Maternal & Reproductive Health"
    CHILD_PEDIATRIC = "Child & Pediatric Health"
    MENTAL_BEHAVIOURAL = "Mental & Behavioural Health"
    CHRONIC_DISEASES = "Chronic Diseases"
    COMMUNICABLE_DISEASES = "Communicable Diseases"
    ADMIN_NAVIGATION = "Administrative & Navigation"
    EMERGENCY_ESCALATION = "Emergency Escalation"
    EPIDEMIC_ENDEMIC = "Epidemic / Pandemic / Endemic Diseases"
    DERMATOLOGY = "Dermatology"  

class SeverityLevel(str, Enum):
    STABLE = "Stable"
    MILD = "Mild"
    MODERATE = "Moderate"
    SEVERE = "Severe"
    LIFE_THREATENING = "Life Threatening"

class ComplexityTier(str, Enum):
    TIER_1 = "Tier 1: Acute / Simple Cases/Illnesses"
    TIER_2 = "Tier 2: Chronic Cases/Illnesses"
    TIER_3 = "Tier 3: Acute on Chronic Cases/Illnesses"
    TIER_4 = "Tier 4: Complex / Comorbid / Multi-Source Cases/Illnesses"
    TIER_5 = "Tier 5: Acute on Complex/Comorbid/Multi-Source Cases/Illnesses"

DISEASES_PER_CLINICAL_CATEGORY = {

}










