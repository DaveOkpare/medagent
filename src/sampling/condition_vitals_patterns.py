"""
The direction a condition moves the vital signs, for conditions with no clinical template.

`data/encounter_clinical_library` carries a `VitalsPattern` for every condition it templates,
but most of the corpus was built from condition names alone, so their encounters fall back to
an unremarkable physiology. That is right for compensated chronic disease -- a fibrotic liver
or a stable nephrotic syndrome does not have to move the numbers -- and wrong for an acute
one: a ST-elevation infarct, a major burn or a decompensated heart failure that reads
118/76, pulse 76, afebrile is a chart no clinician would believe.

This module supplies the missing pattern by name. Conditions absent from the table keep
whatever the encounter already recorded, so silence here means "leave it alone" rather than
"assume normal".
"""

import re
from typing import Optional, Tuple

from data.encounter_clinical_library import VitalsPattern

# Matched in order, so a more specific illness is listed before the family it belongs to.
_PATTERNS: Tuple[Tuple[str, VitalsPattern], ...] = (
    (r"septic shock|severe sepsis|\bsepsis\b|septicaemia|puerperal sepsis|neonatal sepsis|"
     r"necrotizing fasciitis|meningococcaemia|peritonitis", VitalsPattern.SEPTIC),
    (r"haemorrhage|hemorrhage|haematemesis|hematemesis|variceal bleed|ruptured ectopic|"
     r"postpartum h(a)?emorrhage|placental abruption|ruptured spleen|major trauma|"
     r"gastrointestinal bleed|severe iron-deficiency an(a)?emia|severe an(a)?emia", VitalsPattern.BLEEDING),
    (r"cholera|severe dehydration|hypovolaemic shock|hypovolemic shock|burns?\b|"
     r"diabetic ketoacidosis|\bdka\b|hyperosmolar hyperglyc", VitalsPattern.DEHYDRATED_SHOCK),
    (r"malaria|typhoid|dengue|meningitis|encephalitis|abscess|cellulitis|pyelonephritis|measles|"
     r"trypanosomiasis|leptospirosis|relapsing fever|visceral leishmaniasis|osteomyelitis|"
     r"septic arthritis|acute liver failure|hepatitis a", VitalsPattern.FEBRILE),
    (r"gastroenteritis|dysentery|acute diarrh", VitalsPattern.FEBRILE_DEHYDRATED),
    (r"pneumonia|asthma|copd|chronic obstructive|bronchiolitis|tuberculosis|pulmonary oedema|"
     r"pulmonary edema|pneumothorax|pulmonary embolism|respiratory distress|croup|"
     r"inhalation injury|empyema|pleural effusion", VitalsPattern.RESPIRATORY),
    (r"hypertensive (crisis|emergency|urgency)|eclampsia|pre-?eclampsia|"
     r"hypertensive heart disease|raised intracranial pressure", VitalsPattern.HYPERTENSIVE),
    (r"myocardial infarction|acute coronary|unstable angina|heart failure|cardiomyopathy|"
     r"atrial fibrillation with|arrhythmia|cardiogenic shock|rheumatic heart|endocarditis", VitalsPattern.CARDIAC),
    (r"stroke|intracerebral h(a)?emorrhage|subarachnoid|status epilepticus|seizure|"
     r"traumatic brain injury|head injury|cerebral o?edema", VitalsPattern.NEUROLOGICAL),
    (r"fracture|renal colic|biliary colic|acute abdomen|appendicitis|intestinal obstruction|"
     r"volvulus|testicular torsion|priapism|sickle cell (crisis|vaso)|acute severe headache|"
     r"status migrainosus|migraine", VitalsPattern.PAIN),
)
_COMPILED: Tuple[Tuple[re.Pattern, VitalsPattern], ...] = tuple(
    (re.compile(expression, re.I), pattern) for expression, pattern in _PATTERNS
)


def pattern_for(condition: str) -> Optional[VitalsPattern]:
    """How this condition moves the vital signs.

    Args:
        condition: A diagnosis name or linked condition.

    Returns:
        The pattern, or `None` when the condition has no characteristic physiology and the
        recorded vital signs should be left as they are.
    """
    for expression, pattern in _COMPILED:
        if expression.search(condition or ""):
            return pattern
    return None
