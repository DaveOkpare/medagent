"""Let a note be written in English.

Every note in the corpus is written in English and counselled in the patient's own language: a French
speaker's note says "counselled in simple French". Three visits are the exception and are written in
French from the first word: PT000020's twenty-third (a 79-year-old man's cough), PT000132's first (a
94-year-old man's hyperthyroidism, his grandson reporting) and PT000332's ninth (a four-year-old's
contact dermatitis, whose subjective opens in English and turns to French in the middle of a sentence).
All three belong to French-speaking patients, which is how a generator that was told the language came to
write the note in it, and a reader and a grader of this corpus read English.

Each affected field is translated by hand, figure for figure, and the decimal comma written as the point
the rest of the corpus uses (37,2 is 37.2; 0,02 is 0.02). Every value, drug, dose and instruction survives:
the one the translation cannot keep is PT000020's "insulin glargine 10 unités", which its own order
contradicts: the order is 18 units, the next step of a series that has climbed by two since 10 units
33 months before, so the plan is written at the order's 18. PT000132's haemoglobin of 11,8 g/dL is the figure
`let_a_note_quote_the_results_its_panel_holds` restates against its panel of 11.1. The counselling the notes record
"in simple French" is the patient's language and stays French.

A field is translated only while it is still the French one, so a translated note reports nothing.

Usage:
    python src/sampling/let_a_note_be_written_in_english.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import correct_each_record, tallied

# What a French field opens with, so a translated one is not touched again.
A_TRANSLATION = Tuple[str, str, str]

THE_TRANSLATIONS: Dict[Tuple[str, int], Dict[str, A_TRANSLATION]] = {
    ("PT000020", 23): {
        "subjective": ("1. Le patient", (
            "1. The patient, accompanied by his son, reports a dry cough and a feeling of nasal congestion for "
            "5 days. No history of fever, chest pain or dyspnoea. He maintains his usual appetite and continues "
            "his chronic treatments. The son explains that the patient uses a cane for walking, without "
            "difficulty during the visit.\n2. No complaint related to hepatitis B or diabetes during this episode.")),
        "objective": ("1. Temp", (
            "1. Temperature: 37.2 \u00b0C, Pulse: 78 /min, BP: 130/78 mmHg, RR: 16 /min, O\u2082 saturation: 96 % on "
            "room air.\n2. Weight: 70 kg, Height: 172.7 cm.\n3. ENT: nasal mucosa slightly congested, tonsils "
            "slightly erythematous without exudate.\n4. Lungs: clear on auscultation bilaterally, no crackles.\n"
            "5. Abdomen: soft, non-tender, no palpable hepatomegaly.\n6. No peripheral oedema.\n"
            "7. Laboratory already done (see lab_results section).")),
        "assessment": ("1. Infection virale", (
            "1. Viral upper respiratory tract infection (J06.9) \u2013 dry cough, nasal congestion, no fever and no "
            "abnormal lung examination. Inflammatory markers (CRP 4 mg/L) are normal, excluding bacterial "
            "superinfection.\n2. Chronic hepatitis B (B18.1) \u2013 on tenofovir, liver function slightly raised "
            "(ALT 45 U/L, AST 50 U/L) but stable.\n3. Type 2 diabetes (E11.9) \u2013 on insulin therapy, glycaemia not "
            "measured at this visit but usually controlled.\n4. No hepatic decompensation or acute complications "
            "related to the chronic conditions.")),
        "plan": ("1. Infection virale", (
            "1. Viral upper respiratory tract infection:\n   a. Paracetamol 500 mg orally every 6 hours as needed "
            "for discomfort or fever.\n   b. Loratadine 10 mg orally every evening for 5 days for nasal "
            "congestion.\n   c. Adequate hydration, rest, avoid tobacco and smoky environments.\n"
            "2. Chronic hepatitis B:\n   a. Continue tenofovir disoproxil fumarate 300 mg orally once daily.\n"
            "   b. Re-evaluate liver enzymes at the next follow-up visit.\n3. Type 2 diabetes:\n"
            "   a. Continue insulin glargine 18 units subcutaneously once daily (current dose, adherence "
            "verified).\n   b. Glycaemic monitoring according to the usual protocol.\n"
            "4. Monitoring and criteria for re-evaluation:\n   a. Return to the centre if the cough persists "
            ">10 days, or if fever >38 \u00b0C, dyspnoea, chest pain or deterioration of the general condition "
            "appears.\n   b. Education in simple French; the son helps with understanding the dosing schedule.\n"
            "5. No need for antibiotic prescriptions or new investigations at this stage.")),
    },
    ("PT000132", 1): {
        "subjective": ("Le petit", (
            "The grandson reports that his grandfather has lost about 5 kg over the last three months. He is more "
            "restless, complains of feeling hot, has difficulty sleeping, feels occasional palpitations and "
            "increased hunger. No known history of heart disease, no associated respiratory or "
            "gastrointestinal symptoms.")),
        "objective": ("TA 130/80", (
            "BP 130/80 mmHg, HR 110 bpm (tachycardia), temperature 37.2 \u00b0C, RR 18/min, SpO2 96 % on room air. "
            "Weight 68.0 kg, height 177.9 cm. Emaciated patient, warm and moist skin, slight fine tremor of the "
            "hands, diffuse slightly palpable goitre, brisk reflexes in the extremities. No oedema, no "
            "exophthalmos. Cardiopulmonary examination without major abnormalities. FBC shows haemoglobin "
            "11.8 g/dL (mild anaemia).")),
        "assessment": ("1. Hyperthyro", (
            "1. Hyperthyroidism (E05.9) confirmed by very low TSH (0.02 \u00b5IU/mL) and raised FT4 (2.5 ng/dL). "
            "Clinical manifestations: weight loss (~5 kg), restlessness, heat intolerance, moderate "
            "tachycardia, fine tremor. No sign of acute thyrotoxic crisis.\n2. Mild anaemia (probably a "
            "component of the osteoporosis and of nutritional status).")),
        "plan": ("1. Hyperthyro", (
            "1. Hyperthyroidism\n 1.1. Methimazole 10 mg orally, once daily, for an indefinite period.\n"
            " 1.2. Propranolol 20 mg orally, twice daily, PRN for palpitations or severe tremor.\n"
            " 1.3. Repeat thyroid tests (TSH, FT4) in 4 weeks to assess the effect of treatment.\n"
            " 1.4. Repeat the FBC in 2 weeks to screen for agranulocytosis secondary to methimazole.\n"
            " 1.5. Dietary advice: small frequent meals, adequate hydration, avoid stimulants (coffee, strong "
            "tea).\n 1.6. Education of the grandson: watch for severe palpitations, fever, confusion or oedema, "
            "which warrant immediate return.\n 1.7. Follow-up consultation in 4 weeks.\n2. Mild anaemia\n"
            " 2.1. Check the haemoglobin at the follow-up FBC.\n 2.2. Optimise iron and protein intake through "
            "diet; consider supplementation if the anaemia persists.\n 2.3. Reassess at the follow-up "
            "consultation.\n3. General reminder\n 3.1. Use generic medicines suited to the lack of insurance.\n"
            " 3.2. Urgent return if cardiac symptoms worsen (chest pain, dyspnoea), fever >38 \u00b0C, or mental "
            "confusion.")),
    },
    ("PT000332", 9): {
        "subjective": ("3 months ago Divin", (
            "3 months ago Divin was in intensive care with Convulsive status epilepticus, and that admission is "
            "the background to this consultation. The mother reports that Divin developed a small, red, itchy "
            "rash on the right arm yesterday after playing with a new plastic toy given by a relative. No "
            "sign of fever, pain or loss of appetite. No known history of allergy. She says the child eats "
            "normally (breast milk, maize porridge) and continues his usual antiepileptic treatment without "
            "problems.")),
        "objective": ("Enfant calme", (
            "Calm, well alert child. Temperature 36.8 \u00b0C, pulse 92/min, respiratory rate 22/min, O\u2082 "
            "saturation 99 %. Weight at presentation 16.2 kg (slightly down from the reference weight of "
            "17.6 kg), height 105 cm, MUAC 14.3 cm. Skin examination: erythematous papular plaque of about 4 cm "
            "in diameter on the right forearm, sharp edges, slight scaling, no vesicles or pustules, no regional "
            "lymphadenopathy. No oedema, no mucosal involvement. Neurological examination without acute "
            "abnormality, no signs of seizure. The other systems (cardiopulmonary, abdominal, ENT) are within "
            "normal limits.")),
        "assessment": ("Dermatite de contact", (
            "Probable irritant or allergic contact dermatitis related to the plastic toy. No sign of secondary "
            "infection or systemic compromise. Situation stable.")),
        "plan": ("1. Hydrocortisone 1", (
            "1. Hydrocortisone 1 % cream, apply a thin layer of about 0.5 g to the affected area twice daily for "
            "5 days.\n2. Cetirizine 5 mg orally (\u22480.3 mg/kg) once daily for 5 days to relieve the itching.\n"
            "3. Avoid the suspected toy; keep the skin clean and moisturised with a fragrance-free lotion.\n"
            "4. Home monitoring: alert if the redness increases or pustules, swelling or fever appear.\n"
            "5. Continue the usual antiepileptic treatment and the antiretroviral care for HIV according to the "
            "current protocol.\n6. Return to the health centre in 3 days or sooner if the rash worsens, or if "
            "there is fever or severe itching.\n7. Prescription given to the mother, explanations given in "
            "simple French and basic Swahili.")),
    },
}


def the_note_settled(visit: Dict[str, Any]) -> int:
    """Write the French fields of one visit's note in English, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many fields were translated.
    """
    metadata = visit.get("metadata") or {}
    fields = THE_TRANSLATIONS.get((metadata.get("mrn_no"), metadata.get("event_index")), {})
    note = (visit.get("note") or {}).get("note")
    changed = 0
    for field, (opening, english) in fields.items():
        if isinstance(note, dict) and str(note.get(field)).startswith(opening) and note[field] != english:
            note[field] = english
            changed += 1
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Translate the French fields of one record.

    Args:
        patient: The patient (unused: the translation is held by the visit).
        visits: The patient's visits, corrected in place.

    Returns:
        How many fields were translated.
    """
    return tallied({"French fields written in English": sum(the_note_settled(visit) for visit in visits)})


def main() -> None:
    """Let a note be written in English."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
