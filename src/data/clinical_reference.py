"""
The reference tables the advisory tools answer from, and where each one comes from.

A tool that answers a clinical question has to answer it from something. Three of these tools had no
source in this repository at all, so the tables they need are written here, small and legible, with
the reasoning visible: a reader can check a line against the guideline it came from, and correct it
without reading any code.

Each table is deliberately narrow. The immunisation schedule is the WHO Expanded Programme, which is
what these countries run. The interactions are the pairs that matter among the drugs this corpus
actually prescribes -- not a formulary, which is a product, but the handful a primary-care assistant
must not miss. The outbreak-prone illnesses are those the record itself keeps describing as
outbreaks, which is the only honest source for what counts as one here.

Nothing here is a substitute for a formulary or a national schedule. It is enough to answer the
questions the corpus asks, and it says so where it is not sure.
"""

from typing import Dict, Tuple

# ---- immunisation ---------------------------------------------------------------------------------
# The WHO Expanded Programme on Immunization, as the countries in this corpus run it: the vaccine,
# the age in months it is due, and what it protects against. A dose due before the patient's age and
# not recorded is one to ask about.
THE_IMMUNISATION_SCHEDULE: Tuple[Tuple[str, float, str], ...] = (
    ("BCG", 0.0, "tuberculosis"),
    ("Hepatitis B birth dose", 0.0, "hepatitis B"),
    ("Oral polio, birth dose", 0.0, "poliomyelitis"),
    ("Pentavalent 1 (DTP-HepB-Hib)", 1.5, "diphtheria, tetanus, pertussis, hepatitis B, Hib"),
    ("Oral polio 1", 1.5, "poliomyelitis"),
    ("Pneumococcal conjugate 1", 1.5, "pneumococcal disease"),
    ("Rotavirus 1", 1.5, "rotavirus diarrhoea"),
    ("Pentavalent 2", 2.5, "diphtheria, tetanus, pertussis, hepatitis B, Hib"),
    ("Oral polio 2", 2.5, "poliomyelitis"),
    ("Pneumococcal conjugate 2", 2.5, "pneumococcal disease"),
    ("Rotavirus 2", 2.5, "rotavirus diarrhoea"),
    ("Pentavalent 3", 3.5, "diphtheria, tetanus, pertussis, hepatitis B, Hib"),
    ("Inactivated polio", 3.5, "poliomyelitis"),
    ("Pneumococcal conjugate 3", 3.5, "pneumococcal disease"),
    ("Measles-rubella 1", 9.0, "measles, rubella"),
    ("Yellow fever", 9.0, "yellow fever, where the country is endemic"),
    ("Measles-rubella 2", 15.0, "measles, rubella"),
    ("Meningococcal A conjugate", 9.0, "meningococcal A, in the meningitis belt"),
    ("HPV, first dose", 108.0, "cervical cancer, girls from nine years"),
    ("Tetanus-diphtheria booster", 72.0, "tetanus, diphtheria"),
)
MONTHS_PER_YEAR = 12.0

# ---- interactions ---------------------------------------------------------------------------------
# Pairs a primary-care assistant must not miss, among the drugs this corpus prescribes. The key is
# the two drug names lower-cased and sorted, so a lookup does not depend on the order asked.
A_DANGEROUS_PAIR: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("fluconazole", "warfarin"): ("severe", "Fluconazole raises warfarin levels sharply; bleeding risk. Monitor INR closely or avoid."),
    ("rifampicin", "warfarin"): ("severe", "Rifampicin accelerates warfarin clearance; anticoagulation is lost. INR needs rechecking and the dose raising."),
    ("metronidazole", "warfarin"): ("severe", "Metronidazole raises warfarin levels; bleeding risk."),
    ("ciprofloxacin", "warfarin"): ("moderate", "Ciprofloxacin raises warfarin levels; check the INR."),
    ("nevirapine", "rifampicin"): ("severe", "Rifampicin lowers nevirapine to below treatment levels; efavirenz or dolutegravir is used instead."),
    ("oral contraceptive", "rifampicin"): ("severe", "Rifampicin makes hormonal contraception fail; another method is needed throughout and for a month after."),
    ("amiodarone", "digoxin"): ("severe", "Amiodarone roughly doubles digoxin levels; halve the dose and check."),
    ("furosemide", "gentamicin"): ("severe", "Both damage hearing and kidneys; together the risk is much higher."),
    ("gentamicin", "vancomycin"): ("severe", "Both are nephrotoxic; renal function needs watching closely."),
    ("ibuprofen", "warfarin"): ("severe", "Gastrointestinal bleeding risk, and the INR rises. Paracetamol instead."),
    ("ibuprofen", "lisinopril"): ("moderate", "Ibuprofen blunts the antihypertensive and, with a diuretic, risks acute kidney injury."),
    ("ibuprofen", "prednisolone"): ("moderate", "Together they markedly raise the risk of a gastric ulcer and bleeding."),
    ("lisinopril", "spironolactone"): ("severe", "Both raise potassium; together they can cause dangerous hyperkalaemia. Check the potassium."),
    ("amlodipine", "simvastatin"): ("moderate", "Amlodipine raises simvastatin levels; keep simvastatin to 20 mg a day."),
    ("clarithromycin", "simvastatin"): ("severe", "Rhabdomyolysis risk; hold the statin while the antibiotic runs."),
    ("fluoxetine", "tramadol"): ("severe", "Serotonin syndrome and a lowered seizure threshold."),
    ("fluoxetine", "sertraline"): ("severe", "Two SSRIs together risk serotonin syndrome; one is prescribed at a time."),
    ("contrast medium", "metformin"): ("moderate", "Hold metformin around iodinated contrast while kidney function is uncertain."),
    ("carbamazepine", "oral contraceptive"): ("severe", "Carbamazepine makes hormonal contraception fail."),
    ("fluconazole", "phenytoin"): ("moderate", "Fluconazole raises phenytoin to toxic levels."),
    ("artemether", "chloroquine"): ("moderate", "Both prolong the QT interval; together the risk of arrhythmia rises."),
    ("calcium gluconate", "ceftriaxone"): ("severe", "In a neonate the two precipitate in the lungs and kidneys and have caused deaths."),
}

# ---- outbreaks -------------------------------------------------------------------------------------
# The illnesses this corpus itself records as outbreaks. An alert is only honest about what the
# record holds, so this names the illnesses to count and the question is answered from the data.
AN_OUTBREAK_PRONE_ILLNESS: Tuple[str, ...] = (
    "cholera", "measles", "meningococcal meningitis", "epidemic meningococcal meningitis",
    "yellow fever", "lassa fever", "ebola", "marburg", "diphtheria", "poliomyelitis",
    "typhoid fever", "enteric fever", "hepatitis E", "dengue", "mpox", "anthrax", "rabies",
    "influenza", "covid-19", "pertussis", "rift valley fever",
)
# How far back a recorded case still says something about what is going around.
AN_OUTBREAK_IS_RECENT_WITHIN_DAYS = 365.0


# ---- growth ------------------------------------------------------------------------------------------
# Sex-averaged WHO median weight (kg) by age in years, interpolated between points. The viewer keeps
# its own copy (viz/clinical_rules.py) and that is on purpose: the viewer checks this corpus without
# importing it, so a table shared between them would make the check read from what it is checking.
MEDIAN_WEIGHT_BY_AGE: Tuple[Tuple[float, float], ...] = (
    (0.0, 3.3), (0.083, 4.3), (0.167, 5.3), (0.25, 6.1), (0.333, 6.7), (0.5, 7.6), (0.75, 8.7),
    (1.0, 9.4), (1.5, 10.7), (2.0, 12.0), (3.0, 14.1), (4.0, 16.1), (5.0, 18.1), (6.0, 20.5),
    (7.0, 22.9), (8.0, 25.5), (9.0, 28.5), (10.0, 32.0), (11.0, 36.0), (12.0, 40.5), (13.0, 45.5),
    (14.0, 50.0), (15.0, 53.5), (16.0, 56.5), (17.0, 58.5), (18.0, 60.0),
)
