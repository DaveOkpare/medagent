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
    ("aspirin", "warfarin"): ("severe", "Aspirin adds antiplatelet bleeding risk to anticoagulation; avoid unless a specialist chose both."),
    ("trimethoprim", "warfarin"): ("severe", "Co-trimoxazole raises warfarin's effect sharply; bleeding risk. Check the INR within days or avoid."),
    ("carbamazepine", "warfarin"): ("moderate", "Carbamazepine lowers the INR; the warfarin dose may need raising."),
    ("methotrexate", "trimethoprim"): ("severe", "Both lower folate; together they can suppress the bone marrow severely. Avoid."),
    ("diclofenac", "methotrexate"): ("moderate", "NSAIDs reduce methotrexate clearance; watch blood counts and kidney function."),
    ("ibuprofen", "methotrexate"): ("moderate", "NSAIDs reduce methotrexate clearance; watch blood counts and kidney function."),
    ("digoxin", "furosemide"): ("moderate", "Low potassium from the diuretic makes digoxin toxicity likelier; check the potassium."),
    ("clarithromycin", "digoxin"): ("severe", "Clarithromycin raises digoxin levels; toxicity risk. Check the level."),
    ("lisinopril", "potassium"): ("severe", "An ACE inhibitor with a potassium supplement can cause dangerous hyperkalaemia; check the potassium."),
    ("enalapril", "potassium"): ("severe", "An ACE inhibitor with a potassium supplement can cause dangerous hyperkalaemia; check the potassium."),
    ("enalapril", "spironolactone"): ("severe", "Both raise potassium; together they can cause dangerous hyperkalaemia. Check the potassium."),
    ("potassium", "spironolactone"): ("severe", "Both raise potassium; together they can cause dangerous hyperkalaemia. Check the potassium."),
    ("enalapril", "ibuprofen"): ("moderate", "Ibuprofen blunts the antihypertensive and, with a diuretic, risks acute kidney injury."),
    ("diclofenac", "lisinopril"): ("moderate", "Diclofenac blunts the antihypertensive and, with a diuretic, risks acute kidney injury."),
    ("glyceryl", "sildenafil"): ("severe", "Sildenafil with a nitrate causes profound hypotension; never together."),
    ("sertraline", "tramadol"): ("severe", "Serotonin syndrome and a lowered seizure threshold."),
    ("amitriptyline", "tramadol"): ("severe", "Serotonin syndrome and a lowered seizure threshold."),
    ("amitriptyline", "fluoxetine"): ("moderate", "Fluoxetine raises amitriptyline levels; toxicity and serotonin syndrome risk."),
    ("diazepam", "morphine"): ("severe", "An opioid with a benzodiazepine: profound sedation and respiratory depression."),
    ("lorazepam", "morphine"): ("severe", "An opioid with a benzodiazepine: profound sedation and respiratory depression."),
    ("diazepam", "tramadol"): ("severe", "An opioid with a benzodiazepine: profound sedation and respiratory depression."),
    ("ciprofloxacin", "ferrous"): ("moderate", "Iron binds ciprofloxacin and the antibiotic is not absorbed; take it two hours before or six after."),
    ("calcium", "ciprofloxacin"): ("moderate", "Calcium binds ciprofloxacin and the antibiotic is not absorbed; take it two hours before or six after."),
    ("doxycycline", "ferrous"): ("moderate", "Iron binds doxycycline and it is not absorbed; separate the doses by at least two hours."),
    ("calcium", "doxycycline"): ("moderate", "Calcium binds doxycycline and it is not absorbed; separate the doses by at least two hours."),
    ("ferrous", "levothyroxine"): ("moderate", "Iron reduces levothyroxine absorption; take them four hours apart."),
    ("calcium", "levothyroxine"): ("moderate", "Calcium reduces levothyroxine absorption; take them four hours apart."),
    ("isoniazid", "phenytoin"): ("moderate", "Isoniazid raises phenytoin levels to toxic ones; monitor."),
    ("carbamazepine", "isoniazid"): ("severe", "Isoniazid raises carbamazepine levels; toxicity and liver injury risk."),
    ("dolutegravir", "rifampicin"): ("severe", "Rifampicin lowers dolutegravir; the dose is raised to 50 mg twice daily for the rifampicin course."),
    ("phenytoin", "rifampicin"): ("moderate", "Rifampicin lowers phenytoin levels; seizure control may be lost."),
    ("carbamazepine", "rifampicin"): ("moderate", "Rifampicin lowers carbamazepine levels; seizure control may be lost."),
    ("prednisolone", "rifampicin"): ("moderate", "Rifampicin lowers the corticosteroid's effect; the dose may need raising."),
    ("artemether", "rifampicin"): ("moderate", "Rifampicin lowers artemether and lumefantrine levels; treatment may fail. Avoid or choose another antimalarial."),
    ("propranolol", "salbutamol"): ("severe", "Propranolol blocks salbutamol and can cause bronchospasm; avoid in asthma."),
    ("azithromycin", "chloroquine"): ("moderate", "Both prolong the QT interval; together the risk of arrhythmia rises."),
    ("hydrochlorothiazide", "lithium"): ("severe", "Thiazides raise lithium levels; toxicity. Avoid or monitor the level."),
    ("ibuprofen", "lithium"): ("severe", "NSAIDs raise lithium levels; toxicity. Avoid or monitor the level."),
    ("diclofenac", "lithium"): ("severe", "NSAIDs raise lithium levels; toxicity. Avoid or monitor the level."),
    ("lisinopril", "lithium"): ("severe", "ACE inhibitors raise lithium levels; toxicity. Avoid or monitor the level."),
    ("lamotrigine", "valpro"): ("severe", "Valproate doubles lamotrigine levels and raises the risk of a serious rash; lamotrigine is started low."),
    ("clopidogrel", "omeprazole"): ("moderate", "Omeprazole reduces clopidogrel's antiplatelet effect; pantoprazole is used instead."),
    ("aspirin", "ibuprofen"): ("moderate", "Ibuprofen can block aspirin's heart protection and adds bleeding risk."),
    ("atorvastatin", "clarithromycin"): ("moderate", "Clarithromycin raises atorvastatin levels and the risk of muscle damage; hold or lower the statin."),
    ("diclofenac", "tenofovir"): ("moderate", "NSAIDs add to tenofovir's kidney toxicity; check the creatinine."),
    ("ibuprofen", "tenofovir"): ("moderate", "NSAIDs add to tenofovir's kidney toxicity; check the creatinine."),
}

# Names a drug goes by that a pair above is keyed under, so a lookup finds it however the record spells it.
DRUG_ALIASES: Dict[str, str] = {
    "co-trimoxazole": "trimethoprim", "co\u2011trimoxazole": "trimethoprim", "cotrimoxazole": "trimethoprim",
    "sulfamethoxazole": "trimethoprim", "iron sulfate": "ferrous", "iron sulphate": "ferrous",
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
