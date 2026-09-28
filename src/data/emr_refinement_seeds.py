"""Seed material for refining EMR encounters into records a clinician would recognise.

The first EMR pass produced one snapshot of observations and one set of results per encounter,
because that is all the schema had room for. An admission is a period: observations are taken
through it, bloods are repeated to see which way the patient is going, and a note written on day
three reads differently from the one written on arrival. These tables say, for a given encounter,
how often the ward would have looked at the patient, which investigations it would have repeated
and why, how long the patient would have stayed, and in whose voice the note is written.

Nothing here decides clinical content. It decides cadence, depth and register, which is what the
first pass had no way to vary.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

# ----------------------------------------------------------------------------------------------
# How often the ward looks at the patient
# ----------------------------------------------------------------------------------------------

# Observation rounds through a 24-hour day, by where the patient is and how sick they are. An ICU
# bed is charted hourly; a stable ward patient is seen on the nursing round and at night.
OBSERVATION_TIMES: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("ICU / Intensive Care", "Life Threatening"): ("02:00", "06:00", "10:00", "14:00", "18:00", "22:00"),
    ("ICU / Intensive Care", "Severe"): ("06:00", "12:00", "18:00", "22:00"),
    ("Surgical Inpatient Ward / Operating Room", "Life Threatening"): ("00:00", "04:00", "08:00", "12:00", "16:00", "20:00"),
    ("Surgical Inpatient Ward / Operating Room", "Severe"): ("06:00", "12:00", "18:00", "22:00"),
    ("Inpatient Ward", "Life Threatening"): ("00:00", "04:00", "08:00", "12:00", "16:00", "20:00"),
    ("Inpatient Ward", "Severe"): ("06:00", "12:00", "18:00", "22:00"),
    ("Inpatient Ward", "Moderate"): ("06:00", "14:00", "22:00"),
    ("Emergency Department", "Life Threatening"): ("on arrival", "+15 min", "+30 min", "+1 hour", "+2 hours"),
    ("Emergency Department", "Severe"): ("on arrival", "+30 min", "+1 hour", "+2 hours"),
}
DEFAULT_OBSERVATION_TIMES: Tuple[str, ...] = ("06:00", "14:00", "22:00")
# The first hours after an operation are charted far more closely than the days that follow.
RECOVERY_TIMES: Tuple[str, ...] = ("+15 min", "+30 min", "+1 hour", "+2 hours", "+4 hours")


def observation_times(setting: str, severity: str) -> Tuple[str, ...]:
    """The clock times a chart would carry for one day of this stay.

    Args:
        setting: The encounter's care setting.
        severity: How sick the patient was.

    Returns:
        Ward-clock times, earliest first.
    """
    return OBSERVATION_TIMES.get((setting, severity), DEFAULT_OBSERVATION_TIMES)


# ----------------------------------------------------------------------------------------------
# How long the patient stays
# ----------------------------------------------------------------------------------------------

# Nights in the bed, by setting and severity. A range, because the note picks a plausible number
# from it rather than every appendicectomy staying exactly three days.
STAY_NIGHTS: Dict[Tuple[str, str], Tuple[int, int]] = {
    ("ICU / Intensive Care", "Life Threatening"): (3, 9),
    ("ICU / Intensive Care", "Severe"): (2, 5),
    ("Surgical Inpatient Ward / Operating Room", "Life Threatening"): (4, 10),
    ("Surgical Inpatient Ward / Operating Room", "Severe"): (2, 6),
    ("Surgical Inpatient Ward / Operating Room", "Moderate"): (1, 3),
    ("Inpatient Ward", "Life Threatening"): (4, 10),
    ("Inpatient Ward", "Severe"): (3, 7),
    ("Inpatient Ward", "Moderate"): (2, 4),
    ("Inpatient Ward", "Mild"): (1, 2),
}
DEFAULT_STAY_NIGHTS: Tuple[int, int] = (2, 4)

# Some emergencies are life-threatening for an hour and over by the morning. Keeping a resolved
# anaphylaxis in intensive care for a week is the kind of detail that gives a record away, so the
# condition overrides the setting when it is one of these.
SHORT_STAY_CONDITIONS: Tuple[Tuple[re.Pattern, Tuple[int, int]], ...] = (
    (re.compile(r"anaphylaxis|angio-?o?edema|allergic reaction", re.I), (1, 1)),
    (re.compile(r"hypoglyca?emia", re.I), (1, 1)),
    (re.compile(r"simple febrile (?:seizure|convulsion)|syncope|vasovagal", re.I), (1, 1)),
    (re.compile(r"asthma|status asthmaticus", re.I), (1, 3)),
    (re.compile(r"seizure|status epilepticus", re.I), (1, 3)),
    (re.compile(r"ketoacidosis|\bDKA\b|hyperosmolar", re.I), (2, 4)),
    (re.compile(r"snake ?bite|envenomation|poisoning|overdose", re.I), (1, 3)),
    (re.compile(r"malaria", re.I), (2, 5)),
)


def stay_nights(setting: str, severity: str, condition: str = "") -> Tuple[int, int]:
    """The plausible range of nights for this admission.

    Args:
        setting: The encounter's care setting.
        severity: How sick the patient was.
        condition: The condition and diagnosis names, which override the setting where the problem
            is one that resolves in a day however sick it looked on arrival.

    Returns:
        (fewest, most) nights.
    """
    override = next((nights for pattern, nights in SHORT_STAY_CONDITIONS if pattern.search(condition)), None)
    return override or STAY_NIGHTS.get((setting, severity), DEFAULT_STAY_NIGHTS)


# ----------------------------------------------------------------------------------------------
# What gets repeated, and why
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MonitoringProtocol:
    """The investigations an admission for this kind of problem repeats, and what they show."""

    name: str
    matches: re.Pattern
    # (panel, how often in words, what the series should show if the patient is improving)
    serial: Tuple[Tuple[str, str, str], ...]
    watch: str = field(default="")


# Ordered: the first protocol whose pattern matches the condition or diagnosis wins.
MONITORING_PROTOCOLS: Tuple[MonitoringProtocol, ...] = (
    MonitoringProtocol(
        "diabetic ketoacidosis", re.compile(r"ketoacidosis|\bDKA\b|hyperosmolar", re.I),
        (("Capillary Blood Glucose", "hourly until below 14 mmol/L, then 2-hourly", "falling steadily, then held with dextrose"),
         ("Blood Ketones", "hourly until below 0.6 mmol/L", "clearing"),
         ("Electrolytes and Renal Function", "on arrival, at 4 hours, then 12-hourly", "potassium replaced before it falls, bicarbonate and anion gap correcting"),
         ("Arterial Blood Gas", "on arrival and at 6 hours", "acidosis resolving")),
        "potassium before insulin, and the glucose that must not fall too fast"),
    MonitoringProtocol(
        "sepsis and severe infection", re.compile(r"sepsis|septic|meningitis|peritonitis|empyema|osteomyelitis|pyelonephritis|bacteraemia", re.I),
        (("Full Blood Count", "daily", "white count and platelets turning"),
         ("C-Reactive Protein", "day 1 and then 48-hourly", "falling once the right antibiotic is running"),
         ("Serum Lactate", "on arrival and at 6 hours", "clearing with resuscitation"),
         ("Blood Culture", "on arrival, before antibiotics", "organism and sensitivities back by day 2 or 3"),
         ("Electrolytes and Renal Function", "daily", "creatinine recovering as perfusion returns")),
        "the day the antibiotic was narrowed once sensitivities came back"),
    MonitoringProtocol(
        "acute kidney injury and renal failure", re.compile(r"kidney injury|renal failure|uraemi|nephritic|nephrotic|dialysis|hyperkalaemi", re.I),
        (("Electrolytes and Renal Function", "12-hourly while creatinine is moving, then daily", "creatinine and potassium peaking then falling"),
         ("Arterial Blood Gas", "daily while acidotic", "acidosis correcting"),
         ("Urinalysis (Dipstick)", "on arrival and on day 3", "protein and blood settling")),
        "urine output hour by hour, and the potassium that decides whether dialysis happens today"),
    MonitoringProtocol(
        "haemorrhage and transfusion", re.compile(r"ha?emorrhage|bleed|anaemia|transfus|placenta|ruptured", re.I),
        (("Full Blood Count", "on arrival, after each transfusion, then daily", "haemoglobin rising by about 1 g/dL per unit"),
         ("Group and Crossmatch", "on arrival", "units issued and given"),
         ("Coagulation Screen", "on arrival and after massive transfusion", "correcting with product")),
        "haemoglobin against units given, and whether the bleeding stopped"),
    MonitoringProtocol(
        "respiratory failure", re.compile(r"pneumonia|asthma|respiratory (?:failure|distress)|\bCOPD\b|bronchiolitis|pulmonary o?edema", re.I),
        (("Arterial Blood Gas", "on arrival, then 6-hourly while on oxygen", "oxygenation improving, carbon dioxide not climbing"),
         ("Full Blood Count", "daily", "white count settling"),
         ("C-Reactive Protein", "day 1 and day 3", "falling")),
        "the oxygen requirement, and the day it came down"),
    MonitoringProtocol(
        "obstetric emergency", re.compile(r"eclampsia|pre-?eclampsia|obstructed labou?r|postpartum|puerperal", re.I),
        (("Full Blood Count", "on arrival and 12-hourly", "platelets holding or falling"),
         ("Liver Function Tests", "12-hourly", "transaminases, for HELLP"),
         ("Electrolytes and Renal Function", "12-hourly", "creatinine and urate"),
         ("Urinalysis (Dipstick)", "on arrival and daily", "proteinuria")),
        "blood pressure, reflexes and urine output on magnesium"),
    MonitoringProtocol(
        "surgical recovery", re.compile(r"fracture|appendic|hernia|laparotomy|caesarean|cholecystectom|amputat|debride|compartment", re.I),
        (("Full Blood Count", "on the first post-operative day and then as needed", "haemoglobin after blood loss, white count for infection"),
         ("Electrolytes and Renal Function", "first post-operative day", "correcting with fluids")),
        "the wound, the drain, pain scores, and when the patient first mobilised"),
    MonitoringProtocol(
        "dehydration and diarrhoeal disease", re.compile(r"dehydration|diarrhoea|cholera|gastroenteritis|hypovolaemic|hypovolemic", re.I),
        (("Electrolytes and Renal Function", "on arrival, at 6 hours, then 12-hourly", "sodium and potassium corrected, creatinine falling as perfusion returns"),
         ("Arterial Blood Gas", "on arrival and at 6 hours", "acidosis resolving with fluid"),
         ("Stool Microscopy and Culture", "on arrival", "organism where one is found"),
         ("Full Blood Count", "on arrival and on day 3", "haemoconcentration settling")),
        "urine output and the fluid balance hour by hour, and the weight gained back"),
    MonitoringProtocol(
        "severe malaria", re.compile(r"malaria|blackwater", re.I),
        (("Malaria Parasite Density", "on arrival, at 12 hours, then daily", "parasitaemia falling on artesunate"),
         ("Capillary Blood Glucose", "on arrival and 4-hourly", "hypoglycaemia caught early"),
         ("Full Blood Count", "daily", "haemoglobin and platelets, watching for haemolysis"),
         ("Electrolytes and Renal Function", "daily", "creatinine and acidosis")),
        "conscious level, glucose and urine colour"),
    MonitoringProtocol(
        "severe acute malnutrition", re.compile(r"malnutrition|kwashiorkor|marasmus|wasting|\bSAM\b", re.I),
        (("Capillary Blood Glucose", "on arrival and 6-hourly for the first 48 hours", "hypoglycaemia prevented during stabilisation"),
         ("Electrolytes and Renal Function", "on arrival and daily", "potassium and phosphate, watching for refeeding syndrome"),
         ("Full Blood Count", "on arrival and on day 5", "anaemia")),
        "weight and MUAC daily, appetite, and oedema grading"),
    MonitoringProtocol(
        "cardiac decompensation", re.compile(r"heart failure|myocardial infarction|atrial fibrillation|hypertensive (?:crisis|urgency|emergency)|cardiomyopathy|angina|arrhythmia", re.I),
        (("Troponin", "on arrival and at 6 hours", "rising and falling where there was infarction"),
         ("Electrolytes and Renal Function", "daily", "potassium and creatinine on diuretics"),
         ("Full Blood Count", "on arrival and on day 3", "anaemia as a driver"),
         ("Chest Radiograph Report", "on arrival and when the oxygen requirement changes", "congestion clearing")),
        "daily weight, fluid balance and the oxygen requirement, which is how decongestion is judged"),
    MonitoringProtocol(
        "burns", re.compile(r"burn", re.I),
        (("Electrolytes and Renal Function", "6-hourly for the first 48 hours, then daily", "potassium and creatinine through resuscitation"),
         ("Full Blood Count", "daily", "haemoconcentration then the anaemia of burns"),
         ("Serum Albumin", "day 1 and then every third day", "falling with protein loss"),
         ("Arterial Blood Gas", "on arrival where there is any airway concern", "carboxyhaemoglobin and acidosis")),
        "hourly urine output against the calculated fluid requirement, and the burn surface area re-estimated"),
    MonitoringProtocol(
        "head injury", re.compile(r"traumatic brain|head injury|intracranial|skull fracture|concussion", re.I),
        (("Electrolytes and Renal Function", "daily", "sodium, which decides the fluid"),
         ("Full Blood Count", "daily", "stable unless bleeding elsewhere"),
         ("Coagulation Screen", "on arrival", "correctable before any operation")),
        "conscious level and pupils at every round, and the threshold that would trigger a repeat scan"),
    MonitoringProtocol(
        "liver disease", re.compile(r"hepatit|cirrhosis|liver (?:disease|failure)|ascites|encephalopathy|jaundice", re.I),
        (("Liver Function Tests", "on arrival and then every second day", "bilirubin and transaminases turning"),
         ("Coagulation Screen", "on arrival and daily", "INR as the measure of synthetic function"),
         ("Electrolytes and Renal Function", "daily", "creatinine and sodium, watching for hepatorenal failure"),
         ("Full Blood Count", "daily", "platelets and haemoglobin")),
        "conscious level for encephalopathy, abdominal girth, and daily weight"),
    MonitoringProtocol(
        "soft-tissue and skin infection", re.compile(r"cellulitis|abscess|necrotising|erysipelas|scabies|impetigo|ulcer", re.I),
        (("Full Blood Count", "on arrival and on day 3", "white count settling on antibiotics"),
         ("C-Reactive Protein", "on arrival and on day 3", "falling"),
         ("Random Blood Glucose", "on arrival", "diabetes found or excluded as the reason it spread")),
        "the margin of the redness marked on the skin and re-measured daily"),
    MonitoringProtocol(
        "tropical and parasitic disease", re.compile(r"amoebiasis|schistosom|bilharzia|filariasis|helminth|trypanosom|leishman|hydatid", re.I),
        (("Full Blood Count", "on arrival and on day 5", "eosinophilia and anaemia"),
         ("Liver Function Tests", "on arrival", "where the liver is involved"),
         ("Stool Microscopy and Culture", "on arrival and after treatment", "ova or cysts cleared")),
        "the response to the specific antiparasitic, and the complication the parasite caused"),
    MonitoringProtocol(
        "thyroid emergency", re.compile(r"thyroid|thyrotoxic|myxoedema|graves", re.I),
        (("Thyroid Function Tests", "on arrival and then every third day", "free T4 and TSH moving toward range"),
         ("Electrolytes and Renal Function", "daily", "sodium in myxoedema"),
         ("Full Blood Count", "on arrival and on day 5", "watching the white count on carbimazole")),
        "heart rate, temperature and conscious level, which is what the emergency is measured by"),
    MonitoringProtocol(
        "stroke and neurological emergency", re.compile(r"stroke|cerebrovascular|intracranial|seizure|status epilepticus|encephalo", re.I),
        (("Capillary Blood Glucose", "on arrival and 6-hourly", "kept out of the hypoglycaemic range"),
         ("Full Blood Count", "daily", "stable"),
         ("Electrolytes and Renal Function", "daily", "sodium watched closely")),
        "conscious level round by round, and the swallow assessment before anything by mouth"),
)

GENERAL_MONITORING: Tuple[Tuple[str, str, str], ...] = (
    ("Full Blood Count", "on arrival and then every second day", "settling"),
    ("Electrolytes and Renal Function", "on arrival and then daily", "correcting with treatment"),
)


def monitoring_for(text: str) -> Tuple[Optional[MonitoringProtocol], Tuple[Tuple[str, str, str], ...]]:
    """The repeat-investigation pattern an admission for this problem would follow.

    Args:
        text: The encounter's condition and diagnosis names, joined.

    Returns:
        (the matching protocol or `None`, the serial investigations to chart).
    """
    protocol = next((entry for entry in MONITORING_PROTOCOLS if entry.matches.search(text)), None)
    return protocol, protocol.serial if protocol else GENERAL_MONITORING


# ----------------------------------------------------------------------------------------------
# Whose handwriting this is
# ----------------------------------------------------------------------------------------------

# A note reads like the cadre that wrote it. Keyed on the substring that identifies the specialty
# in `author_role.specialty`, so an unmatched specialty falls back to the general habit.
CADRE_HABITS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"nurse|midwif", re.I),
     "observations and what was done about them, what the patient and family were taught, and what "
     "was handed over to the next shift; defers diagnosis to the reviewing clinician"),
    (re.compile(r"clinical officer", re.I),
     "protocol-shaped and decisive, naming the guideline step taken and the referral threshold, "
     "with less differential prose than a physician's note"),
    (re.compile(r"community health", re.I),
     "plain language a supervising clinician can act on, strong on what was found in the home and "
     "what the family can and cannot do"),
    (re.compile(r"emergency", re.I),
     "time-stamped and resuscitation-shaped: what was found, what was given, what happened next, "
     "disposition decided explicitly"),
    (re.compile(r"intensiv|critical care|anaesthe", re.I),
     "system by system, with numbers: respiratory, cardiovascular, renal, neurological, "
     "haematological, each with the day's targets and what was changed"),
    (re.compile(r"surg|orthopaed|obstetric", re.I),
     "operative detail and post-operative milestones: findings, procedure, blood loss, drains, "
     "when the patient ate, sat, mobilised"),
    (re.compile(r"internal medicine|cardiolog|nephrolog|neurolog|endocrin|gastroenterolog|respiratory", re.I),
     "a specialist's reasoning written out, weighing the differential explicitly and saying which "
     "investigation would change management"),
    (re.compile(r"p(a)?ediatric", re.I),
     "growth, feeding and the carer's account, with weight-based doses shown as mg/kg"),
    (re.compile(r"psychiatr", re.I),
     "mental state examination in its own headings, risk stated plainly, collateral named"),
)
GENERAL_PRACTICE_HABIT = ("continuity-minded: what has changed since the last visit, what was agreed "
                          "with the patient, and what would bring them back sooner")


def cadre_habit(specialty: str) -> str:
    """How a clinician of this cadre writes a note.

    Args:
        specialty: The note author's specialty as the record holds it.

    Returns:
        A description of that cadre's documentation habit.
    """
    return next((habit for pattern, habit in CADRE_HABITS if pattern.search(specialty or "")), GENERAL_PRACTICE_HABIT)


# ----------------------------------------------------------------------------------------------
# One name per investigation
# ----------------------------------------------------------------------------------------------

# The corpus grew two names for several tests. These are the names to keep.
CANONICAL_PANELS: Dict[str, str] = {
    "Complete Blood Count": "Full Blood Count",
    "CBC": "Full Blood Count",
    "Basic Metabolic Panel": "Electrolytes and Renal Function",
    "Serum Electrolytes": "Electrolytes and Renal Function",
    "Electrolyte Panel": "Electrolytes and Renal Function",
    "Urea and Electrolytes": "Electrolytes and Renal Function",
    "Serum Urea and Electrolytes": "Electrolytes and Renal Function",
    "Renal Function Panel": "Electrolytes and Renal Function",
    "Renal Panel": "Electrolytes and Renal Function",
    "Urinalysis": "Urinalysis (Dipstick)",
    "Liver Function Panel": "Liver Function Tests",
    "LFTs": "Liver Function Tests",
    "Random Blood Sugar": "Random Blood Glucose",
    "Blood Glucose": "Random Blood Glucose",
    "CRP": "C-Reactive Protein",
}


def canonical_panel(name: str) -> str:
    """The one name this investigation is recorded under.

    Args:
        name: The panel name as written.

    Returns:
        The canonical name, or the name unchanged when it is already canonical.
    """
    return CANONICAL_PANELS.get(name.strip(), name.strip())


# ---- specimens -----------------------------------------------------------------------------------

# `SpecimenType` offers five containers, but a note names the specimen the way a request form does:
# arterial blood for a gas, capillary blood for a bedside glucose, serum for a chemistry. Each maps
# onto the container the schema records it under.
SPECIMEN_ALIASES = {
    "blood": "Whole Blood / Serum", "whole blood": "Whole Blood / Serum", "serum": "Whole Blood / Serum",
    "plasma": "Whole Blood / Serum", "venous blood": "Whole Blood / Serum",
    "arterial blood": "Whole Blood / Serum", "arterial blood gas": "Whole Blood / Serum",
    "capillary": "Whole Blood / Serum", "capillary blood": "Whole Blood / Serum",
    "finger prick": "Whole Blood / Serum", "peripheral blood": "Whole Blood / Serum",
    "urine": "Random Urine / 24hr Urine", "random urine": "Random Urine / 24hr Urine",
    "midstream urine": "Random Urine / 24hr Urine", "24hr urine": "Random Urine / 24hr Urine",
    "stool": "Stool Specimen", "faeces": "Stool Specimen", "rectal swab": "Stool Specimen",
    "sputum": "Sputum Culture", "expectorated sputum": "Sputum Culture",
    "csf": "Cerebrospinal Fluid", "cerebrospinal fluid": "Cerebrospinal Fluid",
    "lumbar puncture": "Cerebrospinal Fluid",
}
# What the panel's own name says about where the sample came from, for a report that names no
# specimen at all. Most investigations are drawn from blood, which is the fallback.
SPECIMEN_BY_PANEL = (
    ("urine", "Random Urine / 24hr Urine"), ("urinalysis", "Random Urine / 24hr Urine"),
    ("stool", "Stool Specimen"), ("faecal", "Stool Specimen"), ("ova and parasite", "Stool Specimen"),
    ("sputum", "Sputum Culture"), ("acid-fast bacilli", "Sputum Culture"),
    ("cerebrospinal", "Cerebrospinal Fluid"), ("csf", "Cerebrospinal Fluid"),
)
DEFAULT_SPECIMEN = "Whole Blood / Serum"


def specimen_for(written: object, panel_name: str) -> str:
    """The container the schema records this sample under.

    Args:
        written: The specimen as the note names it, which may be missing or a request-form word.
        panel_name: The investigation's name, read when the specimen is missing entirely.

    Returns:
        One of `SpecimenType`'s values.
    """
    named = str(written or "").strip()
    if named in set(SPECIMEN_ALIASES.values()):
        return named
    aliased = SPECIMEN_ALIASES.get(named.lower())
    if aliased:
        return aliased
    lowered = panel_name.lower()
    return next((container for word, container in SPECIMEN_BY_PANEL if word in lowered), DEFAULT_SPECIMEN)


# ---- imaging -------------------------------------------------------------------------------------

# `ImagingModality` offers five ways of looking; a report names the study the way a request card does.
MODALITY_WORDS = (
    ("endoscop", "Endoscopy"), ("egd", "Endoscopy"), ("gastroscop", "Endoscopy"), ("colonoscop", "Endoscopy"),
    ("magnetic", "Magnetic Resonance Imaging (MRI)"), ("mri", "Magnetic Resonance Imaging (MRI)"),
    ("computed tomograph", "Computed Tomography (CT)"), ("ct ", "Computed Tomography (CT)"),
    ("ct)", "Computed Tomography (CT)"), ("cect", "Computed Tomography (CT)"),
    ("ultraso", "Ultrasonography (US)"), ("sonograph", "Ultrasonography (US)"),
    ("echocardio", "Ultrasonography (US)"), ("doppler", "Ultrasonography (US)"),
    ("fast", "Ultrasonography (US)"),
    ("radiograph", "Digital Radiography (X-Ray)"), ("x ray", "Digital Radiography (X-Ray)"),
    ("xray", "Digital Radiography (X-Ray)"), ("cxr", "Digital Radiography (X-Ray)"),
    ("axr", "Digital Radiography (X-Ray)"), ("fluorosc", "Digital Radiography (X-Ray)"),
)
DEFAULT_MODALITY = "Digital Radiography (X-Ray)"
# Where the study looked, read off its own name when the report does not say, as the word to find
# and the site to record it as.
SITE_WORDS = (("chest", "Chest"), ("thorax", "Chest"), ("lung", "Chest"),
              ("abdomen", "Abdomen"), ("abdominal", "Abdomen"), ("liver", "Abdomen"),
              ("kidney", "Kidney"), ("renal", "Kidney"),
              ("pelvis", "Pelvis"), ("pelvic", "Pelvis"), ("obstetric", "Abdomen (Obstetric)"),
              ("brain", "Head"), ("head", "Head"), ("skull", "Head"), ("sinus", "Head"),
              ("temporal bone", "Head"), ("cervical", "Cervical spine"), ("lumbar", "Lumbar spine"),
              ("spine", "Spine"), ("neck", "Neck"), ("heart", "Heart"),
              ("oesophagus", "Upper gastrointestinal tract"), ("stomach", "Upper gastrointestinal tract"),
              ("duodenum", "Upper gastrointestinal tract"), ("gastro", "Upper gastrointestinal tract"),
              ("knee", "Knee"), ("hip", "Hip"), ("shoulder", "Shoulder"), ("ankle", "Ankle"),
              ("wrist", "Wrist"), ("forearm", "Forearm"), ("femur", "Femur"), ("tibia", "Tibia"),
              ("humerus", "Humerus"))
NOT_STATED = "Not stated"
DEFAULT_VIEW = "Standard"
# The keys a model has handed back instead of the schema's own, in the order to prefer them.
IMAGING_NARRATIVE_KEYS = ("description", "report", "findings", "narrative")
IMAGING_NAME_KEYS = ("study_name", "study", "examination", "panel_name")


def _first_written(entry: Dict[str, object], keys: Tuple[str, ...]) -> str:
    """The first of these keys the entry actually filled."""
    return next((str(entry[key]) for key in keys if str(entry.get(key) or "").strip()), "")


def modality_for(written: object, named: str) -> str:
    """The way of looking that the schema records this study under.

    Args:
        written: The modality as the report names it, which may be missing.
        named: The study's own name and narrative, read when the modality is missing or unrecognised.

    Returns:
        One of `ImagingModality`'s values.
    """
    lowered = re.sub(r"[^a-z0-9]+", " ", f"{written or ''} {named}".lower())
    return next((modality for word, modality in MODALITY_WORDS if word.strip() in lowered), DEFAULT_MODALITY)


def settled_imaging(entry: Dict[str, object]) -> Dict[str, object]:
    """One imaging report in the shape `ImagingInvestigationReport` declares.

    A model hands the narrative back under `report` or `findings`, names the study under `study_name`
    rather than as a modality and a site, and leaves the interpretive conclusion to the last sentence
    of the narrative. Nothing here is invented: every field is filled from what the report already
    says, or marked as not stated.

    Args:
        entry: The report as it was written.

    Returns:
        A conforming report.
    """
    named = _first_written(entry, IMAGING_NAME_KEYS)
    narrative = _first_written(entry, IMAGING_NARRATIVE_KEYS) or NOT_STATED
    site = str(entry.get("anatomical_site") or "").strip()
    if not site:
        looked = f"{named} {entry.get('modality') or ''} {narrative}".lower()
        site = next((named_site for word, named_site in SITE_WORDS if word in looked), NOT_STATED)
    settled = {key: value for key, value in entry.items()
               if key not in IMAGING_NARRATIVE_KEYS + IMAGING_NAME_KEYS + ("specimen", "metrics")}
    settled["modality"] = modality_for(entry.get("modality"), f"{named} {narrative}")
    settled["anatomical_site"] = site
    settled["view"] = str(entry.get("view") or "").strip() or DEFAULT_VIEW
    settled["description"] = narrative
    settled["clinical_impression"] = str(entry.get("clinical_impression") or "").strip() or _conclusion(narrative)
    if not settled.get("day"):
        settled.pop("day", None)
    return settled


# How a radiologist marks the clause that is the conclusion rather than the appearance.
INTERPRETIVE = re.compile(r"consistent with|suggestive of|in keeping with|impression|compatible with"
                          r"|diagnostic of|no evidence of|features of", re.I)


def _conclusion(narrative: str) -> str:
    """The interpretive clause of a narrative, which is what an impression restates.

    Args:
        narrative: The report's own description of what was seen.

    Returns:
        The clause that draws the conclusion, falling back to the last one.
    """
    clauses = [clause.strip() for clause in re.split(r"(?<=[.;])\s+", narrative) if clause.strip()]
    if not clauses:
        return NOT_STATED
    return next((clause for clause in clauses if INTERPRETIVE.search(clause)), clauses[-1])
