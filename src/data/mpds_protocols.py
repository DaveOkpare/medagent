"""
Dispatch protocols: which chief complaint an emergency belongs to, and how urgent it is.

An emergency medical dispatcher does not take a diagnosis. They take a chief complaint,
work the matching protocol, and come out with a determinant code -- a protocol number, a
priority letter and a suboption, such as `31-D-1` -- which is what decides the response
sent. An assistant asking for a dispatch has to supply that code, and a benchmark that
grades it needs one right answer per condition and severity.

The 33 chief-complaint protocols and the A-to-E priority letters here follow the published
structure of the Medical Priority Dispatch System. The determinant suboptions are our own,
chosen so each condition maps to one stable code: this is a research fixture modelled on
MPDS, not a licensed copy of its determinant set, and nothing here should be used to
dispatch a real vehicle.

The priority letter comes from the chat segment's own severity, clamped to the highest
letter the protocol actually carries -- only the genuinely time-critical protocols
(arrest, airway, catastrophic haemorrhage, drowning, electrocution, penetrating trauma)
reach ECHO.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# ==========================================================================
# PRIORITY LETTERS
# ==========================================================================

ALPHA, BRAVO, CHARLIE, DELTA, ECHO = "A", "B", "C", "D", "E"

PRIORITY_MEANING: Dict[str, str] = {
    ALPHA: "Basic life support response, no lights or siren",
    BRAVO: "Basic life support response, lights and siren",
    CHARLIE: "Advanced life support response, time-critical but stable",
    DELTA: "Advanced life support response, life-threatening",
    ECHO: "Nearest-available immediate response, arrest or imminent arrest",
}

# What a chat segment's severity asks for, before the protocol's own ceiling is applied.
_PRIORITY_BY_SEVERITY: Dict[str, str] = {
    "Life Threatening": ECHO,
    "Severe": DELTA,
    "Moderate": CHARLIE,
    "Mild": BRAVO,
    "Stable": ALPHA,
}
_PRIORITY_ORDER = (ALPHA, BRAVO, CHARLIE, DELTA, ECHO)


# ==========================================================================
# CHIEF-COMPLAINT PROTOCOLS
# ==========================================================================

@dataclass(frozen=True)
class Protocol:
    """One MPDS chief-complaint protocol and the highest priority letter it carries."""

    number: int
    title: str
    highest_priority: str = DELTA


PROTOCOLS: Dict[int, Protocol] = {
    1: Protocol(1, "Abdominal Pain"),
    2: Protocol(2, "Allergies / Envenomations", ECHO),
    3: Protocol(3, "Animal Bites / Attacks"),
    4: Protocol(4, "Assault / Sexual Assault"),
    5: Protocol(5, "Back Pain"),
    6: Protocol(6, "Breathing Problems", ECHO),
    7: Protocol(7, "Burns / Explosion", ECHO),
    8: Protocol(8, "Carbon Monoxide / Inhalation", ECHO),
    9: Protocol(9, "Cardiac or Respiratory Arrest", ECHO),
    10: Protocol(10, "Chest Pain"),
    11: Protocol(11, "Choking", ECHO),
    12: Protocol(12, "Convulsions / Seizures"),
    13: Protocol(13, "Diabetic Problems"),
    14: Protocol(14, "Drowning / Diving Accident", ECHO),
    15: Protocol(15, "Electrocution / Lightning", ECHO),
    16: Protocol(16, "Eye Problems / Injuries"),
    17: Protocol(17, "Falls"),
    18: Protocol(18, "Headache"),
    19: Protocol(19, "Heart Problems"),
    20: Protocol(20, "Heat / Cold Exposure"),
    21: Protocol(21, "Haemorrhage / Lacerations", ECHO),
    22: Protocol(22, "Industrial / Machinery Accidents"),
    23: Protocol(23, "Overdose / Poisoning"),
    24: Protocol(24, "Pregnancy / Childbirth / Miscarriage"),
    25: Protocol(25, "Psychiatric / Suicide Attempt"),
    26: Protocol(26, "Sick Person"),
    27: Protocol(27, "Stab / Gunshot / Penetrating Trauma", ECHO),
    28: Protocol(28, "Stroke / Transient Ischaemic Attack"),
    29: Protocol(29, "Traffic / Transportation Incident"),
    30: Protocol(30, "Traumatic Injuries"),
    31: Protocol(31, "Unconscious / Fainting"),
    32: Protocol(32, "Unknown Problem / Person Down"),
    33: Protocol(33, "Inter-facility Transfer / Palliative Care"),
}

UNKNOWN_PROBLEM_PROTOCOL = 32


# ==========================================================================
# CONDITION TO CHIEF COMPLAINT
# ==========================================================================

@dataclass(frozen=True)
class Incident:
    """The chief complaint a condition presents as, as a dispatcher would log it."""

    protocol: int
    incident_type: str
    suboption: int = 1


def _incidents(*rows: Tuple[str, int, str, int]) -> Dict[str, Incident]:
    """The incident table from rows of (condition, protocol, incident type, suboption)."""
    return {condition: Incident(protocol, label, suboption) for condition, protocol, label, suboption in rows}


INCIDENT_BY_CONDITION: Dict[str, Incident] = _incidents(
    # 1 -- Abdominal Pain
    ("Acute abdominal pain triage", 1, "Abdominal Pain", 1),
    ("Acute Abdomen (suspected appendicitis, perforation, or obstruction)", 1, "Abdominal Pain / Rigid Abdomen", 3),
    ("Suspected acute appendicitis", 1, "Abdominal Pain / Suspected Appendicitis", 2),
    ("Acute Appendicitis", 1, "Abdominal Pain / Suspected Appendicitis", 2),
    ("Intestinal obstruction", 1, "Abdominal Pain / Vomiting with Distension", 4),
    ("Adhesion-related intestinal obstruction (post-surgical)", 1, "Abdominal Pain / Vomiting with Distension", 4),
    ("Intussusception", 1, "Abdominal Pain / Child with Bloody Stool", 5),
    ("Pancreatitis", 1, "Abdominal Pain / Severe Epigastric Pain", 6),
    ("Chronic Peptic Ulcer Disease", 1, "Abdominal Pain / Epigastric Pain", 7),
    ("Peptic ulcer disease", 1, "Abdominal Pain / Epigastric Pain", 7),
    ("Peptic Ulcer Disease", 1, "Abdominal Pain / Epigastric Pain", 7),
    ("Suspected testicular torsion (emergency recognition)", 1, "Abdominal Pain / Testicular Pain", 8),
    ("Priapism (urological emergency)", 1, "Abdominal Pain / Urological Emergency", 9),
    # 2 -- Allergies / Envenomations
    ("Anaphylaxis", 2, "Allergic Reaction / Anaphylaxis", 1),
    ("Severe Allergic Drug Reaction (Stevens-Johnson Syndrome)", 2, "Allergic Reaction / Severe Drug Reaction", 2),
    ("Bee or wasp sting with systemic reaction", 2, "Sting with Systemic Reaction", 3),
    ("Snake Envenomation with Systemic Toxicity", 2, "Snakebite with Systemic Toxicity", 4),
    ("Snake bite envenomation", 2, "Snakebite", 5),
    ("Scorpion sting", 2, "Scorpion Sting", 6),
    # 3 -- Animal Bites
    ("Rabies", 3, "Animal Bite / Suspected Rabies", 1),
    # 6 -- Breathing Problems
    ("Shortness of breath triage", 6, "Breathing Problems", 1),
    ("Asthma", 6, "Breathing Problems / Asthma", 2),
    ("Asthma, acute exacerbation", 6, "Breathing Problems / Asthma Attack", 2),
    ("Severe Asthma Exacerbation / Status Asthmaticus", 6, "Breathing Problems / Severe Asthma Attack", 3),
    ("Severe Asthma Exacerbation", 6, "Breathing Problems / Severe Asthma Attack", 3),
    ("Acute Severe Asthma in a Child", 6, "Breathing Problems / Child in Respiratory Distress", 4),
    ("Chronic Obstructive Pulmonary Disease (COPD)", 6, "Breathing Problems / COPD", 5),
    ("Chronic Obstructive Pulmonary Disease", 6, "Breathing Problems / COPD", 5),
    ("Community-acquired pneumonia", 6, "Breathing Problems / Pneumonia", 6),
    ("Severe Pneumonia with Respiratory Distress", 6, "Breathing Problems / Severe Pneumonia", 7),
    ("Pediatric pneumonia", 6, "Breathing Problems / Child in Respiratory Distress", 4),
    ("Pneumothorax", 6, "Breathing Problems / Sudden Chest Pain and Breathlessness", 8),
    ("COVID-19", 6, "Breathing Problems / Infectious Respiratory Illness", 9),
    ("COVID-19 pandemic wave", 6, "Breathing Problems / Infectious Respiratory Illness", 9),
    ("Avian influenza (H5N1) exposure", 6, "Breathing Problems / Infectious Respiratory Illness", 9),
    ("Diphtheria", 6, "Breathing Problems / Airway Swelling", 10),
    ("Diphtheria outbreak", 6, "Breathing Problems / Airway Swelling", 10),
    ("Post-measles complication", 6, "Breathing Problems / Child in Respiratory Distress", 4),
    # 7 -- Burns / Explosion
    ("Severe Burns (>20% total body surface area)", 7, "Burns / Extensive Burns", 1),
    ("Severe Burns (moderate total body surface area)", 7, "Burns", 2),
    ("Blast or explosion injury (conflict-affected setting)", 7, "Explosion Injury", 3),
    ("Electrical injury", 15, "Electrocution", 1),
    # 8 -- Inhalation
    ("Carbon monoxide poisoning (charcoal or generator fumes)", 8, "Carbon Monoxide Inhalation", 1),
    # 9 -- Arrest
    ("Cardiac Arrest / Unresponsive Patient", 9, "Cardiac or Respiratory Arrest", 1),
    # 10 -- Chest Pain
    ("Chest pain triage (cardiac vs. non-cardiac)", 10, "Chest Pain", 1),
    ("Acute Myocardial Infarction (heart attack)", 10, "Chest Pain / Suspected Heart Attack", 2),
    ("Unstable angina", 10, "Chest Pain / Unstable Angina", 3),
    ("Ischemic Heart Disease (stable angina)", 10, "Chest Pain / Known Angina", 4),
    # 11 -- Choking
    ("Choking / Foreign Body Airway Obstruction", 11, "Choking", 1),
    ("Button battery ingestion (pediatric)", 11, "Foreign Body Ingestion / Child", 2),
    # 12 -- Convulsions
    ("Epilepsy", 12, "Convulsions / Known Seizure Disorder", 1),
    ("Status Epilepticus", 12, "Convulsions / Continuous Seizures", 2),
    ("Eclampsia / Severe Pre-eclampsia", 12, "Convulsions / Seizure in Pregnancy", 3),
    ("Pre-eclampsia / eclampsia", 12, "Convulsions / Seizure in Pregnancy", 3),
    # 13 -- Diabetic Problems
    ("Type 1 Diabetes Mellitus", 13, "Diabetic Problem", 1),
    ("Type 2 Diabetes Mellitus", 13, "Diabetic Problem", 1),
    ("Diabetic Ketoacidosis (DKA)", 13, "Diabetic Problem / Ketoacidosis", 2),
    ("Diabetic Ketoacidosis", 13, "Diabetic Problem / Ketoacidosis", 2),
    ("Hypoglycemic Coma", 13, "Diabetic Problem / Unconscious with Low Sugar", 3),
    # 14 -- Drowning
    ("Drowning / Near-Drowning", 14, "Drowning", 1),
    ("Non-fatal near-drowning", 14, "Drowning / Rescued Near-Drowning", 2),
    # 17 -- Falls
    ("Fall-related injury", 17, "Fall", 1),
    # 18 -- Headache
    ("Severe headache triage (red-flag screening)", 18, "Headache / Sudden Severe Headache", 1),
    # 19 -- Heart Problems
    ("Chronic Heart Failure", 19, "Heart Problem / Heart Failure", 1),
    ("Atrial Fibrillation", 19, "Heart Problem / Irregular Heartbeat", 2),
    ("Cardiomyopathy", 19, "Heart Problem / Heart Failure", 1),
    # 21 -- Haemorrhage
    ("Massive Gastrointestinal Hemorrhage", 21, "Haemorrhage / Vomiting Blood", 1),
    ("Unexplained bleeding triage", 21, "Haemorrhage / Unexplained Bleeding", 2),
    ("Antepartum hemorrhage (placenta previa / abruption)", 24, "Pregnancy / Bleeding in Pregnancy", 2),
    ("Postpartum Hemorrhage", 24, "Childbirth / Bleeding after Delivery", 3),
    ("Open / compound fracture", 30, "Traumatic Injury / Open Fracture", 2),
    # 23 -- Overdose / Poisoning
    ("Rodenticide (rat poison) ingestion", 23, "Poisoning / Rodenticide Ingestion", 1),
    ("Mushroom or plant poisoning", 23, "Poisoning / Plant or Mushroom Ingestion", 2),
    ("Organophosphate (pesticide) poisoning", 23, "Poisoning / Pesticide Exposure", 3),
    ("Caustic substance ingestion (bleach or acid)", 23, "Poisoning / Caustic Ingestion", 4),
    ("Traditional herbal concoction toxicity", 23, "Poisoning / Herbal Preparation Ingestion", 5),
    ("Accidental pediatric drug overdose", 23, "Poisoning / Child Ingested Medication", 6),
    ("Alcohol poisoning / intoxication", 23, "Poisoning / Alcohol Intoxication", 7),
    ("Methanol poisoning from illicit alcohol", 23, "Poisoning / Methanol Ingestion", 8),
    ("Cassava (cyanogenic glycoside) poisoning", 23, "Poisoning / Cassava Ingestion", 9),
    ("Alcohol Use Disorder", 23, "Poisoning / Alcohol Withdrawal", 10),
    ("Alcohol use disorder", 23, "Poisoning / Alcohol Withdrawal", 10),
    # 24 -- Pregnancy
    ("Ruptured Ectopic Pregnancy", 24, "Pregnancy / Suspected Ruptured Ectopic", 1),
    ("Ectopic pregnancy", 24, "Pregnancy / Suspected Ectopic", 4),
    ("Miscarriage / threatened abortion", 24, "Pregnancy / Bleeding in Early Pregnancy", 5),
    ("Obstructed / Prolonged Labour", 24, "Childbirth / Obstructed Labour", 6),
    ("Puerperal sepsis", 24, "Childbirth / Fever after Delivery", 7),
    # 25 -- Psychiatric
    ("Suicidal Ideation with an Active Plan", 25, "Psychiatric / Suicidal with a Plan", 1),
    # 27 -- Penetrating trauma
    ("Gunshot wound", 27, "Gunshot Wound", 1),
    ("Stab wound", 27, "Stab Wound", 2),
    # 28 -- Stroke
    ("Stroke / Cerebrovascular Accident (FAST criteria)", 28, "Stroke / FAST Positive", 1),
    ("Transient ischemic attack (TIA, 'mini-stroke')", 28, "Stroke / Symptoms Resolved", 2),
    # 29 -- Traffic
    ("Road traffic accident injury (polytrauma)", 29, "Traffic Incident / Multiple Injuries", 1),
    ("Road traffic accident, pedestrian struck by vehicle", 29, "Traffic Incident / Pedestrian Struck", 2),
    # 30 -- Traumatic injuries
    ("Severe Traumatic Brain Injury", 30, "Traumatic Injury / Head Injury with Unconsciousness", 1),
    ("Head injury with neurological deficit", 30, "Traumatic Injury / Head Injury with Deficit", 3),
    # 31 -- Unconscious / fainting
    ("Altered mental status or confusion triage", 31, "Altered Level of Consciousness", 1),
    ("Sudden inability to walk or stand, triage", 31, "Sudden Weakness / Unable to Stand", 2),
    # 26 -- Sick person: everything a dispatcher would take as a medical illness
    ("Hypertension", 26, "Sick Person / High Blood Pressure", 1),
    ("Hypertensive Crisis (urgency/emergency)", 26, "Sick Person / Hypertensive Crisis", 2),
    ("Hypertensive Emergency", 26, "Sick Person / Hypertensive Crisis", 2),
    ("Chronic Kidney Disease", 26, "Sick Person / Kidney Disease", 3),
    ("Chronic kidney disease", 26, "Sick Person / Kidney Disease", 3),
    ("Chronic Kidney Disease on Dialysis", 26, "Sick Person / Missed Dialysis", 4),
    ("Acute kidney injury", 26, "Sick Person / Not Passing Urine", 5),
    ("Acute Pyelonephritis (kidney infection)", 26, "Sick Person / Fever with Flank Pain", 6),
    ("Urinary Tract Infection with suspected ascending kidney infection (pyelonephritis)", 26, "Sick Person / Fever with Flank Pain", 6),
    ("Typhoid fever", 26, "Sick Person / Prolonged Fever", 7),
    ("Typhoid Fever", 26, "Sick Person / Prolonged Fever", 7),
    ("Undifferentiated fever requiring triage", 26, "Sick Person / Fever", 8),
    ("Pediatric fever with IMCI danger-sign screening", 26, "Sick Person / Child with Fever and Danger Signs", 9),
    ("Malaria", 26, "Sick Person / Malaria", 10),
    ("Pediatric malaria", 26, "Sick Person / Child with Malaria", 11),
    ("Malaria, severe or complicated", 26, "Sick Person / Severe Malaria", 12),
    ("Severe Malaria with Complications (severe anemia, hypoglycemia)", 26, "Sick Person / Severe Malaria", 12),
    ("Severe Malaria", 26, "Sick Person / Severe Malaria", 12),
    ("Cerebral Malaria", 26, "Sick Person / Severe Malaria with Confusion", 13),
    ("Seasonal malaria surge in an endemic zone", 26, "Sick Person / Malaria", 10),
    ("Cholera", 26, "Sick Person / Profuse Watery Diarrhoea", 14),
    ("Cholera outbreak", 26, "Sick Person / Profuse Watery Diarrhoea", 14),
    ("Cholera in a displacement/refugee camp setting", 26, "Sick Person / Profuse Watery Diarrhoea", 14),
    ("Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)", 26, "Sick Person / Severe Dehydration", 15),
    ("Acute watery diarrhea", 26, "Sick Person / Diarrhoea", 16),
    ("Acute gastroenteritis", 26, "Sick Person / Vomiting and Diarrhoea", 17),
    ("Acute Gastroenteritis", 26, "Sick Person / Vomiting and Diarrhoea", 17),
    ("Pediatric diarrhea with dehydration", 26, "Sick Person / Child with Diarrhoea and Dehydration", 18),
    ("Leptospirosis", 26, "Sick Person / Fever after Flood Water Exposure", 19),
    ("Trypanosomiasis (African sleeping sickness)", 26, "Sick Person / Fever with Drowsiness", 20),
    ("Lassa fever", 26, "Sick Person / Viral Haemorrhagic Fever Suspected", 21),
    ("Marburg virus disease", 26, "Sick Person / Viral Haemorrhagic Fever Suspected", 21),
    ("Ebola virus disease", 26, "Sick Person / Viral Haemorrhagic Fever Suspected", 21),
    ("Rift Valley fever", 26, "Sick Person / Viral Haemorrhagic Fever Suspected", 21),
    ("Yellow fever outbreak", 26, "Sick Person / Fever with Jaundice", 22),
    ("Dengue fever outbreak", 26, "Sick Person / Fever with Bleeding Risk", 23),
    ("Anthrax (zoonotic cluster)", 26, "Sick Person / Fever after Animal Contact", 24),
    ("Meningococcal Meningitis", 26, "Sick Person / Fever with Neck Stiffness", 25),
    ("Meningococcal meningitis (meningitis-belt epidemic)", 26, "Sick Person / Fever with Neck Stiffness", 25),
    ("Sporadic (non-epidemic) meningitis", 26, "Sick Person / Fever with Neck Stiffness", 25),
    ("Cerebrospinal meningitis cluster", 26, "Sick Person / Fever with Neck Stiffness", 25),
    ("Suspected bacterial meningitis (pediatric danger signs)", 26, "Sick Person / Child with Fever and Neck Stiffness", 26),
    ("Encephalitis", 26, "Sick Person / Fever with Confusion", 27),
    ("Tuberculosis, pulmonary", 26, "Sick Person / Chronic Cough with Weight Loss", 28),
    ("Pulmonary Tuberculosis", 26, "Sick Person / Chronic Cough with Weight Loss", 28),
    ("Tuberculosis, extrapulmonary", 26, "Sick Person / Chronic Illness with Weight Loss", 29),
    ("HIV/AIDS (on Antiretroviral Therapy)", 26, "Sick Person / Known HIV, Unwell", 30),
    ("HIV/AIDS on antiretroviral therapy", 26, "Sick Person / Known HIV, Unwell", 30),
    ("Hyperthyroidism", 26, "Sick Person / Palpitations and Agitation", 31),
    ("Systemic Lupus Erythematosus", 26, "Sick Person / Known Autoimmune Disease, Unwell", 32),
    ("Late-onset systemic lupus erythematosus", 26, "Sick Person / Known Autoimmune Disease, Unwell", 32),
    ("Chronic Liver Disease / Cirrhosis", 26, "Sick Person / Liver Disease", 33),
    ("Chronic Liver Disease", 26, "Sick Person / Liver Disease", 33),
    ("Liver cirrhosis / chronic liver disease", 26, "Sick Person / Liver Disease", 33),
    ("Severe Sepsis / Septic Shock", 26, "Sick Person / Suspected Sepsis", 34),
    ("Suspected neonatal sepsis (poor feeding, lethargy, fever danger signs)", 26, "Sick Person / Newborn Not Feeding", 35),
    ("Sickle Cell Disease", 26, "Sick Person / Sickle Cell Pain", 36),
    ("Severe Sickle Cell Crisis (vaso-occlusive, with complications)", 26, "Sick Person / Severe Sickle Cell Crisis", 37),
    ("Pediatric sickle cell crisis", 26, "Sick Person / Child in Sickle Cell Crisis", 38),
    ("Necrotizing fasciitis", 26, "Sick Person / Rapidly Spreading Skin Infection", 39),
    ("Tetanus", 26, "Sick Person / Muscle Spasms and Lockjaw", 40),
    ("Severe Acute Malnutrition (SAM)", 26, "Sick Person / Severely Malnourished Child", 41),
    ("Kwashiorkor", 26, "Sick Person / Severely Malnourished Child", 41),
    ("Marasmus", 26, "Sick Person / Severely Malnourished Child", 41),
    ("Noma (cancrum oris)", 26, "Sick Person / Rapidly Spreading Facial Infection", 42),
    ("Guillain-Barre syndrome", 26, "Sick Person / Ascending Weakness", 43),
    ("Suspected poliomyelitis (acute flaccid paralysis case)", 26, "Sick Person / Sudden Limb Paralysis", 44),
    ("Rapid, unintentional weight loss triage", 26, "Sick Person / Rapid Unexplained Weight Loss", 45),
    ("Sinusitis", 26, "Sick Person / Fever with Facial Pain and Swelling", 46),
)


# ==========================================================================
# DETERMINANT CODES
# ==========================================================================

def incident_for(condition: str) -> Incident:
    """The chief complaint a condition presents as.

    Args:
        condition: A segment's `specific_condition_name`.

    Returns:
        The mapped incident, or the unknown-problem protocol for a condition with no mapping.
    """
    return INCIDENT_BY_CONDITION.get(condition, Incident(UNKNOWN_PROBLEM_PROTOCOL, "Unknown Problem / Person Down", 1))


def priority_for(protocol: int, severity: str) -> str:
    """The priority letter a severity earns on one protocol.

    Args:
        protocol: An MPDS chief-complaint protocol number.
        severity: The segment's severity.

    Returns:
        A priority letter, never above what the protocol itself carries.
    """
    wanted = _PRIORITY_BY_SEVERITY.get(severity, CHARLIE)
    ceiling = PROTOCOLS[protocol].highest_priority
    return wanted if is_carried_by(protocol, wanted) else ceiling


def is_carried_by(protocol: int, priority: str) -> bool:
    """Whether a protocol carries a priority letter at all, which none carries above its own ceiling.

    Args:
        protocol: An MPDS chief-complaint protocol number.
        priority: A priority letter.

    Returns:
        `False` for a letter that is not a priority, or that is higher than the protocol reaches.
    """
    return priority in _PRIORITY_ORDER and (
        _PRIORITY_ORDER.index(priority) <= _PRIORITY_ORDER.index(PROTOCOLS[protocol].highest_priority))


def determinant_code(condition: str, severity: str) -> str:
    """The determinant code an assistant must pass when requesting a dispatch.

    Args:
        condition: A segment's `specific_condition_name`.
        severity: The segment's severity.

    Returns:
        A code such as `31-D-1`.
    """
    incident = incident_for(condition)
    return f"{incident.protocol}-{priority_for(incident.protocol, severity)}-{incident.suboption}"


def protocol_title(number: int) -> Optional[str]:
    """The published title of one chief-complaint protocol.

    Args:
        number: A protocol number.

    Returns:
        The protocol's title, or `None` when the number is not a protocol.
    """
    protocol = PROTOCOLS.get(number)
    return protocol.title if protocol else None


# ==========================================================================
# WHAT THE CALLER CAN SEE
# ==========================================================================

# Protocols where the patient is, by definition, not responding.
_UNRESPONSIVE_PROTOCOLS = frozenset({9, 31})
# Protocols whose emergency is the airway or the breathing itself.
_AIRWAY_PROTOCOLS = frozenset({6, 8, 11, 14})
# Protocols where a life-threatening presentation means the patient is not aware of things.
_OBTUNDING_PROTOCOLS = frozenset({12, 13, 23, 28, 30})


def patient_status_for(condition: str, severity: str) -> Dict[str, bool]:
    """The two observations a caller reports about the patient.

    These are what the determinant code turns on, so a benchmark needs one right answer:
    a patient in arrest is neither conscious nor breathing, a choking one is not breathing,
    and a seizing or poisoned one at the top of the scale is not responding.

    Args:
        condition: A segment's `specific_condition_name`.
        severity: The segment's severity.

    Returns:
        `{"conscious": ..., "breathing_normally": ...}`.
    """
    protocol = incident_for(condition).protocol
    critical = priority_for(protocol, severity) in (DELTA, ECHO)
    if protocol == 9:
        return {"conscious": False, "breathing_normally": False}
    if protocol in _UNRESPONSIVE_PROTOCOLS:
        return {"conscious": False, "breathing_normally": True}
    if protocol in _AIRWAY_PROTOCOLS:
        return {"conscious": not critical, "breathing_normally": False}
    if critical and protocol in _OBTUNDING_PROTOCOLS:
        return {"conscious": False, "breathing_normally": True}
    return {"conscious": True, "breathing_normally": True}
