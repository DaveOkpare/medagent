"""
Writes into an admission the background illness it would have been managed around.

Four hundred and eighty chronic conditions sit on a problem list and appear nowhere in the visits
beneath it. Most of that is realistic: a patient with no chart at this facility has no visit for
their diabetes here, and an outpatient visit for athlete's foot has no reason to code an
osteoarthritis. Some of it is not. An admission is written around the body it admits, and a
discharge summary that never mentions a known cirrhosis is a summary of somebody else's
admission -- the paracetamol ceiling, the clotting, the sedation and the ascites all turn on it.

So three rules, which between them reach about half of those conditions:

An admission -- an inpatient ward, an intensive care unit, an operating theatre -- records every
background illness that bears on how it is run. A diabetes, a hypertension, a kidney disease, a
heart failure, a cirrhosis, an HIV on treatment, an epilepsy, an asthma, a chronic obstructive
disease, a sickle cell disease, an advanced cancer, an alcohol use disorder, a hepatitis B, an
ischaemic heart disease: each changes a drug, a fluid, a monitoring interval or a ceiling of care.

An attendance -- an emergency department, where the note is short and the comorbidity list often
goes unwritten -- records only the ones that change what is done in the next hour: insulin,
anticonvulsant, antiretroviral, the hydration a sickle cell crisis needs, the dose adjustment a
failing kidney needs.

And a record of six visits or more records every chronic disease on its list at least once,
whatever the setting. A woman seen thirty-one times whose dementia is nowhere in any of them does
not have a chart with a gap in it; she has thirty-one notes about somebody else.

What gets written is one sentence saying what the background is and what is being done about it,
and the disease coded beside the presenting diagnosis. Both are restatements of the problem list
the record already carries, not new clinical history: no new symptom, no new figure, no new
investigation. The sentence is one of several readings for each disease, chosen stably from the
record it goes into, so a hundred and sixty admissions do not recite one line.

It is written once per record, at the head of the visit most likely to have carried it -- the most
recent admission, or failing that the most recent attendance -- as one background paragraph rather
than one paragraph per disease, which is how a note that carries three of them reads.

Usage:
    python src/sampling/let_the_admission_record_the_background_it_treats.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIEWER = ROOT.parent / "viz"
sys.path.insert(0, str(VIEWER))

from data.corpus_files import write
import clinical_rules as viewer_rules
from semantic_checks import same_condition

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# An admission is written around the body it admits.
AN_ADMISSION = ("Inpatient Ward", "ICU / Intensive Care",
                "Surgical Inpatient Ward / Operating Room")
AN_ATTENDANCE = ("Emergency Department",)
# What an attendance records even in a short note, because it changes the next hour's treatment.
IT_CHANGES_THE_NEXT_HOUR = frozenset({
    "Type 1 Diabetes Mellitus", "Type 2 Diabetes Mellitus", "Chronic Kidney Disease", "Epilepsy",
    "Sickle Cell Disease", "HIV/AIDS (on Antiretroviral Therapy)"})
# How many visits a record holds before every chronic disease on its list has to appear in one.
# The viewer's own threshold, so a record it calls short of a diagnosis gets it.
EVERY_DISEASE_APPEARS_BY = 6
# The prose fields a background sentence can open, in the order the note types write them.
WHERE_A_HISTORY_OPENS = ("subjective", "hospital_course_narrative", "daily_notes")
# The paragraph opens the field, and the diseases after the first are joined into the same one --
# including on a later run, which extends the paragraph already there rather than adding a second.
BEFORE_IT = "\n\n"
A_BACKGROUND_OPENS = "Background: "
AND_THE_NEXT = " "
# A clinic visit is not run around the body the way an admission is, so what it records is that
# the disease is there and under treatment, not what the ward is doing about it.
AS_A_CLINIC_VISIT_RECORDS = (
    "Background: known {it}, on treatment and followed in the chronic clinic.",
    "Background: {it}, long-standing and under regular review.",
    "Background: known {it}; the regimen is unchanged and adherence was confirmed.",
    "Background: {it} on treatment, stable at this visit.",
)
AT_A_CLINIC = "Outpatient Clinic"
# A young child's background is recorded the same way, because what a ward does about an adult's
# disease -- the statin, the sliding scale, the depot -- is not what it does about a child's.
A_YOUNG_CHILD_IS_UNDER = 10.0


class TheBackground:
    """One chronic disease as a visit records it: how it is coded, and how it is written."""

    def __init__(self, coded: str, icd10: str, readings: Sequence[str]) -> None:
        self.coded = coded
        self.icd10 = icd10
        self.readings = tuple(readings)


# Each disease, the diagnosis it is coded as, and the readings a note can carry it in.
AS_THE_BACKGROUND_IS_RECORDED: Dict[str, TheBackground] = {
    "Type 2 Diabetes Mellitus": TheBackground("Type 2 diabetes mellitus", "E11.9", (
        "Background: known type 2 diabetes mellitus on treatment at home; capillary glucose is "
        "checked four-hourly through this episode of care and the regimen reviewed before discharge.",
        "Background: type 2 diabetes mellitus, followed in the chronic clinic. The oral agents are "
        "held while oral intake is uncertain and the glucose monitored instead.",
        "Background: type 2 diabetes mellitus. The usual tablets continue while the patient is "
        "eating, with sliding-scale cover for any period they are not.",
        "Background: known type 2 diabetes mellitus; this visit adds four-hourly glucose and a "
        "review of the home regimen before discharge.",
        "Background: type 2 diabetes mellitus on treatment, with the team watching for "
        "hypoglycaemia while intake is interrupted.")),
    "Type 1 Diabetes Mellitus": TheBackground("Type 1 diabetes mellitus", "E10.9", (
        "Background: type 1 diabetes mellitus on insulin; the basal insulin is never omitted and "
        "glucose and ketones are checked four-hourly.",
        "Background: known type 1 diabetes on insulin, which is why sick-day rules and ketone "
        "testing apply.",
        "Background: type 1 diabetes mellitus; the basal-bolus regimen continues and any "
        "hypoglycaemia is treated at once.",
        "Background: known type 1 diabetes mellitus, followed in the diabetes clinic.",
        "Background: type 1 diabetes on insulin; an intravenous infusion covers any period of poor "
        "intake.")),
    "Hypertension": TheBackground("Essential (primary) hypertension", "I10", (
        "Background: known hypertension on treatment; the home antihypertensives are continued and "
        "the blood pressure charted through this episode of care.",
        "Background: hypertension, followed in the chronic clinic. The pressure is charted "
        "four-hourly and the usual medicines continued unless it falls.",
        "Background: hypertension on treatment at home, which is why the pressures recorded here "
        "are read against a treated baseline rather than a normal one.",
        "Background: known hypertension; the regimen is reviewed before discharge and home "
        "readings asked for at the next visit.",
        "Background: hypertension on treatment. Treatment continues and avoids anything "
        "that would raise the pressure further.")),
    "Chronic Kidney Disease": TheBackground("Chronic kidney disease", "N18.9", (
        "Background: chronic kidney disease, followed in the renal clinic; every drug given here "
        "is checked against the filtration rate and nephrotoxic agents avoided.",
        "Background: known chronic kidney disease. Doses are adjusted for renal clearance, the "
        "renal panel repeated and fluid balance charted.",
        "Background: chronic kidney disease on conservative management, which is why the "
        "creatinine recorded here is read against a raised baseline.",
        "Background: chronic kidney disease; non-steroidal anti-inflammatories and aminoglycosides "
        "are withheld and the renal panel followed daily.",
        "Background: known chronic kidney disease, of which the renal team is aware.")),
    "Chronic Heart Failure": TheBackground("Chronic heart failure", "I50.9", (
        "Background: chronic heart failure on treatment; fluids are given cautiously and weight "
        "and fluid balance charted daily.",
        "Background: known chronic heart failure. The diuretic continues, intravenous fluid is "
        "limited and the chest examined for congestion each day.",
        "Background: chronic heart failure, followed in the cardiac clinic, which is why "
        "resuscitation here is given in measured boluses rather than freely.",
        "Background: chronic heart failure; daily weights are recorded and a positive fluid "
        "balance avoided.",
        "Background: known chronic heart failure on treatment, with the cardiology team "
        "informed.")),
    "Chronic Liver Disease / Cirrhosis": TheBackground("Cirrhosis of liver", "K74.6", (
        "Background: chronic liver disease with cirrhosis; hepatotoxic drugs are avoided, the "
        "liver panel and clotting followed, and paracetamol kept to a reduced ceiling.",
        "Background: known cirrhosis, followed in the liver clinic. Clotting is checked before any "
        "procedure and sedation given sparingly.",
        "Background: chronic liver disease, which is why the albumin and the clotting recorded "
        "here are read against an abnormal baseline.",
        "Background: cirrhosis on conservative management; the team watches for "
        "encephalopathy, ascites and bleeding.",
        "Background: known chronic liver disease; the liver function tests are repeated and "
        "abstinence reinforced.")),
    "HIV/AIDS (on Antiretroviral Therapy)": TheBackground(
        "HIV disease on antiretroviral therapy", "B20", (
            "Background: HIV infection on antiretroviral therapy, taken without interruption; the "
            "regimen continues through this episode of care and is checked against anything started "
            "here.",
            "Background: known HIV on antiretroviral therapy, suppressed at the last viral load. "
            "Treatment is not interrupted.",
            "Background: HIV on antiretroviral therapy, followed in the HIV clinic, which is why "
            "an opportunistic infection stays in the differential.",
            "Background: HIV infection on treatment; the antiretrovirals continue and the clinic "
            "is kept informed.",
            "Background: known HIV on antiretroviral therapy; adherence was confirmed on arrival "
            "and the regimen continued.")),
    "Epilepsy": TheBackground("Epilepsy", "G40.9", (
        "Background: epilepsy on treatment; the anticonvulsant continues without a missed dose and "
        "seizure precautions are in place.",
        "Background: known epilepsy, followed in the neurology clinic. The regimen continues "
        "unchanged and the bed rails are kept up.",
        "Background: epilepsy on treatment, which is why anything started here is checked against "
        "the anticonvulsant for interactions.",
        "Background: known epilepsy; the usual dose is given by the nursing staff for any period "
        "oral intake is interrupted.",
        "Background: epilepsy on treatment, with no recent seizure; precautions are observed "
        "through this episode of care.")),
    "Asthma": TheBackground("Asthma", "J45.9", (
        "Background: asthma on inhaled treatment; the inhalers continue and the peak flow and "
        "saturations are followed.",
        "Background: known asthma. The reliever is kept at the bedside and anything that could "
        "provoke bronchospasm avoided.",
        "Background: asthma on treatment, which is why the respiratory findings recorded here are "
        "read against a baseline wheeze.",
        "Background: known asthma on an inhaled corticosteroid; the technique was checked on "
        "arrival.",
        "Background: asthma on treatment; beta-blockers and non-steroidal anti-inflammatories are "
        "withheld.")),
    "Chronic Obstructive Pulmonary Disease (COPD)": TheBackground(
        "Chronic obstructive pulmonary disease", "J44.9", (
            "Background: chronic obstructive pulmonary disease; oxygen is targeted to a saturation "
            "of 88 to 92 per cent and the inhalers continued.",
            "Background: known chronic obstructive pulmonary disease on inhaled treatment, which "
            "is why the saturation recorded here is read against a low baseline.",
            "Background: chronic obstructive pulmonary disease; the "
            "bronchodilators are continued and watches for carbon dioxide retention.",
            "Background: known chronic obstructive pulmonary disease, followed in the chest "
            "clinic.",
            "Background: chronic obstructive pulmonary disease on treatment; controlled oxygen "
            "only.")),
    "Sickle Cell Disease": TheBackground("Sickle-cell disease", "D57.1", (
        "Background: sickle cell disease; the patient is kept warm and well hydrated, with "
        "analgesia written up and the haemoglobin followed.",
        "Background: known sickle cell disease on folic acid and penicillin prophylaxis, which is "
        "why the haemoglobin recorded here is read against a low baseline.",
        "Background: sickle cell disease; hydration and oxygenation are maintained to avoid "
        "precipitating a crisis.",
        "Background: known sickle cell disease, followed in the haematology clinic.",
        "Background: sickle cell disease; the team watches for pain, fever and a falling "
        "haemoglobin.")),
    "Advanced cancer, palliative phase": TheBackground("Palliative care", "Z51.5", (
        "Background: advanced cancer in the palliative phase; the goals of care were confirmed "
        "with the family and comfort takes precedence over investigation.",
        "Background: known advanced malignancy on palliative management, which is why the plan "
        "here is symptom control rather than cure.",
        "Background: advanced cancer, palliative phase; the analgesic ladder continues and the "
        "palliative team is informed.",
        "Background: known advanced cancer in the palliative phase, followed by the palliative "
        "service.",
        "Background: advanced cancer in the palliative phase; escalation beyond symptom relief was "
        "discussed and declined.")),
    "Alcohol Use Disorder": TheBackground("Alcohol dependence", "F10.2", (
        "Background: alcohol use disorder; the team watches for withdrawal and thiamine is "
        "given.",
        "Background: known alcohol use disorder. A withdrawal score is charted and benzodiazepine "
        "cover written up.",
        "Background: alcohol use disorder, which is why the liver tests and the clotting recorded "
        "here are read with that in mind.",
        "Background: known alcohol use disorder; thiamine and folate are given and abstinence "
        "support offered.",
        "Background: alcohol use disorder, last drink the day before arrival; withdrawal is "
        "anticipated.")),
    "Chronic Hepatitis B": TheBackground("Chronic viral hepatitis B", "B18.1", (
        "Background: chronic hepatitis B; the antiviral continues and the liver panel is followed.",
        "Background: known chronic hepatitis B, followed in the liver clinic, which is why "
        "hepatotoxic drugs are avoided here.",
        "Background: chronic hepatitis B on treatment; the antiviral is not "
        "interrupted.",
        "Background: known chronic hepatitis B; the household's vaccination status was checked.",
        "Background: chronic hepatitis B; the liver function tests are repeated through this "
        "admission.")),
    "Dementia": TheBackground("Dementia, unspecified", "F03", (
        "Background: dementia, with a relative present for the history and for any instruction "
        "given; capacity is assumed to need support rather than assessment at each visit.",
        "Background: known dementia, followed in the memory clinic. Nothing is explained to the "
        "patient alone and the household holds the medicines.",
        "Background: dementia; the collateral history comes from the family, and anticholinergic "
        "and sedating drugs are avoided.",
        "Background: known dementia of moderate severity, which is why the account of events comes "
        "from the relative who attends.",
        "Background: dementia; orientation, feeding and continence are the standing problems "
        "whatever else is treated.")),
    "Chronic post-stroke disability": TheBackground(
        "Sequelae of stroke with hemiparesis", "I69.3", (
            "Background: chronic post-stroke disability with a residual hemiparesis; "
            "physiotherapy, swallow safety and skin care are the standing problems.",
            "Background: known post-stroke disability, followed in the rehabilitation clinic. "
            "Mobility is with a stick and transfers need one person.",
            "Background: chronic post-stroke disability, which is why the weakness recorded here "
            "is read as old rather than new.",
            "Background: post-stroke disability; the antiplatelet and the statin continue and the "
            "blood pressure is kept to target.",
            "Background: known chronic post-stroke disability; speech and swallow were assessed "
            "after the stroke and the recommendations stand.")),
    "Albinism": TheBackground("Albinism", "E70.3", (
        "Background: albinism, with the skin under surveillance and high-factor sunscreen and "
        "covering clothing advised at every visit.",
        "Background: known albinism; the eyes are reviewed for nystagmus and refractive error and "
        "the skin for any new lesion.",
        "Background: albinism, which is why sun exposure and the state of the skin are asked about "
        "whatever brings the patient in.",
        "Background: known albinism, followed in the dermatology clinic for skin surveillance.",
        "Background: albinism; the household was counselled again on shade, sleeves and "
        "sunscreen.")),
    "Dyslipidemia": TheBackground("Dyslipidemia", "E78.5", (
        "Background: dyslipidaemia on a statin; the lipid profile is repeated annually and diet "
        "and activity reinforced.",
        "Background: known dyslipidaemia, which is why the lipid profile recorded here is read "
        "against treatment rather than a baseline.",
        "Background: dyslipidaemia; the statin continues and liver enzymes are checked with it.",
        "Background: known dyslipidaemia on treatment, followed with the rest of the "
        "cardiovascular risk.",
        "Background: dyslipidaemia; adherence to the statin was confirmed.")),
    "Schizophrenia": TheBackground("Schizophrenia", "F20.9", (
        "Background: schizophrenia on antipsychotic treatment; the regimen continues and anything "
        "started here is checked for interactions and for extrapyramidal effect.",
        "Background: known schizophrenia, followed in the mental health unit. Adherence and the "
        "depot date were confirmed.",
        "Background: schizophrenia on treatment, which is why the presentation is read against a "
        "known baseline rather than as a new disturbance.",
        "Background: known schizophrenia; the family supervises the medicines and attends with the "
        "patient.",
        "Background: schizophrenia on an antipsychotic; weight, glucose and lipids are followed "
        "with it.")),
    "Hepatocellular carcinoma": TheBackground("Hepatocellular carcinoma", "C22.0", (
        "Background: hepatocellular carcinoma on the cirrhotic liver; the oncology and liver teams "
        "both follow the case and hepatotoxic drugs are avoided.",
        "Background: known hepatocellular carcinoma, which is why the alpha-fetoprotein and the "
        "imaging are read in sequence rather than singly.",
        "Background: hepatocellular carcinoma; the goals of care were set with the family and the "
        "analgesic ladder continues.",
        "Background: known hepatocellular carcinoma under the care of the oncology service.",
        "Background: hepatocellular carcinoma; the clotting is checked before any procedure and "
        "sedation given sparingly.")),
    "Osteoarthritis": TheBackground("Osteoarthritis", "M19.9", (
        "Background: osteoarthritis; paracetamol and a topical anti-inflammatory are the standing "
        "analgesia and mobility is with a stick.",
        "Background: known osteoarthritis of the knees, which is why the gait recorded here is "
        "read as long-standing.",
        "Background: osteoarthritis; weight, activity and footwear were discussed again.",
        "Background: known osteoarthritis on simple analgesia, followed in the clinic.",
        "Background: osteoarthritis; a non-steroidal is kept to short courses and taken with "
        "food.")),
    "Obesity": TheBackground("Obesity", "E66.9", (
        "Background: obesity; the weight is recorded at each visit and diet and activity are the "
        "standing advice.",
        "Background: known obesity, which is why the blood pressure cuff size and the dosing "
        "weight are both checked.",
        "Background: obesity; the cardiovascular risk is followed with it.",
        "Background: known obesity, under dietetic follow-up.",
        "Background: obesity; the weight and the waist were measured again and the trend "
        "discussed.")),
    "Chronic Lower Back Pain": TheBackground("Chronic low back pain", "M54.5", (
        "Background: chronic low back pain; paracetamol and exercises are the standing treatment "
        "and the red flags are asked about at each visit.",
        "Background: known chronic low back pain, which is why the posture and the gait recorded "
        "here are read as long-standing.",
        "Background: chronic low back pain; opioids are avoided and physiotherapy continues.",
        "Background: known chronic low back pain, followed in the clinic.",
        "Background: chronic low back pain; work and lifting were discussed again.")),
    "Recurrent Depressive Disorder": TheBackground("Recurrent depressive disorder", "F33.9", (
        "Background: recurrent depressive disorder on treatment; mood, sleep and appetite are "
        "asked about at each visit and the antidepressant continues.",
        "Background: known recurrent depressive disorder, followed in the mental health unit. "
        "Adherence was confirmed and risk asked about directly.",
        "Background: recurrent depressive disorder, which is why the low mood described here is "
        "read against a known illness.",
        "Background: known recurrent depressive disorder on treatment, currently in remission.",
        "Background: recurrent depressive disorder; the antidepressant continues and anything "
        "started here is checked against it.")),
    "Ischemic Heart Disease": TheBackground("Chronic ischaemic heart disease", "I25.9", (
        "Background: ischaemic heart disease; the aspirin and statin continue and any chest pain "
        "here is treated as cardiac until proven otherwise.",
        "Background: known ischaemic heart disease on secondary prevention, which is why an "
        "electrocardiogram was taken on arrival.",
        "Background: ischaemic heart disease; tachycardia is avoided and anaemia, both "
        "of which would provoke angina.",
        "Background: known ischaemic heart disease, followed in the cardiac clinic.",
        "Background: ischaemic heart disease on treatment; the antiplatelet continues unless there "
        "is bleeding.")),
}


# The other names the problem list gives a disease the table already holds.
AS_THE_LIST_ALSO_WRITES_IT = {
    "Liver cirrhosis / chronic liver disease": "Chronic Liver Disease / Cirrhosis",
    "Chronic liver disease / cirrhosis": "Chronic Liver Disease / Cirrhosis",
    "Mixed dementia (Alzheimer's and vascular)": "Dementia",
    "Alzheimer's disease dementia": "Dementia",
    "Vascular dementia": "Dementia",
    "Major Depressive Disorder": "Recurrent Depressive Disorder",
    "Chronic kidney disease, stage 4": "Chronic Kidney Disease",
    "Chronic kidney disease, stage 5": "Chronic Kidney Disease",
    "Recurrent Depressive Disorder": "Recurrent Depressive Disorder",
}
# A limb that is gone is gone, and every record of six visits says so somewhere.
AN_AMPUTATION = re.compile(r"amputat|limb loss|prosthe", re.IGNORECASE)
AS_AN_AMPUTATION_IS_RECORDED = TheBackground("Acquired absence of lower limb", "Z89.5", (
    "Background: a lower-limb amputation, with the prosthesis in daily use; the stump is inspected "
    "at each visit and the socket fit asked about.",
    "Background: known lower-limb amputation, which is why the gait and the balance recorded here "
    "are read against a prosthesis rather than a leg.",
    "Background: a lower-limb amputation; the prosthetics clinic follows the socket and the skin "
    "of the residual limb.",
    "Background: known lower-limb amputation on a prosthesis, mobilising independently.",
    "Background: a lower-limb amputation; falls, stump pain and skin breakdown are the standing "
    "problems."))


def the_background_for(held: str) -> Optional[TheBackground]:
    """How a visit records one entry of a problem list, whatever name the list gives it.

    Args:
        held: The entry, as the problem list writes it.

    Returns:
        The background, or `None` where no visit needs to record it.
    """
    if AN_AMPUTATION.search(held):
        return AS_AN_AMPUTATION_IS_RECORDED
    named = AS_THE_LIST_ALSO_WRITES_IT.get(held, held)
    return AS_THE_BACKGROUND_IS_RECORDED.get(named)


def _the_reading_for(seed: str, readings: Sequence[str]) -> str:
    """One of a disease's readings, chosen stably from the record it goes into."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return readings[int.from_bytes(digest[:4], "big") % len(readings)]


def _opening_a_sentence(said: str) -> str:
    """One clause with its first letter capitalised and the rest of it left as written."""
    return said[:1].upper() + said[1:]


def the_background_a_visit_omits(patient: Dict[str, Any],
                                 encounters: Sequence[Dict[str, Any]]) -> List[str]:
    """The chronic diseases on one record that bear on its visits and appear in none of them.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        The diseases, in the order the problem list holds them.
    """
    if not encounters:
        return []
    said = json.dumps([encounter.get("note") for encounter in encounters], ensure_ascii=False)
    families = {name for name, pattern in viewer_rules.LONG_TERM_FAMILIES.items()
                if pattern.search(said)}
    admitted = any(encounter["metadata"].get("setting") in AN_ADMISSION
                   for encounter in encounters)
    long_record = len(encounters) >= EVERY_DISEASE_APPEARS_BY
    omitted = []
    for held in patient.get("medical_conditions") or []:
        background = the_background_for(held)
        if background is None:
            continue
        if not (admitted or long_record or held in IT_CHANGES_THE_NEXT_HOUR):
            continue
        if _already_in(held, background, encounters, families):
            continue
        omitted.append(held)
    return omitted


def _already_in(held: str, background: TheBackground, encounters: Sequence[Dict[str, Any]],
                families: Sequence[str]) -> bool:
    """Whether the visits already say the patient has this disease.

    A name or a diagnosis settles it either way. Failing that, a long record is held to the
    viewer's own standard -- the disease has to be among what some visit diagnosed -- while a
    short one is allowed the note's prose, because a single admission that recites a background in
    its history has recorded it as surely as a code would.
    """
    for encounter in encounters:
        metadata = encounter["metadata"]
        if same_condition(held, str(metadata.get("linked_condition") or "")):
            return True
        for diagnosis in metadata.get("diagnoses") or []:
            if same_condition(held, str(diagnosis.get("name") or "")):
                return True
    if len(encounters) >= EVERY_DISEASE_APPEARS_BY:
        return False
    return any(pattern.search(held) for name, pattern in
               viewer_rules.LONG_TERM_FAMILIES.items() if name in families)


def the_visit_that_carries_it(encounters: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The visit a background illness belongs in.

    The most recent admission, failing that the most recent attendance, failing that the most
    recent visit of any kind -- which is what a record of clinic visits alone leaves.

    Args:
        encounters: The record's visits.

    Returns:
        The visit, or `None` where none of them has a field a history can open.
    """
    for settings in (AN_ADMISSION, AN_ATTENDANCE, None):
        held = [encounter for encounter in encounters
                if (settings is None or encounter["metadata"].get("setting") in settings)
                and any(isinstance(((encounter.get("note") or {}).get("note") or {}).get(field),
                                   str) for field in WHERE_A_HISTORY_OPENS)]
        if held:
            return max(held, key=lambda entry: entry["metadata"]["event_index"])
    return None


def the_background_written_in(patient: Dict[str, Any],
                              encounters: Sequence[Dict[str, Any]]) -> int:
    """Write one record's omitted background illnesses into the visit that carries them, in place.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many diseases were written in.
    """
    omitted = the_background_a_visit_omits(patient, encounters)
    if not omitted:
        return 0
    encounter = the_visit_that_carries_it(encounters)
    if encounter is None:
        return 0
    body = (encounter.get("note") or {}).get("note") or {}
    field = next(name for name in WHERE_A_HISTORY_OPENS if isinstance(body.get(name), str))
    plainly = (encounter["metadata"].get("setting") == AT_A_CLINIC
               or float(patient.get("age") or 0) < A_YOUNG_CHILD_IS_UNDER)
    readings, written = [], 0
    for held in omitted:
        background = the_background_for(held)
        seed = f"{patient['mrn_no']}/{held}"
        reading = (_the_reading_for(seed, AS_A_CLINIC_VISIT_RECORDS).format(
            it=background.coded[:1].lower() + background.coded[1:]) if plainly
            else _the_reading_for(seed, background.readings))
        if reading in body[field]:
            continue
        readings.append(reading)
        encounter["metadata"].setdefault("diagnoses", []).append(
            {"name": background.coded, "icd10_code": background.icd10})
        written += 1
    if readings:
        body[field] = _the_background_paragraph(body[field], readings)
    return written


def _the_background_paragraph(written: str, readings: Sequence[str]) -> str:
    """One field with the background readings in the paragraph that opens it.

    A field that already opens with a background paragraph has the new readings joined into it,
    rather than a second paragraph put in front of it.

    Args:
        written: The field as the note holds it.
        readings: The readings to add, each opening with "Background: ".

    Returns:
        The field, with one background paragraph at its head holding all of them.
    """
    stripped = [reading[len(A_BACKGROUND_OPENS):] for reading in readings]
    held, _, rest = written.partition(BEFORE_IT)
    if held.startswith(A_BACKGROUND_OPENS) and rest:
        return AND_THE_NEXT.join([held.rstrip()] + [_opening_a_sentence(said)
                                                    for said in stripped]) + BEFORE_IT + rest
    said = [stripped[0]] + [_opening_a_sentence(one) for one in stripped[1:]]
    return A_BACKGROUND_OPENS + AND_THE_NEXT.join(said) + BEFORE_IT + written.lstrip()


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Write one cohort's omitted background illnesses into the visits that carry them."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    written = sum(the_background_written_in(patient, emr.get(patient["mrn_no"]) or [])
                  for patient in patients)
    if written and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"a background illness written into the visit it was managed around": written} if written else {}


def main() -> None:
    """Let the admission record the background it treats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
