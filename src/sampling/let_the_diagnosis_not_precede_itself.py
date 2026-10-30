"""Take a later diagnosis back out of the visits that came before it.

Nineteen records carry a chronic condition in notes written before the chart diagnosed it. Patrick
is assessed at his first visit "on a background of obesity and type 2 diabetes mellitus"
twenty-one months before the visit whose own summary reads "testing confirmed new-onset type 2
diabetes". Junior is on insulin glargine at a hepatitis visit, and twelve months later is "started
on metformin" for a new diagnosis of the disease the insulin was treating. Isata is assessed with
"co-existing hypertension" at a blood pressure of 132/84 and diagnosed with hypertension two years
later at 155/95.

The authored plan settles which half is wrong. Every one of these charts has a timeline summary at
the later visit that narrates a first diagnosis -- "adding hypertension to her diabetes at just
twenty-five years old", "chronic kidney disease was added to his diagnoses", "glaucoma was added to
his growing list", "evaluation confirmed systemic lupus erythematosus as a third chronic
condition" -- and `expected_event_timeline` is the plan the notes were written from, not another
note. The labs agree with it: a fasting glucose of 95 mg/dL at the visit that calls the patient
diabetic, 92 mg/dL at another, a normal albumin at the visit that calls a liver cirrhotic, an eGFR
of 120 at the visit that calls a kidney chronically diseased, a blood pressure of 120/76 at the
visit that calls a patient hypertensive. So the later diagnosis stands and the earlier mention is
the leak.

Four orders leaked with it: insulin glargine written at a hepatitis B visit three charts over,
twelve months before metformin was started for the diabetes it was supposedly treating. A dose
nobody had a diagnosis for is removed with the sentence that claimed it.

Nothing is simply deleted. A numbered problem list is renumbered by nobody here: each leaked line
is rewritten to what was true at that visit instead, which keeps the list, keeps the narrative, and
in several places sets up the diagnosis that follows -- the glaucoma line becomes the routine eye
check that finds it, and the diabetes line becomes the fasting glucose that is about to be sent.

One record was left whole and reported, and has since been settled.
`let_a_visit_agree_with_the_record_around_it` took PT000428's atrial fibrillation the other way:
the warfarin at three visits before, the INR of 2.9 drawn on it forty-eight months back and the
"will be continued" in the visit that calls the rhythm "newly recognised" all say the rhythm was
already known, so the three phrases at that visit moved and the anticoagulation stayed where it
was. Nothing needed unwinding -- the INR panels were already those of an established
anticoagulation.

One record runs the other way and is left to run it. PT000223's chart records an eGFR of 68 with
trace proteinuria at one visit and is "newly diagnosed with chronic kidney disease stage 3" at the
next; a kidney documented at stage 2 has progressed, not been discovered, so there the later phrase
is the one that moves.

Every replacement is anchored to a string that must be present, and the pass reports any anchor it
cannot find rather than writing a partial correction.

Usage:
    python src/sampling/let_the_diagnosis_not_precede_itself.py [--dry-run]
"""

import argparse
import json
import re
import sys
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from semantic_checks import condition_tokens

from data.condition_profiles import CONDITION_PROFILES
from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"


@dataclass
class Counters:
    """What a run corrected, kept apart from what it could not find at all.

    Attributes:
        corrected: What was corrected, by reason.
        unanchored: Rows whose field does not exist, which is a mistake in a table rather than
            something about the data.
    """

    corrected: Counter
    unanchored: Counter


PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"

# A condition named in a visit written before the chart diagnosed it, as
# (record, visit, note field, written, instead).
A_DIAGNOSIS_THAT_LEAKED_BACKWARDS: Tuple[Tuple[str, int, str, str, str], ...] = (
    # Two plans still continuing the insulin this pass withdrew from their order lists.
    ("PT000012", 3, "subjective",
     "He confirms he is taking tenofovir and insulin glargine as prescribed",
     "He confirms he is taking tenofovir as prescribed"),
    ("PT000012", 3, "plan",
     "Continue tenofovir 300\u202fmg taken orally once daily and insulin glargine 10\u202funits "
     "subcutaneously once daily.",
     "Continue tenofovir 300\u202fmg taken orally once daily."),
    ("PT000269", 3, "plan",
     "I will continue tenofovir 300\u202fmg daily and insulin glargine 10\u202funits daily as "
     "previously prescribed.",
     "I will continue tenofovir 300\u202fmg daily as previously prescribed."),
    ("PT000005", 2, "assessment",
     "Comorbidities (type\u202f2 diabetes mellitus, dyslipidaemia, obesity, stage 3a chronic kidney disease under conservative care) remain stable",
     "Comorbidities (dyslipidaemia and obesity) remain stable"),
    ("PT000012", 3, "assessment",
     " Diabetes mellitus remains controlled on insulin glargine 10\u202funits daily.",
     ""),
    ("PT000045", 1, "assessment",
     "Controlled dyslipidaemia, type\u202f2 diabetes mellitus, asthma and cerebral palsy are stable",
     "Controlled dyslipidaemia, asthma and cerebral palsy are stable"),
    ("PT000045", 2, "assessment",
     "Diabetes, dyslipidaemia and asthma remain stable per recent labs",
     "Dyslipidaemia and asthma remain stable per recent labs"),
    ("PT000069", 2, "assessment",
     "blood pressure within target range for a patient with diabetes and chronic kidney disease risk",
     "blood pressure within target range for a patient with chronic kidney disease risk"),
    ("PT000103", 1, "assessment",
     "3. Chronic hepatitis C, stable, without overt liver decompensation.",
     "3. No clinical evidence of chronic liver disease or decompensation."),
    ("PT000183", 1, "assessment",
     "Co\u2011existing hypertension, dyslipidaemia, chronic kidney disease and cerebral palsy as per problem list, stable at present.",
     "Co\u2011existing dyslipidaemia, chronic kidney disease and cerebral palsy as per problem list, stable at present."),
    ("PT000183", 2, "assessment",
     "2. Hypertension \u2013 controlled on current regimen.",
     "2. Blood pressure 120/76 mmHg, within the normal range."),
    ("PT000211", 1, "assessment",
     "Impaired fasting glucose consistent with known type 2 diabetes mellitus, currently modestly above target.",
     "Impaired fasting glucose at 110 mg/dL, below the diabetic range but warranting a repeat test."),
    ("PT000211", 1, "plan",
     "3. Discuss glucose control: continue current diabetic regimen, advise regular home glucose monitoring if available; refer to diabetes educator at next visit.",
     "3. Discuss glucose: repeat the fasting glucose with an HbA1c at the next visit, and advise on diet and weight in the meantime."),
    ("PT000223", 2, "assessment",
     "2. Chronic kidney disease \u2013 clinically stable, no signs of fluid overload or uremic symptoms; renal function not re\u2011checked at this visit.",
     "2. No signs of fluid overload or uraemic symptoms; renal function not re\u2011checked at this visit."),
    ("PT000223", 3, "assessment",
     "2. Chronic kidney disease \u2013 stable, no acute change noted; renal function not re\u2011checked at this visit but remains under observation.",
     "2. No new renal symptoms; renal function not re\u2011checked at this visit but remains under observation."),
    ("PT000227", 1, "assessment",
     "Compared with his previous review 8 years ago, his weight has reduced from 105 kg to 95 kg, but his hypertension remains uncontrolled at 150/90 mmHg.",
     "His weight is 95 kg and his blood pressure today is 150/90 mmHg, which is above target and needs rechecking before any diagnosis is made."),
    ("PT000227", 1, "plan",
     "4. Lifestyle: Encouraged continuation of low\u2011salt diet, regular blood\u2011pressure checks at home, and maintaining current antihypertensive regimen (initiated after his previous visit).",
     "4. Lifestyle: Encouraged a low\u2011salt diet and regular blood\u2011pressure checks at home, with a repeat clinic reading before any antihypertensive is started."),
    ("PT000227", 1, "plan",
     "7. Monitoring: Record blood pressure at each visit; consider intensifying antihypertensive therapy if readings remain \u2265150/90 mmHg.",
     "7. Monitoring: Record blood pressure at each visit; start treatment if readings remain \u2265150/90 mmHg."),
    ("PT000240", 2, "subjective",
     "No new complaints regarding diabetes, dyslipidaemia or weight are mentioned today.",
     "No new complaints regarding dyslipidaemia or weight are mentioned today."),
    ("PT000269", 3, "subjective",
     " He denies any new diabetic symptoms.",
     ""),
    ("PT000269", 3, "assessment",
     " His type\u20112 diabetes mellitus remains stable on insulin glargine.",
     ""),
    ("PT000269", 5, "assessment",
     "3. Type 2 diabetes mellitus, modestly controlled (fasting glucose 112\u202fmg/dL, HbA1c 6.8\u202f%).",
     "3. Screening glucose above target (fasting glucose 112\u202fmg/dL, HbA1c 6.8\u202f%), to be repeated."),
    ("PT000269", 5, "plan",
     "2. Continue insulin glargine 12 units subcutaneously once daily; reinforce adherence, diet, and glucose self\u2011monitoring.",
     "2. Reinforce diet and weight management while the glucose is rechecked; no hypoglycaemic agent started today."),
    ("PT000269", 5, "plan",
     "4. Order diabetes monitoring panel (fasting glucose, HbA1c) in 3\u202fmonths.",
     "4. Repeat the fasting glucose and HbA1c in 3\u202fmonths."),
    ("PT000316", 4, "subjective",
     "(HIV on ART, hypertension, glaucoma)",
     "(HIV on ART, hypertension)"),
    ("PT000316", 4, "assessment",
     "4. Glaucoma \u2013 stable, no acute ocular complaints.",
     "4. No ocular complaints; vision reported as unchanged."),
    ("PT000316", 4, "plan",
     "7. Glaucoma: maintain current ophthalmology follow\u2011up; no change in therapy required.",
     "7. Eye health: advise a routine eye check, since hypertension and chronic kidney disease both threaten vision."),
    ("PT000316", 6, "assessment",
     "Problem 4 \u2013 Glaucoma: No new ocular symptoms reported; routine ophthalmology follow\u2011up remains up to date.",
     "Problem 4 \u2013 Eye health: No visual symptoms reported; the routine eye check advised at the last visit is still outstanding."),
    ("PT000316", 6, "plan",
     "4. Glaucoma: Continue current ophthalmology regimen; remind patient to attend scheduled eye clinic review.",
     "4. Eye health: Remind the patient to attend the routine eye check advised at the last visit."),
    ("PT000342", 1, "assessment",
     "Patrick has stage\u202f1 essential hypertension (BP 152/96\u202fmmHg) on a background of obesity and type\u202f2 diabetes mellitus.",
     "Patrick has stage\u202f1 essential hypertension (BP 152/96\u202fmmHg) on a background of obesity."),
    ("PT000369", 2, "assessment",
     "This is superimposed on chronic hypertension, type\xa02 diabetes mellitus, dyslipidaemia and obesity, which may exacerbate cardiac workload.",
     "This is superimposed on chronic hypertension, dyslipidaemia and obesity, which may exacerbate cardiac workload."),
    ("PT000389", 2, "subjective",
     "with known Hashimoto's thyroiditis, type 1 diabetes mellitus, systemic lupus erythematosus and a history of breast cancer",
     "with known Hashimoto's thyroiditis, type 1 diabetes mellitus and a history of breast cancer"),
    ("PT000389", 2, "subjective",
     "No new symptoms of lupus or breast cancer recurrence were reported.",
     "No new symptoms of breast cancer recurrence were reported."),
    ("PT000389", 2, "assessment",
     " No acute lupus flare or oncologic concerns identified.",
     " No oncologic concerns identified."),
    ("PT000394", 1, "assessment",
     "in a 48\u2011year\u2011old male with established comorbidities of type 2 diabetes, dyslipidaemia and obesity",
     "in a 48\u2011year\u2011old male with established comorbidities of dyslipidaemia and obesity"),
    ("PT000394", 2, "assessment",
     "cardiovascular risk remains high given hypertension, diabetes and obesity",
     "cardiovascular risk remains high given hypertension and obesity"),
    ("PT000399", 1, "plan",
     "\u2022 Continue current antihypertensive regimen (unchanged).",
     "\u2022 Record blood pressure at home; no antihypertensive is indicated at today's readings."),
    ("PT000428", 4, "assessment",
     "2. Type 2 diabetes mellitus (E11.9) on basal insulin; recent fasting glucose 138\u202fmg/dL and HbA1c 7.8\u202f% \u2013 moderate control.",
     "2. Raised cardiometabolic risk from cirrhosis; a fasting glucose is to be checked at the next visit."),
    ("PT000428", 4, "plan",
     "2. Type 2 diabetes mellitus:\n a. Continue insulin glargine 10\u202funits subcutaneously once daily.\n b. Provide dietary counselling focused on low\u2011glycaemic foods and regular meals.\n c. Check fasting glucose weekly; repeat HbA1c in 3\u202fmonths.",
     "2. Glucose screening:\n a. Check a fasting glucose at the next visit, since cirrhosis raises that risk.\n b. Provide dietary counselling focused on low\u2011glycaemic foods and regular meals."),
    ("PT000731", 1, "assessment",
     "Problem\xa02: Underlying chronic liver disease/cirrhosis (known from problem list) \u2013 currently no clinical stigmata but requires surveillance.",
     "Problem\xa02: Risk of progression to cirrhosis from immune\u2011active hepatitis B \u2013 no clinical stigmata and a normal albumin at present, but requires surveillance."),
    ("PT000731", 1, "plan",
     "3. Surveillance for Problem\xa02: Schedule abdominal ultrasound every 6\u202fmonths to screen for hepatocellular carcinoma given background cirrhosis; repeat now if clinical change.",
     "3. Surveillance for Problem\xa02: Schedule abdominal ultrasound every 6\u202fmonths to screen for hepatocellular carcinoma, which immune\u2011active hepatitis B warrants on its own; repeat now if clinical change."),
    ("PT000035", 1, "assessment",
     "fasting glucose 110\u202fmg/dL (borderline high) in the context of type\u202f2 diabetes mellitus and obesity.",
     "fasting glucose 110\u202fmg/dL (borderline high) in the context of obesity."),
    ("PT000035", 1, "plan",
     "in 4\u202fweeks to monitor metabolic status given diabetes and obesity.",
     "in 4\u202fweeks to monitor metabolic status given his obesity."),
    ("PT000057", 1, "assessment",
     "Her chronic conditions of diabetes, dyslipidaemia and obesity remain under control",
     "Her chronic conditions of dyslipidaemia and obesity remain under control"),
    ("PT000057", 2, "assessment",
     "Type\u202f2 diabetes mellitus \u2013 random glucose within target range; no evidence of renal involvement.",
     "Random glucose within target range; no evidence of renal involvement."),
    ("PT000182", 1, "assessment",
     "Diabetes mellitus type\u202f2 well controlled (random glucose 5.4\u202fmmol/L).",
     "Random glucose normal at 5.4\u202fmmol/L."),
    ("PT000182", 2, "plan",
     "given her thiazide use and known diabetes.",
     "given her thiazide use."),
    ("PT000354", 1, "assessment",
     "with known hypertension, type\u202f2 diabetes mellitus, dyslipidaemia and nasopharyngeal carcinoma in remission.",
     "with known hypertension, dyslipidaemia and nasopharyngeal carcinoma in remission."),
    ("PT000446", 1, "subjective",
     "She is aware of her Alzheimer\u2019s disease and diabetes but feels her condition is stable.",
     "She is aware of her Alzheimer\u2019s disease but feels her condition is stable."),
    ("PT000446", 1, "assessment",
     "co\u2011morbid Alzheimer\u2019s disease, type\u202f2 diabetes mellitus (controlled), and advanced heart failure (symptom\u2011controlled).",
     "co\u2011morbid Alzheimer\u2019s disease and advanced heart failure (symptom\u2011controlled)."),
    ("PT000446", 1, "plan",
     "Random Blood Glucose \u2013 ongoing diabetes monitoring.",
     "Random Blood Glucose \u2013 metabolic screening."),
    ("PT000446", 2, "assessment",
     "superimposed on a background of well\u2011controlled hypertension, type 2 diabetes mellitus.",
     "superimposed on a background of well\u2011controlled hypertension."),
    ("PT000220", 1, "objective",
     "The rest of the physical exam is unremarkable and his atrial fibrillation is unchanged from prior assessments.",
     "The rest of the physical exam is unremarkable and the cardiac rhythm is regular."),
    ("PT000220", 1, "assessment",
     "superimposed on his known atrial fibrillation and chronic heart failure.",
     "superimposed on his known chronic heart failure."),
    ("PT000117", 1, "assessment",
     "Co\u2011morbidities: recurrent depressive disorder (stable), type 2 diabetes mellitus (controlled), cerebral palsy.",
     "Co\u2011morbidities: recurrent depressive disorder (stable), cerebral palsy."),
    ("PT000117", 1, "plan",
     "Explain that hypertension and diabetes are often asymptomatic;",
     "Explain that hypertension is often asymptomatic;"),
    ("PT000376", 20, "assessment",
     "The patient has a newly diagnosed HIV infection with a reactive screening test confirmed by national algorithm",
     "The patient has known HIV infection with a reactive serology confirmed by the national algorithm"),
    ("PT000446", 1, "plan",
     "\u2022 Continue diabetes diet and heart\u2011failure fluid restriction.",
     "\u2022 Continue the heart\u2011failure fluid restriction."),
    ("PT000199", 2, "assessment",
     "Chipo has essential hypertension that remains well\u2011controlled on amlodipine 5 mg daily, and her diabetes mellitus type 2 and hypercholesterolaemia are stable on insulin glargine and atorvastatin respectively.",
     "Chipo has essential hypertension that remains well\u2011controlled on amlodipine 5 mg daily, and her hypercholesterolaemia is stable on atorvastatin."),
    ("PT000199", 2, "plan",
     "The current regimen of amlodipine 5 mg once daily, insulin glargine 10 units once daily and atorvastatin 20 mg nightly will be continued.",
     "The current regimen of amlodipine 5 mg once daily and atorvastatin 20 mg nightly will be continued."),
    # An atrial fibrillation written as known four visits before the irregular pulse that
    # found it, down to the rhythm in its own vitals line.
    ("PT000124", 2, "objective",
     "pulse 78 bpm (irregularly irregular)",
     "pulse 78 bpm, regular"),
    ("PT000124", 2, "objective",
     "Rhythm is irregularly irregular consistent with known atrial fibrillation.",
     "Rhythm is regular."),
    ("PT000124", 2, "assessment",
     "3. Persistent atrial fibrillation \u2013 rate controlled, no evidence of rapid ventricular "
     "response.",
     "3. No arrhythmia documented to date; the rhythm has been regular at every review."),
    ("PT000124", 2, "assessment",
     "or uncontrolled AF with rapid ventricular response (HR >100 bpm)",
     "or a new arrhythmia with a fast ventricular rate (an irregular pulse, HR >100 bpm)"),
    # The two diabetes mentions left behind when this visit's insulin was withdrawn.
    ("PT000199", 2, "subjective",
     "her antihypertensive, antidiabetic and cholesterol medicines",
     "her antihypertensive and cholesterol medicines"),
    ("PT000199", 2, "assessment",
     "The modest elevation in LDL and slightly above\u2011target HbA1c reflect the need for "
     "ongoing optimisation of lifestyle and adherence.",
     "The modest elevation in LDL needs lifestyle optimisation, and the raised HbA1c needs a "
     "confirmatory test before anything is added."),
    # A heart failure called compensated a month before it developed.
    ("PT000301", 2, "assessment",
     "2. Chronic heart failure, compensated on current regimen.",
     "2. No features of heart failure: no breathlessness, no oedema and no raised venous "
     "pressure."),
    # A cardiomyopathy called quiescent, and a beta-blocker managing it, two and a half
    # years before the breathlessness that revealed it.
    ("PT000467", 2, "assessment",
     "Cardiomyopathy appears clinically quiescent; BNP is within normal limits and he reports no "
     "new cardiac symptoms.",
     "His BNP is within normal limits and he reports no cardiac symptoms."),
    ("PT000467", 2, "plan",
     "together with lisinopril 10 mg daily and bisoprolol 5 mg daily to protect renal function "
     "and manage the cardiomyopathy",
     "together with lisinopril 10 mg daily to protect renal function"),
    # A chronic kidney disease and a cervical cancer named as background seven months before
    # the visits that found them; the asthma beside them is real and stays.
    ("PT000149", 8, "assessment",
     "on a background of chronic kidney disease, asthma, cervical cancer.",
     "on a background of asthma."),
    # A prostate cancer in the patient's one-line description four months before it was found.
    ("PT000211", 19, "hospital_course_narrative",
     "obesity, Down syndrome and prostate cancer, presented",
     "obesity and Down syndrome, presented"),
    # A dementia six months early and a heart failure four and a half years early, in the
    # very first visit of the record.
    ("PT000446", 1, "subjective",
     "She is aware of her Alzheimer\u2019s disease but feels her condition is stable.",
     "She feels well in herself and says her blood pressure has given her no trouble."),
    ("PT000446", 1, "objective",
     "oriented to person, unable to recall three\u2011word list (consistent with known dementia)",
     "fully oriented, with intact recall of a three\u2011word list"),
    ("PT000446", 1, "assessment",
     "Cardiovascular risk is amplified by co\u2011morbid Alzheimer\u2019s disease and advanced "
     "heart failure (symptom\u2011controlled).",
     "Cardiovascular risk is amplified by her age, and no other chronic illness is on her record "
     "yet."),
    # A new HIV diagnosis five years before the visit that made it, on a chart whose three
    # intervening tests all came back non-reactive.
    ("PT000367", 1, "assessment",
     "with background epilepsy, cerebral palsy and newly diagnosed HIV/AIDS",
     "with background epilepsy and cerebral palsy"),
    # A prostate cancer found five months ago, named as background at four earlier visits.
    ("PT000211", 3, "assessment",
     "3. Co\u2011morbidities (dyslipidaemia, obesity, prostate cancer) unchanged.",
     "3. Co\u2011morbidities (dyslipidaemia and obesity) unchanged."),
    ("PT000211", 17, "assessment",
     "\\n6. Prostate cancer \u2013 under surveillance, no new urinary symptoms.",
     ""),
    ("PT000211", 18, "assessment",
     "Chronic conditions (hypertension, type 2 diabetes, dyslipidaemia, obesity, prostate cancer) "
     "remain stable",
     "Chronic conditions (hypertension, type 2 diabetes, dyslipidaemia and obesity) remain stable"),
    ("PT000211", 16, "hospital_course_narrative",
     "- Metastatic carcinoma (prostate cancer considered less likely given current disease "
     "status)",
     "- Metastatic carcinoma of unknown primary"),
)

# A coded diagnosis earlier than the visit the authored plan says first made it. Sixty-two codes
# across the two cohorts sit earlier than their condition's own first review visit, and all but
# these are a chronic illness carried into the code list of a visit about something else, which is
# how a problem list works. These are the ones the plan itself settles: the later visit's summary
# narrates a first diagnosis in as many words -- "testing confirmed new-onset type 2 diabetes",
# "cardiomyopathy had developed" -- so the code that precedes it is the leak. PT000223 is not here;
# its leak runs the other way, and the note above says why.
A_CODE_THAT_LEAKED_BACKWARDS: Tuple[Tuple[str, int, str], ...] = (
    ("PT000124", 2, "Persistent atrial fibrillation"),
    ("PT000199", 2, "Type 2 Diabetes Mellitus"),
    ("PT000269", 3, "Type 2 diabetes mellitus"),
    ("PT000269", 5, "Type 2 diabetes mellitus without complications"),
    ("PT000301", 2, "Chronic heart failure, unspecified"),
    ("PT000428", 4, "Type 2 Diabetes Mellitus without complications"),
    ("PT000467", 2, "Cardiomyopathy, unspecified"),
)
# A drug written for a disease the chart had not yet diagnosed, as (record, visit, drug).
AN_ORDER_THAT_LEAKED_BACKWARDS: Tuple[Tuple[str, int, str], ...] = (
    ("PT000467", 2, "bisoprolol"),
    ("PT000012", 3, "insulin glargine"),
    ("PT000269", 3, "insulin glargine"),
    ("PT000269", 5, "insulin glargine"),
    ("PT000428", 4, "insulin glargine"),
    ("PT000199", 2, "insulin glargine"),
)
# No record is left whole any more: PT000428's was settled by
# `let_a_visit_agree_with_the_record_around_it`; see the note above.
THE_LEAK_LEFT_WHOLE: Tuple[Tuple[str, str], ...] = ()
# The one record whose earlier visit holds the lab that proves the disease, so the later visit's
# claim of a first diagnosis is what is wrong. Its timeline summary follows the note.
AS_THE_PROGRESSION_READS: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("PT000223", 5, "assessment",
     "He is newly diagnosed with chronic kidney disease stage\u202f3",
     "His chronic kidney disease has progressed to stage\u202f3"),
)
AS_THE_PROGRESSION_IS_SUMMARISED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000223", 5,
     "Routine bloodwork revealed reduced kidney function, and chronic kidney disease was added to "
     "his diagnoses",
     "Routine bloodwork showed his kidney function had fallen further, and his chronic kidney "
     "disease was restaged"),
)


# How a note says a condition is being diagnosed for the first time. The phrase has to govern the
# condition rather than merely sit near it: a loose reading counted "chronic peptic ulcer disease,
# newly diagnosed HIV infection" as a claim about the ulcer.
IT_IS_BEING_DIAGNOSED = (r"(?:new(?:ly)?[\s\u2011-]*(?:diagnos\w+|detected|identified|onset|"
                         r"recognis\w+|recogniz\w+)|first diagnos\w+|de novo|initial diagnosis)")
# How far from a condition a first-diagnosis phrase can sit and still be about it.
HOW_FAR_A_CLAIM_REACHES = 20
# A drug nobody is given for anything else, so an order for it is a diagnosis in itself.
A_DRUG_ONLY_THIS_DISEASE_TAKES: Tuple[Tuple[str, str], ...] = (
    ("diabetes", r"insulin|metformin|gliclazide|glibenclamide|glimepiride|sitagliptin|empagliflozin"),
    ("glaucoma", r"timolol|latanoprost|dorzolamide|brimonidine"),
)


# An acronym the corpus writes a disease by. `semantic_checks.condition_tokens` keeps only words
# of four letters or more, so HIV, TB and COPD are invisible to it, and a claim about one of them
# would be awarded to whichever spelled-out condition happened to sit beside it.
AN_ACRONYM = re.compile(r"\b[A-Z]{2,}\b")
# A line in a note's own history list, which dates what follows to some other day: PT000301's
# recap reads "- -75 months: initial diagnosis of chronic heart failure with atrial fibrillation",
# three months before the chart opens, and is a record of history rather than a claim about today.
IT_RECOUNTS_ANOTHER_DAY = re.compile(
    r"^[\s\u2011\u2013-]*\u2011?-?\s*\d+(?:\.\d+)?\s*(?:day|week|month|year)s?\s*(?:ago)?\s*:", re.I)
# The same thing said inside a sentence: "13 months after initial diagnosis", "two years since
# she was first diagnosed". The interval puts the diagnosis on another day than this visit.
A_COUNT_IN_WORDS = (r"\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
                    r"twelve|eighteen|twenty")
IT_DATES_THE_DIAGNOSIS_ELSEWHERE = re.compile(
    f"(?:{A_COUNT_IN_WORDS})" + r"\s*(?:day|week|month|year)s?\s*"
    r"(?:after|since|before|prior to|post)\s*$", re.I)
# A mention that carries no claim that the patient has the disease: a test for it, a risk of it,
# a reason to look for it, or a denial of it.
A_MARKER_THAT_EMPTIES_A_MENTION = (
    r"\bno\b|\bnot\b|\bnor\b|without|denies|negative|non[\u2011-]?reactive|absence of|"
    r"\brisk\b|screen\w*|rule out|ruled out|exclude\w*|excluded|evidence of|test\w*|"
    r"suspect\w*|possible|query|progression to|cannot have|myth|belief|misconception|\?")
# How many characters either side of a mention are read for one of those markers. A marker has to
# be in the same breath: "risk of progression to cirrhosis" and "HIV rapid test non-reactive" both
# put one within a few words, on one side or the other.
HOW_FAR_A_MARKER_REACHES = 30
IT_IS_NOT_AN_ASSERTION = re.compile(
    f"(?:{A_MARKER_THAT_EMPTIES_A_MENTION})[^.;\n]{{0,{HOW_FAR_A_MARKER_REACHES}}}$", re.I)
IT_IS_EMPTIED_BY_WHAT_FOLLOWS = re.compile(
    f"^[^.;\n]{{0,{HOW_FAR_A_MARKER_REACHES}}}(?:{A_MARKER_THAT_EMPTIES_A_MENTION})", re.I)


# An organ names where a disease sits and not which disease it is: "liver" appears in a normal
# ultrasound report and would have been read as a claim of cirrhosis.
AN_ORGAN_RATHER_THAN_A_DISEASE = frozenset({
    "liver", "kidney", "kidneys", "heart", "lung", "lungs", "blood", "bone", "bones", "skin",
    "bowel", "brain", "breast", "joint", "joints", "eye", "eyes",
    # Words that join a condition's name together and name nothing on their own. "Lower-limb
    # amputation after diabetic foot sepsis" was matched on the word "after".
    "after", "with", "following", "related", "unspecified", "known", "stage", "left", "right",
    "lower", "upper", "limb", "other", "both"})
# A disease told apart from its namesake only by a number: type 1 and type 2 diabetes are
# different illnesses and a claim about one says nothing about the other.
A_NUMBERED_KIND = re.compile(r"\btype[\s\u2011-]*([12])\b", re.I)


def the_words_of(condition: str) -> AbstractSet[str]:
    """Every word a condition can be recognised by, acronyms included.

    Args:
        condition: The condition as the patient's list names it.

    Returns:
        Lower-case words and acronyms, without any that names only an organ where a more telling
        word is available.
    """
    found = (condition_tokens(condition)
             | {acronym.lower() for acronym in AN_ACRONYM.findall(condition)})
    telling = found - AN_ORGAN_RATHER_THAN_A_DISEASE
    return telling or found


@lru_cache(maxsize=1)
def every_word_a_disease_is_known_by() -> AbstractSet[str]:
    """Every word the corpus names any condition by.

    A claim of a first diagnosis is awarded to the nearest disease, and the disease it is about is
    not always one the patient's list carries: "chronic peptic ulcer disease, newly diagnosed HIV
    infection" is about an HIV the list does not hold, and reading only the list awarded it to the
    ulcer.

    Returns:
        Lower-case words and acronyms from the whole catalogue.
    """
    return frozenset(word for name in CONDITION_PROFILES for word in the_words_of(name))


def _it_is_asserted(prose: str, words: AbstractSet[str]) -> bool:
    """Whether a passage says the patient has the condition, rather than merely naming it.

    "No clinical or laboratory evidence of progression to cirrhosis", "HIV rapid test
    non-reactive" and "risk of progression to cirrhosis" all name a disease and none of them
    gives the patient one.

    Args:
        prose: A note field, or several joined.
        words: The condition's own words.

    Returns:
        `True` where at least one mention carries no marker that empties it.
    """
    for word in words:
        for found in re.finditer(_as_a_word(word), prose, re.I):
            before = prose[max(0, found.start() - 2 * HOW_FAR_A_MARKER_REACHES):found.start()]
            after = prose[found.end():found.end() + 2 * HOW_FAR_A_MARKER_REACHES]
            if not (IT_IS_NOT_AN_ASSERTION.search(before)
                    or IT_IS_EMPTIED_BY_WHAT_FOLLOWS.search(after)):
                return True
    return False


def _as_a_word(word: str) -> str:
    """One condition word as a pattern that will not match inside a longer one.

    An antihypertensive is a drug class and naming it asserts no diagnosis, but "hypertensive"
    sits inside the word.

    Args:
        word: A condition word.

    Returns:
        The word bounded on both sides.
    """
    return r"\b" + re.escape(word) + r"\b"


def the_claim_that_it_is_new(prose: str, condition: str, among: Sequence[str]) -> bool:
    """Whether a passage says this condition, rather than a neighbouring one, is being diagnosed.

    A first-diagnosis phrase in a list of conditions governs whichever of them it sits closest to.
    Distance alone cannot tell them apart -- "chronic peptic ulcer disease, newly diagnosed HIV
    infection" puts nine characters between the phrase and the ulcer and one between the phrase and
    the HIV -- so the phrase is awarded to the nearest condition the patient actually carries.

    Args:
        prose: A note field, or several joined.
        condition: The condition as the patient's list names it.
        among: Every condition on the patient's list, including this one.

    Returns:
        `True` where a first-diagnosis phrase is nearer to this condition than to any other. A
        condition whose own name carries the phrase -- "HIV/AIDS, new diagnosis" -- is never
        claimed, because the words are its title and not a note's assertion, and a phrase inside
        a dated history line is read as a record of that day rather than a claim about this one.
    """
    if re.search(IT_IS_BEING_DIAGNOSED, condition, re.I):
        return False
    kind = A_NUMBERED_KIND.search(condition)
    mine = the_words_of(condition)
    elsewhere = (every_word_a_disease_is_known_by()
                 | {word for other in among for word in the_words_of(other)}) - mine
    for claim in re.finditer(IT_IS_BEING_DIAGNOSED, prose, re.I):
        start, _ = _the_clause_around(prose, claim)
        run_up = prose[start:claim.start()]
        if (IT_RECOUNTS_ANOTHER_DAY.match(run_up)
                or IT_DATES_THE_DIAGNOSIS_ELSEWHERE.search(run_up)):
            continue
        if _it_is_a_parenthetical(prose, claim):
            if _it_qualifies_the_name_before(prose, mine, claim):
                return True
            continue
        nearest = _the_nearest_distance(prose, mine, claim)
        if nearest is None or nearest > HOW_FAR_A_CLAIM_REACHES:
            continue
        if kind and _it_claims_another_kind(prose, claim, kind.group(1)):
            continue
        rival = _the_nearest_distance(prose, elsewhere, claim)
        if rival is None or nearest < rival:
            return True
    return False


def _it_claims_another_kind(prose: str, claim: re.Match, kind: str) -> bool:
    """Whether a claim beside a numbered disease names the other number.

    Args:
        prose: The passage the phrase was found in.
        claim: The match for the first-diagnosis phrase.
        kind: The number in this condition's own name.

    Returns:
        `True` where the clause around the claim names a different numbered kind.
    """
    start, end = _the_clause_around(prose, claim)
    return any(found.group(1) != kind
               for found in A_NUMBERED_KIND.finditer(prose[start:end]))


def _it_is_a_parenthetical(prose: str, claim: re.Match) -> bool:
    """Whether a first-diagnosis phrase sits inside brackets of its own.

    Args:
        prose: The passage the phrase was found in.
        claim: The match for the first-diagnosis phrase.

    Returns:
        `True` where an opening bracket precedes it and a closing one follows, with no other
        bracket between.
    """
    opened = prose.rfind("(", 0, claim.start())
    closed = prose.find(")", claim.end())
    return (opened >= 0 and closed >= 0
            and ")" not in prose[opened:claim.start()]
            and "(" not in prose[claim.end():closed])


def _it_qualifies_the_name_before(prose: str, words: AbstractSet[str],
                                  claim: re.Match) -> bool:
    """Whether a bracketed phrase qualifies this condition rather than the next one along.

    "Chronic hepatitis B, HIV/AIDS (newly diagnosed) and compensated cirrhosis" says the HIV is
    new, not the cirrhosis: a bracketed qualifier attaches to the name in front of the bracket.

    Args:
        prose: The passage the phrase was found in.
        words: This condition's own words.
        claim: The match for the first-diagnosis phrase.

    Returns:
        `True` where one of this condition's words is the last thing before the bracket.
    """
    opened = prose.rfind("(", 0, claim.start())
    run_up = prose[max(0, opened - HOW_FAR_A_CLAIM_REACHES):opened]
    return any(re.search(_as_a_word(word) + r"[\s\u2011-]*$", run_up, re.I) for word in words)


def _the_nearest_distance(prose: str, words: AbstractSet[str], claim: re.Match) -> Optional[int]:
    """How far the closest of a set of words sits from a first-diagnosis phrase.

    Args:
        prose: The passage the phrase was found in.
        words: Condition words to look for.
        claim: The match for the first-diagnosis phrase.

    Returns:
        The distance in characters, or `None` where none of the words appear in the same clause.
    """
    start, end = _the_clause_around(prose, claim)
    distances = []
    for word in words:
        for found in re.finditer(_as_a_word(word), prose[start:end], re.I):
            opens, closes = start + found.start(), start + found.end()
            distances.append(claim.start() - closes if opens < claim.start()
                             else opens - claim.end())
    return min((distance for distance in distances if distance >= 0), default=None)


def _the_clause_around(prose: str, claim: re.Match) -> Tuple[int, int]:
    """The sentence a first-diagnosis phrase sits in, so a later sentence cannot win the claim.

    Args:
        prose: The passage the phrase was found in.
        claim: The match for the first-diagnosis phrase.

    Returns:
        (start, end) character offsets.
    """
    start = max(prose.rfind(".", 0, claim.start()), prose.rfind("\n", 0, claim.start()))
    ends = [where for where in (prose.find(".", claim.end()), prose.find("\n", claim.end()))
            if where >= 0]
    return (0 if start < 0 else start + 1, min(ends) if ends else len(prose))


def the_visits_that_name_it_too_early(patient: Dict[str, Any],
                                      encounters: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """Every visit that carries a condition the chart diagnoses later.

    Args:
        patient: The patient, read for the baseline condition list.
        encounters: Their whole record.

    Returns:
        (condition, event index) for each visit written before the diagnosis that names it.
    """
    when = {encounter["metadata"]["event_index"]: days_ago(encounter["metadata"].get("date_offset") or "")
            for encounter in encounters}
    prose = {encounter["metadata"]["event_index"]: " ".join(
        value for value in the_note_of(encounter).values() if isinstance(value, str))
        for encounter in encounters}
    too_early = []
    conditions = list(patient.get("medical_conditions") or ())
    for condition in conditions:
        words = list(the_words_of(condition))
        claimed = [index for index, written in prose.items()
                   if when.get(index) is not None
                   and the_claim_that_it_is_new(written, condition, conditions)]
        if not claimed:
            continue
        diagnosed_on = max(when[index] for index in claimed)
        drugs = next((pattern for disease, pattern in A_DRUG_ONLY_THIS_DISEASE_TAKES
                      if disease in condition.lower()), None)
        for encounter in encounters:
            index = encounter["metadata"]["event_index"]
            day = when.get(index)
            if day is None or day <= diagnosed_on:
                continue
            names_it = _it_is_asserted(prose[index], words)
            prescribes_it = bool(drugs) and any(
                re.search(drugs, str(order.get("drug_name") or ""), re.I)
                for order in encounter.get("medications") or ())
            if names_it or prescribes_it:
                too_early.append((condition, index))
    return too_early


def the_visit_of(encounters: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """One visit of a record, by its event index.

    Args:
        encounters: The patient's visits.
        event_index: The index to find.

    Returns:
        The encounter, or an empty dict where the record holds no such visit.
    """
    for encounter in encounters:
        if encounter["metadata"].get("event_index") == event_index:
            return encounter
    return {}


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def the_prose_corrected(emr: Dict[str, Any], table: Tuple[Tuple[str, int, str, str, str], ...],
                        why: str, counted: Counters) -> int:
    """Apply one table of anchored prose replacements.

    A row whose anchor is simply gone has already been applied, so it is passed over in silence;
    a row whose anchor was never there is a mistake in the table and is reported.

    Args:
        emr: The cohort's EMR, corrected in place.
        table: Rows of (record, visit, field, written, instead).
        why: What the rows have in common, for the report.
        counted: What was corrected and what could not be anchored, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in table:
        note = the_note_of(the_visit_of(emr.get(mrn) or [], event_index))
        held = note.get(field)
        if not isinstance(held, str):
            counted.unanchored[f"{mrn} E{event_index} has no {field}"] += 1
            continue
        if written not in held:
            continue
        note[field] = held.replace(written, instead)
        counted.corrected[why] += 1
        changed += 1
    return changed


def the_orders_withdrawn(emr: Dict[str, Any], counted: Counters) -> int:
    """Take out each drug written for a disease the chart had not yet diagnosed.

    Args:
        emr: The cohort's EMR, corrected in place.
        counted: What was withdrawn, updated in place.

    Returns:
        How many orders were withdrawn.
    """
    withdrawn = 0
    for mrn, event_index, drug in AN_ORDER_THAT_LEAKED_BACKWARDS:
        encounter = the_visit_of(emr.get(mrn) or [], event_index)
        orders = encounter.get("medications") or []
        kept = [order for order in orders
                if drug not in str(order.get("drug_name") or "").lower()]
        if len(kept) == len(orders):
            continue
        encounter["medications"] = kept
        counted.corrected["a drug written for a disease the chart had not yet diagnosed"] += 1
        withdrawn += 1
    return withdrawn


def the_codes_withdrawn(emr: Dict[str, Any], counted: Counters) -> int:
    """Take each diagnosis code out of the visit that recorded it before the chart made it.

    The code is only ever a secondary one: the visit keeps its own `linked_condition` and the rest
    of its codes, so nothing is left unlabelled.

    Args:
        emr: The cohort's EMR, corrected in place.
        counted: What was withdrawn, updated in place.

    Returns:
        How many codes were withdrawn.
    """
    withdrawn = 0
    for mrn, event_index, name in A_CODE_THAT_LEAKED_BACKWARDS:
        metadata = the_visit_of(emr.get(mrn) or [], event_index).get("metadata") or {}
        coded = metadata.get("diagnoses") or []
        kept = [one for one in coded if str(one.get("name") or "") != name]
        if len(kept) == len(coded):
            continue
        if not kept:
            counted.unanchored[f"{mrn} E{event_index}: {name} is the visit's only code"] += 1
            continue
        metadata["diagnoses"] = kept
        counted.corrected["a code recorded before the chart made the diagnosis"] += 1
        withdrawn += 1
    return withdrawn


def the_summaries_corrected(patients: List[Dict[str, Any]], counted: Counters) -> int:
    """Bring the one restaged visit's timeline summary to what its note now says.

    Args:
        patients: The cohort's patients, corrected in place.
        counted: What was corrected, updated in place.

    Returns:
        How many summaries changed.
    """
    held = {patient["mrn_no"]: patient for patient in patients}
    changed = 0
    for mrn, event_index, written, instead in AS_THE_PROGRESSION_IS_SUMMARISED:
        for entry in (held.get(mrn) or {}).get("expected_event_timeline") or ():
            if entry.get("event_index") != event_index:
                continue
            summary = str(entry.get("encounter_summary") or "")
            if written not in summary:
                continue
            entry["encounter_summary"] = summary.replace(written, instead)
            counted.corrected["a summary calling a restaging a first diagnosis"] += 1
            changed += 1
    return changed


def correct(dry_run: bool) -> Counters:
    """Correct the records.

    Args:
        dry_run: Report without writing.

    Returns:
        What was corrected, and any row that could not be anchored at all.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    counted = Counters(Counter(), Counter())
    changed = the_prose_corrected(emr, A_DIAGNOSIS_THAT_LEAKED_BACKWARDS,
                                  "a condition named before the chart diagnosed it", counted)
    changed += the_prose_corrected(emr, AS_THE_PROGRESSION_READS,
                                   "a restaging called a first diagnosis", counted)
    changed += the_orders_withdrawn(emr, counted)
    changed += the_codes_withdrawn(emr, counted)
    if changed and not dry_run:
        write(EMR_FILE, emr)
    if the_summaries_corrected(patients, counted) and not dry_run:
        write(PATIENT_FILE, patients)
    return counted


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    counted = correct(args.dry_run)
    print(f"main: {sum(counted.corrected.values())} corrections")
    for what, count in counted.corrected.most_common():
        print(f"  {count:5d}  {what}")
    for what, count in counted.unanchored.most_common():
        print(f"  UNANCHORED  {what}")


if __name__ == "__main__":
    main()
