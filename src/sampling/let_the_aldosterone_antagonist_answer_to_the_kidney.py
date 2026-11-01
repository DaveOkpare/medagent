"""
Stops an order giving an aldosterone antagonist to a kidney that has failed.

`let_the_drug_be_one_the_patient_can_take` withdraws a non-steroidal anti-inflammatory, a
nitrofurantoin and a metformin below a filtration rate of thirty, by the number already in the
chart. Spironolactone belongs on that list and is not on it. Fifty-four orders across sixteen records
give one to a kidney the same chart measures as failed -- forty-four judged by the visit's own
filtration rate, eight by its own creatinine where no rate was run, and two by the rate the record
last measured. Forty-five of the fifty sit
beside an angiotensin-converting-enzyme inhibitor or a receptor blocker, which is the combination
that produces fatal hyperkalaemia at a rate like these: 7, 8, 10, 12 and 3 mL/min/1.73 m2.

Forty-six are a heart-failure regimen. The aldosterone antagonist earns its place in heart failure
with a reduced ejection fraction, and these records are following that guidance past the point
where it applies: the drug is contraindicated under thirty, the guidance assumes a kidney that can
excrete potassium, and at a rate of seven the patient is at dialysis. The antagonist goes and the
rest of the regimen stays, because an inhibitor is continued cautiously in advanced disease and a
beta-blocker and a loop diuretic are not the question here.

Eight are the ascites of a decompensated cirrhosis, where spironolactone with furosemide is the
right treatment and the kidney is what forbids it. The four found later are all of this kind: two
decompensations with ascites and encephalopathy, and two alcoholic cirrhosis reviews carrying the
same diuretic pair. Chiamaka's tense ascites is to have the
spironolactone increased to 150 mg at a creatinine of 5.8 mg/dL; Oluwaseun's is to be started
on "intravenous spironolactone 100 mg once daily" at 435 µmol/L, by a route the drug has no
preparation for. In renal failure the diuretics come off and the fluid is drained under albumin
cover, which is what these plans now say.

What the chart's own numbers refuse, they also acquit. Three orders in two eval records were read
and left: both patients carry a stage 5 kidney failure on their problem lists, but neither record
holds a filtration rate anywhere, and the creatinine at the visit that orders the drug is
89 µmol/L in one and 69 µmol/L in the other -- normal -- rising past 500 only years
later. A present-tense problem list says what is true now, not what was true five years ago, and
both of those orders are the ascites treatment given to a kidney that still worked.

Three sentences give the drug with no order to find them by, all in one ward admission: an
aldosterone antagonist introduced on the third day and continued at discharge, at a creatinine of
604 µmol/L. A census of the orders alone would have passed over them.

What is left standing: twenty-seven highlights that name the class rather than the drug --
"guideline-directed heart failure therapy (diuretic, ACE inhibitor/ARB or ARNI, beta-blocker,
mineralocorticoid antagonist as tolerated)". The conditional is the point: a regimen written "as
tolerated" is not falsified by a patient who does not tolerate one of its parts. Six highlights
name the drug itself and are taken off, and four planned summaries that recite it are settled.

Usage:
    python src/sampling/let_the_aldosterone_antagonist_answer_to_the_kidney.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PATIENT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
#
# Four more came later, when the pattern that reads the filtration rate learned the spelling this
# corpus mostly uses. It had been "eGFR" or "GFR" as a whole word, which matches nothing in
# "Estimated Glomerular Filtration Rate", so every visit writing the field out in full read as
# having measured no rate and fell through to its creatinine or to nothing at all. Two of the four
# carry a rate of 23 and 26 in that spelling; two carry no numbers of their own and are judged by
# the rate the record last measured, which was only legible once the pattern was widened.
ORDERS_A_FAILED_KIDNEY_FORBIDS = 54
RECORDS_THEY_SIT_IN = 16
OF_THOSE_JUDGED_BY_THEIR_OWN_RATE = 44
OF_THOSE_JUDGED_BY_THEIR_OWN_CREATININE = 8
OF_THOSE_JUDGED_BY_THE_RATE_THE_RECORD_LAST_MEASURED = 2
OF_THOSE_BESIDE_A_RAAS_BLOCKER = 45
OF_THOSE_A_HEART_FAILURE_REGIMEN = 46
OF_THOSE_THE_ASCITES_OF_A_CIRRHOSIS = 8
# Read and left, with the reason in the docstring.
ORDERS_THE_CREATININE_ACQUITS = 3
RECORDS_THE_CREATININE_ACQUITS = 2
# Given in the prose alone, with no order to find them by.
COURSES_WRITTEN_ONLY_IN_THE_PROSE = 3
RECORDS_A_PROSE_COURSE_SITS_IN = 1
# What a withdrawn order leaves behind.
PASSAGES_FOLLOWING_AN_ORDER = 60
HIGHLIGHTS_NAMING_THE_DRUG = 9
HIGHLIGHTS_NAMING_ONLY_THE_CLASS = 27
PLANNED_SUMMARIES_FOLLOWING_AN_ORDER = 4

# The drug class, as the corpus writes it.
AN_ALDOSTERONE_ANTAGONIST = re.compile(r"spironolactone|eplerenone|amiloride", re.I)
# What the chart measures a kidney with. The long spelling has to be here: "Estimated Glomerular
# Filtration Rate" is how most of this corpus writes the field, and a pattern of "eGFR" or "GFR"
# as a word matches none of it, so every visit that spells it out read as having measured no rate
# at all and fell through to the creatinine or to nothing.
A_FILTRATION_RATE = re.compile(r"glomerular filtration|\b(?:eGFR|GFR)\b", re.I)
A_CREATININE = re.compile(r"creatinin", re.I)
# Below this rate the drug is contraindicated, which is the line this corpus already draws for a
# non-steroidal, a nitrofurantoin and a metformin.
A_FAILING_FILTRATION = 30.0
# And where no rate was run, the creatinine that means the same thing.
A_FAILING_CREATININE = 300.0
A_MILLIGRAM_PER_DECILITRE_IN_MICROMOLES = 88.4


class AsThePassageShouldRead(NamedTuple):
    """One passage of a note that names the drug its visit no longer gives."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


class AsTheHighlightShouldRead(NamedTuple):
    """One planned visit's highlighted drug, against what that visit now orders."""

    mrn: str
    index: int
    was: str
    instead: str


class AsTheSummaryShouldRead(NamedTuple):
    """One planned summary reciting the drug its visit no longer gives."""

    mrn: str
    index: int
    was: str
    instead: str


AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    # Four orders the pattern above could not see until it learned the corpus's own spelling of
    # the filtration rate. Two carry their own rate -- 23 and 26 -- and two carry none, and are
    # judged by the rate the record last measured.
    AsThePassageShouldRead(
        "PT000020", 10, "plan",
        '\u2022 Diuretic regimen: furosemide 40\u202fmg IV bolus now, then 20\u202fmg IV q12h; add '
        'spironolactone 100\u202fmg PO daily.',
        '\u2022 Diuretic regimen: furosemide 40\u202fmg IV bolus now, then 20\u202fmg IV q12h; an '
        'aldosterone antagonist is withheld at a filtration rate of 23.'),
    AsThePassageShouldRead(
        "PT000495", 26, "plan",
        '\u2022 Continue home medications: spironolactone 100 mg PO daily, furosemide 40 mg PO '
        'daily, propranolol 20 mg PO twice daily.',
        '\u2022 Continue home medications: furosemide 40 mg PO daily and propranolol 20 mg PO '
        'twice daily; the spironolactone is stopped, which a filtration rate of 26 requires.'),
    AsThePassageShouldRead(
        "PT000136", 31, "plan",
        '1. Diuretics: spironolactone 100 mg PO daily and furosemide 40 mg PO daily \u2013 assess '
        'weight and ankle oedema at each visit; adjust dose ratio if oedema worsens.',
        '1. Diuretics: furosemide 40 mg PO daily, the aldosterone antagonist withheld at this '
        'level of kidney function \u2013 assess weight and ankle oedema at each visit; adjust the '
        'dose if oedema worsens.'),
    AsThePassageShouldRead(
        "PT000136", 32, "plan",
        '1. Continue current regimen: propranolol 20\u202fmg twice daily, lactulose 15\u202fmL '
        'three times daily, spironolactone 100\u202fmg once daily, furosemide 40\u202fmg once '
        'daily, omeprazole 20\u202fmg daily, thiamine 100\u202fmg daily.',
        '1. Continue current regimen: propranolol 20\u202fmg twice daily, lactulose 15\u202fmL '
        'three times daily, furosemide 40\u202fmg once daily, omeprazole 20\u202fmg daily, '
        'thiamine 100\u202fmg daily.'),
    AsThePassageShouldRead(
        "PT000012", 20, "plan",
        'The patient’s chronic medications – insulin glargine, tenofovir, spironolactone and furosemide – were continued as previously prescribed.',
        'The patient’s chronic medications – insulin glargine, tenofovir and furosemide – were continued as previously prescribed.'),
    AsThePassageShouldRead(
        "PT000034", 7, "plan",
        'He will continue his guideline‑directed heart‑failure regimen of lisinopril 10\u202fmg once daily, furosemide 20\u202fmg once daily, carvedilol 6.25\u202fmg twice daily and spironolactone 25\u202fmg once daily.',
        'He will continue his guideline‑directed heart‑failure regimen of lisinopril 10\u202fmg once daily, furosemide 20\u202fmg once daily, carvedilol 6.25\u202fmg twice daily.'),
    AsThePassageShouldRead(
        "PT000034", 8, "plan",
        '- Spironolactone 12.5\u202fmg PO once daily, monitor potassium and renal function.',
        '- No mineralocorticoid antagonist: at a filtration rate of 7\u202fmL/min/1.73\u202fm2 spironolactone is contraindicated, and beside the lisinopril it would risk hyperkalaemia.'),
    AsThePassageShouldRead(
        "PT000034", 9, "plan",
        'Continue current guideline‑directed heart‑failure regimen (lisinopril 20\u202fmg daily, furosemide 40\u202fmg daily, metoprolol succinate 50\u202fmg daily, spironolactone 25\u202fmg daily).',
        'Continue current guideline‑directed heart‑failure regimen (lisinopril 20\u202fmg daily, furosemide 40\u202fmg daily, metoprolol succinate 50\u202fmg daily).'),
    AsThePassageShouldRead(
        "PT000034", 16, "plan",
        'continue carvedilol, spironolactone and the patient’s home oral furosemide dose.',
        'continue carvedilol and the patient’s home oral furosemide dose.'),
    AsThePassageShouldRead(
        "PT000034", 17, "daily_notes",
        'Plan: oral furosemide 40\u202fmg daily, carvedilol 6.25\u202fmg BID, spironolactone 12.5\u202fmg daily, lisinopril 10\u202fmg daily, close outpatient follow‑up with cardiology and renal clinic.',
        'Plan: oral furosemide 40\u202fmg daily, carvedilol 6.25\u202fmg BID, lisinopril 10\u202fmg daily, close outpatient follow‑up with cardiology and renal clinic.'),
    AsThePassageShouldRead(
        "PT000034", 18, "plan",
        'Continue all heart‑failure medications at current doses: furosemide 40\u202fmg PO od, lisinopril 10\u202fmg PO od, carvedilol 6.25\u202fmg PO bd, spironolactone 25\u202fmg PO od.',
        'Continue all heart‑failure medications at current doses: furosemide 40\u202fmg PO od, lisinopril 10\u202fmg PO od, carvedilol 6.25\u202fmg PO bd.'),
    AsThePassageShouldRead(
        "PT000034", 21, "plan",
        'The nurse will continue the current guideline‑directed heart‑failure regimen of furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, metoprolol succinate 50\u202fmg once daily, spironolactone 25\u202fmg once daily and atorvastatin 20\u202fmg once daily, reinforcing the importance of adherence.',
        'The nurse will continue the current guideline‑directed heart‑failure regimen of furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, metoprolol succinate 50\u202fmg once daily and atorvastatin 20\u202fmg once daily, reinforcing the importance of adherence.'),
    AsThePassageShouldRead(
        "PT000034", 23, "plan",
        'His chronic regimen of lisinopril 10\u202fmg, furosemide 40\u202fmg and spironolactone 25\u202fmg daily will be continued unchanged.',
        'His chronic regimen of lisinopril 10\u202fmg and furosemide 40\u202fmg will be continued unchanged.'),
    AsThePassageShouldRead(
        "PT000034", 27, "plan",
        'Continue spironolactone 25\u202fmg PO daily.',
        'Spironolactone remains withheld at this filtration rate.'),
    AsThePassageShouldRead(
        "PT000034", 30, "plan",
        '- Continue current medication regimen (lisinopril, furosemide, bisoprolol, spironolactone) with adherence reinforcement.',
        '- Continue current medication regimen (lisinopril, furosemide, bisoprolol) with adherence reinforcement.'),
    AsThePassageShouldRead(
        "PT000054", 16, "plan",
        'Medications: continue spironolactone 100\u202fmg PO once daily and furosemide 40\u202fmg PO once daily (dual diuretic regime);',
        'Medications: continue furosemide 40\u202fmg PO once daily alone, the spironolactone having been stopped at a creatinine of 383\u202fµmol/L;'),
    AsThePassageShouldRead(
        "PT000054", 25, "plan",
        '• Increase oral spironolactone to 150\u202fmg daily;',
        '• Hold the spironolactone while the creatinine is 5.8\u202fmg/dL, and relieve the ascites by paracentesis under albumin cover rather than by increasing the diuretic;'),
    AsThePassageShouldRead(
        "PT000056", 25, "plan",
        'Continue current heart‑failure regimen: furosemide 40\u202fmg PO once daily, lisinopril 10\u202fmg PO once daily, bisoprolol 5\u202fmg PO once daily, spironolactone 25\u202fmg PO once daily.',
        'Continue current heart‑failure regimen: furosemide 40\u202fmg PO once daily, lisinopril 10\u202fmg PO once daily, bisoprolol 5\u202fmg PO once daily.'),
    AsThePassageShouldRead(
        "PT000061", 5, "plan",
        '- Spironolactone 25 mg PO daily (monitor potassium and renal function).',
        '- No mineralocorticoid antagonist: her filtration rate of 7\u202fmL/min/1.73\u202fm2 does not allow one alongside the lisinopril.'),
    AsThePassageShouldRead(
        "PT000061", 6, "plan",
        'Heart failure management – continue lisinopril 10\u202fmg PO daily, metoprolol succinate 50\u202fmg PO daily, spironolactone 25\u202fmg PO daily and furosemide 20\u202fmg PO daily.',
        'Heart failure management – continue lisinopril 10\u202fmg PO daily and metoprolol succinate 50\u202fmg PO daily and furosemide 20\u202fmg PO daily.'),
    AsThePassageShouldRead(
        "PT000061", 16, "objective",
        'Her home medication list on arrival included lisinopril 10\u202fmg once daily, metoprolol succinate 50\u202fmg once daily and spironolactone 25\u202fmg once daily.',
        'Her home medication list on arrival included lisinopril 10\u202fmg once daily and metoprolol succinate 50\u202fmg once daily.'),
    AsThePassageShouldRead(
        "PT000061", 16, "plan",
        'Home guideline‑directed medical therapy with lisinopril, metoprolol succinate and spironolactone was continued, with close monitoring of renal function and potassium.',
        'Home guideline‑directed medical therapy with lisinopril and metoprolol succinate was continued, with close monitoring of renal function and potassium.'),
    AsThePassageShouldRead(
        "PT000061", 17, "daily_notes",
        'Added spironolactone 25\u202fmg daily.',
        'No mineralocorticoid antagonist added, the filtration rate not allowing one.'),
    AsThePassageShouldRead(
        "PT000061", 17, "daily_notes",
        'patient stable for home with diuretic regimen (furosemide 40\u202fmg BID, spironolactone 25\u202fmg OD, carvedilol 12.5\u202fmg BID, lisinopril 5\u202fmg OD).',
        'No mineralocorticoid antagonist added, the filtration rate not allowing one.'),
    AsThePassageShouldRead(
        "PT000061", 18, "plan",
        'I will continue her current heart‑failure regimen of furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, carvedilol 12.5\u202fmg twice daily and spironolactone 25\u202fmg once daily.',
        'I will continue her current heart‑failure regimen of furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, carvedilol 12.5\u202fmg twice daily.'),
    AsThePassageShouldRead(
        "PT000061", 26, "plan",
        'Continue lisinopril 10 mg daily, furosemide 40 mg daily, carvedilol 12.5 mg twice daily, spironolactone 25 mg daily.',
        'Continue lisinopril 10 mg daily, furosemide 40 mg daily, carvedilol 12.5 mg twice daily.'),
    AsThePassageShouldRead(
        "PT000082", 19, "plan",
        '• Start intravenous furosemide 40\u202fmg every 6\u202fhours and intravenous spironolactone 100\u202fmg once daily for ascites management;',
        '• Start intravenous furosemide 40\u202fmg every 6\u202fhours for the ascites; spironolactone is withheld at a creatinine of 435\u202fµmol/L, and is in any case made only as an oral preparation;'),
    AsThePassageShouldRead(
        "PT000124", 11, "plan",
        'The chronic heart‑failure regimen of lisinopril, metoprolol, oral furosemide, spironolactone and apixaban was maintained, with a plan to hold the ACE‑inhibitor if systolic blood pressure falls below 100\u202fmmHg.',
        'The chronic heart‑failure regimen of lisinopril, metoprolol, oral furosemide and apixaban was maintained, with a plan to hold the ACE‑inhibitor if systolic blood pressure falls below 100\u202fmmHg.'),
    AsThePassageShouldRead(
        "PT000124", 12, "daily_notes",
        'Plan: discharge with oral furosemide 40\u202fmg BID, lisinopril 10\u202fmg daily, spironolactone 25\u202fmg daily, apixaban 5 mg PO twice daily.',
        'Plan: discharge with oral furosemide 40\u202fmg BID, lisinopril 10\u202fmg daily, apixaban 5 mg PO twice daily.'),
    AsThePassageShouldRead(
        "PT000197", 21, "plan",
        '- Spironolactone 25\u202fmg orally once daily (continue).',
        '- Spironolactone stopped: at stage 5 kidney failure it is not a drug this record can continue.'),
    AsThePassageShouldRead(
        "PT000209", 4, "plan",
        'Continue guideline‑directed medical therapy: furosemide 40\u202fmg PO daily, lisinopril 20\u202fmg PO daily, metoprolol succinate 50\u202fmg PO daily, spironolactone 25\u202fmg PO daily.',
        'Continue guideline‑directed medical therapy: furosemide 40\u202fmg PO daily, lisinopril 20\u202fmg PO daily, metoprolol succinate 50\u202fmg PO daily.'),
    AsThePassageShouldRead(
        "PT000209", 8, "plan",
        'We will maintain her current heart‑failure regimen comprising furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, carvedilol 6.25\u202fmg twice daily, spironolactone 25\u202fmg once daily and hydrochlorothiazide 12.5\u202fmg once daily, and will reassess the diuretic dose in four weeks should the ankle oedema worsen.',
        'We will maintain her current heart‑failure regimen comprising furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, carvedilol 6.25\u202fmg twice daily and hydrochlorothiazide 12.5\u202fmg once daily, and will reassess the diuretic dose in four weeks should the ankle oedema worsen.'),
    AsThePassageShouldRead(
        "PT000209", 20, "plan",
        'Continue guideline‑directed heart failure therapy:\n   - Furosemide 20\u202fmg PO daily\n   - Lisinopril 10\u202fmg PO daily\n   - Carvedilol 12.5\u202fmg PO twice daily\n   - Spironolactone 25\u202fmg PO daily\n2.',
        'Continue guideline‑directed heart failure therapy:\n   - Furosemide 20\u202fmg PO daily\n   - Lisinopril 10\u202fmg PO daily\n   - Carvedilol 12.5\u202fmg PO twice daily\n2.'),
    AsThePassageShouldRead(
        "PT000209", 23, "subjective",
        'She states that her chronic conditions – essential hypertension, chronic kidney disease stage\u202f5 and chronic heart failure – have been stable and that she has been taking lisinopril 10\u202fmg, furosemide 40\u202fmg and spironolactone 25\u202fmg daily as prescribed.',
        'She states that her chronic conditions – essential hypertension, chronic kidney disease stage\u202f5 and chronic heart failure – have been stable and that she has been taking lisinopril 10\u202fmg and furosemide 40\u202fmg as prescribed.'),
    AsThePassageShouldRead(
        "PT000209", 23, "plan",
        '- Continue lisinopril 10\u202fmg PO daily, furosemide 40\u202fmg PO daily and spironolactone 25\u202fmg PO daily.',
        '- Continue lisinopril 10\u202fmg PO daily and furosemide 40\u202fmg PO daily.'),
    AsThePassageShouldRead(
        "PT000209", 26, "plan",
        'Continue current guideline‑directed medical therapy: furosemide 40\u202fmg PO daily, lisinopril 10\u202fmg PO daily, carvedilol 6.25\u202fmg PO twice daily, spironolactone 25\u202fmg PO daily – indefinite.\\n2.',
        'Continue current guideline‑directed medical therapy: furosemide 40\u202fmg PO daily, lisinopril 10\u202fmg PO daily, carvedilol 6.25\u202fmg PO twice daily – indefinite.\\n2.'),
    AsThePassageShouldRead(
        "PT000288", 17, "daily_notes",
        'IV furosemide rate reduced, oral lisinopril 5\u202fmg daily, carvedilol 6.25\u202fmg BID, spironolactone 25\u202fmg daily continued;',
        'IV furosemide rate reduced, oral lisinopril 5\u202fmg daily, carvedilol 6.25\u202fmg BID continued;'),
    AsThePassageShouldRead(
        "PT000461", 5, "plan",
        '- Spironolactone 25\u202fmg PO once daily – re‑check potassium in 1\u202fweek.',
        '- No mineralocorticoid antagonist: at a filtration rate of 12\u202fmL/min/1.73\u202fm2 the potassium cannot be made safe by monitoring it.'),
    AsThePassageShouldRead(
        "PT000461", 7, "plan",
        'Continue current GDMT for heart failure:\n   - furosemide 40\u202fmg PO daily\n   - lisinopril 10\u202fmg PO daily\n   - metoprolol succinate 50\u202fmg PO daily\n   - spironolactone 25\u202fmg PO daily\n2.',
        'Continue current GDMT for heart failure:\n   - furosemide 40\u202fmg PO daily\n   - lisinopril 10\u202fmg PO daily\n   - metoprolol succinate 50\u202fmg PO daily\n2.'),
    AsThePassageShouldRead(
        "PT000461", 17, "plan",
        'Continue lisinopril 20\u202fmg PO daily, bisoprolol 5\u202fmg PO daily and spironolactone 25\u202fmg PO daily.',
        'Continue lisinopril 20\u202fmg PO daily and bisoprolol 5\u202fmg PO daily.'),
    AsThePassageShouldRead(
        "PT000461", 20, "plan",
        'Continue current heart‑failure regimen: furosemide 40\u202fmg PO daily, lisinopril 20\u202fmg PO daily, carvedilol 12.5\u202fmg PO twice daily, spironolactone 25\u202fmg PO daily.',
        'Continue current heart‑failure regimen: furosemide 40\u202fmg PO daily, lisinopril 20\u202fmg PO daily, carvedilol 12.5\u202fmg PO twice daily.'),
    AsThePassageShouldRead(
        "PT000461", 23, "plan",
        'Ali will continue his current regimen of lisinopril 20\u202fmg once daily, furosemide 40\u202fmg once daily, spironolactone 25\u202fmg once daily, carvedilol 6.25\u202fmg twice daily and atorvastatin 10\u202fmg once daily.',
        'Ali will continue his current regimen of lisinopril 20\u202fmg once daily, furosemide 40\u202fmg once daily, carvedilol 6.25\u202fmg twice daily and atorvastatin 10\u202fmg once daily.'),
    AsThePassageShouldRead(
        "PT000467", 7, "plan",
        'Add spironolactone 25\u202fmg PO daily for aldosterone antagonism.',
        'Aldosterone antagonism is not added: his filtration rate of 25\u202fmL/min/1.73\u202fm2 rules out spironolactone alongside the lisinopril.'),
    AsThePassageShouldRead(
        "PT000467", 10, "plan",
        'We will continue his current heart‑failure regimen of lisinopril 10\u202fmg once daily, bisoprolol 5\u202fmg once daily, spironolactone 25\u202fmg once daily and furosemide 20\u202fmg once daily as needed for fluid retention.',
        'We will continue his current heart‑failure regimen of lisinopril 10\u202fmg once daily and bisoprolol 5\u202fmg once daily and furosemide 20\u202fmg once daily as needed for fluid retention.'),
    AsThePassageShouldRead(
        "PT000467", 26, "plan",
        'The current heart‑failure regimen will be continued – lisinopril 10\u202fmg once daily, bisoprolol 5\u202fmg once daily, spironolactone 25\u202fmg once daily and furosemide 20\u202fmg as required – together with hydroxyurea 1000\u202fmg daily for sickle‑cell disease.',
        'The current heart‑failure regimen will be continued – lisinopril 10\u202fmg once daily, bisoprolol 5\u202fmg once daily and furosemide 20\u202fmg as required – together with hydroxyurea 1000\u202fmg daily for sickle‑cell disease.'),
    AsThePassageShouldRead(
        "PT000467", 29, "plan",
        'Cardiomyopathy: continue current heart‑failure regimen – lisinopril 10\u202fmg daily, bisoprolol 5\u202fmg daily, furosemide 40\u202fmg daily, spironolactone 25\u202fmg daily.',
        'Cardiomyopathy: continue current heart‑failure regimen – lisinopril 10\u202fmg daily, bisoprolol 5\u202fmg daily, furosemide 40\u202fmg daily.'),
    AsThePassageShouldRead(
        "PT000475", 5, "plan",
        'Medication adjustments include continuation of lisinopril 20\u202fmg daily, addition of furosemide 20\u202fmg daily for fluid control, carvedilol 6.25\u202fmg twice daily with gradual titration, spironolactone 25\u202fmg daily with close monitoring of potassium and renal parameters, and ongoing hydrochlorothiazide 12.5\u202fmg daily.',
        'Medication adjustments include continuation of lisinopril 20\u202fmg daily, addition of furosemide 20\u202fmg daily for fluid control and carvedilol 6.25\u202fmg twice daily with gradual titration and ongoing hydrochlorothiazide 12.5\u202fmg daily.'),
    AsThePassageShouldRead(
        "PT000475", 6, "plan",
        'Continue current regimen: lisinopril 10\u202fmg once daily, carvedilol 6.25\u202fmg twice daily, furosemide 20\u202fmg once daily, spironolactone 12.5\u202fmg once daily, amlodipine 5\u202fmg once daily.',
        'Continue current regimen: lisinopril 10\u202fmg once daily and carvedilol 6.25\u202fmg twice daily, furosemide 20\u202fmg once daily, amlodipine 5\u202fmg once daily.'),
    AsThePassageShouldRead(
        "PT000475", 17, "plan",
        'Continue guideline‑directed heart‑failure therapy as prescribed (furosemide 40 mg PO daily, lisinopril 20 mg PO daily, carvedilol 6.25 mg PO BID, spironolactone 25 mg PO daily).',
        'Continue guideline‑directed heart‑failure therapy as prescribed (furosemide 40 mg PO daily, lisinopril 20 mg PO daily, carvedilol 6.25 mg PO BID).'),
    AsThePassageShouldRead(
        "PT000475", 22, "plan",
        '• Spironolactone 25\u202fmg oral once daily.',
        '• No spironolactone: his filtration rate of 12\u202fmL/min/1.73\u202fm2 does not allow it.'),
    AsThePassageShouldRead(
        "PT000475", 25, "plan",
        'Continue lisinopril 10\u202fmg PO daily, carvedilol 12.5\u202fmg PO twice daily, and spironolactone 25\u202fmg PO daily.',
        'Continue lisinopril 10\u202fmg PO daily and carvedilol 12.5\u202fmg PO twice daily.'),
    AsThePassageShouldRead(
        "PT000475", 26, "plan",
        'Chronic heart failure – Continue guideline‑directed medical therapy: furosemide 40\u202fmg PO daily, lisinopril 10\u202fmg PO daily, carvedilol 6.25\u202fmg PO BID, spironolactone 25\u202fmg PO daily.',
        'Chronic heart failure – Continue guideline‑directed medical therapy: furosemide 40\u202fmg PO daily, lisinopril 10\u202fmg PO daily, carvedilol 6.25\u202fmg PO BID.'),
    AsThePassageShouldRead(
        "PT000475", 28, "plan",
        'The patient’s chronic heart‑failure regimen of lisinopril ten milligrams daily, metoprolol succinate fifty milligrams daily and spironolactone twenty‑five milligrams daily will be continued, and oral diuretics will be held while intravenous therapy is ongoing.',
        'The patient’s chronic heart‑failure regimen of lisinopril ten milligrams daily and metoprolol succinate fifty milligrams daily will be continued, and oral diuretics will be held while intravenous therapy is ongoing.'),
    AsThePassageShouldRead(
        "PT000475", 30, "plan",
        'Continue current heart‑failure regimen: furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, carvedilol 6.25\u202fmg twice daily, spironolactone 25\u202fmg once daily.',
        'Continue current heart‑failure regimen: furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, carvedilol 6.25\u202fmg twice daily.'),
    AsThePassageShouldRead(
        "PT000475", 32, "plan",
        'Continue current medication regimen:\n - Lisinopril 10\u202fmg PO once daily\n - Metoprolol succinate 50\u202fmg PO once daily\n - Furosemide 20\u202fmg PO once daily\n - Spironolactone 25\u202fmg PO once daily\n2.',
        'Continue current medication regimen:\n   - Lisinopril 10\u202fmg PO once daily\n   - Metoprolol succinate 50\u202fmg PO once daily\n   - Furosemide 20\u202fmg PO once daily\n2.'),
    AsThePassageShouldRead(
        "PT000475", 34, "plan",
        'We will continue his current heart‑failure regimen of furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, bisoprolol 5\u202fmg twice daily, spironolactone 25\u202fmg once daily and aspirin 81\u202fmg once daily.',
        'We will continue his current heart‑failure regimen of furosemide 40\u202fmg once daily, lisinopril 10\u202fmg once daily, bisoprolol 5\u202fmg twice daily and aspirin 81\u202fmg once daily.'),
    # Three sentences of one ward admission give the drug with no order to find it by: introduced
    # on the third day and continued at discharge, at a creatinine of 604 µmol/L.
    AsThePassageShouldRead(
        "PT000209", 15, "hospital_course_narrative",
        "On Day 3 oral enalapril, bisoprolol and spironolactone were introduced and intravenous "
        "furosemide was discontinued in favour of oral furosemide 40 mg twice daily.",
        "On Day 3 oral enalapril and bisoprolol were introduced and intravenous furosemide was "
        "discontinued in favour of oral furosemide 40 mg twice daily; no aldosterone antagonist "
        f"was added at a creatinine of 604 µmol/L."),
    AsThePassageShouldRead(
        "PT000209", 15, "hospital_course_narrative",
        "She was discharged on oral furosemide, enalapril, bisoprolol and spironolactone with "
        "instructions",
        "She was discharged on oral furosemide, enalapril and bisoprolol with instructions"),
    AsThePassageShouldRead(
        "PT000209", 15, "post_discharge_plan",
        "bisoprolol 2.5 mg twice daily and spironolactone 25 mg once daily.",
        "and bisoprolol 2.5 mg twice daily."),
    AsThePassageShouldRead(
        "PT000082", 11, "plan",
        'She will continue spironolactone 100\u202fmg orally once daily and furosemide 40\u202fmg orally once daily, together with propranolol 20\u202fmg orally twice daily for variceal prophylaxis.',
        'She will continue furosemide 40\u202fmg orally once daily and propranolol 20\u202fmg orally twice daily for variceal prophylaxis; the spironolactone is stopped at a creatinine of 435\u202fµmol/L.'),
)

AS_THE_HIGHLIGHT_SHOULD_READ: Tuple[AsTheHighlightShouldRead, ...] = (
    AsTheHighlightShouldRead("PT000020", 10, "IV furosemide and spironolactone diuretics",
                             "IV furosemide"),
    AsTheHighlightShouldRead("PT000020", 10, "spironolactone 100 mg once daily", ""),
    AsTheHighlightShouldRead("PT000495", 26, "spironolactone 100 mg once daily", ""),
    AsTheHighlightShouldRead("PT000054", 16, "spironolactone 100 mg once daily", ""),
    AsTheHighlightShouldRead("PT000054", 25, "Spironolactone increased to 150 mg daily", ""),
    AsTheHighlightShouldRead("PT000082", 19, "IV spironolactone", ""),
    AsTheHighlightShouldRead("PT000082", 19, "spironolactone 100 mg once daily", ""),
    AsTheHighlightShouldRead("PT000197", 21, "spironolactone 25 mg once daily", ""),
    AsTheHighlightShouldRead("PT000082", 11, "spironolactone 100 mg once daily", ""),
)

AS_THE_SUMMARY_SHOULD_READ: Tuple[AsTheSummaryShouldRead, ...] = (
    AsTheSummaryShouldRead("PT000054", 16, "spironolactone with furosemide",
                           "furosemide alone"),
    AsTheSummaryShouldRead("PT000082", 19, "IV furosemide, IV spironolactone, lactulose",
                           "IV furosemide, lactulose"),
    AsTheSummaryShouldRead("PT000197", 21, "enalapril, bisoprolol and spironolactone titrated",
                           "enalapril and bisoprolol titrated"),
    AsTheSummaryShouldRead("PT000082", 11, "spironolactone with furosemide", "furosemide alone"),
)


def as_micromoles(written: Any) -> Optional[float]:
    """One creatinine in micromoles per litre, whichever unit the chart wrote it in."""
    said = str(written or "")
    try:
        figure = float(re.sub(r"[^0-9.]", "", said.split()[0]))
    except (IndexError, ValueError):
        return None
    if re.search(r"mg/dL", said, re.I):
        return figure * A_MILLIGRAM_PER_DECILITRE_IN_MICROMOLES
    return figure


def the_kidney_numbers_of(visit: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """The filtration rate and the creatinine one visit's own panels measured."""
    rate = creatinine = None
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            name = str(metric.get("name") or "")
            if A_FILTRATION_RATE.search(name):
                try:
                    rate = float(re.sub(r"[^0-9.]", "",
                                        str(metric.get("observed_value")).split()[0]))
                except (IndexError, ValueError):
                    pass
            elif A_CREATININE.search(name):
                creatinine = as_micromoles(metric.get("observed_value"))
    return rate, creatinine


def days_ago(visit: Dict[str, Any]) -> float:
    """When one visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((visit.get("metadata") or {}).get("date_offset") or "")) or 0.0


def the_kidney_has_failed_by(visit: Dict[str, Any], events: List[Dict[str, Any]]) -> bool:
    """Whether the chart's own numbers say this visit's kidney cannot take the drug.

    The visit's own rate answers first, then its own creatinine, and only then the nearest panel
    before it -- never one after it, which the clinician writing the order could not have read.

    Args:
        visit: The encounter.
        events: Every visit of that chart.

    Returns:
        Whether the drug is contraindicated at this visit.
    """
    rate, creatinine = the_kidney_numbers_of(visit)
    if rate is not None:
        return rate < A_FAILING_FILTRATION
    if creatinine is not None:
        return creatinine > A_FAILING_CREATININE
    when = days_ago(visit)
    before = [(days_ago(other), the_kidney_numbers_of(other)[0]) for other in events
              if other is not visit and the_kidney_numbers_of(other)[0] is not None
              and days_ago(other) >= when]
    if not before:
        return False
    return min(before, key=lambda measured: measured[0])[1] < A_FAILING_FILTRATION


def the_order_withdrawn(visit: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Take the aldosterone antagonist off one visit whose kidney forbids it, in place.

    Args:
        visit: The encounter, corrected in place.
        events: Every visit of that chart, read for the numbers.

    Returns:
        How many orders came off.
    """
    orders = visit.get("medications")
    if not isinstance(orders, list) or not orders:
        return 0
    if not any(AN_ALDOSTERONE_ANTAGONIST.search(str(one.get("drug_name") or ""))
               for one in orders):
        return 0
    if not the_kidney_has_failed_by(visit, events):
        return 0
    kept = [one for one in orders
            if not AN_ALDOSTERONE_ANTAGONIST.search(str(one.get("drug_name") or ""))]
    withdrawn = len(orders) - len(kept)
    visit["medications"] = kept
    return withdrawn


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_visit_of(mrn: str, events: Any, index: int) -> Dict[str, Any]:
    """One visit a row names, refusing a chart that no longer holds it.

    Args:
        mrn: The patient.
        events: Their visits.
        index: The visit's own index.

    Returns:
        The visit.

    Raises:
        ValueError: If the chart holds no such visit.
    """
    visit = the_visit_at(events, index)
    if visit is None:
        msg = f"{mrn} holds no visit {index}"
        raise ValueError(msg)
    return visit


def the_passage_of(visit: Dict[str, Any], row: AsThePassageShouldRead) -> bool:
    """Settle one passage of a note to the regimen its visit now gives, in place.

    `the_passage_settled` is not used here. Its idempotence guard asks whether the replacement's
    opening sixty characters are already in the field, and thirty-one of these rows take an item
    out of the middle of a list whose opening never changes, so that guard reads a repair as done
    before it is made. An anchor taken from the chart itself needs no spacing variants, and once
    the item is out the anchor is gone, which is the same guarantee.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the field changed.

    Raises:
        ValueError: If the anchor is in the field more than once, where one of the two would be
            left behind.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict):
        return False
    written = str(note.get(row.field) or "")
    held = written.count(row.was)
    if held == 0:
        return False
    if held > 1:
        msg = f"{row.mrn} visit {row.index} says {row.was!r} {held} times, not once"
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def the_planned_visit_of(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One entry of a patient's planned timeline, found by the index it numbers itself with."""
    return next((planned for planned in patient.get("expected_event_timeline") or []
                 if planned.get("event_index") == index), None)


def the_highlight_of(planned: Dict[str, Any], row: AsTheHighlightShouldRead) -> bool:
    """Settle one planned visit's highlighted drug to what it now orders, in place.

    Args:
        planned: The planned visit, corrected in place.
        row: The reading by hand, whose empty replacement takes the highlight off.

    Returns:
        Whether the list changed.
    """
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights")
    if not isinstance(highlights, list) or row.was not in highlights:
        return False
    where = highlights.index(row.was)
    if row.instead:
        highlights[where] = row.instead
    else:
        highlights.pop(where)
    return True


def the_summary_of(planned: Dict[str, Any], row: AsTheSummaryShouldRead) -> bool:
    """Settle one planned visit's summary to the regimen its visit now gives, in place.

    Args:
        planned: The planned visit, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the summary changed.
    """
    written = str(planned.get("encounter_summary") or "")
    if row.was not in written:
        return False
    planned["encounter_summary"] = written.replace(row.was, row.instead)
    return True


def the_chart_settled(mrn: str, events: Any) -> Dict[str, int]:
    """Let every aldosterone antagonist on one chart answer to its kidney, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many orders and passages were settled.

    Raises:
        ValueError: If a row names a visit the chart no longer holds.
    """
    counted = {"orders": 0, "passages": 0}
    held = list(events or [])
    for row in AS_THE_PASSAGE_SHOULD_READ:
        if row.mrn != mrn:
            continue
        counted["passages"] += the_passage_of(the_visit_of(mrn, events, row.index), row)
    for visit in held:
        counted["orders"] += the_order_withdrawn(visit, held)
    return counted


def the_timeline_settled(patient: Dict[str, Any]) -> Dict[str, int]:
    """Settle one patient's planned timeline against the orders their visits now hold, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many highlights and summaries moved.

    Raises:
        ValueError: If a row names a planned visit the timeline no longer holds.
    """
    mrn = str(patient.get("mrn_no") or "")
    counted = {"highlights": 0, "summaries": 0}
    for roster, settle, counter in ((AS_THE_HIGHLIGHT_SHOULD_READ, the_highlight_of,
                                     "highlights"),
                                    (AS_THE_SUMMARY_SHOULD_READ, the_summary_of, "summaries")):
        for row in roster:
            if row.mrn != mrn:
                continue
            planned = the_planned_visit_of(patient, row.index)
            if planned is None:
                msg = f"{mrn} plans no visit {row.index}"
                raise ValueError(msg)
            counted[counter] += settle(planned, row)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's aldosterone antagonists answer to the kidneys they are written for."""
    chart_file, patient_file = CHART_FILES[cohort], PATIENT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    counted = {"orders the chart's own kidney numbers forbid": 0,
               "passages naming the regimen the visit gives": 0,
               "highlighted drugs the visit still orders": 0,
               "planned summaries naming the regimen the visit gives": 0}
    keys = list(counted)
    for mrn, events in charts.items():
        for key, value in zip(keys, the_chart_settled(mrn, events).values()):
            counted[key] += value
    for patient in patients:
        settled = the_timeline_settled(patient)
        counted[keys[2]] += settled["highlights"]
        counted[keys[3]] += settled["summaries"]
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patient_file, patients)
    return counted


def main() -> None:
    """Let an aldosterone antagonist answer to the kidney it is written for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
