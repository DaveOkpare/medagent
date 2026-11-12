"""
Reads the twenty-nine moved notes the dispersal left half-written, and finishes them by hand.

Moving an illness to a patient of its own took the previous owner out of the note sentence by
sentence, and a note is not a list of sentences. Four things were left behind.

A numbered problem list lost its entries but kept its numbers, so an eclampsia admission closes
"1. Eclampsia (O15.0) - ... 2. 3. 4. 5. 6." and two assessments were emptied altogether. Where the
note still holds the sub-plan that managed a problem -- "Review home antihypertensive regimen on
discharge", "Monitor bilirubin and INR daily" -- the problem is named back from what its own plan
treats. Where nothing is left of it, the entry goes, and the ones after it move up.

A paediatric note carried to an adult kept the child's world: a seventy-three-year-old "brought in
by his parents" and "transferred to the paediatric ward", a forty-four-year-old "girl" whose
illness cost "ten missed school days", an eighty-four-year-old admitted to paediatric observation
with his mother counselled in Amharic. Each now reads for the ward and the family the patient
actually has.

A weight-based dose kept the body it was calculated for: cholera fluid at 100 mL/kg "(approximately
2 860 mL)" for a woman of fifty-five kilograms, ceftriaxone "100 mg/kg (approximately 780 mg)" for
a man of sixty-four, melarsoprol for a body twenty-one kilograms heavier than the patient's. Each
figure is recomputed from the weight the record holds.

A single letter standing alone was read as a sex and flipped: "f. Monitoring" became "M.
Monitoring" in a plan's lettered list, and GeneXpert reported "F. tuberculosis" in two records
where the organism is Mycobacterium. The reading that caused it is out of
`let_no_patient_carry_more_than_two_catastrophes.py`, and the three notes it reached are repaired
here.

The chronic list follows the finished note. A nineteen-year-old does not carry hypertension,
kidney disease, heart failure, epilepsy, a stroke and cirrhosis because the woman her eclampsia
came from did; a twenty-year-old with one episode of abdominal pain carries no palliative cancer.
Where the note names the disease the list keeps it, and the burden and the tier are recomputed from
what is left.

PT000252's heading row is superseded and must not be run. On 2026-11-01 `4ebfba6` read that visit
as mumps -- its own diagnosis is "Mumps with meningitis", and its narrative says the throat sample
"was positive for mumps, which accounts for the parotitis and for the meningism without a bacterial
growth", six weeks after a meningococcal meningitis that had completed ceftriaxone. This pass points
the visit back at the meningococcal episode the note distinguishes it from.

Usage:
    python src/sampling/let_the_moved_note_read_as_one_record.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_no_patient_carry_more_than_two_catastrophes import the_burden_of, the_tier_for

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# What each half-written note should read, by patient, visit and field: the passage as it stands
# and the passage as the record supports it. A reading whose old passage is already absent is
# skipped, so the pass settles after one run.
AS_THE_NOTE_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    # --- the problem list that lost its entries ------------------------------------------------
    "PT000784": ((1, "assessment",
                  "normal ECG). 2. 3.",
                  "normal ECG). 2. Chronic kidney disease - stable, and the reason the electrolyte "
                  "and renal panel is repeated as part of the syncope work-up. 3. Soft "
                  "ejection-systolic murmur - newly noted, for transthoracic echocardiography."),),
    "PT000833": ((1, "assessment",
                  "evolving HELLP syndrome. 2. 3. 4. 5. 6.",
                  "evolving HELLP syndrome. 2. Severe thrombocytopenia with transaminitis - "
                  "consistent with HELLP and followed daily. 3. Acute kidney injury - 3+ "
                  "proteinuria on a background of generalised oedema."),
                 (1, "plan",
                  "2. a. Review antihypertensive regimen postpartum; consider adding low‑dose "
                  "ACE‑inhibitor or ARB once breastfeeding is established. b. Home BP log; return "
                  "if systolic >150 mmHg. 3. a. Repeat renal panel daily while inpatient; avoid "
                  "nephrotoxic agents. b. Post‑discharge nephrology follow‑up in 1 week. 4. a. "
                  "Daily weight and fluid balance chart; diuretic adjustment as needed. b. "
                  "Cardiology outpatient review within 2 weeks. 5. a. Monitor LFTs; avoid "
                  "hepatotoxic medications. b. Hepatology review if ALT remains >3× ULN. 6. a. "
                  "Physiotherapy to maintain mobility; reassess for any new deficits before "
                  "discharge. Discharge planning:",
                  "2. Blood pressure after delivery\n a. Review the antihypertensive regimen "
                  "postpartum; an ACE inhibitor or ARB may be added once breastfeeding is "
                  "established. b. Home BP log; return if systolic >150 mmHg. 3. Acute kidney "
                  "injury\n a. Repeat renal panel daily while inpatient; avoid nephrotoxic agents. "
                  "b. Daily weight and fluid balance chart. 4. HELLP syndrome\n a. Monitor LFTs "
                  "and platelets; avoid hepatotoxic medications. b. Hepatology review if ALT "
                  "remains >3× ULN. Discharge planning:"),),
    "PT000847": ((1, "assessment", "1. 2.",
                  "1. Hypertensive emergency (I16.1) - BP 186/118 mmHg with papilloedema and "
                  "confusion, six hours after she ran out of her antihypertensive tablets. 2. "
                  "Acute target-organ injury - acute kidney impairment with hyperkalaemia and 3+ "
                  "proteinuria, and early pulmonary congestion on auscultation."),),
    "PT000848": ((1, "assessment", "pending cultures. 3. 4.", "pending cultures."),),
    "PT000883": ((1, "assessment",
                  "numerous WBCs in urine). 2. 3.",
                  "numerous WBCs in urine). 2. Type 2 diabetes mellitus - the background that "
                  "predisposed to an ascending infection; capillary glucose is checked "
                  "four-hourly while she is febrile. 3. Sepsis of urinary origin - temperature "
                  "39.8 °C with tachycardia at 118 bpm and a systolic of 100 mmHg."),
                 (1, "subjective", "was brought by her adult child because of",
                  "attended with her sister because of"),
                 (1, "objective", "General: Elderly woman, appears fatigued",
                  "General: appears fatigued")),
    "PT000900": ((1, "assessment", "1. 2. 3. 4.",
                  "1. Severe alcohol withdrawal with delirium tremens (F10.4) - agitation, coarse "
                  "tremor, visual hallucination and autonomic instability after about 1.5 L of "
                  "local spirit in 24 hours. 2. Alcohol-related liver disease - AST 120 U/L and "
                  "ALT 80 U/L with albumin 3.5 g/dL. 3. Hypomagnesaemia - magnesium 1.5 mg/dL, "
                  "which lowers the seizure threshold during withdrawal. 4. Chronic obstructive "
                  "pulmonary disease - diffuse wheeze without crackles or fever."),
                 (1, "plan", "5. hold any oral anticoagulant until coagulation status reassessed.",
                  "5. Withhold any oral anticoagulant until the coagulation screen is reviewed.")),
    "PT000937": ((1, "plan", "maintain systolic <140 mmHg. e. Neurosurgical review for malignant "
                  "cerebral oedema. f. 2. Dyslipidaemia:",
                  "maintain systolic <140 mmHg. e. Neurosurgical review for malignant cerebral "
                  "oedema. 2. Dyslipidaemia:"),
                 (1, "plan", "5. Education and secondary prevention:\n a. b. Counsel on smoking",
                  "5. Education and secondary prevention:\n a. Counsel on smoking")),
    "PT000945": ((1, "assessment", "3. no change in mood, sleep or appetite. 4. no acute "
                  "bronchospasm noted. 5.",
                  "3. Recurrent depressive disorder - no change in mood, sleep or appetite since "
                  "her review three months ago. 4. Asthma - no acute bronchospasm noted, and the "
                  "airway obstruction was mechanical rather than reactive."),
                 (1, "objective", "BP 115/59.9 mmHg", "BP 115/60 mmHg"),
                 (2, "plan", "until follow‑up. 4. 5. 6.", "until follow‑up.")),
    "PT001033": ((1, "plan", "2. a. Provide culturally appropriate dietary counselling",
                  "2. Cardiovascular risk reduction\n a. Provide culturally appropriate dietary "
                  "counselling"),
                 (1, "plan", "consider referral to nutritionist. 3. a. Continue physiotherapy and "
                  "occupational therapy for right‑sided weakness. b. c.",
                  "consider referral to nutritionist. 3. Post-stroke rehabilitation\n a. Continue "
                  "physiotherapy and occupational therapy for right‑sided weakness.")),
    "PT001139": ((1, "assessment", "on CT head. 4. 5.", "on CT head."),),
    "PT001147": ((1, "assessment", "1. 2. 3.",
                  "1. Large-territory ischaemic stroke with cerebral oedema (I63.9) - dense right "
                  "hemiplegia, global aphasia and NIHSS 22, with 4 mm of midline shift on CT. 2. "
                  "Malignant cerebral oedema, threatened - GCS 9 on arrival, for neurosurgical "
                  "review. 3. Unswallowed airway at risk - nasogastric feeding and head-up "
                  "nursing until a swallow assessment is possible."),
                 (1, "plan", "fluid balance chart. 2. a. Continue current topical therapy as per "
                  "ophthalmology plan; schedule routine review. 3. a. Reinforce BP control, "
                  "smoking cessation, low‑salt diet. b. c. Arrange physiotherapy",
                  "fluid balance chart. 2. Secondary prevention\n a. Reinforce BP control, "
                  "smoking cessation and a low‑salt diet. b. Arrange physiotherapy"),
                 (1, "plan", "assessments before discharge. 4. Follow‑up\n a. b. Ophthalmology "
                  "review in 3", "assessments before discharge. 3. Follow‑up\n a. Ophthalmology "
                  "review in 3")),
    "PT001159": ((1, "assessment", "GeneXpert MTB/RIF was positive. 2. 3. 4.",
                  "GeneXpert MTB/RIF was positive. 2. HIV infection on antiretroviral therapy - "
                  "the background that makes extrapulmonary disease the presenting form, with the "
                  "rapid test repeated at this visit. 3. Chronic liver disease - no jaundice, "
                  "hepatomegaly or ascites today, and the reason the hepatotoxic agents in the "
                  "regimen need monthly liver function tests."),),
    "PT001169": ((1, "assessment", "CT head performed (see imaging). 2. 3.",
                  "CT head performed (see imaging). 2. Epilepsy - no breakthrough seizure, and "
                  "the regimen is unchanged at this visit. 3. Albinism - under regular skin "
                  "surveillance, with no new lesion found today."),
                 (1, "plan", "2. a. Continue current antiepileptic regimen",
                  "2. Epilepsy\n a. Continue current antiepileptic regimen"),
                 (1, "plan", "if any breakthrough seizures occur. 3. a. Continue regular skin "
                  "surveillance", "if any breakthrough seizures occur. 3. Albinism\n a. Continue "
                  "regular skin surveillance")),
    "PT001276": ((1, "assessment", "1. pattern suggests a re‑entrant SVT. 2. 3. 4.",
                  "1. Supraventricular tachycardia (I47.1) - a narrow-complex tachycardia whose "
                  "abrupt onset and offset pattern suggests a re‑entrant SVT. 2. Chronic kidney "
                  "disease - stable, and the reason the renal panel is repeated in two weeks and "
                  "nephrotoxic agents avoided. 3. Hypertension and chronic heart failure - "
                  "neither decompensated today: BP 106/69 mmHg with no peripheral oedema and "
                  "clear lung fields."),
                 (1, "plan", "for at least 30 minutes. Cardiology referral for outpatient "
                  "electrophysiology review. 2. 3. CKD:",
                  "for at least 30 minutes. Cardiology referral for outpatient electrophysiology "
                  "review. 2. CKD:"),
                 (1, "plan", "ensure adequate hydration. 4. 5. Education:",
                  "ensure adequate hydration. 3. Education:"),
                 (1, "plan", "does not terminate within 5 minutes. 6. Follow‑up:",
                  "does not terminate within 5 minutes. 4. Follow‑up:")),
    "PT001320": ((1, "assessment", "surgical or urological cause. 2. 3. 4. 5. 6.",
                  "surgical or urological cause."),
                 (1, "plan", "based on imaging findings. 5. 6. Safety net:",
                  "based on imaging findings. 5. Safety net:")),
    "PT001324": ((1, "plan", "2. a. Capillary glucose monitoring q4h while inpatient",
                  "2. Type 2 diabetes mellitus\n a. Capillary glucose monitoring q4h while "
                  "inpatient"),
                 (1, "plan", "given recent hypoglycaemia. c. d. 3. General",
                  "given recent hypoglycaemia. 3. General"),
                 (1, "plan", "seizures or altered consciousness. b. c. Provide printed "
                  "information", "seizures or altered consciousness. b. Provide printed "
                  "information")),
    "PT001328": ((2, "assessment", "WCC elevated. 4. 5.", "WCC elevated."),),
    "PT001370": ((1, "plan", "M. Monitoring: serial neurovascular checks",
                  "f. Monitoring: serial neurovascular checks"),
                 (1, "assessment", "comminuted pattern evident on CT. 3. 4.",
                  "comminuted pattern evident on CT."),
                 (1, "plan", "3. a. Continue current anti‑epileptic medication (dose unchanged).",
                  "3. Epilepsy\n a. Continue current anti‑epileptic medication (dose "
                  "unchanged)."),
                 (1, "plan", "Review drug levels if clinically indicated. 4. a. Review footwear "
                  "and skin integrity daily. b. Physiotherapy referral for gait training once "
                  "fracture stabilised. c. 5. Discharge / follow‑up",
                  "Review drug levels if clinically indicated. 4. Diabetic foot care\n a. Review "
                  "footwear and skin integrity daily. b. Physiotherapy referral for gait training "
                  "once the fracture is stabilised. 5. Discharge / follow‑up"),
                 (1, "plan", "follow‑up scheduled in 5‑7 days. d.",
                  "follow‑up scheduled in 5‑7 days."),
                 (2, "assessment", "compartment syndrome of the thigh. 5. 6.",
                  "compartment syndrome of the thigh.")),
    # --- the organism whose genus was read as a sex --------------------------------------------
    "PT000932": ((2, "objective", "F. tuberculosis not detected", "M. tuberculosis not detected"),),
    "PT000997": ((1, "objective", "positive for F. tuberculosis", "positive for M. tuberculosis"),),
    # --- a child's ward, a child's family, a child's body --------------------------------------
    "PT000771": ((1, "plan", "Admit for observation on the paediatric ward",
                  "Admit for observation on the medical ward"),
                 (1, "plan", "Counsel mother on seizure first‑aid",
                  "Counsel the patient and her husband on seizure first‑aid")),
    "PT000919": ((1, "plan", "Admit to paediatric ward for intravenous antibiotics",
                  "Admit to the medical ward for intravenous antibiotics"),
                 (1, "plan", "analgesia with paracetamol 15 mg/kg PO q6h PRN",
                  "analgesia with paracetamol 1 g PO q6h PRN"),
                 (1, "plan", "counselled mother on signs of worsening",
                  "counselled the patient and his daughter on signs of worsening")),
    "PT000986": ((2, "daily_notes", "Thabo was brought in by his parents with sudden",
                  "Thabo was brought in by his son with sudden"),
                 (2, "daily_notes", "IM adrenaline 0.3 mg (0.01 mg/kg) was given immediately, "
                  "0.9 % NaCl 600 mL bolus (≈20 mL/kg) commenced, IV chlorphenamine 6 mg "
                  "(0.2 mg/kg q8h) and hydrocortisone 120 mg (4 mg/kg q6h) started",
                  "IM adrenaline 0.5 mg was given immediately, 0.9 % NaCl 1 300 mL bolus "
                  "(≈20 mL/kg) commenced, IV chlorphenamine 10 mg q8h and hydrocortisone 200 mg "
                  "q6h started"),
                 (2, "daily_notes", "was transferred to the paediatric ward for discharge "
                  "planning", "was transferred to the general ward for discharge planning"),
                 (2, "daily_notes", "Overall the child responded well to standard anaphylaxis",
                  "Overall he responded well to standard anaphylaxis")),
    "PT000999": ((1, "plan", "normal saline bolus 20 mL/kg IV (≈220 mL)",
                  "normal saline bolus 20 mL/kg IV (≈1 190 mL)"),
                 (1, "plan", "morphine 0.1 mg/kg IV (≈1 mg)", "morphine 0.1 mg/kg IV (≈6 mg)"),
                 (1, "plan", "Perform 12.6‑lead ECG", "Perform 12‑lead ECG"),
                 (1, "plan", "Admit to Pediatric ICU for close monitoring",
                  "Admit to the intensive care unit for close monitoring"),
                 (1, "plan", "Keep child NPO until hemodynamically stable",
                  "Keep nil by mouth until haemodynamically stable"),
                 (1, "plan", "Educate mother on signs of worsening",
                  "Educate the patient and his wife on signs of worsening")),
    "PT001003": ((1, "plan", "melarsoprol therapy 2.5 mg/kg IV once daily for 4 days (≈216 mg per "
                  "dose)", "melarsoprol therapy 2.5 mg/kg IV once daily for 4 days (≈164 mg per "
                  "dose)"),),
    "PT001049": ((1, "plan", "Diazepam 0.3 mg/kg intravenously (≈7 mg)",
                  "Diazepam 0.15 mg/kg intravenously (≈9 mg)"),
                 (1, "plan", "Phenytoin loading dose 20 mg/kg intravenously (≈464 mg) given over "
                  "20 minutes (450 mg administered, acceptable rounding)",
                  "Phenytoin loading dose 18 mg/kg intravenously (≈1 118 mg) given over 30 "
                  "minutes (1 100 mg administered, acceptable rounding)"),
                 (1, "plan", "3. Admit to paediatric observation unit for monitoring",
                  "3. Admit to the medical observation unit for monitoring"),
                 (1, "plan", "4. a. Continue current inhaled short‑acting β2‑agonist",
                  "4. Asthma\n a. Continue current inhaled short‑acting β2‑agonist"),
                 (1, "plan", "Provide education to mother in Amharic regarding seizure first aid",
                  "Provide education to the patient and his family in Amharic regarding seizure "
                  "first aid")),
    "PT001095": ((1, "plan", "1.1 Immediate management: 33 mL of 10 % dextrose IV bolus "
                  "(≈2.3 mg/kg/min)", "1.1 Immediate management: 150 mL of 10 % dextrose IV "
                  "bolus (≈0.26 g/kg)"),
                 (1, "plan", "Educate caregivers on recognising early hypoglycaemia signs, "
                  "importance of regular meals, and use of rapid‑acting carbohydrate (e.g., 10 % "
                  "glucose gel 0.5 mL/kg) if child becomes drowsy or sweaty",
                  "Educate the patient and her household on recognising early hypoglycaemia "
                  "signs, the importance of regular meals, and the use of rapid‑acting "
                  "carbohydrate if she becomes drowsy or sweaty"),
                 (1, "plan", "2.1 Fluid resuscitation: 30 mL/kg isotonic saline bolus (≈292 mL) "
                  "over 30 min, then maintenance fluids adjusted for age and ongoing losses",
                  "2.1 Fluid resuscitation: 20 mL/kg isotonic saline bolus (≈1 170 mL) over 30 "
                  "min, then maintenance fluids adjusted for ongoing losses"),
                 (1, "plan", "2.4 Consult paediatric nephrology if eGFR remains",
                  "2.4 Consult nephrology if eGFR remains"),
                 (1, "plan", "3.1 Admit to high‑dependency paediatric ward",
                  "3.1 Admit to the high‑dependency unit"),
                 (1, "plan", "3.2 Provide psychosocial support to family; arrange follow‑up",
                  "3.2 Provide psychosocial support to the household; arrange follow‑up"),
                 (1, "plan", "3.4 Schedule review in the paediatric clinic within 1 week of "
                  "discharge, and a home visit to check how the family's medicines are stored",
                  "3.4 Schedule review in the renal clinic within 1 week of discharge, and a home "
                  "visit to check how the household's medicines are stored")),
    "PT001120": ((1, "plan", "30 mL/kg over the first 30 minutes (≈2100 mL for 57.2 kg)",
                  "30 mL/kg over the first 30 minutes (≈1 720 mL for 57.2 kg)"),),
    "PT001135": ((1, "plan", "Ringer's lactate 100 mL/kg (≈2 860 mL) over 3 hours, delivering "
                  "30 mL/kg (≈860 mL) in the first 30 minutes",
                  "Ringer's lactate 100 mL/kg (≈5 480 mL) over 3 hours, delivering 30 mL/kg "
                  "(≈1 640 mL) in the first 30 minutes"),
                 (1, "plan", "Doxycycline 125 mg PO single dose (≈4.4 mg/kg)",
                  "Doxycycline 300 mg PO single dose"),
                 (1, "plan", "6. a. Continue basal insulin as per home regimen",
                  "6. Type 2 diabetes mellitus\n a. Continue basal insulin as per home regimen"),
                 (1, "plan", "a. Advise mother to boil or chlorinate all drinking water",
                  "a. Advise her to boil or chlorinate all drinking water"),
                 (1, "plan", "or Fatou becomes more lethargic. c.",
                  "or Fatou becomes more lethargic.")),
    "PT001208": ((1, "plan", "5. Admission: Admit to paediatric observation for IV rehydration",
                  "5. Admission: Admit to the medical observation unit for IV rehydration"),
                 (1, "plan", "6. Nutrition: Early re‑feeding with age‑appropriate diet once "
                  "vomiting subsides",
                  "6. Nutrition: Early re‑feeding with a light diet once vomiting subsides")),
    "PT001212": ((2, "hospital_course_narrative",
                  "Peace Okwuosa, a 44-year-old girl, presented to the paediatric ward",
                  "Peace Okwuosa, a 44-year-old woman, presented to the medical ward"),
                 (2, "hospital_course_narrative", "The child remained afebrile, pain‑free",
                  "She remained afebrile, pain‑free"),
                 (2, "hospital_course_narrative", "The child sat up unaided",
                  "She sat up unaided"),
                 (2, "hospital_course_narrative", "normalising renal function (creatinine "
                  "44 mg/dL)", "normalising renal function (creatinine 74 µmol/L)"),
                 (2, "hospital_course_narrative", "The illness resulted in ten missed school days "
                  "and two days of lost parental income, which were addressed during discharge "
                  "counselling.", "The illness cost her ten days of trading, which was addressed "
                  "during discharge counselling.")),
    "PT001346": ((1, "daily_notes", "IV cloxacillin 1.25 g (≈49.6 mg/kg) q6h and oral paracetamol "
                  "360 mg (≈14.3 mg/kg) qid started",
                  "IV cloxacillin 2 g q6h and oral paracetamol 1 g qid started"),
                 (1, "daily_notes", "Antibiotic narrowed to oral flucloxacillin 250 mg "
                  "(≈10 mg/kg) q6h from day 3",
                  "Antibiotic narrowed to oral flucloxacillin 1 g q6h from day 3")),
    # --- a child's note on a patient of ninety-one and of fifty -------------------------------
    "PT001424": ((1, "subjective", "Mother reports that over the past two weeks Fikirte has had "
                  "increasing difficulty walking and a dull ache in her residual limb that "
                  "worsens when she walks or runs. She notes mild redness",
                  "Fikirte reports that over the past two weeks she has had increasing difficulty "
                  "walking and a dull ache in her residual limb that worsens the longer she is on "
                  "her prosthesis. She notes mild redness"),
                 (1, "objective", "Child appears comfortable, alert and oriented.",
                  "Frail but comfortable, alert and oriented."),
                 (1, "plan", "2. Ibuprofen 200 mg PO every 6 hours as needed for pain, max 3 "
                  "doses per day, continue for 5 days and reassess.",
                  "2. Paracetamol 1 g PO every 6 hours as needed for pain, maximum 4 g in 24 "
                  "hours, for 5 days and reassess; a non-steroidal is avoided at her age and "
                  "renal reserve."),
                 (1, "plan", "Advise her and her daughter to discontinue the herbal paste",
                  "Advise her and the relative who attends with her to discontinue the herbal "
                  "paste"),
                 (1, "plan", "Educate her and her daughter on signs of infection",
                  "Educate her and the relative who attends with her on signs of infection"),
                 (1, "plan", "3. Advise mother to discontinue the herbal paste",
                  "3. Advise her and the relative who attends with her to discontinue the herbal "
                  "paste"),
                 (1, "plan", "5. Educate mother on signs of infection",
                  "5. Educate her and the relative who attends with her on signs of infection")),
    "PT001423": ((1, "subjective", "Amarachi was brought in by her mother who reports that the "
                  "breathlessness", "Amarachi attends alone and reports that the breathlessness"),
                 (1, "subjective", "The mother is concerned that the symptoms have not improved "
                  "despite regular use of the salbutamol inhaler.",
                  "She is concerned that the symptoms have not improved despite regular use of "
                  "the salbutamol inhaler."),
                 (1, "objective", "weight 45.0 kg, height 148.4 cm",
                  "weight 52.7 kg, height 148.4 cm"),
                 (2, "subjective", "Mother presented Amarachi, a 50-year-old girl, reporting that "
                  "over the past few weeks her daughter’s breathlessness on ordinary activity has "
                  "become more noticeable",
                  "Amarachi, a 50-year-old woman, reports that over the past few weeks her "
                  "breathlessness on ordinary activity has become more noticeable"),
                 (2, "subjective", "Mother adds that Amarachi feels more tired when walking to "
                  "school and has had to rest more often.",
                  "She adds that she feels more tired walking to the market and has had to rest "
                  "more often."),
                 (2, "objective", "Weight 45.0 kg, height 148.4 cm",
                  "Weight 52.7 kg, height 148.4 cm"),
                 (2, "plan", "4. Educate mother on red‑flag symptoms",
                  "4. Educate her and her household on red‑flag symptoms")),
    # --- a figure a varying pass replaced with the wrong body's ---------------------------------
    "PT000936": ((1, "hospital_course_narrative", "Her vitals were BP 118/61.4 mmHg",
                  "Her vitals were BP 118/77 mmHg"),
                 (1, "hospital_course_narrative", "Weight increased modestly from 77.0 kg on "
                  "admission to 78.4 kg on discharge",
                  "Weight increased modestly from 61.4 kg on admission to 62.1 kg on discharge"),
                 (1, "hospital_course_narrative", "haemoglobin remained stable (~14.0‑13.0 g/dL)",
                  "haemoglobin remained stable (~13.0‑14.0 g/dL)")),
    "PT001119": ((1, "hospital_course_narrative", "he was euvolaemic with BP 120/76 mmHg, PR 69 "
                  "bpm", "he was euvolaemic with BP 120/76 mmHg, PR 78 bpm"),),
    # --- an illness the record has already had, written as though it never happened ------------
    "PT001323": ((2, "hospital_course_narrative",
                  "Day 1 – Admission: The patient presented from the community after a five‑day "
                  "history of stepwise rising fever",
                  "This is a relapse of the enteric fever treated here a month ago, for which she "
                  "completed treatment; blood cultures again grew Salmonella Typhi.\n\nDay 1 – "
                  "Admission: The patient presented from the community after a five‑day history of "
                  "stepwise rising fever"),),
    # --- a whole number written as a decimal by a weight substitution --------------------------
    "PT000189": ((2, "plan", "repeat lipid panel at 12.6 months of age",
                  "repeat lipid panel at 12 months of age"),
                 (9, "plan", "Routine follow‑up in 12.6 months",
                  "Routine follow‑up in 12 months")),
    "PT000341": ((14, "post_discharge_plan", "give zinc 8.3 mg daily for 8.3 days",
                  "give zinc 20 mg daily for 14 days"),),
    "PT000455": ((3, "assessment", "mumps meningitis at 13.2 months",
                  "mumps meningitis at 13 months"),),
    "EV000087": ((1, "subjective", "reporting a 3.8‑day history", "reporting a 3‑day history"),
                 (1, "plan", "four times daily for 3.8 days", "four times daily for 3 days"),
                 (1, "plan", "fever persisting beyond 3.8 days",
                  "fever persisting beyond 3 days")),
    "EV000111": ((2, "daily_notes", "artesunate 30 mg intravenous every 13.4 hours",
                  "artesunate 30 mg intravenous every 12 hours"),
                 (5, "plan", "Repeat wrist X‑ray in 13.4 weeks",
                  "Repeat wrist X‑ray in 12 weeks"),
                 (5, "plan", "Cholecalciferol 3000 IU orally once daily for 13.4 weeks",
                  "Cholecalciferol 3000 IU orally once daily for 12 weeks"),
                 (5, "plan", "Calcium carbonate 500 mg orally once daily for 13.4 weeks",
                  "Calcium carbonate 500 mg orally once daily for 12 weeks"),
                 (5, "plan", "25‑OH vitamin D at 13.4 weeks",
                  "25‑OH vitamin D at 12 weeks")),
    "EV000393": ((1, "plan", "bolus 30 mL/kg (≈1 440 mL)", "bolus 30 mL/kg (≈1 870 mL)"),),
    "EV000487": ((1, "plan", "30 mL/kg IV bolus (≈1500 mL) followed by continuous infusion of "
                  "Ringer's Lactate 100 mL/kg over 3 hours (≈2500 mL)",
                  "30 mL/kg IV bolus (≈2 110 mL) followed by continuous infusion of Ringer's "
                  "Lactate 100 mL/kg over 3 hours (≈7 020 mL)"),
                 (1, "assessment",
                  "secondary to cholera-related gastroenteritis. 3. 4. The clinical picture",
                  "secondary to cholera-related gastroenteritis. 3. Chronic kidney disease, on "
                  "which the acute loss is superimposed; nephrotoxic agents are avoided and the "
                  "renal panel is repeated after each bolus. 4. Hypertension, whose "
                  "antihypertensive is held while he is hypotensive. The clinical picture"),
                 (2, "assessment", "Severe cholera (A00.9) in an outbreak setting.",
                  "Severe cholera (A00.9) in an outbreak setting, and his second episode: the "
                  "first, three months ago, was treated here with intravenous fluid and a single "
                  "dose of doxycycline.")),
    "EV000488": ((1, "plan", "20 mL/kg normal saline bolus (≈156 mL)",
                  "20 mL/kg normal saline bolus (≈1 290 mL)"),
                 (1, "plan", "ceftriaxone 100 mg/kg (≈780 mg) every 12 hours",
                  "ceftriaxone 2 g every 12 hours"),
                 (1, "plan", "dexamethasone 0.15 mg/kg (≈1.2 mg) every 6 hours",
                  "dexamethasone 10 mg every 6 hours"),
                 (1, "plan", "IV paracetamol 120 mg (≈15 mg/kg) every 6 hours",
                  "IV paracetamol 1 g every 6 hours"),
                 (1, "plan", "Admit to pediatric inpatient ward for continued IV antibiotics",
                  "Admit to the medical ward for continued IV antibiotics")),
}

# A visit whose heading names an illness its own diagnoses do not. X11 of PT000252 is headed
# "Mumps" and diagnoses meningococcal meningitis, which made a mumps presented as new seven days
# ago look like a repeat of a visit that was never about mumps.
AS_THE_VISIT_IS_HEADED: Dict[str, Tuple[Tuple[int, str], ...]] = {
    "PT000252": ((11, "Meningococcal Meningitis"),),
}

# A planned event whose severity the visit beneath it contradicts. The visit is the record of what
# happened, so the plan follows it.
AS_THE_PLAN_IS_GRADED: Dict[str, Tuple[Tuple[int, str], ...]] = {
    "PT000322": ((2, "Moderate"), (11, "Moderate"), (16, "Moderate")),
}

# Who speaks for a patient whose own notes record a dementia. Three records had them typing for
# themselves, which is what the moved note's own history rules out.
AS_THEY_ARE_SPOKEN_FOR: Dict[str, Tuple[str, str]] = {
    "PT000854": ("Adult child querying for an elderly parent",
                 "Daughter presenting on behalf of her 62-year-old mother, who has a dementia "
                 "recorded and is not able to give the history herself"),
    "PT001308": ("Adult child querying for an elderly parent",
                 "Son presenting on behalf of his 78-year-old mother, whose dementia means the "
                 "history comes from the household"),
    # Fifty-eight is nobody's elderly parent, so the one who speaks for her is her husband.
    "PT001392": ("Spouse or partner querying for the patient",
                 "Husband presenting on behalf of his 58-year-old wife, who has a dementia "
                 "recorded and does not manage her own medicines"),
}

# An observation that reads as a different body between one visit and the next. Each series is
# settled to the trend the visits either side of it describe, not to a new figure.
AS_THE_WEIGHT_RAN: Dict[str, Tuple[Tuple[int, float], ...]] = {
    # Ninety-two kilograms for a year, then a hundred and eight in a fortnight and back again.
    "PT000182": ((20, 95.0), (21, 94.5), (22, 94.0)),
    # A boy of one, 7.9 kg at sixteen months back and 10.6 kg at ten, with 10.1 kg between them.
    "PT000189": ((7, 9.3),),
}

# The diagnoses a moved visit should record. A visit carries the comorbidities of whoever it
# belonged to, and the two the previous owner brought to this encephalitis -- a hypertension and a
# type 2 diabetes in a man of twenty-six -- left with the assessment entries that managed them.
AS_THE_DIAGNOSES_SHOULD_READ: Dict[str, Tuple[Tuple[int, Tuple[str, ...]], ...]] = {
    "PT000848": ((1, ("Acute viral encephalitis (probable)",)),),
}

# The chronic list each finished note supports. A list the note never mentions is the previous
# owner's and comes off; the burden and the tier are recomputed from what is left.
AS_THE_LIST_SHOULD_READ: Dict[str, Tuple[str, ...]] = {
    "PT000833": (),
    "PT000848": (),
    # A late effect needs the illness behind it on the record, and the notes of all three say the
    # disease was treated and completed: "six months since completion of TB treatment".
    "PT001024": ("Previous pulmonary tuberculosis, treated",),
    "PT001258": ("Previous pulmonary tuberculosis, treated",),
    "PT001423": ("Previous pulmonary tuberculosis, treated",),
    # A limb is lost to something. At ninety-one, with no diabetes anywhere in her record, it is
    # the gangrene of an ischaemic leg, and the list says so rather than naming only the loss.
    "PT001424": ("Below-knee amputation after gangrene from peripheral arterial disease",),
    # "Limb Loss" names the fact without naming the limb or the cause, which is how a problem list
    # ends up not matching the absence of a lower limb its own visit codes.
    "PT000894": ("Type 2 Diabetes Mellitus", "Lower-limb amputation after diabetic foot sepsis"),
    "PT000900": ("Chronic Liver Disease / Cirrhosis",
                 "Chronic Obstructive Pulmonary Disease (COPD)"),
    # The corpus writes this one with capitals, twenty-three times; a later pass that spells every
    # field one way had already put her list that way and left this row unable to apply.
    "PT000945": ("Asthma", "Recurrent Depressive Disorder"),
    "PT001147": ("Chronic post-stroke disability",),
    "PT001320": (),
    "PT001328": (),
}
# Narrow no-break space and non-breaking hyphen, which the notes are written with.
# How much of a reading's opening tells it apart from the passage it replaces.
A_DISTINCTIVE_OPENING = 60
_THIN = " "
_NBSP = " "


def _as_the_note_holds_it(passage: str) -> Tuple[str, ...]:
    """Every spelling of one passage the notes might hold, for the spaces and hyphens they use."""
    readings = {passage, passage.replace(" ", _THIN), passage.replace(" ", _NBSP)}
    for reading in tuple(readings):
        readings.add(reading.replace("-", "‑"))
        readings.add(reading.replace(" - ", " – "))
    return tuple(readings)


def the_passage_settled(written: str, was: str, instead: str) -> str:
    """One field with a half-written passage replaced by the reading the record supports.

    The passage is looked for in each of the spacings the notes are written with, because a figure
    and its unit are joined by a narrow no-break space and a range by an en dash. A field the
    passage has already gone from is returned unchanged, which is what makes the pass settle.

    Args:
        written: The field as the note holds it.
        was: The passage to replace.
        instead: What it should read.

    Returns:
        The field, unchanged where the passage is already gone.
    """
    # A reading that adds a sentence in front of the passage it matches would match again on the
    # next run and add it twice, so a field that already opens with the new sentence is finished.
    opening = instead[:A_DISTINCTIVE_OPENING]
    if opening not in was[:A_DISTINCTIVE_OPENING] and opening in written:
        return written
    for reading in _as_the_note_holds_it(was):
        if reading in written:
            return written.replace(reading, instead)
    # A figure group written with one spacing and a word with another: fall back to a pattern that
    # treats every run of space, thin space and no-break space as interchangeable.
    loose = re.sub(r"[\s  ]+", r"[\\s\\u202f\\u00a0]+",
                   re.escape(was).replace("\\ ", " "))
    loose = loose.replace("\\-", "[‐-―-]")
    return re.sub(loose, instead.replace("\\", "\\\\"), written, count=1)


def the_notes_finished(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Finish one patient's half-written notes, in place.

    Args:
        mrn: Their record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for event, field, was, instead in AS_THE_NOTE_SHOULD_READ.get(mrn) or ():
        for encounter in encounters:
            if encounter["metadata"]["event_index"] != event:
                continue
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str):
                continue
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                body[field] = settled
                changed += 1
    return changed


def the_diagnoses_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Leave one moved visit recording only the diagnoses it is for, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits changed.
    """
    changed = 0
    for event, keeps in AS_THE_DIAGNOSES_SHOULD_READ.get(mrn) or ():
        for encounter in encounters:
            if encounter["metadata"]["event_index"] != event:
                continue
            held = encounter["metadata"].get("diagnoses") or []
            settled = [entry for entry in held if entry.get("name") in keeps]
            if settled and settled != held:
                encounter["metadata"]["diagnoses"] = settled
                changed += 1
    return changed


def the_heading_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Head one visit with the illness its own diagnoses name, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits changed.
    """
    changed = 0
    for event, named in AS_THE_VISIT_IS_HEADED.get(mrn) or ():
        for encounter in encounters:
            if (encounter["metadata"]["event_index"] == event
                    and encounter["metadata"].get("linked_condition") != named):
                encounter["metadata"]["linked_condition"] = named
                changed += 1
    return changed


def the_planned_heading_settled(patient: Dict[str, Any]) -> int:
    """Head one patient's planned event with the illness its visit records, in place.

    The planned timeline and the visit beneath it are two statements of one event, so a heading
    corrected in the visit has to be corrected in the plan beside it.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many planned events changed.
    """
    changed = 0
    for event, named in AS_THE_VISIT_IS_HEADED.get(patient["mrn_no"]) or ():
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") == event and entry.get("linked_condition") != named:
                entry["linked_condition"] = named
                changed += 1
    return changed


def the_weight_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Settle one patient's recorded weights to the trend their visits describe, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits changed.
    """
    changed = 0
    for event, kilograms in AS_THE_WEIGHT_RAN.get(mrn) or ():
        for encounter in encounters:
            vitals = encounter.get("vitals") or {}
            if (encounter["metadata"]["event_index"] == event
                    and vitals.get("weight_kg") != kilograms):
                vitals["weight_kg"] = kilograms
                changed += 1
    return changed


def the_grading_settled(patient: Dict[str, Any]) -> int:
    """Grade one patient's planned events as the visits beneath them record, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many planned events changed.
    """
    changed = 0
    for event, severity in AS_THE_PLAN_IS_GRADED.get(patient["mrn_no"]) or ():
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") == event and entry.get("severity") != severity:
                entry["severity"] = severity
                changed += 1
    return changed


def the_speaker_settled(patient: Dict[str, Any]) -> int:
    """Give one patient the proxy their own notes say they need, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the consultation changed, `0` otherwise.
    """
    held = AS_THEY_ARE_SPOKEN_FOR.get(patient["mrn_no"])
    if held is None or patient.get("consultation_type") == held[0]:
        return 0
    patient["consultation_type"], patient["proxy_details"] = held
    return 1


def the_list_settled(patient: Dict[str, Any]) -> int:
    """Trim one patient's chronic list to what their finished notes name, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the list changed, `0` otherwise.
    """
    mrn = patient["mrn_no"]
    if mrn not in AS_THE_LIST_SHOULD_READ:
        return 0
    carried = list(AS_THE_LIST_SHOULD_READ[mrn])
    if carried == list(patient.get("medical_conditions") or []):
        return 0
    patient["medical_conditions"] = carried
    burden = the_burden_of(carried)
    patient["baseline_comorbidity_burden"] = burden
    patient["tier"] = the_tier_for(burden)
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Finish one cohort's moved notes."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    fields = sum(the_notes_finished(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                 for patient in patients)
    coded = sum(the_diagnoses_settled(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                for patient in patients)
    headed = sum(the_heading_settled(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                 + the_planned_heading_settled(patient) for patient in patients)
    weighed = sum(the_weight_settled(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                  for patient in patients)
    lists = sum(the_list_settled(patient) for patient in patients)
    graded = sum(the_grading_settled(patient) for patient in patients)
    spoken = sum(the_speaker_settled(patient) for patient in patients)
    counted = {"a half-written passage finished": fields,
               "a visit left recording only its own diagnoses": coded,
               "a visit headed with the illness its diagnoses name": headed,
               "a recorded weight settled to the trend around it": weighed,
               "a chronic list settled to what the notes name": lists,
               "a planned event graded as its visit records": graded,
               "a patient whose dementia is on record given the proxy who speaks for them": spoken}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        for path, held in ((patients_file, patients), (emr_file, emr)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let the moved note read as one record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
