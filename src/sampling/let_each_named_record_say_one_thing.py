"""
Settles a hundred and forty-six records read one by one, each a statement its own
record denies.

PT000018's pain-clinic note is dated nine months ago and its assessment narrates the six and three
months after it -- a telephone follow-up, a physiotherapy review, the start of cognitive therapy --
which had not happened when the note was written. The assessment keeps what was known on the day.

PT000099 was seen twice on the same day. The hypertension visit records 158/92 and adds a thiazide
to an uncontrolled pressure; the lipid visit two indices later records 119/76 and calls the
hypertension well controlled on the existing regimen. Both are the same afternoon, so the lipid
visit reads the pressure the other one took and the regimen it left her on.

PT000325's third stroke is coded "acute ischaemic stroke" a month after the second was coded
recurrent, while its own assessment already calls it "recurrent presentation similar to event 12
months prior". The code follows the note.

PT000731's hepatitis review is stable and says his type 2 diabetes is well controlled on metformin.
He has no diabetes on his problem list and no glucose anywhere in his record; what he does have,
seven months earlier, is a hepatocellular carcinoma the review never mentions. The diabetes goes
and the carcinoma takes its place.

PT000551 is thirteen, in secondary school by her own education field, and works as a primary school
pupil. PT000705 is married and lives with his girlfriend, and carries a Yoruba given name on a
Hausa surname in a Hausa household. PT000656 is thirteen and shares a flat with a colleague.

EV000096's admission is a four-month-old with gastroenteritis, and its narrative quotes figures
nothing in the record holds. "Electrolytes normalised (Na 31, K 3.5)" sits beside a panel reading
135 and 3.5, so the potassium is the panel's and the sodium is a sodium nobody survives. The
haemoglobin is said to fall from 180 to 50 g/L as the volume re-equilibrated, where both of the
visit's own blood counts read 18.6 g/dL and both haematocrits 54. And the child gains weight to
7.4 kg and is discharged at 7 kg, having been weighed at 4.3 on arrival -- three kilograms in four
days -- and is "moving independently" at four months, where the record's own discharge line says
"alert and moving all four limbs". Each takes what the record holds; the weights take the arrival
weight plus the rehydrated deficit.

What is reported rather than corrected in that record: its observation chart climbs to a blood
pressure of 112/74 and a pulse of 70 by day 5, which are an adult's figures and not a
four-month-old's, and its narrative quotes the renal panels against the wrong days. Redrawing an
infant's chart is generation rather than repair.

PT001197's only visit is a severe traumatic brain injury, assessed as sitting "on a background of
obesity (BMI = 34 kg/m2)", and her problem list carries the same figure as its single entry. The
weight her own admission recorded is 63.1 kilograms at 173.5 centimetres, which is a body mass index
of 21. The measurement stands and the derived figure goes, from the clause and from the list, as the
background pass's own docstring says these bracketed ones must be read by hand.

PT000056's septic shock is assessed as "secondary to Gram-positive bacilli sepsis" in the same
sentence that says the cultures confirmed E. coli, which is a Gram-negative bacillus, and the daily
notes say both things one clause apart. The organism stays and the stain follows it.

PT000093's herpes zoster ophthalmicus is admitted with "burning pain in a band on the right side of
her chest followed by a vesicular rash ... over the ophthalmic division of the trigeminal nerve".
One shingles is one dermatome; the band moves to the forehead the rest of the admission is about.

PT000265's type 1 diabetes is diagnosed as new-onset at one visit and called longstanding at the
next, three weeks later. The second visit says what the first one found. Twenty-one months later
his failing kidney is attributed to "longstanding hypertension and diabetes": he has no
hypertension on his list or anywhere in his record, and a diabetes of three years does not produce
a filtration rate of twelve, so the sentence stops naming a cause.

PT000472's cervical cancer is listed among her background conditions at two visits, twenty-six and
fourteen months ago, and diagnosed at the visit twelve months ago -- whose own assessment names
"osteoarthritis, obesity, hypertension and chronic lower back pain" and correctly leaves the cancer
out. The two earlier mentions go.

PT000160's growth review, at seventeen months, records no concern about his milestones, a child who
walks with confidence, climbs stairs and uses two-word phrases, and an assessment calling the visit
stable. Two months earlier the same chart diagnosed a moderate global developmental delay in a boy
not yet able to sit unsupported, referred him to physiotherapy, speech therapy and occupational
therapy, and recorded that no skill had been lost. Nothing between the two visits explains walking
and two-word phrases, so the review reads as the follow-up it is: the delay persists, with early
gross-motor progress, and the therapies are checked on. The same note dates his pertussis to eleven
months of age and his septal defect to ten; the record's own offsets put them at eight and nine.

PT000351's admission narrative opens by bringing a baby to the health centre "at six weeks of age".
The visit is four weeks ago and the baby is six weeks old now, so he was two weeks old -- which is
also what makes the discharge diagnosis of neonatal sepsis the right name for it.

PT000656 and PT000661 carry an acute triage label as their whole chronic problem list -- a
suspected paediatric meningitis and an unexplained bleeding triage, neither of which is a condition
anybody lives with. Both lists empty, and the burden and the tier follow.

PT000715's five-night Parkinson's admission narrates an admission screen nobody ran: a
leukocytosis, a hyponatraemia, a hypokalaemia and a hypoglycaemia, against panels reading 8.1,
136, 5.0 and 6.6, and a statin and liver enzymes the visit neither prescribes nor tests. His
second visit then diagnoses Alzheimer's disease four months after the Parkinson's, which is two
neurodegenerative diseases in one man; the cognitive decline is the dementia of the illness he
has, and the head CT read as Alzheimer's is read as what it shows.

PT000335's record holds an infant before it holds a delivery. The emergency visit two months ago
asks when she can care for her baby and is told to keep breastfeeding, the admission the next day
discharges her "able to care for infant while breastfeeding", and the postpartum check five weeks
later dates the delivery three weeks before itself -- after both of them. The infant is asserted
on both sides of the admission and the interval only once, so the check becomes the seven-week one
its own date makes it. The admission also carries the emergency department's blood pressure and
pulse from the day before, and neither visit mentions the other.

PT000276 is prescribed insulin glargine at two visits, soluble insulin in intensive care at two
more, and records an HbA1c of 8.1, 9.1, 9.0 and 8.5 per cent, on a problem list that names a
diabetic foot ulcer and never the diabetes.

Fourteen notes declare one kind of note and carry another kind's body. Eleven call themselves a
hospital discharge summary, two an ICU daily progress note and one an inpatient note, and all
fourteen hold the four fields of an outpatient SOAP note instead: a subjective, an objective, an
assessment and a plan. Each is a real five-day admission -- the bodies narrate day-one arrival
observations, day-three and day-five panels and a stay, and every one of the fourteen observation
charts runs from day 1 to a discharge. So the declared type is right and the shape is what is
wrong, and each body is written again in the shape its own type takes.

Nothing clinical is dropped: every figure the old body held is carried across, and the check for
that is mechanical. What is not carried is the fourteen figures that contradicted a panel in the
same visit -- a day-five haemoglobin of 12.6 beside a panel reading 14.7, a potassium of 2.5
beside a panel reading 4.2, a creatinine written 139 five times over panels that all read 201 --
and those come to the panel, as they do everywhere else in this module. Two of the rewritten
narratives then needed a look-back the old body had not had: a second cholera a month after the
first, and a fourth one that had to name the illness rather than just the admissions, because
the viewer reads an illness re-diagnosed without mention of the earlier episode as a first
episode that is not one.

Two groups of rows are superseded and must not be run. PT000252's diagnoses were read as mumps on
2026-11-01 by `4ebfba6`, and this pass renames them back to meningococcal meningitis, which its own
narrative refutes. The cholera rows -- PT000780 among them -- would flatten the per-kilogram fluid
orders that `let_a_cholera_admission_be_resuscitated` and `let_a_severe_dehydration_be_resuscitated` wrote on 2026-11-05; 30 mL/kg then 70 mL/kg is the
rehydration plan those passes exist to write, and a flat volume is not.

Usage:
    python src/sampling/let_each_named_record_say_one_thing.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_chart_open_on_the_arrival_it_recorded import the_arrival_row
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled
from sampling.let_no_patient_carry_more_than_two_catastrophes import the_burden_of, the_tier_for

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# What each note should read: the patient, the visit, the field, the passage and its correction.
AS_THE_NOTE_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    # A temperature of 38.4 called a low-grade fever, in the one examination line of a visit whose
    # subjective calls the fever continuous, whose assessment is an acute undifferentiated febrile
    # illness, whose plan tests for malaria and whose planned summary opens "Febrile". A low-grade
    # fever is under 38, and the same sentence calls every observation normal while that one is
    # not. Six statements of a plain fever against one of a low-grade one.
    "PT000033": ((12, "objective",
                  "All observations within normal limits apart from low\u2011grade fever.",
                  "All observations within normal limits apart from the fever."),),
    # The other way round: a low-grade fever named in the examination, in the planned summary and
    # in the planned highlights, with a temperature of 37.4 that is neither a fever nor the
    # unremarkable range -- the corpus puts a low-grade fever at 37.6 to 37.9, and this patient's
    # pneumonia reviews either side of this one read 37.6 and 37.9.
    # A severe chickenpox urgently referred on the same day as the admission at visit 11, which
    # records a urinary sepsis and never mentions the rash. The sepsis stays as the cause of the
    # confusion; the rash is written in as the state he arrived in.
    "PT000289": ((5, "objective", "temperature 37.4\u00b0C", "temperature 37.7\u00b0C"),
                 (11, "hospital_course_narrative",
                  "drowsiness of 3\u202fdays\u2019 duration.",
                  "drowsiness of 3\u202fdays\u2019 duration, on a crusting chickenpox rash of "
                  "ten days\u2019 standing."),),
    # Seven examinations that call the patient afebrile in the same breath as the febrile
    # temperature they state. The figure is the measurement and the word is the gloss on it, so the
    # word is the side that moves.
    "PT000109": ((1, "objective", "the child is afebrile with a temperature of 38.6\u00b0C",
                  "the child is febrile with a temperature of 38.6\u00b0C"),),
    "PT000128": ((1, "objective", "is afebrile apart from the measured temperature",
                  "is febrile at the measured temperature"),),
    "PT000252": ((12, "objective",
                  "the child is afebrile but has a temperature of 38.5\u202f\u00b0C",
                  "the child is febrile, with a temperature of 38.5\u202f\u00b0C"),
                 (12, "assessment", "stable apart from a low\u2011grade fever.",
                  "stable apart from the fever."),),
    "EV000020": ((2, "objective", "appeared afebrile aside from the measured temperature",
                  "appeared febrile at the measured temperature"),),
    "EV000024": ((2, "objective",
                  "the child is afebrile to a mild degree with a temperature of 38.0\u202f\u00b0C",
                  "the child is mildly febrile, with a temperature of 38.0\u202f\u00b0C"),),
    "EV000176": ((2, "objective", "Nneka was afebrile at 38.1\u202f\u00b0C",
                  "Nneka was febrile at 38.1\u202f\u00b0C"),),
    # Four outpatient examinations that deny the fever their own arrival observations record. The
    # first states 39.3 two clauses earlier and its assessment opens "She is febrile (39.3 °C)".
    "EV000043": ((1, "objective",
                  "Examination: No fever on auscultation, no costovertebral angle tenderness. "
                  "Afebrile appearance, suprapubic tenderness present.",
                  "Examination: febrile and flushed, no costovertebral angle tenderness, "
                  "suprapubic tenderness present."),),
    "PT000500": ((11, "objective", "No fever, no flank pain, no vaginal symptoms.",
                  "Febrile at 38.2\u202f\u00b0C, no flank pain, no vaginal symptoms."),),
    "PT000882": ((1, "objective", "No fever documented on examination.",
                  "Fever of 38.0\u202f\u00b0C documented on examination."),),
    # The fourth also calls 38.5 low-grade, which the corpus puts at 37.6 to 37.9, and its own plan
    # makes a fever above 38.5 the red flag to return on.
    "EV000129": ((1, "objective", "No fever documented at the time of exam.",
                  "Fever of 38.5\u202f\u00b0C documented at the time of exam."),
                 (1, "assessment", "moderate symptoms and low\u2011grade fever",
                  "moderate symptoms and fever"),),
    # A woman whose record holds an infant before it holds a delivery. The emergency visit two
    # months ago asks when she can care for her baby and is told to keep breastfeeding; the
    # admission the next day is discharged "able to care for infant while breastfeeding"; and the
    # postpartum check five weeks later dates the delivery three weeks before itself, which is
    # after both of them. The infant is asserted on both sides of the admission and the interval
    # only once, so the interval is the side that is wrong: the check becomes the seven-week one
    # its own date makes it, and its uterus is where a uterus is at seven weeks. The two visits
    # either side then say what they never said -- that she was two weeks delivered, that the
    # ward admission began the day after the emergency department sent her home, and that the
    # treatment she left on is the one she is still taking at the visits that follow.
    "PT000335": ((3, "subjective", "reports feeling well three weeks after delivery.",
                  "reports feeling well seven weeks after delivery."),
                 (3, "subjective", "any increase in asthma symptoms.",
                  "any increase in asthma symptoms, and she is in the second month of her "
                  "anti\u2011tuberculosis treatment, taking it each morning with pyridoxine, "
                  "with no jaundice, vomiting or change in her vision."),
                 (3, "objective",
                  "Abdomen: uterus firm, mid\u2011line, approximately 2\u202fcm below the "
                  "umbilicus, consistent with normal involution.",
                  "Abdomen: soft and non\u2011tender, the uterus no longer palpable "
                  "abdominally, involution complete."),
                 (3, "assessment",
                  "Uncomplicated postpartum recovery at three weeks with well\u2011established "
                  "exclusive breastfeeding.",
                  "Uncomplicated postpartum recovery at seven weeks with well\u2011established "
                  "exclusive breastfeeding, on anti\u2011tuberculosis treatment."),
                 (3, "plan",
                  "2. Continue oral ferrous sulphate 200\u202fmg with folic acid once daily for "
                  "a total of three months; reinforce adherence.",
                  "2. Continue oral ferrous sulphate 200\u202fmg with folic acid once daily for "
                  "a total of three months, and the fixed\u2011dose anti\u2011tuberculosis "
                  "regimen with pyridoxine, which is compatible with breastfeeding; reinforce "
                  "adherence to both."),
                 (3, "plan", "6. Schedule routine postpartum review in six weeks.",
                  "6. Review at the tuberculosis clinic in four weeks, and sooner if any "
                  "postpartum concern arises."),
                 (1, "subjective",
                  "Face\u2011to\u2011face review in primary care (7 days post\u2011ED): "
                  "patient stated that symptoms were largely controlled;",
                  "Face\u2011to\u2011face review in primary care (7 days post\u2011ED, the day "
                  "after she came home from the ward where she had been admitted overnight with "
                  "a tuberculous pleural effusion): patient stated that the wheeze was largely "
                  "controlled;"),
                 (1, "assessment",
                  "No evidence of complications, and breastfeeding remains uninterrupted.",
                  "The admission the following day with a tuberculous pleural effusion accounts "
                  "for the breathlessness that outlasted the wheeze; no complication of the "
                  "asthma itself, and breastfeeding remains uninterrupted."),
                 (2, "hospital_course_narrative",
                  "Onyinye Chukwuka presented with a four\u2011week history of dry cough, "
                  "right\u2011sided chest heaviness, evening fevers and exertional dyspnoea.",
                  "Onyinye Chukwuka, two weeks after an uncomplicated delivery and "
                  "breastfeeding, presented with a four\u2011week history of dry cough, "
                  "right\u2011sided chest heaviness, evening fevers and exertional dyspnoea, "
                  "having been treated in the emergency department the previous day for what "
                  "was taken there to be an exacerbation of her asthma."),
                 (2, "hospital_course_narrative",
                  "On arrival (Day\u202f1, 06:00) her vitals were BP 120/76\u202fmmHg, PR "
                  "85\u202fbpm,",
                  "On arrival (Day\u202f1, 06:00) her vitals were BP 112/70\u202fmmHg, PR "
                  "98\u202fbpm,"),
                 (2, "hospital_course_narrative",
                  "Observations on admission: BP 120/76\u202fmmHg, PR 85\u202fbpm,",
                  "Observations on admission: BP 112/70\u202fmmHg, PR 98\u202fbpm,"),
                 (2, "hospital_course_narrative",
                  "with creatinine falling from 0.63\u202fmg/dL on admission to "
                  "0.8\u202fmg/dL by Day\u202f5",
                  "with creatinine moving from 0.60\u202fmg/dL on admission to "
                  "0.83\u202fmg/dL by Day\u202f5, inside the reference range throughout"),
                 (2, "post_discharge_plan",
                  "Continue fixed\u2011dose anti\u2011TB regimen for 6 months with pyridoxine, "
                  "repeat chest X\u2011ray at 2 months,",
                  "Continue the fixed\u2011dose anti\u2011TB regimen for 6 months with "
                  "pyridoxine, which is compatible with breastfeeding, and the beclometasone "
                  "controller and salbutamol reliever started in the emergency department, with "
                  "a repeat chest X\u2011ray at 2 months,"),
                 (4, "subjective", "Mood is low but she denies suicidal ideation.",
                  "Mood is low but she denies suicidal ideation. She is breastfeeding a "
                  "ten\u2011week\u2011old infant and is in the third month of "
                  "anti\u2011tuberculosis treatment."),
                 (4, "plan",
                  "monitor for sedation or anticholinergic side effects.",
                  "monitor for sedation or anticholinergic side effects. The dose is low enough "
                  "to be compatible with breastfeeding, and she has been asked to watch the "
                  "infant for drowsiness or poor feeding.")),
    # A five-night Parkinson's admission whose narrative reads a sicker man than its own panels
    # record -- leukocytosis, hyponatraemia, hypokalaemia and hypoglycaemia, none of which was
    # measured -- and quotes a statin and liver enzymes the visit neither prescribes nor runs. The
    # figures come to the panels, and the panels keep the one abnormality they agree on: an
    # anaemia and a mild renal impairment settling over the stay. The blood pressure of 87/53 is
    # the illness itself, so the note now says why a man with longstanding hypertension arrives
    # on no tablet for it.
    "PT000715": ((1, "hospital_course_narrative",
                  "Background: dyslipidaemia; the statin continues and liver enzymes are checked "
                  "with it. Obesity; the weight and the waist were measured again and the trend "
                  "discussed.",
                  "Background: dyslipidaemia and obesity, neither on drug treatment; the weight "
                  "was recorded again at 95\u202fkg and the trend discussed."),
                 (1, "hospital_course_narrative",
                  "man with longstanding hypertension, type 2 diabetes, dyslipidaemia and "
                  "obesity, was admitted",
                  "man with longstanding hypertension and type 2 diabetes, both held on diet "
                  "since his pressures began to fall with the autonomic features of this "
                  "illness, and with dyslipidaemia and obesity, was admitted"),
                 (1, "hospital_course_narrative",
                  "Initial labs showed anaemia, leukocytosis, hyponatraemia, hypokalaemia, "
                  "acute\u2011on\u2011chronic renal impairment and hypoglycaemia.",
                  "Initial labs showed an anaemia of 10.3\u202fg/dL and an "
                  "acute\u2011on\u2011chronic renal impairment -- creatinine "
                  "105\u202f\xb5mol/L, urea 11\u202fmmol/L, eGFR "
                  "63\u202fmL/min/1.73m2 -- with the sodium, potassium, white\u2011cell count "
                  "and glucose all within range."),
                 (1, "hospital_course_narrative",
                  "Repeat electrolytes on Day\u202f2 showed modest correction of sodium "
                  "(133\u202fmmol/L) and potassium (3.4\u202fmmol/L) and rising glucose "
                  "(5.2\u202fmmol/L).",
                  "Repeat electrolytes on Day\u202f2 held the sodium at 138\u202fmmol/L and the "
                  "potassium at 5.1\u202fmmol/L, with a random glucose of 7.8\u202fmmol/L."),
                 (1, "hospital_course_narrative",
                  "Blood pressure stabilised at 115/72\u202fmmHg, and white\u2011cell count "
                  "fell to 13.0\u202f\xd710\u2079/L.",
                  "Blood pressure stabilised at 115/72\u202fmmHg, and the creatinine came down "
                  "to 88\u202f\xb5mol/L with an eGFR of 79\u202fmL/min/1.73m2."),
                 (1, "hospital_course_narrative",
                  "Full blood count repeated \u2013 haemoglobin rose to 10.3\u202fg/dL and "
                  "white\u2011cell count to 12.0\u202f\xd710\u2079/L. Electrolytes normalised "
                  "(Na\u207a 135\u202fmmol/L, K\u207a 3.6\u202fmmol/L) and creatinine fell to "
                  "120\u202f\xb5mol/L.",
                  "Full blood count repeated \u2013 haemoglobin 9.9\u202fg/dL after "
                  "rehydration, white\u2011cell count 5.8\u202f\xd710\u2079/L. The sodium was "
                  "140\u202fmmol/L, the potassium 5.1\u202fmmol/L and the urea down to "
                  "6\u202fmmol/L."),
                 (1, "hospital_course_narrative",
                  "Day\u202f4: Haematology continued to improve (Hb 11.1\u202fg/dL, WCC "
                  "8.5\u202f\xd710\u2079/L). Renal function returned to baseline (creatinine "
                  "110\u202f\xb5mol/L).",
                  "Day\u202f4: Renal function continued to recover (creatinine "
                  "88\u202f\xb5mol/L, eGFR 79\u202fmL/min/1.73m2, urea 6\u202fmmol/L)."),
                 (1, "hospital_course_narrative",
                  "normal electrolytes, and satisfactory fluid balance.",
                  "a pre\u2011discharge haemoglobin of 11.1\u202fg/dL, a creatinine of "
                  "82\u202f\xb5mol/L with an eGFR of 85\u202fmL/min/1.73m2, and satisfactory "
                  "fluid balance."),
                 # A dementia diagnosed four months after a severe Parkinson's admission, read as
                 # a second neurodegenerative disease. A man does not acquire two of them at once:
                 # the cognitive decline is the one he already has, and the forgetfulness is dated
                 # after the movement disorder so that it reads as what it is.
                 (2, "subjective",
                  "progressive forgetfulness over the past two years.",
                  "progressive forgetfulness over the past year, on top of the tremor and "
                  "stiffness he has had for several years."),
                 (2, "objective",
                  "Head CT shows generalised atrophy with medial temporal lobe volume loss "
                  "consistent with Alzheimer\u2019s disease.",
                  "Head CT shows generalised cortical atrophy with no infarcts and no "
                  "disproportionate medial temporal loss."),
                 (2, "assessment",
                  "Mild Alzheimer\u2019s disease dementia (G30.9).",
                  "Mild dementia in Parkinson\u2019s disease (F02.80), on a movement disorder "
                  "present for several years before it."),
                 (2, "assessment",
                  "(thyroid dysfunction, B12 deficiency, HIV, depression, syphilis) have been "
                  "excluded by recent investigations.",
                  "(thyroid dysfunction, B12 deficiency, HIV and poor glycaemic control) have "
                  "been excluded by recent investigations, and the head CT shows no vascular or "
                  "structural cause."),
                 (2, "plan",
                  "head CT have already been performed to rule out reversible causes and to "
                  "support the diagnosis.",
                  "head CT have already been performed to rule out reversible causes and to "
                  "exclude a vascular or structural cause."),
                 (2, "plan",
                  "plan to increase to 10 mg after four weeks if tolerated.",
                  "plan to increase to 10 mg after four weeks if tolerated. Levodopa/carbidopa "
                  "100 mg three times daily continues unchanged; antipsychotics and "
                  "anticholinergics are to be avoided, as either would worsen the movement "
                  "disorder and the confusion together.")),
    # Silicosis needs ten to thirty years of silica and shows up long after it, which is why the
    # corpus can put it on a man who no longer quarries -- "since his earlier work as a quarry and
    # stone-crushing labourer", as PT000140's own note has it. Five records state the exposure in
    # the present instead, on a bank supervisor, a pharmacist, a motorcycle taxi rider and two
    # retired civil servants. The disease stays, and the quarry goes where it belongs: before the
    # work they do now.
    "PT000089": ((4, "objective", "Craig is afebrile at 38.4\u202f\u00b0C",
                  "Craig is febrile at 38.4\u202f\u00b0C"),
                 (10, "subjective",
                  "following many years of quarrying and stone\u2011crushing work without "
                  "respiratory protection.",
                  "following the years he spent quarrying and crushing stone without respiratory "
                  "protection, before he trained as an electrician."),),
    "EV000116": ((19, "subjective",
                  "following several years of quarrying and stone\u2011crushing work without "
                  "respiratory protection.",
                  "following the years he spent quarrying and crushing stone without respiratory "
                  "protection, before he took work at the clinic."),),
    "PT000138": ((14, "subjective",
                  "He recalls many years of quarry work and stone\u2011crushing without "
                  "respiratory protection and wonders if this exposure is the cause.",
                  "He recalls the years of quarry work and stone\u2011crushing before the bank, "
                  "without respiratory protection, and wonders if that exposure is the cause."),
                 (13, "subjective",
                  "He relates a long history of quarrying and stone\u2011crushing work without "
                  "respiratory protection.",
                  "He relates it to the years he spent quarrying and crushing stone without "
                  "respiratory protection, before he took work at the bank."),),
    "PT000141": ((4, "subjective",
                  "She relates this to many years of quarrying and stone\u2011crushing work "
                  "performed without a respirator.",
                  "She relates this to the years she spent quarrying and crushing stone without a "
                  "respirator, before she trained as a pharmacist."),),
    "PT000310": ((14, "subjective",
                  "for the past six months after years of quarrying and stone\u2011crushing "
                  "without respiratory protection.",
                  "for the past six months, after the years he spent crushing stone without "
                  "respiratory protection before he took up riding."),),
    "EV000088": ((12, "subjective",
                  "She relates these symptoms to decades of quarrying and stone\u2011crushing "
                  "work performed without respiratory protection.",
                  "She relates these symptoms to the years she spent quarrying and crushing stone "
                  "without respiratory protection, before she joined the civil service."),),
    # An irritant hand dermatitis blamed on engine oils and solvents in three records whose work
    # involves neither: an accountant, a woman who bakes injera to sell, and a bank manager who no
    # longer works at all. The pattern -- worse on working days, better on the days off -- is the
    # diagnosis, and it survives being told about the hands it actually happens to.
    "PT000017": ((4, "subjective",
                  "He notes that the symptoms worsen on work days when he is handling engine oils "
                  "and solvents and improve on his days off.",
                  "He notes that the symptoms worsen on the days he spends counting stock in the "
                  "firm's workshop store, with his hands in engine oils and solvents, and improve "
                  "on his days off."),),
    "PT000090": ((3, "subjective",
                  "The lesions worsen on the days she works with engine oils and solvents and "
                  "improve on her days off.",
                  "The lesions worsen on the days she bakes injera, oiling the mitad and washing "
                  "up afterwards, and improve on the days she does not."),
                 (3, "assessment",
                  "The pattern remains classic for irritant dermatitis secondary to repeated "
                  "exposure to oil and solvent irritants.",
                  "The pattern remains classic for irritant dermatitis secondary to repeated "
                  "exposure to cooking oil, heat and detergents."),),
    "PT001453": ((1, "assessment",
                  "Occupational irritant contact dermatitis of the hands, moderate severity.",
                  "Irritant contact dermatitis of the hands, moderate severity."),
                 (1, "subjective",
                  "She reports that the irritation worsens during the work week when she is "
                  "handling engine oils and solvents and improves on her days off.",
                  "She reports that the irritation worsens on the days she cleans the house with "
                  "bleach and detergent, and settles when she keeps her hands out of water."),
                 (1, "assessment",
                  "Chronic hand dermatitis with clear work\u2011related aggravation from oils and "
                  "solvents;",
                  "Chronic hand dermatitis aggravated by household cleaning agents;"),),
    # Two admissions a month apart for the same influenza, each written as a fresh infection with
    # the same two days of abrupt fever, the same observations and the same antiviral. A woman of
    # sixty-nine does not catch influenza twice in four weeks; what comes back is the pneumonia
    # after it, which is what the second admission's own discharge diagnosis calls it. So the
    # second reads as the relapse it is, and the oseltamivir goes with the influenza that is four
    # weeks behind her. Its narrative also quotes a haemoglobin of 16.1 where its own count reads
    # 12.8.
    "PT001318": ((2, "hospital_course_narrative",
                  "She presented with abrupt high fever, dry cough, sore throat and myalgia for "
                  "2\u202fdays.",
                  "She had not fully recovered since that discharge, and presented with fever, a "
                  "worsening cough and breathlessness over 2\u202fdays."),
                 (2, "hospital_course_narrative", "normal (Hb 16.1\u202fg/dL", "normal (Hb "
                  "12.8\u202fg/dL"),
                 (2, "hospital_course_narrative",
                  "Started on oral oseltamivir 75\u202fmg bid and IV ceftriaxone 2\u202fg od",
                  "Started on IV ceftriaxone 2\u202fg od"),
                 (2, "post_discharge_plan",
                  "1. Oseltamivir 75 mg oral twice daily for a total of 5 days (continue if any "
                  "days remain). 2. Ceftriaxone 2 g intravenous once daily for a total of 7 days "
                  "(complete inpatient course).",
                  "1. Ceftriaxone 2 g intravenous once daily for a total of 7 days (complete "
                  "inpatient course). No further antiviral: the influenza itself is four weeks "
                  "behind her."),
                 (2, "post_discharge_plan",
                  "Complete full course of antivirals; no further antibiotics needed after IV "
                  "course.",
                  "No further antibiotics are needed after the intravenous course."),
                 (2, "admission_diagnosis", "Influenza complicated by secondary pneumonia",
                  "Relapsed pneumonia after influenza")),
    # A commercial driver of forty-five written as a university student in a hostel, and weighed at
    # fifty-five kilograms where his own observations record sixty-two.
    "PT000965": ((1, "subjective", "a 45-year-old male university student",
                  "a 45-year-old commercial driver"),
                 (1, "subjective", "weight 55.0\u202fkg", "weight 62.3\u202fkg"),
                 (1, "objective", "weight 55.0\u202fkg", "weight 62.3\u202fkg"),
                 (1, "plan", "Educate the patient and his hostel mates on choking",
                  "Educate the patient and the drivers he shares the motor park with on choking")),
    # A man of sixty-six called a breastfeeding mother in his own note, with his analgesia chosen
    # for a nursing infant and his breastfeeding status listed among the red flags of a thunderclap
    # headache. He has no infant and no record of one.
    "PT001073": ((1, "subjective",
                  "Jacob Ntsihlele, a 66-year-old breastfeeding mother, presents",
                  "Jacob Ntsihlele, a 66-year-old man, presents"),
                 (1, "subjective",
                  "He reports using a traditional herbal decoction for headaches but is concerned "
                  "about medication safety while breastfeeding.",
                  "He reports using a traditional herbal decoction for headaches, and says this "
                  "one is not like those."),
                 (1, "assessment",
                  "(thunderclap onset, meningism, breastfeeding status)",
                  "(thunderclap onset, meningism)"),
                 (1, "assessment",
                  "2. Breastfeeding \u2013 requires reassurance regarding analgesic safety. 3. Low "
                  "health literacy",
                  "2. Low health literacy"),
                 (1, "plan", "for 3\u202fdays (safe in breastfeeding).",
                  "for 3\u202fdays, with the care his age calls for.")),
    # A retired civil servant of sixty-two, nursing an infant through two malaria admissions three
    # years apart, on a record whose header says she has never been pregnant. The age and the
    # header agree, so the infant goes.
    "EV000414": ((1, "subjective",
                  "Neema Mwakasege, 59-year-old female, currently breastfeeding, presents",
                  "Neema Mwakasege, 59-year-old female, presents"),
                 (2, "subjective",
                  " She is currently breastfeeding and worries about the effect of the illness on "
                  "her infant.", ""),
                 (2, "plan",
                  "in 3 days for repeat labs and review of infant feeding safety.",
                  "in 3 days for repeat labs and review of her recovery.")),
    # A subsistence farmer of seventy-eight, breastfeeding an infant, in a note about a diarrhoeal
    # illness. The sentence is the whole of the claim and the record holds no infant.
    "PT001067": ((1, "subjective", " He is currently breastfeeding his infant.", ""),),
    # A man's oral thrush managed as an infant's: feeding bottles to sterilise and a partner's
    # nipples to treat.
    "PT000144": ((12, "plan",
                  "sterilise feeding bottles and any oral care devices, and avoid sugary drinks. "
                  "If breastfeeding, advise partner to treat possible nipple thrush.",
                  "sterilise any oral care devices, and avoid sugary drinks."),),
    # A child's examination form on an adult: the two notes that record a mid-upper arm and a head
    # circumference as not taken.
    "PT000479": ((16, "objective", " MUAC and head circumference not recorded.", ""),),
    # A large ventricular septal defect in a woman of eighteen, managed as an infant's: frequent
    # high-calorie feeds, RSV prophylaxis for an infant feeding context, and a red flag of feeding
    # less than half her usual. Her own note has her breathless on exertion and losing weight
    # despite eating well, and what a defect this size needs at her age is a surgical review and
    # cover against endocarditis.
    "PT000369": ((2, "plan",
                  "3. Nutrition: advise high\u2011calorie, frequent feeds; monitor intake and "
                  "weight weekly.",
                  "3. Nutrition: advise a high\u2011calorie diet with frequent meals; monitor "
                  "intake and weight weekly."),
                 (2, "plan",
                  "5. Preventive care: ensure up\u2011to\u2011date immunisations, consider RSV "
                  "prophylaxis given infant feeding context.",
                  "5. Preventive care: ensure her influenza and pneumococcal vaccinations are up "
                  "to date, and counsel her on endocarditis cover before any dental work."),
                 (2, "plan",
                  "return sooner if worsening tachypnoea, feeding less than half of usual, new "
                  "cyanosis, fever, or rapid weight loss.",
                  "return sooner if worsening breathlessness, new cyanosis, fever, or rapid "
                  "weight loss.")),
    # The corpus's only note that opens on the same sentence twice, and a discharge plan counselling
    # a man towards riding a motorcycle taxi again on the day he first stood with a walker. His
    # cerebral palsy is on file from four years back and two visits before this one record the
    # contractures that took his ambulation, so the work is what gives.
    "PT000117": ((30, "hospital_course_narrative", "4 weeks ago Moses was brought in as an emergency with Hypertensive emergency, and that admission is the background to this consultation. 4 weeks ago Moses was brought in as an emergency with Hypertensive emergency, and that admission is the background to this consultation. ",
                  "4 weeks ago Moses was brought in as an emergency with Hypertensive emergency, and that admission is the background to this consultation. "),
                 (30, "post_discharge_plan",
                  "Vocational counselling for safe return to boda\u2011boda driving.",
                  "Vocational counselling about work he can manage seated, now that riding is no "
                  "longer safe for him.")),
    # A chat's standing question -- a colorectal cancer screening query the record genuinely holds,
    # with a positive faecal test and a colonoscopy already arranged -- written into the emergency
    # that brought her in anuric and confused, as a worry she voiced and a problem to be assessed
    # beside her hyperkalaemia. The thread stays where the record keeps it; this visit is a kidney.
    "PT000143": ((16, "subjective",
                  "She denies flank pain and is worried about possible colorectal cancer "
                  "symptoms.",
                  "She denies flank pain."),
                 (16, "assessment",
                  "superimposed on chronic obstructive pulmonary disease and a current query "
                  "regarding colorectal cancer symptoms.",
                  "superimposed on chronic obstructive pulmonary disease and chronic kidney "
                  "disease."),
                 (16, "plan",
                  "A separate outpatient appointment will be made to evaluate her colorectal "
                  "cancer concerns.",
                  "The colonoscopy already arranged for her waits until she is through this "
                  "admission.")),
    # A schoolboy's life written on a school administrator of fifty-three: escorted by his mother,
    # his attendance falling, peers and teachers persecuting him, an illness called early-onset.
    # The header says otherwise three times over -- his age, his job, and the friend who speaks for
    # him in the chat, which is not how a child's care is reported -- and schizophrenia at
    # fifty-two is late-onset, not early. So the illness, the drug and the two visits stay, and the
    # life they are written on becomes his: the school is where he works, and a relative of the
    # household he lives in brings him.
    "PT001434": ((1, "subjective",
                  "Johan was escorted to the clinic by his mother. The mother reports that",
                  "Johan was escorted to the clinic by a relative he lives with. The relative "
                  "reports that"),
                 (1, "subjective",
                  "and his school attendance has fallen markedly.",
                  "and he has stopped going in to the school where he works."),
                 (1, "subjective", "The mother is concerned about Johan's safety",
                  "The relative is concerned about Johan's safety"),
                 (1, "assessment", "(social withdrawal, reduced school performance)",
                  "(social withdrawal, no longer going in to work)"),
                 (1, "plan", "school liaison for academic support",
                  "liaison with his employer about a graded return to work"),
                 (2, "subjective", "Mother reports that over the past three weeks",
                  "The relative reports that over the past three weeks"),
                 (2, "subjective",
                  "persecutory beliefs that peers and teachers intend to harm his.",
                  "persecutory beliefs that colleagues at the school intend to harm him."),
                 (2, "subjective",
                  "Mother also reports hearing voices commenting on Johan's actions.",
                  "He also describes voices commenting on his own actions."),
                 (2, "subjective",
                  "a recent decline in school performance. Mother is anxious",
                  "three weeks away from work. The relative is anxious"),
                 (2, "assessment", "Schizophrenia, early\u2011onset, moderate severity",
                  "Schizophrenia, moderate severity"),
                 (2, "plan", "Counsel mother on medication adherence",
                  "Counsel Johan and the relative who brings him on medication adherence")),
    # A silicosis a civil engineer acquired quarrying and crushing stone, in a record whose own
    # header has him on building sites -- that is where he lost a leg to a crush injury -- and a
    # second severe pyelonephritis a month after the first, admitted as though it were the first,
    # with the renal ultrasound its own planned summary promises never arranged.
    "PT000435": ((6, "subjective",
                  "years of quarrying and stone\u2011crushing work without a respirator.",
                  "years on building sites where concrete and stone were cut and crushed without "
                  "a respirator."),
                 (16, "hospital_course_narrative",
                  "was admitted with a one\u2011day history",
                  "was readmitted a month after his last pyelonephritis with a one\u2011day "
                  "history"),
                 # The `was` is written so that applying it removes it: a row whose replacement
                 # still holds its own anchor appends again on every run.
                 (16, "post_discharge_plan",
                  "vomiting or visible blood in urine.",
                  "vomiting or visible blood in the urine.\n6. Renal tract ultrasound within the "
                  "week, this being his second pyelonephritis in a month, and urology review if "
                  "it shows an obstruction or a stone.")),
    # The three gastritis reviews that reason from a negative stool antigen the record's bleeding
    # ulcers either side of them contradict, and the last bleed, which promises an eradication
    # course for the third time and orders nothing. The course is given there, which is what makes
    # the negative antigen a month later mean anything. The same visit would transfuse at a
    # haemoglobin of three and check it three-hourly; seven is the threshold its five siblings use.
    "PT000053": ((8, "assessment", "The negative Helicobacter pylori stool antigen makes H.",
                  "The positive Helicobacter pylori stool antigen makes H."),
                 (8, "assessment", "pylori infection unlikely.", "pylori the likely cause."),
                 (8, "plan",
                  "I have ordered a Helicobacter pylori stool antigen test to confirm the current "
                  "negative result.",
                  "I have ordered a Helicobacter pylori stool antigen test to confirm the positive "
                  "result, and eradication is to follow once his bleeding has settled."),
                 (16, "assessment", "pylori stool antigen is negative, making active H.",
                  "pylori stool antigen is positive, and untreated, making active H."),
                 (16, "assessment", "pylori infection unlikely.", "pylori infection likely."),
                 (18, "objective", "A stool sample tested negative for Helicobacter pylori "
                  "antigen.",
                  "A stool sample tested positive for Helicobacter pylori antigen."),
                 (18, "assessment",
                  "pylori stool antigen test is negative, making infection an unlikely driver of "
                  "the current inflammation.",
                  "pylori stool antigen test is positive, which is the likely driver of the "
                  "current inflammation."),
                 (22, "plan",
                  "Monitor haemoglobin q3\u202fh; transfuse packed red cells if haemoglobin falls "
                  "<3\u202fg/dL.",
                  "Monitor haemoglobin q12\u202fh; transfuse packed red cells if haemoglobin "
                  "falls <7\u202fg/dL."),
                 (24, "plan",
                  "After stabilisation a standard H. pylori eradication regimen comprising "
                  "amoxicillin, clarithromycin and a proton\u2011pump inhibitor will be started.",
                  "After stabilisation the standard H. pylori eradication regimen -- amoxicillin, "
                  "clarithromycin and a proton\u2011pump inhibitor for fourteen days -- is "
                  "started, promised at two earlier bleeds and not given either time, which is "
                  "the likeliest reason this is his sixth.")),
    # The plan that recites those four drugs.
    "PT001292": ((1, "plan",
                  "Continue chronic medications: clopidogrel 75\u202fmg PO daily, atorvastatin "
                  "40\u202fmg PO daily, amlodipine 5\u202fmg PO daily, baclofen 10\u202fmg PO "
                  "TID, metformin 1000\u202fmg PO BID.",
                  "Continue her amlodipine 5\u202fmg PO daily."),),
    # A man whose record carries a lower-limb amputation after diabetic foot sepsis, and whose
    # visits never say when it happened: his first visit records intact sensation and palpable
    # pulses in both feet, and five months after the clinic last saw him he is admitted with his
    # contractures, then turns up ten weeks later with a fitted prosthesis rubbing. The corpus
    # carries an amputation as history on thirty-odd other records rather than as an operation of
    # its own, so this one is dated in the admission that follows the gap it happened in. The same
    # narrative also quotes two creatinines its panels put three and eleven higher, and calls a
    # haemoglobin of eight normal twice.
    "PT000330": ((12, "hospital_course_narrative",
                  "Day 1 (Admission): Okon presented with worsening leg stiffness",
                  "Background: a below-knee amputation at the district hospital four months ago "
                  "for diabetic foot sepsis, the stump healed and a prosthesis awaited.\n"
                  "Day 1 (Admission): Okon presented with worsening leg stiffness"),
                 (12, "hospital_course_narrative",
                  "creatinine fell to 122\u202f\u00b5mol/L",
                  "creatinine fell to 125\u202f\u00b5mol/L"),
                 (12, "hospital_course_narrative",
                  "Labs within reference (Hb\u202f8.1\u202fg/dL, WCC\u202f8.9\u202f\u00d710\u2079/L, "
                  "Na\u207a\u202f138\u202fmmol/L, K\u207a\u202f4.0\u202fmmol/L, "
                  "Creatinine\u202f122\u202f\u00b5mol/L",
                  "Labs improving, his anaemia unchanged (Hb\u202f8.1\u202fg/dL, "
                  "WCC\u202f8.9\u202f\u00d710\u2079/L, Na\u207a\u202f138\u202fmmol/L, "
                  "K\u207a\u202f4.0\u202fmmol/L, Creatinine\u202f133\u202f\u00b5mol/L"),
                 (12, "hospital_course_narrative",
                  "labs normal (Hb\u202f8.1\u202fg/dL, WCC\u202f8.9\u202f\u00d710\u2079/L",
                  "his anaemia unchanged (Hb\u202f8.0\u202fg/dL, WCC\u202f8.0\u202f\u00d710\u2079/L"),
                 (12, "post_discharge_plan", "review orthotics in 2 weeks",
                  "review the prosthetic fitting in 2 weeks")),
    # A kidney failure found six months after a normal renal panel, and a note that accounts for it
    # by the hypertension diagnosed at that same normal visit: hypertensive nephrosclerosis takes
    # years, and a woman of twenty-three losing her filtration in months has a glomerulonephritis
    # whose first sign was the blood pressure. The note also calls her creatinine stable against
    # prior values that were normal, grades a filtration rate of ten as mild, writes the code of
    # the stage above the one it names, and plans to look again in three months for a decline that
    # has already happened.
    "PT000209": ((2, "assessment",
                  "stage\u202f5 (N18.3), secondary to essential hypertension (I10). The reduced "
                  "eGFR (10\u202fmL/min/1.73\u202fm\u00b2) and mild proteinuria (1+ on dipstick) "
                  "confirm progression from previously undiagnosed renal impairment.",
                  "stage\u202f5 (N18.5), with essential hypertension (I10). The reduced eGFR "
                  "(10\u202fmL/min/1.73\u202fm\u00b2) and proteinuria (1+ on dipstick), six "
                  "months after a normal renal panel, are a rapid loss of function and not the "
                  "slow course hypertensive damage takes."),
                 (2, "assessment",
                  "1. Hypertensive nephropathy (most likely given the history and imaging).",
                  "1. A rapidly progressive glomerulonephritis (most likely: the function went "
                  "over months, and her blood pressure rose with it rather than years before "
                  "it)."),
                 (2, "assessment",
                  "unlikely as creatinine is stable compared with prior values and there is no "
                  "recent nephrotoxic exposure.",
                  "possible on top of it, though there has been no nephrotoxic exposure and no "
                  "fall in urine output."),
                 (2, "assessment",
                  "ratio in 3\u202fmonths to assess trajectory; a rapid decline would prompt "
                  "escalation of antihypertensive regimen and possible referral for renal "
                  "replacement planning.",
                  "ratio at two weeks rather than three months, given how fast the function has "
                  "gone; nephrology to decide on biopsy and on renal replacement planning."),
                 (2, "assessment",
                  "Overall severity is mild, but blood pressure remains above target",
                  "She is not acutely unwell, but her blood pressure remains above target"),
                 (2, "plan", "and urinalysis in 3\u202fmonths", "and urinalysis in 2\u202fweeks")),
    # A background line three visits into a kidney failure, calling the disease stage 4 and giving
    # a filtration rate of 55 for it. The record's panels either side of this visit report 12 and
    # every diagnosis from four visits earlier codes stage 5, so both halves come to the record.
    # `let_the_kidney_be_staged_once` passes this note over by design: a note arguing a stage from
    # a figure is corrected against the record's own figures, not by raising the word.
    "PT000054": ((11, "subjective", "stage 4 chronic kidney disease",
                  "stage 5 chronic kidney disease"),
                 (11, "objective", "CKD stage 4 with eGFR ~55 mL/min/1.73m\u00b2",
                  "CKD stage 5 with eGFR ~12 mL/min/1.73m\u00b2"),
                 (11, "assessment", "chronic kidney disease stage 4",
                  "chronic kidney disease stage 5")),
    "EV000096": (
(1, "hospital_course_narrative",
                  "Electrolytes normalised (Na 31, K 3.5)",
                  "Electrolytes normalised (Na 135, K 3.5)"),
                 (1, "hospital_course_narrative",
                  "haemoglobin falling from 180\u202fg/L to 50\u202fg/L as intravascular volume re\u2011equilibrated",
                  "haemoglobin unchanged at 18.6 g/dL across both counts"),
                 (1, "hospital_course_narrative",
                  "gaining weight (now 7.4\u202fkg)",
                  "gaining weight (now 4.5\u202fkg)"),
                 (1, "hospital_course_narrative",
                  "moving independently, weight 7\u202fkg",
                  "moving all four limbs, weight 4.5\u202fkg"),
                 ),
    "PT001197": ((1, "assessment",
                  "bifrontal contusions on a background of obesity (BMI\u202f\u2248\u202f34\u202fkg/m\xb2).",
                  "bifrontal contusions."),),
    "PT000056": ((26, "daily_notes",
                  "Blood cultures grew Gram-positive bacilli; sensitivities returned",
                  "Blood cultures grew Gram-negative bacilli; sensitivities returned"),
                 (26, "assessment",
                  "Septic shock secondary to Gram-positive bacilli sepsis",
                  "Septic shock secondary to Gram-negative bacilli sepsis")),
    "PT000093": ((23, "hospital_course_narrative",
                  "burning pain in a band on the right side of her chest followed by a vesicular "
                  "rash",
                  "burning pain over her right forehead and scalp followed by a vesicular rash"),),
    "PT000265": ((3, "assessment",
                  "in the context of longstanding type\xa01 diabetes",
                  "in the context of the type\xa01 diabetes diagnosed earlier today after a "
                  "long unrecognised period"),
                 (7, "assessment",
                  "secondary to longstanding hypertension and diabetes.",
                  "whose cause is not established: he has no hypertension and his diabetes is too "
                  "recent to account for it.")),
    "PT000472": ((4, "assessment",
                  "\n5. Cervical cancer \u2013 no new concerns at this visit.",
                  ""),
                 (4, "plan",
                  "\n5. Cervical cancer \u2013 continue oncology follow\u2011up; no acute issues today.",
                  ""),
                 (7, "assessment",
                  "osteoarthritis, obesity, hypertension, chronic lower back pain and cervical "
                  "cancer. Urine dipstick",
                  "osteoarthritis, obesity, hypertension and chronic lower back pain. Urine "
                  "dipstick")),
    "PT000160": ((7, "subjective",
                  "she has no concerns about his motor or language milestones",
                  "she reports no change in his motor or language milestones since they were "
                  "assessed two months ago"),
                 (7, "subjective",
                  "previous admissions for pertussis at 11 months and a large ventricular septal "
                  "defect diagnosed at 10 months",
                  "previous admissions for pertussis at 8 months and a large ventricular septal "
                  "defect diagnosed at 9 months"),
                 (7, "objective",
                  "Child is alert, active, and meets age-appropriate motor (walking with "
                  "confidence, climbing stairs) and language milestones (uses 2-word phrases).",
                  "Child is alert and active; his motor and language milestones remain behind age "
                  "expectations, as they were two months ago, with some early progress - he now "
                  "sits unsupported but does not yet walk unaided, and his speech is a few single "
                  "words."),
                 (7, "assessment",
                  "1. Routine child growth and development check - stable, mild presentation. "
                  "Growth trajectory remains appropriate for a 17-month-old male.",
                  "1. Routine child growth and development check - growth trajectory remains "
                  "appropriate for a 17-month-old male, while the global developmental delay "
                  "assessed two months ago persists, with early progress in gross motor skills."),
                 (7, "plan",
                  "5. Schedule next routine growth review in 3 months",
                  "5. Confirm attendance at physiotherapy and speech-language therapy, and "
                  "schedule the next routine growth review in 3 months")),
    "PT000351": ((2, "hospital_course_narrative",
                  "brought to the primary health centre at six weeks of age",
                  "brought to the primary health centre at two weeks of age"),),
    "PT000099": ((5, "objective", "BP 119/76 mmHg, HR 77 bpm",
                  "BP 158/92 mmHg, HR 78 bpm"),
                 (5, "assessment", "2. Essential hypertension – well controlled on existing "
                  "regimen.",
                  "2. Essential hypertension – uncontrolled at 158/92 mmHg earlier today, with "
                  "hydrochlorothiazide 25 mg added to her amlodipine at that visit.")),
    "PT000731": ((8, "assessment", "His compensated cirrhosis is unchanged. Type 2 diabetes "
                  "mellitus is well controlled on metformin. Overall his clinical status is "
                  "stable.",
                  "His compensated cirrhosis is unchanged. The hepatocellular carcinoma found "
                  "seven months ago is under the care of the oncology service, with no new "
                  "abdominal pain, weight loss or jaundice since. Overall his clinical status is "
                  "stable."),
                 (8, "plan", "We will continue tenofovir 300 mg orally once daily and metformin "
                  "500 mg orally twice daily as before. Liver function tests and HBV DNA viral "
                  "load will be repeated in three months, and fasting glucose with HbA1c in six "
                  "months.",
                  "We will continue tenofovir 300 mg orally once daily as before. Liver function "
                  "tests, HBV DNA viral load and alpha-fetoprotein will be repeated in three "
                  "months, with a surveillance ultrasound of the liver at the same visit.")),
    # A glycated haemoglobin cannot move 2.4 points in a fortnight: it averages three months,
    # and the fasting glucose of 150 mg/dL beside it is the figure of an HbA1c near eight.
    "PT000342": ((27, "objective",
                   "HbA1c 10.0\u202f%",
                   "HbA1c 7.9\u202f%"),
                 (27, "assessment",
                   "HbA1c 10.0\u202f%",
                   "HbA1c 7.9\u202f%"),
                 ),
    # A prostate with a known adenocarcinoma and bone metastases, hard and nodular two months
    # earlier, does not come back smooth, and the obstruction belongs to the cancer.
    "PT000211": ((20, "objective", " No MUAC or head circumference recorded.", ""),
                 (21, "assessment",
                   "Work\u2011related muscle strain, mild presentation",
                   "Muscle strain of the neck and shoulder, mild presentation"),
                 (21, "assessment",
                   "Overuse muscle strain from work ergonomics without neurological involvement.",
                   "Overuse muscle strain from lifting at home without neurological "
                   "involvement."),
                 (24, "objective",
                   "Digital rectal exam: prostate enlarged, smooth, non\u2011nodular.",
                   "Digital rectal exam: prostate hard, irregular and nodular, as at the previous "
                   "review."),
                 (24, "assessment",
                   "1. Urge urinary incontinence with bladder outlet obstruction secondary to "
                   "benign prostatic enlargement (ICD\u201110 N39.4)",
                   "1. Urge urinary incontinence with bladder outlet obstruction from his "
                   "prostate carcinoma (ICD\u201110 N39.4)"),
                 (21, "plan",
                   "and implement workplace ergonomic adjustments;",
                   "and change how he lifts and carries at home;"),
                 (21, "plan",
                   "provide fitness note for modified duties.",
                   "advise two weeks of lighter lifting."),
                 (21, "subjective",
                   "building up over 2 weeks from repetitive lifting and carrying at work",
                   "building up over 2 weeks from repetitive lifting and carrying at home"),
                 ),
    # A widow living in her daughter's household, assaulted by a partner she does not have.
    "PT000446": ((10, "subjective",
                   "after being hit and kicked by her partner about 6 hours prior to arrival",
                   "after being hit and kicked by a relative in her household about 6 hours prior "
                   "to arrival"),
                 (10, "subjective",
                   "this is not the first episode of intimate\u2011partner violence",
                   "this is not the first episode of violence at home"),
                 (10, "assessment",
                   "1. Injuries from intimate partner physical assault (ICD\u201110 T74.1)",
                   "1. Injuries from physical assault by a household member (ICD\u201110 T74.1)"),
                 (10, "assessment",
                   "4. Safety risk: ongoing intimate\u2011partner violence places the patient at "
                   "imminent risk",
                   "4. Safety risk: ongoing violence at home places the patient at imminent risk"),
                 ),
    # The visit a month earlier records a haemoglobin of 13.5 and a ferritin of 80 on treatment,
    # so this one is the anaemia coming back after the course ended, not a first presentation.
    "EV000052": ((10, "subjective",
                   "She mentions that she has been using traditional remedies intermittently "
                   "before seeking formal care.",
                   "She mentions that she stopped the iron tablets when the three\u2011month "
                   "course ended and has been using traditional remedies since."),
                 (10, "assessment",
                   "1. Mild iron\u2011deficiency anaemia, microcytic with low ferritin",
                   "1. Recurrent iron\u2011deficiency anaemia, microcytic with low ferritin"),
                 (10, "plan",
                   "Ferrous sulphate 200\u202fmg oral twice daily for 3\u202fmonths (adherence "
                   "verified).",
                   "Ferrous sulphate 200\u202fmg oral twice daily for 3\u202fmonths (restarted "
                   "today)."),
                 ),
    # New-onset type 1 diabetes in a man of seventy-two whose own subjective, two sentences above,
    # lists type 2 diabetes in his past medical history, and whose problem list carries it. A
    # ketoacidosis is what type 2 does under stress at that age; a first type 1 is not.
    "PT000124": ((15, "assessment",
                   "1. New\u2011onset Type 1 Diabetes Mellitus presenting in Diabetic Ketoacidosis "
                    "(DKA)",
                   "1. Diabetic ketoacidosis complicating his known type 2 diabetes mellitus"),
                 ),
    # A kidney described as a background stage 5 at the visit eight months after it read 90.
    "EV000018": ((15, "assessment",
                   "superimposed on stage 5 chronic kidney disease",
                   "superimposed on a diabetic nephropathy that has fallen through stage 3 to "
                    "stage 5 over the past two years"),
                 ),
    # A retired fisherman counselled on seizure safety at a workplace he left.
    "PT001064": ((2, "plan",
                   "counselled on seizure first\u2011aid, safety at work and home",
                   "counselled on seizure first\u2011aid, safety at home and around water"),
                 ),
    # Advice written for somebody who holds a job, on patients whose occupation says retired:
    # a fitness note for modified duties, ergonomic changes at a work station, adjustments at
    # a workplace. The advice itself is right; it is the place it names that is not.
    "PT000036": ((21, "plan",
                   "and appropriate adjustments at school or workplace.",
                   "and strategies for the conversations he finds hardest."),
                 (21, "subjective",
                   "and avoids speaking in class or at work.",
                   "and avoids speaking up in company."),
                 ),
    # A retired trader's strain, written as a second episode of a visit the record does not hold,
    # and a hepatitis C admission that asks for the hepatitis B serology this record settled four
    # years earlier. Her cirrhosis is graded C on laboratory values scoring eight -- class B -- and
    # the same note puts her at Child-Pugh B six months before.
    "PT000086": ((22, "plan",
                   "and provided a fitness note to allow modified duties while she recovers.",
                   "and advised her to let the family take the heavier chores while she recovers."),
                 (1, "assessment", "Pugh class C", "Pugh class B"),
                 (22, "subjective",
                   "three weeks that mirrors the episode she described a few weeks ago when she "
                   "first sought care for a similar strain.",
                   "three weeks."),
                 (22, "subjective",
                   "weakness, or any worsening since the last visit.",
                   "weakness, or any worsening since it began."),
                 (22, "assessment",
                   "a work\u2011related muscle strain of the cervical\u2011shoulder girdle, mild",
                   "a muscle strain of the cervical\u2011shoulder girdle, mild"),
                 (22, "plan", "I have continued paracetamol", "I have prescribed paracetamol"),
                 (22, "plan",
                   "course to reduce inflammation and pain.",
                   "course to ease the pain."),
                 (22, "plan",
                   "including the use of a supportive belt and avoiding heavy lifting where "
                   "possible",
                   "including carrying smaller loads close to the body and avoiding heavy lifting "
                   "where possible"),
                 (24, "admission_diagnosis",
                   "Chronic hepatitis C with cirrhosis (severe)",
                   "Chronic hepatitis C on known hepatitis B cirrhosis (severe)"),
                 (24, "discharge_diagnosis",
                   "Chronic hepatitis C with cirrhosis",
                   "Chronic hepatitis C on known hepatitis B cirrhosis"),
                 (24, "hospital_course_narrative",
                   "chronic liver disease and cervical cancer, was admitted",
                   "hepatitis B cirrhosis and cervical cancer, was admitted"),
                 (24, "hospital_course_narrative",
                   "liver function tests were within normal limits (ALT",
                   "liver function tests were preserved (ALT"),
                 (24, "hospital_course_narrative",
                   "and INR 1.2. She was started on pangenotypic",
                   "and INR 1.2, her cirrhosis compensated on treatment and abstinence. She was "
                   "started on pangenotypic"),
                 (24, "hospital_course_narrative",
                   "for HBV/HIV testing and SVR12 viral load at 12",
                   "for hepatitis B viral load monitoring and an SVR12 viral load at 12"),
                 (24, "discharge_condition",
                   ", no ascites or encephalopathy, wound sites clean.",
                   ", no ascites or encephalopathy."),
                 (24, "post_discharge_plan",
                   "Arrange HBV and HIV testing if not already done.",
                   "Monitor her hepatitis B viral load during and after the antiviral course, "
                   "since chronic hepatitis B can reactivate on direct\u2011acting antivirals; HIV "
                   "serology this admission was non\u2011reactive. Book variceal screening "
                   "endoscopy and six\u2011monthly liver ultrasound."),
                 ),
    "PT000126": ((9, "plan",
                   "and make ergonomic adjustments at work.",
                   "and make ergonomic adjustments to the tasks he does at home."),
                 (20, "plan",
                   "Advise workplace ergonomic modifications: use of a supportive shoulder "
                   "harness for heavy loads, avoid overhead lifting where possible, and take "
                   "micro\u2011breaks every hour.",
                   "Advise ergonomic changes at home: a supportive shoulder harness for heavy "
                   "loads, avoiding overhead lifting where possible, and a rest every hour."),
                 (20, "plan",
                   "Provide a fitness note for modified duties at work for the next two weeks.",
                   "Advise two weeks of lighter work around the house."),
                 (20, "subjective",
                   "when he was repeatedly lifting and carrying parcels at work",
                   "after repeatedly lifting and carrying heavy loads at home"),
                 (20, "assessment",
                   "The recurrence is likely due to ongoing ergonomic stressors at work.",
                   "The recurrence is likely due to the lifting he still does at home."),
                 (20, "subjective",
                   "has recurred over the past fortnight, mirroring the episode he described two "
                   "weeks ago after repeatedly",
                   "has built up over the past fortnight after repeatedly"),
                 (20, "subjective",
                   "He states he has been using the ibuprofen prescribed at the last visit and "
                   "finds it modestly helpful but the pain persists.",
                   "He states he has been taking ibuprofen bought from a nearby pharmacy and "
                   "finds it modestly helpful but the pain persists."),
                 (20, "assessment",
                   "Recurrent work\u2011related muscle strain (ICD\u201110 M62.6)",
                   "Muscle strain of the neck and shoulder (ICD\u201110 M62.6)"),
                 (20, "assessment",
                   "The recurrence is likely due to the lifting he still does at home.",
                   "The strain is likely due to the lifting he still does at home."),
                 (20, "plan",
                   "(already commenced at previous visit)", "(already started on his own)"),
                 ),
    "PT000227": ((21, "plan",
                   "and implement ergonomic adjustments at his work station.",
                   "and set up the table where he does close work more comfortably."),
                 ),
    "PT000274": ((7, "plan",
                   "Advise ergonomic adjustments at work and at home to reduce strain on the "
                   "elbow.",
                   "Advise ergonomic adjustments at home to reduce strain on the elbow."),
                 ),
    "PT000441": ((10, "plan",
                   "Advise ergonomic adjustments at work/home.",
                   "Advise ergonomic adjustments at home."),
                 ),
    # A generalized anxiety disorder named as the background of an ADHD assessment three years
    # before the worry that was diagnosed as it.
    "EV000095": ((1, "assessment",
                   ", superimposed on a background of generalized anxiety disorder",
                   ""),
                 ),
    # One note saying he is on oral agents and, two sentences earlier, that he missed his insulin.
    "EV000250": ((1, "subjective",
                   "He states he missed his usual insulin doses while unwell.",
                   "He states he stopped his usual diabetes tablets while unwell and could not "
                    "keep fluids down."),
                 ),
    # Venous disease takes decades; at sixteen this is a chronic wound, not varicose veins.
    "PT000464": ((7, "objective",
                   "Left medial malleolus: 4\u202fcm shallow ulcer, sloughy base, surrounding "
                    "hyperpigmentation, varicose veins noted.",
                   "Left medial malleolus: 4\u202fcm shallow ulcer with a sloughy base over an "
                    "old graze; no varicosities and no surrounding pigmentation."),
                 ),
    # An adult review of systems, and a full examination "one year ago", for a twelve-month-old.
    "PT000340": ((7, "subjective",
                   "Last full examination was approximately one year ago. No history of chest "
                    "pain, weight loss, bowel or urinary symptoms, or dyspnoea since the "
                    "previous visit.",
                   "He was last seen four weeks ago. The parent reports no fever, no cough, no "
                    "vomiting or diarrhoea, and no change in feeding, stooling or activity "
                    "since then."),
                 ),
    # Menopause as the account of amenorrhoea in a woman treated for a cervical carcinoma.
    "PT000197": ((20, "subjective",
                   "presented to the primary health centrewith her younger sibling",
                   "presented to the primary health centre with her younger sibling"),
                  (18, "subjective",
                   "Her periods stopped 6 weeks ago and have not resumed.",
                   "Her periods stopped after her cancer treatment and have not resumed."),
                 (20, "subjective",
                   "She notes that her periods stopped three months ago; there has been no "
                    "post\u2011menopausal bleeding, no new breast lumps and no change in "
                    "appetite.",
                   "She notes that her periods stopped after her cancer treatment; there has "
                    "been no vaginal bleeding, no new breast lumps and no change in appetite."),
                 ),
    # Confusion as a sign for a mother to watch for in a ten-month-old.
    "PT000553": ((1, "subjective",
                   "She is concerned about his confusion and reduced activity.",
                   "She is concerned about his drowsiness and reduced activity."),
                 (1, "plan",
                   "(increasing work of breathing, persistent fever, worsening confusion)",
                   "(increasing work of breathing, persistent fever, drowsiness or refusing to "
                    "feed)"),
                 ),
    # Actinic keratoses, and cryotherapy for them, on a nineteen-month-old.
    "PT000400": ((4, "assessment",
                   "The presence of actinic keratoses highlights the need for regular monitoring "
                    "for premalignant change",
                   "The photodamage already visible at this age makes lifelong sun protection and "
                    "regular skin surveillance the priority"),
                 (4, "objective",
                   "The skin shows numerous freckles and solar lentigines over "
                    "sun\u2011exposed sites with scattered actinic keratoses on the forehead; "
                    "there are no ulcerated or suspicious lesions.",
                   "The skin shows early freckling over sun\u2011exposed sites and a healing "
                    "sunburn on the forehead; there are no keratoses, ulcerated or suspicious "
                    "lesions."),
                 (4, "plan",
                   "The actinic keratoses on the forehead will be treated with cryotherapy "
                    "during this visit.",
                   "The sunburn on the forehead needs no treatment beyond emollient and shade."),
                 ),
    # Infant wording, and a centile the weight beside it denies, on an eight-year-old whose
    # weight has in fact risen at every visit.
    "PT000241": ((3, "subjective",
                   "Ian has had faster breathing and sweats during feeds, with poor weight "
                    "gain.",
                   "Ian has had faster breathing and sweats on exertion, and tires quickly at "
                    "play."),
                 (3, "objective",
                   "Weight 28.5\u202fkg (below 3rd centile), height 125.7\u202fcm.",
                   "Weight 28.5\u202fkg and height 125.7\u202fcm, both on or just above the 50th "
                    "centile for his age."),
                 (3, "assessment",
                   "pulmonary over\u2011circulation causing early heart failure and failure to "
                    "thrive.",
                   "pulmonary over\u2011circulation causing early heart failure."),
                 (3, "plan",
                   "2. High\u2011calorie, frequent feeds; weigh weekly and plot on growth chart.",
                   "2. High\u2011calorie diet with supplements between meals; weigh at each visit "
                    "and plot on the growth chart."),
                 (3, "plan",
                   "(threshold: worsening failure to thrive or signs of pulmonary "
                    "hypertension)",
                   "(threshold: faltering growth or signs of pulmonary hypertension)"),
                 ),
    # The stay reports a creatinine of 311 and a filtration rate of 24 on every day of it, which is
    # a kidney at stage 4 holding steady rather than one inside its own normal range.
    "PT000759": ((1, "hospital_course_narrative",
                  "Electrolytes and renal function remained within normal limits",
                  "Electrolytes remained within normal limits and renal function was unchanged "
                  "from admission"),
                 ),
}

# A phrase that describes a body other than the one the record holds: the age word a note reaches for
# when the template, not the patient, chose it.
AS_THE_BODY_IS_DESCRIBED: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000951": ((1, "objective", "General: elderly female, appears uncomfortable",
                  "General: woman in her mid\u201130s, appears uncomfortable"),),
    "PT000962": ((2, "assessment",
                  "In this young adult, a focused secondary\u2011prevention work\u2011up "
                  "(sickle\u2011cell screen, echocardiography, HIV test, thrombophilia screen) is "
                  "indicated to identify a treatable aetiology.",
                  "At her age and with treated HIV, hypertension and a previous stroke, the "
                  "secondary\u2011prevention work\u2011up is directed at the causes that fit: "
                  "echocardiography and a carotid study for a cardioembolic or large\u2011artery "
                  "source, a fasting lipid profile, and a review of her blood pressure control and "
                  "antiretroviral adherence."),),
    "PT001109": ((1, "assessment", "in a frail elderly woman with multiple comorbidities",
                  "in a 34\u2011year\u2011old woman with multiple comorbidities"),
                 (1, "plan", "Review in the Geriatric Medicine clinic",
                  "Review in the Medical Outpatient clinic")),
    "PT001111": ((1, "assessment", "generalized seizure in a young adult with severe presentation",
                  "generalized seizure in a woman in her forties with severe presentation"),),
    "PT001436": ((2, "objective", "Physical exam: well\u2011nourished adolescent",
                  "Physical exam: well\u2011nourished elderly woman"),),
    # A twelve-year-old's influenza admission written into the chart of a retired trader of
    # sixty-nine, down to the school she was to go back to. The stay itself is hers -- the same
    # fever, the same oxygen, the same two drugs -- so only the body it is written on moves.
    "PT001211": ((1, "hospital_course_narrative",
                  "A single dose of praziquantel 1350 mg was given orally",
                  "A single dose of praziquantel 2256 mg was given orally"),),
    "PT001318": ((1, "post_discharge_plan",
                  "Keep child at home until at least 24\u202fhours fever\u2011free.",
                  "Stay at home until at least 24\u202fhours fever\u2011free."),
                 (2, "hospital_course_narrative", "12\u2011yr female presented", "She presented"),
                 (2, "hospital_course_narrative",
                  "showed febrile, tachypnoeic child with",
                  "showed a febrile, tachypnoeic patient with"),
                 (2, "hospital_course_narrative", "Child remained afebrile thereafter",
                  "She remained afebrile thereafter"),
                 (2, "post_discharge_plan", "Return to school when afebrile for 24\u202fh",
                  "Resume her usual activities when afebrile for 24\u202fh")),
}

# A note claiming a history its own record does not support: a comorbidity list written for another
# patient, an illness called established at a visit earlier than the one that diagnoses it, a
# severity word the figure beside it contradicts. Each was read against the record's own timeline.
AS_THE_RECORD_ALLOWS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    # Epilepsy cannot both be stable on carbamazepine and be confirmed by this visit.
    "PT000088": ((1, "assessment",
                  "Eseza has epilepsy that remains clinically stable on carbamazepine, with two or "
                  "more unprovoked generalized tonic\u2011clonic seizures confirming the diagnosis.",
                  "Eseza has epilepsy, diagnosed some years ago on two or more unprovoked "
                  "generalized tonic\u2011clonic seizures, and it remains clinically stable on "
                  "carbamazepine."),),
    # Hashimoto's is diagnosed at E3 and the lupus at E5, both after this visit, so neither can be
    # stable on a treatment nobody has started.
    "PT000169": ((2, "assessment",
                  " Co\u2011morbid Hashimoto\u2019s thyroiditis (stable on levothyroxine) and "
                  "systemic lupus erythematosus (stable on hydroxychloroquine) are unchanged.", ""),),
    # The Alzheimer's disease is diagnosed at E2, six months after this visit, which is the visit
    # whose own history is "increasingly forgetful over the past several years".
    "PT000446": ((1, "subjective", "She is aware of her Alzheimer\u2019s disease and diabetes but "
                  "feels her condition is stable.",
                  "She is aware of her diabetes and feels her condition is stable; her daughter "
                  "adds that she has been growing more forgetful."),
                 (1, "objective", "unable to recall three\u2011word list (consistent with known "
                  "dementia)",
                  "unable to recall three\u2011word list, which her daughter says has been "
                  "worsening"),
                 (1, "assessment", "Cardiovascular risk is amplified by co\u2011morbid "
                  "Alzheimer\u2019s disease, type\u202f2 diabetes mellitus (controlled), and "
                  "advanced heart failure (symptom\u2011controlled).",
                  "Cardiovascular risk is amplified by co\u2011morbid type\u202f2 diabetes "
                  "mellitus (controlled) and advanced heart failure (symptom\u2011controlled)."),
                 (10, "plan", "ibuprofen 400\u202fmg PO TID for 5\u202fdays; paracetamol "
                  "1000\u202fmg PO QID for 3\u202fdays",
                  "paracetamol 1000\u202fmg PO QID for 5\u202fdays")),
    # An eGFR of 25 is stage 4, which the record codes as severe in the same breath.
    "PT000467": ((2, "assessment", "eGFR of 25\u202fmL/min/1.73m2 are consistent with moderate "
                  "impairment", "eGFR of 25\u202fmL/min/1.73m2 are consistent with severe "
                  "impairment"),),
    # A routine follow-up on a drug started at the previous visit is not a new diagnosis.
    "PT000342": ((1, "subjective", "is moderately anxious about the new diagnosis",
                  "is moderately anxious about what the reading means"),),
    # Comorbidity lists belonging to other records: a hydrocele review, a prostate cancer, a breast
    # cancer, a Parkinson's disease, an Alzheimer's disease and a status epilepticus, each given the
    # problem list of somebody else.
    "PT000148": ((5, "assessment", "type\u20112 diabetes mellitus, Alzheimer\u2019s disease do not "
                  "currently impact", "type\u20112 diabetes mellitus do not currently impact"),),
    "PT000694": ((1, "assessment", " His comorbidities of Hashimoto\u2019s thyroiditis with "
                  "hypothyroidism, latent autoimmune diabetes in adults and late\u2011onset "
                  "systemic lupus erythematosus remain stable.",
                  " He carries no other chronic illness, which leaves androgen deprivation and "
                  "bone\u2011directed therapy as the whole of his treatment burden."),),
    "PT000704": ((2, "assessment", "Co\u2011morbidities: Hashimoto's thyroiditis with "
                  "hypothyroidism, Type 1 diabetes mellitus, systemic lupus erythematosus "
                  "\u2013 all currently well controlled.", "Co\u2011morbidities: none recorded."),),
    "PT000736": ((1, "assessment", "currently stable, superimposed on known atrial fibrillation, "
                  "hypertension and type 2 diabetes mellitus.",
                  "currently stable, and she carries no other chronic illness."),),
    "PT000708": ((1, "assessment", "2. Co\u2011morbidities: essential hypertension, chronic "
                  "kidney disease stage 5, chronic heart failure (NYHA II), chronic hepatitis C "
                  "genotype 1 \u2013 all stable.",
                  "2. Co\u2011morbidity: Parkinson\u2019s disease \u2013 stable, with no change "
                  "in his motor fluctuations or his gait."),),
    "PT000689": ((1, "assessment", "in a 34\u2011year\u2011old man with longstanding COPD, chronic "
                  "heart failure, persistent atrial fibrillation, alcohol use disorder and liver "
                  "cirrhosis.", "in a 34\u2011year\u2011old man with longstanding epilepsy."),
                 (1, "daily_notes", "optimisation of his chronic cardiac and respiratory "
                  "conditions, and discharge planning pending social assessment.",
                  "and discharge planning once the social assessment is complete."),
                 (3, "assessment", "5. Chronic comorbidities (COPD, heart failure, atrial "
                  "fibrillation, cirrhosis) noted but stable for now.",
                  "5. No chronic comorbidity other than the epilepsy.")),
    # The childhood algorithm applied to a school-age child. IMCI covers the under-fives: its
    # danger signs, its feeding questions and its pneumonia criteria all stop there, and a
    # thirteen-year-old does not breastfeed.
    "PT000218": ((12, "subjective", "He remains able to drink and breastfeed.",
                  "He remains able to drink and eat."),
                 (12, "subjective", "reduced feeding, irritability and post\u2011feed vomiting",
                  "reduced appetite, irritability and vomiting after meals"),
                 (12, "assessment", "No IMCI danger signs; oral ACT appropriate.",
                  "No features of severe malaria; oral ACT appropriate."),
                 (12, "plan", "Encourage continued breastfeeding; offer small, frequent feeds.",
                  "Encourage small, frequent meals and plenty of fluids."),
                 (12, "plan", "to exclude hypoglycaemia in febrile child",
                  "to exclude hypoglycaemia in a febrile patient")),
    "PT000419": ((4, "reason", "Falciparum malaria in a child, life\u2011threatening: admitted for "
                  "IV artesunate, glucose monitoring every 4\u202fhours, transfusion if "
                  "haemoglobin falls below 4\u202fg/dL",
                  "Falciparum malaria, life\u2011threatening: admitted for IV artesunate, glucose "
                  "monitoring every 4\u202fhours, transfusion if haemoglobin falls below "
                  "5\u202fg/dL"),
                 (4, "daily_notes", "reduced feeding, irritability and vomiting after feeds",
                  "reduced appetite, irritability and vomiting after meals"),
                 (4, "assessment", "IMCI danger signs resolved after 24\u202fh of injectable "
                  "therapy", "The features of severe malaria resolved after 24\u202fh of "
                  "injectable therapy")),
    "PT000524": ((1, "assessment", "This presentation fulfills the IMCI criteria for severe "
                  "pneumonia in a child, with hypoxaemia and chest indrawing",
                  "This presentation fulfills the WHO criteria for severe pneumonia, with "
                  "hypoxaemia and chest indrawing"),),
    # A second episode of meningitis recalling a first that is nowhere on the record: the nearest
    # earlier visit, ten months before, was for malaria.
    "PT000252": ((10, "subjective", " This is a second episode of meningitis; eight months ago she "
                  "was treated in the Emergency Department for bacterial meningitis with a "
                  "10\u2011day course of ceftriaxone and diazepam for seizures lasting over five "
                  "minutes.", ""),
                 (10, "assessment", "Recurrent acute meningococcal meningitis",
                  "Acute meningococcal meningitis"),
                 (11, "subjective", "The mother reports that Zuhura was admitted 52\u202fdays ago "
                  "with severe meningitis that was first diagnosed during the admission eight "
                  "weeks ago.", "The mother reports that Zuhura was admitted three months ago "
                  "with severe meningitis and has been treated for it since.")),
    # A parent bringing in, speaking for and being counselled about an adult whose own header says
    # they query for themselves, on records whose childhood noun showed the leak.
    "PT000987": ((1, "daily_notes", "brought to the surgical ward by his mother after",
                  "brought to the surgical ward after"),),
    "PT000988": ((1, "subjective", "08:10 \u2013 Mother brought Refilwe, a 43-year-old woman, "
                  "complaining", "08:10 \u2013 Refilwe, a 43-year-old woman, attended complaining"),),
    "PT001039": ((1, "hospital_course_narrative", "was brought to the PHC by his parents with a "
                  "1\u2011day history", "attended the PHC with a 1\u2011day history"),),
    "PT001049": ((1, "subjective", "was brought by his mother who reports a first witnessed "
                  "generalized seizure", "attended after a first witnessed generalized seizure"),
                 (1, "subjective", "The mother, who speaks Amharic and has low health literacy, is "
                  "concerned", "He speaks Amharic and has low health literacy, and is concerned")),
    "PT001107": ((1, "hospital_course_narrative", "was brought in by his parents with a "
                  "2\u2011week history", "presented with a 2\u2011week history"),),
    "PT001169": ((1, "subjective", "was brought in by his mother reporting a sudden, severe "
                  "headache", "presented reporting a sudden, severe headache"),
                 (1, "plan", "advise mother to alert clinic", "advise him to alert the clinic"),
                 (2, "subjective", "The mother reports that Hamza described the pain as",
                  "Hamza described the pain as"),
                 (2, "plan", "Educate parents on red\u2011flag signs",
                  "Educate him on red\u2011flag signs")),
    "PT001241": ((1, "hospital_course_narrative", "was brought to the primary health centre by her "
                  "mother after five days", "attended the primary health centre after five days"),),
    "PT001414": ((1, "hospital_course_narrative", "was carried into the district hospital by her "
                  "mother during a community cholera outbreak",
                  "was carried into the district hospital during a community cholera outbreak"),),
    "PT001432": ((1, "subjective", "is brought by his mother who reports progressive abdominal "
                  "swelling", "attends reporting progressive abdominal swelling"),
                 (1, "plan", "Counsel mother on strict alcohol abstinence",
                  "Counsel him on strict alcohol abstinence")),
    "PT001433": ((1, "subjective", "Mother reports that over the past six weeks Ryan has developed",
                  "Ryan reports that over the past six weeks he has developed"),
                 (1, "subjective", "Mother records daily weights", "He records daily weights"),
                 (1, "plan", "advise mother to report a gain", "advise him to report a gain")),
    "PT001439": ((1, "subjective", "Parent reports that Rukayat, a 66-year-old woman, had a "
                  "witnessed", "Rukayat, a woman of sixty-six, had a witnessed"),
                 (1, "plan", "Counsel parents on supervision around water",
                  "Counsel her on supervision around water"),
                 (2, "subjective", "Mother reports that since the emergency department visit",
                  "Rukayat reports that since the emergency department visit"),
                 (2, "subjective", "Mother asks whether any treatment is now indicated",
                  "She asks whether any treatment is now indicated")),
    "PT001456": ((1, "plan", "Advise parents to seek immediate medical attention",
                  "Advise him to seek immediate medical attention"),
                 (2, "subjective", "Parent reports that Willem is feeding well since discharge and "
                  "has a good appetite", "Willem reports that he is eating well since discharge "
                  "and has a good appetite"),
                 (2, "assessment", "now stable with normal growth parameters and no recurrent "
                  "events", "now stable with no recurrent events"),
                 (2, "plan", "Advise parents to return urgently", "Advise him to return urgently")),
    "PT000985": ((1, "subjective", "Mother reports that over the past 6\u202fhours Lwazi has had",
                  "Lwazi reports that over the past 6\u202fhours he has had"),
                 (1, "plan", "Admit to the paediatric high\u2011dependency area",
                  "Admit to the high\u2011dependency unit")),
    "PT000782": ((1, "plan", "prescribe age\u2011appropriate adrenaline auto\u2011injector",
                  "prescribe an adrenaline auto\u2011injector"),
                 (1, "plan", "educate parents on trigger avoidance",
                  "educate him on trigger avoidance"),
                 (1, "plan", "advise parents to return sooner", "advise him to return sooner")),
    # Paediatric reference ranges and infant milestones quoted for an adult.
    "PT001050": ((1, "hospital_course_narrative", "within normal paediatric ranges",
                  "within normal adult ranges"),),
    "PT001052": ((1, "hospital_course_narrative", "vitals were within normal paediatric limits and "
                  "the patient was eating well, walking independently and engaging in play",
                  "vitals were within normal limits and the patient was eating well and walking "
                  "independently"),),
    "PT001213": ((1, "hospital_course_narrative", "within paediatric reference ranges",
                  "within adult reference ranges"),),
    "PT001214": ((1, "hospital_course_narrative", "within paediatric normal limits",
                  "within normal adult limits"),),
    "PT000998": ((2, "hospital_course_narrative", "and continued to feed well",
                  "and continued to eat well"),),
    "PT001041": ((1, "hospital_course_narrative", "became alert, fed well and was able to sit with "
                  "support", "became alert, ate well and was able to sit up unaided"),
                 (1, "discharge_condition", "Alert, feeding well, sitting with support, moving "
                  "limbs spontaneously", "Alert, eating well, sitting up unaided, moving all "
                  "limbs")),
    # Prose that quotes an order the record forbids.
    "PT000065": ((13, "hospital_course_narrative",
                  "ketorolac 30\u202fmg q8h", "paracetamol 1\u202fg q6h"),),
    "PT000274": ((3, "subjective", "adherent to carbamazepine 200\u202fmg twice daily",
                  "adherent to levetiracetam 500\u202fmg twice daily"),
                 (3, "assessment", "stable epilepsy on carbamazepine",
                  "stable epilepsy on levetiracetam"),
                 (3, "plan", "monitor renal parameters while on carbamazepine",
                  "monitor renal parameters while on levetiracetam"),
                 (3, "plan", "Continue carbamazepine 200\u202fmg orally twice daily",
                  "Switch to levetiracetam 500\u202fmg orally twice daily, because carbamazepine "
                  "lowers the rivaroxaban he is anticoagulated with"),
                 (3, "plan", "Review serum carbamazepine level at the next visit; titrate only if "
                  "breakthrough seizures recur", "Review seizure control at the next visit; "
                  "titrate only if breakthrough seizures recur")),
    "PT000348": ((12, "plan", "Continue Norfloxacin 400\u202fmg PO daily for spontaneous bacterial "
                  "peritonitis prophylaxis.", "Change the peritonitis prophylaxis from norfloxacin "
                  "to ceftriaxone 1\u202fg intravenously once daily, because a fluoroquinolone is "
                  "not given in pregnancy."),),
    "PT000005": ((9, "daily_notes", "Nifedipine 100\u202fmg PO commenced",
                  "Nifedipine 60\u202fmg PO commenced"),),
    "PT000056": ((8, "plan", "Continue tiotropium 2\u202fmg daily",
                  "Continue tiotropium 18\u202f\u00b5g daily"),
                 (7, "plan", "continue tiotropium bromide 2.5\u202fmcg",
                  "continue tiotropium bromide 5\u202fmcg")),
    "PT000428": ((22, "assessment", "rate controlled (~78\u202fbpm) on metoprolol",
                  "rate controlled (~78\u202fbpm) on propranolol"),
                 (22, "plan", "Atrial fibrillation: continue metoprolol tartrate 50\u202fmg twice "
                  "daily and warfarin", "Atrial fibrillation: the propranolol below controls the "
                  "rate as well as the portal pressure, so no second beta-blocker is added; "
                  "continue warfarin")),
    "PT000197": ((18, "subjective", "since starting the transdermal estradiol patch",
                  "since starting venlafaxine"),
                 (18, "subjective", "She confirms adherence to both estradiol and micronised "
                  "progesterone.", "She confirms adherence to venlafaxine."),
                 (18, "assessment", "persisting despite hormone replacement therapy (HRT)",
                  "persisting despite non-hormonal treatment"),
                 (18, "plan", "Continue current HRT: estradiol transdermal patch 50 mcg weekly and "
                  "micronised progesterone 200 mg daily for 12 days each cycle.",
                  "Continue venlafaxine 37.5\u202fmg orally once daily; hormone replacement is not "
                  "offered, because her cancer is metastatic and she is anticoagulated.")),
    "PT000203": ((17, "plan", "artesunate 160 mg/kg (\u2248160\u202fmg)",
                  "artesunate 2.4\u202fmg/kg (\u2248160\u202fmg)"),
                 (9, "assessment", "his known type 2 diabetes mellitus, asthma and chronic "
                  "hepatitis B\u2011related liver disease",
                  "his known type 2 diabetes mellitus and cirrhosis")),
    "PT000773": ((1, "hospital_course_narrative", "artesunate 109 mg IV",
                  "artesunate 31.5\u202fmg IV"),),
    "PT001040": ((1, "daily_notes", "IV artesunate 78 mg started",
                  "IV artesunate 133\u202fmg started"),),
    "PT001319": ((1, "daily_notes", "IV artesunate 96.7\u202fmg", "IV artesunate 43.5\u202fmg"),),
    # An adult's lobar pneumonia described in a ten-month-old: sputum he cannot produce, pleuritic
    # pain he cannot report, and a fremitus nobody elicits at that age.
    "PT000553": ((1, "subjective", "a productive cough with rusty coloured sputum, "
                  "right\u2011sided pleuritic chest pain and increasing breathlessness for the "
                  "past 5 days. No haemoptysis.", "a cough, fast breathing and increasing "
                  "difficulty feeding for the past 5 days. No vomiting."),
                 (1, "objective", "febrile, mildly confused, tachypnoeic",
                  "febrile, drowsy but rousable, tachypnoeic"),
                 (1, "objective", ", dullness to percussion at the right base, increased tactile "
                  "fremitus", " and dullness to percussion at the right base"),
                 (1, "assessment", "hypoxia, tachypnoea, altered mental status",
                  "hypoxia, tachypnoea, lethargy"),
                 (1, "plan", "Obtain sputum sample for GeneXpert",
                  "Obtain a nasopharyngeal aspirate for GeneXpert")),
    # A milestone the child had not reached at that visit.
    "PT000160": ((3, "discharge_condition", "sitting unsupported, walking unaided, no respiratory "
                  "distress", "sitting unsupported, no respiratory distress"),),
    "PT000213": ((4, "discharge_condition", "Stable, eating well and mobilising independently "
                  "(crawling, sitting unsupported).",
                  "Stable, eating well and moving all four limbs freely."),),
    "PT000225": ((4, "hospital_course_narrative", "alert, feeding well, ambulating independently, "
                  "and the crusted lesions", "alert, feeding well, and the crusted lesions"),
                 (4, "discharge_condition", "feeding well, walking independently, crusted lesions",
                  "feeding well, crusted lesions")),
    "EV000096": ((1, "discharge_condition", "Stable, feeding well, alert, walking independently",
                  "Stable, feeding well, alert and moving all four limbs"),),
    "EV000214": ((4, "hospital_course_narrative", "afebrile and ambulating independently across the "
                  "ward floor", "afebrile and pulling to stand at the cot side"),
                 (4, "discharge_condition", "sitting unsupported, walking independently across the "
                  "ward, afebrile", "sitting unsupported, pulling to stand, afebrile")),
    # A look-back with no earlier visit on the record to name.
    "PT000326": ((1, "subjective", "since the clinic visit 125 days ago",
                  "since the plaques were first noticed"),),
    "PT000351": ((1, "subjective", " The rash looks similar to the episode 5 weeks ago.", ""),),
    "EV000228": ((1, "subjective", " She notes that this presentation mirrors the episode seven "
                  "months ago when Muthoni was seen for an acute viral upper respiratory tract "
                  "infection and recovered uneventfully with supportive care and paracetamol.",
                  " This is her first such illness."),),
    # Backgrounds whose every name belongs to another record. The general pass reports these rather
    # than cutting them, because an emptied clause is a sentence with no subject and what should
    # stand in its place is a judgement about the record.
    "PT000082": ((21, "assessment", "(CKD, cirrhosis, hepatitis B, cervical cancer)",
                  "(CKD, cirrhosis, hepatitis B)"),),
    "PT000282": ((8, "assessment", "superimposed on chronic recurrent depressive disorder, "
                  "type\u20112 diabetes mellitus, alcohol use disorder and post\u2011poliomyelitis "
                  "syndrome", "superimposed on type\u20112 diabetes mellitus, alcohol use disorder "
                  "and post\u2011poliomyelitis syndrome"),),
    "PT000714": ((1, "hospital_course_narrative", "superimposed on long\u2011standing hypertension, "
                  "type\u20112 diabetes and dyslipidaemia",
                  "with no other chronic illness recorded"),),
    "PT000730": ((1, "assessment", "Co\u2011morbidities: hypertension, type 2 diabetes mellitus, "
                  "dyslipidaemia and obesity, all previously documented and currently controlled.",
                  "Co\u2011morbidities: none recorded."),),
    "PT001284": ((1, "assessment", "in a patient with chronic Hashimoto's hypothyroidism, Type 1 "
                  "diabetes mellitus and systemic lupus erythematosus",
                  "in a patient with type 2 diabetes mellitus and chronic hypertension"),),
    "EV000023": ((5, "assessment", "(type 2 diabetes, asthma, alcohol use disorder)",
                  "(type 2 diabetes, alcohol use disorder)"),),
    "EV000223": ((7, "assessment", "stable HIV infection on ART, alcohol use disorder (mild, "
                  "stable), dyslipidaemia contributing to cardiovascular risk",
                  "stable HIV infection on ART and alcohol use disorder (mild, stable)"),),
    "EV000246": ((2, "assessment", "in a patient with type 2 diabetes mellitus and dyslipidaemia",
                  "in a patient with type 2 diabetes mellitus"),),
    "EV000381": ((2, "plan", "(diabetic peripheral neuropathy, hypertension, benign prostatic "
                  "hyperplasia, chronic liver disease, chronic hepatitis B, chronic "
                  "lower\u2011back pain)", "(chronic lower\u2011back pain)"),),
    # Mixed dementia, not an HIV infection the record never tests positive for.
    "PT000696": ((2, "assessment", "moderate Alzheimer\u2019s disease dementia superimposed on "
                  "chronic HIV infection, stage 5 chronic kidney disease and inflammatory bowel "
                  "disease.", "moderate dementia of mixed Alzheimer\u2019s and vascular type."),),
}

# A field rebuilt from a marker rather than by replacing a passage: everything from the marker
# onward is kept and the opening is written in front of it. Used where the passage to replace runs
# over several lines and mixes ordinary spaces with the narrow ones the notes join figures with,
# which no single literal matches.
AS_THE_FIELD_IS_REBUILT: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000018": ((17, "assessment", "chronic pain syndrome remains stable but is still driven by",
                  "Chronic pain syndrome, diagnosed at the last clinic visit nine months ago on a "
                  "background of stable compensated cirrhosis, chronic peptic ulcer disease and "
                  "alcohol use disorder. She has completed eight weekly physiotherapy sessions "
                  "since, with a modest gain in movement tolerance, and reports taking "
                  "amitriptyline 10 mg daily with mild dry mouth and no sedation. Today the "),),
}

# A visit filed under a condition its own diagnosis contradicts. The planned timeline carries the
# same label, so it follows.
AS_THE_VISIT_IS_FILED: Dict[str, Tuple[Tuple[int, str], ...]] = {
    # A second neonatal admission filed as a fever, diagnosed as acute gastroenteritis.
    "PT000388": ((2, "Pediatric diarrhea with dehydration"),),
    # An assault on a widow in her daughter's household, filed as partner violence.
    "PT000446": ((10, "Suspected elder abuse or neglect"),),
    # A ketoacidosis filed under the type of diabetes this patient does not have.
    "PT000124": ((15, "Type 2 Diabetes Mellitus"),),
    # A dermatitis filed as occupational on a bank manager who no longer works.
    "PT001453": ((1, "Contact Dermatitis"),),
    # A strain from lifting in her son's household, filed as an occupational one on a retiree.
    "PT000086": ((22, "Musculoskeletal Strain"),),
    # The same strain on two more men retired from the work it is named for, whose notes already
    # put the lifting at home.
    "PT000126": ((20, "Musculoskeletal Strain"),),
    "PT000211": ((21, "Musculoskeletal Strain"),),
    # A cognitive decline filed as a disease of its own beside the Parkinson's it belongs to.
    "PT000715": ((2, "Dementia / cognitive decline"),),
}

# A diagnosis a visit should code, where its own note already says so.
AS_THE_DIAGNOSIS_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    # A dermatitis coded as occupational on a woman who has not worked for years.
    "PT001453": ((1, "Occupational irritant contact dermatitis of the hands",
                  "Irritant contact dermatitis of the hands"),),
    "PT000446": ((10, "Injuries from intimate partner physical assault",
                  "Injuries from physical assault by a household member"),),
    # A recurrence coded on the only episode the record holds.
    "PT000252": ((10, "Meningococcal meningitis, recurrent", "Meningococcal meningitis"),),
    "PT000325": ((8, "Acute ischaemic stroke",
                  "Recurrent acute ischaemic stroke, left middle cerebral artery territory"),),
    "PT000731": ((8, "Chronic Hepatitis B",
                  "Chronic hepatitis B with compensated cirrhosis, on hepatocellular carcinoma "
                  "surveillance"),),
    # A strain named for work on a woman retired from it, and a new hepatitis C read as the cause
    # of a cirrhosis this record has attributed to hepatitis B since the first visit.
    "PT000126": ((20, "Work-related muscle strain",
                  "Muscle strain of the neck and shoulder"),),
    "PT000211": ((21, "Work-related muscle strain",
                  "Muscle strain of the neck and shoulder"),),
    "PT000086": ((22, "Work-related muscle strain",
                  "Muscle strain of the neck and shoulder"),
                 (24, "Chronic hepatitis C with cirrhosis",
                  "Chronic hepatitis C on known hepatitis B cirrhosis")),
}

# A field written for another body altogether, replaced whole. PT000780's only admission is a
# toddler's gastroenteritis -- nine kilograms, a heart rate of 150, breastfeeding and paediatric
# zinc -- on a woman of seventy-nine whose own observations record 56.3 kg. Severe dehydration from
# acute gastroenteritis is entirely ordinary at her age, so the admission is kept and written for
# her, with the clock corrected: the original charts "Day 1 (51:00)" and a blood pressure of 34/60.
AS_THE_FIELD_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000780": ((1, "hospital_course_narrative",
                  "Day 1 (06:00): Divine arrived lethargic, BP 80/50\u202fmmHg, HR 110\u202fbpm, "
                  "RR 26/min, Temp 37.2\u00b0C, SpO2 97% on room air, weight 54.0\u202fkg. The "
                  "picture was of hypovolaemic shock secondary to acute watery diarrhoea. "
                  "Resuscitation with Ringer's lactate 1000\u202fmL intravenously over two hours "
                  "and ondansetron 4\u202fmg intravenously was started.\n"
                  "Day 1 (12:00): After six hours of fluid replacement the pressure rose to "
                  "104/62 with a pulse of 96 and a respiratory rate of 22. Electrolytes showed "
                  "persistent hyponatraemia (Na 129\u202fmmol/L) and hypokalaemia "
                  "(K 2.5\u202fmmol/L); the blood gas showed a metabolic acidosis (pH 7.29). "
                  "Urine output over those six hours was 120\u202fmL.\n"
                  "Day 1 (18:00): BP 112/68, HR 88, RR 20, Temp 37.0\u00b0C. Sodium rose to "
                  "132\u202fmmol/L, potassium to 3.2\u202fmmol/L and creatinine fell to "
                  "98\u202f\u00b5mol/L. Oral rehydration solution 200\u202fmL was given after "
                  "each loose stool.\n"
                  "Day 1 (22:00): Observations stable (BP 118/72, HR 84, RR 18). Fluid balance "
                  "over the first 24\u202fhours was +1510\u202fmL and her weight had risen to "
                  "55.2\u202fkg.\n"
                  "Day 2 (06:00\u201322:00): The intravenous fluids were stopped after 24 hours "
                  "and oral intake increased. Electrolytes normalised (Na 136\u202fmmol/L, "
                  "K 3.8\u202fmmol/L, creatinine 86\u202f\u00b5mol/L). Urine output averaged "
                  "1150\u202fmL/24\u202fh. She was alert, her skin turgor was improving and "
                  "there was no further vomiting.\n"
                  "Day 3: The full blood count showed resolution of the haemoconcentration "
                  "(Hb 11.8\u202fg/dL, WBC 10\u202f\u00d710\u2079/L) and the electrolytes "
                  "stayed within reference ranges. Weight 55.8\u202fkg.\n"
                  "Day 4: Oral rehydration continued, she tolerated a normal diet and walked to "
                  "the bathroom unaided. No further blood in the stool.\n"
                  "Day 5 (06:00): Final observations were stable (BP 122/84, HR 72, RR 16, "
                  "Temp 36.5\u00b0C, SpO\u2082 99%). Net fluid balance over the admission was "
                  "+2280\u202fmL and her weight 56.3\u202fkg. She was discharged in stable "
                  "condition with clear instructions for home care."),
                 (1, "discharge_condition",
                  "Alert, drinking oral rehydration solution, tolerating a normal diet, walking "
                  "unaided, weight 56.3\u202fkg"),
                 (1, "post_discharge_plan",
                  "Continue oral rehydration solution after each loose stool and maintain a "
                  "normal diet. Reinforce hand-washing and safe drinking water. Return to the "
                  "health centre if blood appears in the stool, vomiting persists, urine output "
                  "falls, she becomes drowsy or confused, or fever lasts more than three days.")),
}

# An order the record's own contents forbid, and the one that replaces it. Read against the problem
# list, the earlier notes and the patient's weight.
AS_THE_ORDER_IS_PRESCRIBED: Dict[str, Tuple[Tuple[int, str, str, float, str, str, str], ...]] = {
    # Ketorolac for a migraine in a record that holds an upper gastrointestinal bleed.
    "PT000065": ((13, "ketorolac", "paracetamol", 1000.0, "mg", "intravenous", "every 6 hours"),),
    # Carbamazepine induces the metabolism of the rivaroxaban this record started two years
    # earlier, and the pair leaves the anticoagulation unreliable; levetiracetam does not.
    "PT000274": ((3, "carbamazepine", "levetiracetam", 500.0, "mg", "oral", "twice daily"),),
    # A fluoroquinolone for peritonitis prophylaxis in a woman eight weeks pregnant.
    "PT000348": ((12, "norfloxacin", "ceftriaxone", 1.0, "g", "intravenous", "once daily"),),
    # Tiotropium ordered in milligrams: a thousand times the inhaled dose, and the same record
    # writes 18 micrograms at four other visits.
    "PT000056": ((8, "tiotropium", "tiotropium inhalation powder", 18.0, "mcg", "inhalation",
                  "once daily"),
                 (7, "tiotropium", "tiotropium bromide inhalation", 5.0, "mcg", "inhalation",
                  "once daily")),
    "PT000118": ((27, "tiotropium", "tiotropium inhalation powder", 18.0, "mcg", "inhalation",
                  "once daily"),),
    # Oestrogen for hot flushes in metastatic cancer, on a failing kidney and an anticoagulant.
    "PT000197": ((18, "estradiol", "venlafaxine", 37.5, "mg", "oral", "once daily"),
                 (20, "estradiol", "venlafaxine", 37.5, "mg", "oral", "once daily")),
    # A toddler's fluid and antiemetic doses on a woman of seventy-nine.
    "PT000780": ((1, "Ringer's lactate", "Ringer's lactate", 1000.0, "mL", "intravenous",
                  "continuous infusion"),
                 (1, "ondansetron", "ondansetron", 4.0, "mg", "intravenous", "every 8 hours"),
                 (1, "oral rehydration salts", "oral rehydration salts", 200.0, "mL", "oral",
                  "as needed")),
}

# A dose the patient's own weight or the drug's own range contradicts. Artesunate is 2.4 mg/kg, or
# 3 mg/kg under twenty kilograms, and nifedipine does not reach a hundred milligrams a day.
AS_THE_DOSE_READS: Dict[str, Tuple[Tuple[int, str, float], ...]] = {
    # Her own discharge plan says "praziquantel 40 mg/kg single dose (already administered)", and
    # she weighs 56.4 kg: the order and the narrative both read 1350 mg, which is 24 mg/kg and
    # under-treats a urogenital schistosomiasis. The plan is the side the record asserts twice.
    "PT001211": ((1, "praziquantel", 2256.0),),
    "PT000005": ((9, "nifedipine", 60.0),),
    "PT000773": ((1, "artesunate", 31.5),),
    "PT001040": ((1, "artesunate", 133.4),),
    "PT001319": ((1, "artesunate", 43.5),),
    "EV000443": ((1, "artesunate", 165.1),),
}

# A drug a visit should not have ordered. The name is matched loosely, because a record writes the
# salt as often as the drug: "metoprolol tartrate" is the metoprolol being withdrawn.
AS_THE_ORDERS_READ: Dict[str, Tuple[Tuple[int, str], ...]] = {
    # A second course of oseltamivir four weeks after the influenza it was for, at an admission for
    # the pneumonia that followed it.
    "PT001318": ((2, "oseltamivir"),),
    # Another patient's repeat prescription, continued at the bedside of a woman of eighty-seven
    # whose record holds one condition: a clopidogrel with no vascular disease behind it, a statin
    # with no lipids measured, a baclofen with no spasticity and a metformin with no diabetes --
    # the cerebral palsy and diabetes set of a man thirty years younger. Her amlodipine is the one
    # her hypertension accounts for, and it stays.
    "PT001292": ((1, "clopidogrel"), (1, "atorvastatin"), (1, "baclofen"), (1, "metformin")),
    "PT000731": ((8, "metformin"),),
    # An NSAID in advanced heart failure, where the same visit already orders paracetamol.
    "PT000446": ((10, "ibuprofen"),),
    # A second beta-blocker: the propranolol this visit also orders controls the rate as well as
    # the portal pressure it was started for.
    "PT000428": ((22, "metoprolol"),),
}

# A biodata field and what the rest of the record makes of it.
AS_THE_HEADER_READS: Dict[str, Dict[str, Any]] = {
    # Eight weeks pregnant at the only visit in her record, six months ago, which puts her at
    # about thirty-two weeks now; the header said she was not pregnant at all.
    "PT001412": {"pregnancy_status": "Currently pregnant"},
    # Eighteen weeks pregnant at a visit seventeen months ago, which that pregnancy has long
    # outlasted, on a header that says she has never been pregnant at all.
    "PT000812": {"pregnancy_status": "History of prior pregnancy (not currently pregnant or "
                                     "breastfeeding)"},
    # Breastfeeding at a visit seven months ago, and reassured in its plan that the treatment is
    # compatible with it, on the same header.
    "PT001069": {"pregnancy_status": "History of prior pregnancy (not currently pregnant or "
                                     "breastfeeding)"},
    # Living with her husband and children by her own note, on the same header.
    "PT001407": {"pregnancy_status": "History of prior pregnancy (not currently pregnant or "
                                     "breastfeeding)"},
    # A ruptured tubal ectopic five months ago, and a header that still says she is pregnant.
    "PT000371": {"pregnancy_status": "History of prior pregnancy (not currently pregnant or "
                                     "breastfeeding)"},
    # Thirteen, and in secondary school by her own education field.
    "PT000551": {"occupation": "Secondary school student"},
    # Married on the header, living with his girlfriend in the household; and a Yoruba given name
    # on a Hausa surname in a Hausa, Muslim household.
    "PT000705": {"marital_status": "Cohabiting, not formally married", "name": "Bashir Mohammed"},
}
AS_THE_HOUSEHOLD_READS = {
    # Thirteen years old, and nobody that age has a colleague to share a flat with.
    "PT000656": "Lives with parents and two siblings",
}
# A problem list holding an acute triage label as though it were a condition lived with.
AS_THE_LIST_READS = {"PT000656": (), "PT000661": (),
                    # Alzheimer's disease and Parkinson's disease carried side by side on one
                    # man, four months apart. The dementia belongs to the illness he has.
                    "PT000715": ("Dementia / cognitive decline", "Parkinson's disease",
                                 "Hypertension", "Type 2 Diabetes Mellitus", "Dyslipidemia",
                                 "Obesity"),
                    # A diabetic foot ulcer twice, insulin glargine twice, soluble insulin in
                    # intensive care twice and an HbA1c of 8.1, 9.1, 9.0 and 8.5 per cent -- and
                    # a problem list that never names the diabetes all of it is for.
                    "PT000276": ("Osteoporosis", "Chronic Kidney Disease",
                                 "Type 2 Diabetes Mellitus", "Diabetic foot ulcer")}


# What a planned timeline should read where its own note has been corrected under it. The same
# clause stands in the summary and again in the highlights, so one row settles both; a highlight
# that is left empty is dropped, because a drug that was never given has no highlight.
AS_THE_TIMELINE_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000335": ((2, "observations moved from BP 120/76, PR 85",
                  "observations moved from BP 112/70, PR 98"),
                 (3, "postpartum check 3 weeks after", "postpartum check 7 weeks after")),
    "PT000715": ((2, "Alzheimer's disease dementia", "Dementia in Parkinson's disease"),
                 (2, "Head CT: Features consistent with Alzheimer's disease",
                  "Head CT: Atrophy in keeping with a neurodegenerative dementia"),
                 (2, "money over about 2 years", "money over about a year")),
    "PT000089": ((10, "without a respirator. Fine crackles",
                  "without a respirator, before he trained as an electrician. Fine crackles"),),
    "EV000116": ((19, "without a respirator. Fine crackles",
                  "without a respirator, before he took work at the clinic. Fine crackles"),
                 (20, "without a respirator. Fine crackles",
                  "without a respirator, before he took work at the clinic. Fine crackles")),
    "PT000140": ((3, "without a respirator. Fine crackles",
                  "without a respirator, before he joined the ministry. Fine crackles"),),
    # The eight visits above, as the planned timelines state them, and a snake bite the summary puts
    # in a field a day ago where the note has it in a compound a week ago.
    "PT000138": ((13, "without a respirator. Fine crackles",
                  "without a respirator, before he took work at the bank. Fine crackles"),
                 (14, "without a respirator. Fine crackles",
                  "without a respirator, before he took work at the bank. Fine crackles")),
    "PT000141": ((4, "without a respirator. Fine crackles",
                  "without a respirator, before she trained as a pharmacist. Fine crackles"),
                 (6, "without a respirator. Fine crackles",
                  "without a respirator, before she trained as a pharmacist. Fine crackles")),
    "EV000088": ((12, "without a respirator. Fine crackles",
                  "without a respirator, before she joined the civil service. Fine crackles"),),
    "PT000098": ((22, "without a respirator. Breathless at rest",
                  "without a respirator, before she joined the civil service. Breathless at rest"),),
    "PT000017": ((4, "that worsens during the work week and improves on days off for 3 months, "
                  "working with engine oils and solvents",
                  "that worsens on the days he counts stock in the firm's workshop store and "
                  "improves on days off for 3 months, his hands in engine oils and solvents"),),
    "PT000090": ((3, "that worsens during the work week and improves on days off for 3 months, "
                  "working with engine oils and solvents",
                  "that worsens on the days she bakes injera and improves on the days she does "
                  "not, for 3 months, oiling the mitad and washing up afterwards"),),
    "PT001453": ((1, "that worsens during the work week and improves on days off for 3 months, "
                  "working with engine oils and solvents",
                  "that worsens on the days she cleans the house and settles when she keeps her "
                  "hands dry, for 3 months, with bleach and detergent"),
                 (1, "Occupational irritant contact dermatitis of the hands",
                  "Irritant contact dermatitis of the hands")),
    "EV000370": ((1, "snake bite to the leg while farming, 1 day ago",
                  "snake bite to the leg while clearing the yard of the house where he works, a "
                  "week ago"),),
    # The second admission above, whose planned summary and highlights are the first's copied word
    # for word, down to the two days of abrupt fever and the antiviral it no longer gives.
    "PT001318": ((2, "was admitted to the ward with sudden high fever, dry cough, sore throat, "
                  "headache and marked muscle aches for 2 days.",
                  "was readmitted to the ward a month after the first admission, never fully "
                  "recovered, with fever, a worsening cough and breathlessness for 2 days."),
                 (2, "Diagnosed with Influenza with secondary pneumonia; admitted for oxygen, "
                  "oseltamivir and empirical antibiotics for secondary bacterial pneumonia.",
                  "Diagnosed with a relapse of the pneumonia that followed her influenza; "
                  "admitted for oxygen and intravenous antibiotics."),
                 (2, "oseltamivir 75 mg twice daily", "")),
    # Two household contact screenings and a ventricular septal defect, whose notes read as the
    # adults' they are while the planned summaries above them keep the child's version: a weight on
    # the fifteenth centile, poor weight gain, sweating during feeds, and a screening the coded
    # diagnosis calls an adult's.
    "PT000433": ((4, "with a cough and poor weight gain for 3 weeks",
                  "with a cough and weight loss over 3 weeks"),
                 (4, "Weight on the 15th centile having fallen from the 50th, chest clear, no "
                  "lymphadenopathy",
                  "Weight down since the household contact was diagnosed, chest clear, no "
                  "lymphadenopathy"),
                 (4, "Tuberculosis screening of a child household contact",
                  "Tuberculosis screening of an adult household contact")),
    "PT000369": ((2, "with fast breathing and sweating during feeds with poor weight gain for "
                  "4 weeks",
                  "with breathlessness and sweating on exertion, losing weight despite eating "
                  "well, for 4 weeks"),
                 (2, "Tachypnoeic, weight below the 3rd centile, pansystolic murmur",
                  "Tachypnoeic, pansystolic murmur"),
                 (2, "furosemide, high-calorie feeds, echocardiogram and cardiology referral for "
                  "surgical closure, immunisations and RSV precautions.",
                  "furosemide, a high-calorie diet, echocardiogram and cardiology referral for "
                  "surgical closure.")),
    # A child's version of a visit whose note reads as the adult's it is: a man of twenty-eight,
    # seventy-one kilograms, screened as a household contact of an adult with tuberculosis, whose
    # planned summary has him gaining weight poorly and sitting on the fifteenth centile, and
    # names the visit a child's screening where the coded diagnosis says an adult's.
    "PT000310": ((10, "with a cough and poor weight gain for 3 weeks",
                  "with a cough and 5 kg of weight loss over 3 weeks"),
                 (10, "Weight on the 15th centile having fallen from the 50th, chest clear, no "
                  "lymphadenopathy",
                  "Five kilograms down since the last visit, chest clear, no lymphadenopathy"),
                 (10, "Tuberculosis screening of a child household contact",
                  "Tuberculosis screening of an adult household contact"),
                 (14, "without a respirator. Fine crackles",
                  "without a respirator, before he took up riding. Fine crackles")),
    # The second of those two visits, as the planned timeline states it: a mother who brought "his"
    # in, and a concern for a daughter this record has no trace of.
    "PT001434": ((2, "Johan's mother brought his in describing",
                  "A relative Johan lives with brought him in describing"),
                 (2, "that had begun affecting his schoolwork.",
                  "that had begun keeping him away from work."),
                 (2, "His mother was deeply anxious throughout the evaluation, caught between "
                  "concern for his daughter and uncertainty",
                  "The relative was deeply anxious throughout the evaluation, caught between "
                  "concern for him and uncertainty")),
    # The two visits above, as the planned timeline states them. Visit 16's summary promises an
    # ultrasound its own note says was never done; the note is where the stay is recorded, so the
    # promise moves to the discharge plan and the summary states the stay.
    "PT000435": ((6, "after years of quarrying and stone crushing without a respirator",
                  "after years on building sites where concrete and stone were cut without a "
                  "respirator"),
                 (16, "admitted for IV ceftriaxone for pyelonephritis/urosepsis with renal "
                  "ultrasound, switch to oral based on culture.",
                  "readmitted a month after the first for IV ceftriaxone, switched to oral on "
                  "culture, with a renal ultrasound to follow as an outpatient.")),
    # The admission above, as the planned timeline states it: the amputation the record never dates
    # belongs in the background it recites.
    "PT000330": ((12, "with cerebral palsy since early childhood.",
                  "with cerebral palsy since early childhood and a below-knee amputation four "
                  "months earlier for diabetic foot sepsis."),),
    # The second admission's summary and highlights, copied from the first word for word: the same
    # five weeks of cough, the same four kilograms, the same crackles and the same suspicion of a
    # tuberculosis its own visit excluded.
    "PT000932": ((2, "was admitted to the ward with a persistent dry to productive cough for 5 "
                  "weeks. Low-grade fever, weight loss of 4 kg, coarse crackles in the right "
                  "upper zone. Diagnosed with Chronic cough with suspected pulmonary "
                  "tuberculosis; sputum GeneXpert and chest X-ray done; trial of intranasal "
                  "steroid for postnasal drip, stop smoking and avoid smoke from cooking fires.",
                  "was readmitted to the ward with a cough that had not settled since her "
                  "admission 3 months earlier, less frequent but still present. Low-grade fever "
                  "on arrival, chest clear with no respiratory distress, no night sweats or "
                  "haemoptysis. Diagnosed with Chronic cough, tuberculosis excluded; repeat "
                  "sputum GeneXpert and chest X-ray both negative, intranasal steroid for "
                  "postnasal drip continued to completion, avoid smoke from cooking fires."),
                 (2, "Low-grade fever, weight loss of 4 kg, coarse crackles in the right upper "
                  "zone",
                  "Low-grade fever on arrival, chest clear with no respiratory distress"),
                 (2, "Chronic cough with suspected pulmonary tuberculosis",
                  "Chronic cough, tuberculosis excluded")),
    # The same strain, as the two planned timelines state it.
    "PT000126": ((20, "carrying at work.", "carrying at home."),
                 (20, "Work-related muscle strain", "Muscle strain of the neck and shoulder"),
                 (20, "stretching programme, workplace ergonomic adjustments and a fitness note "
                  "for modified duties.",
                  "a stretching programme and advice on lifting at home.")),
    "PT000211": ((17, "with a cough and poor weight gain for 4 weeks",
                  "with a cough and weight loss over 4 weeks"),
                 (17, "Weight on the 15th centile having fallen from the 50th, chest clear, no "
                  "lymphadenopathy",
                  "Weight down since his wife was diagnosed, chest clear, no lymphadenopathy"),
                 (17, "Tuberculosis screening of a child household contact",
                  "Tuberculosis screening of an adult household contact"),
                 (21, "carrying at work.", "carrying at home."),
                 (21, "Work-related muscle strain", "Muscle strain of the neck and shoulder"),
                 (21, "stretching programme, workplace ergonomic adjustments and a fitness note "
                  "for modified duties.",
                  "a stretching programme and advice on lifting at home.")),
    # The three visits above, as the planned timeline and its highlights state them. Visit 1's
    # highlights quote an INR and a platelet count the panel beneath them never reported.
    "PT000086": ((1, "(Child-Pugh C)", "(Child-Pugh B)"),
                 (1, "INR 1.7", "INR 1.4"),
                 (1, "Platelet Count 98 x10^9/L", "Platelet Count 97 x10^9/L"),
                 (22, "carrying at work.", "carrying in the household."),
                 (22, "Work-related muscle strain", "Muscle strain of the neck and shoulder"),
                 (22, "stretching programme, workplace ergonomic adjustments and a fitness note "
                  "for modified duties.",
                  "a stretching programme and advice on lifting at home."),
                 (24, "with a positive hepatitis C antibody found at blood donation 2 months ago, "
                  "with mild tiredness.",
                  "with a reactive hepatitis C antibody and mild tiredness."),
                 (24, "sofosbuvir/daclatasvir for 24 weeks given cirrhosis,",
                  "sofosbuvir/daclatasvir for 12 weeks,"),
                 (24, "Chronic hepatitis C with cirrhosis",
                  "Chronic hepatitis C on known hepatitis B cirrhosis")),
    # The two gastritis reviews whose highlight quotes the negative antigen their own panel no
    # longer holds: the record's bleeding ulcers either side of them read positive and no
    # eradication was given until the last of them, so the reviews between read positive too. The
    # phrasing is the one the record's seven positive highlights use.
    "PT000053": ((8, "Helicobacter pylori Stool Antigen: Negative",
                  "Helicobacter pylori Stool Antigen: H. pylori antigen Positive"),
                 (16, "Helicobacter pylori Stool Antigen: Negative",
                  "Helicobacter pylori Stool Antigen: H. pylori antigen Positive")),
    # The same assault, as the planned timeline and its highlights state it.
    "PT000446": ((10,
                  "injuries from being hit and kicked by a partner about 6 hours ago",
                  "injuries from being hit and kicked by a relative in her household about 6 "
                  "hours ago"),
                 (10,
                  "Diagnosed with Injuries from intimate partner physical assault",
                  "Diagnosed with Injuries from physical assault by a household member"),
                 (10,
                  "Injuries from intimate partner physical assault",
                  "Injuries from physical assault by a household member"),
                 ),
    # The same visit, as the planned timeline and its highlights state it.
    "PT000124": ((15, "consistent with new\u2011onset Type 1 Diabetes presenting in diabetic "
                  "ketoacidosis",
                  "consistent with diabetic ketoacidosis complicating his known type 2 diabetes"),
                 (15, "New onset Type 1 Diabetes Mellitus with diabetic ketoacidosis",
                  "Diabetic ketoacidosis in type 2 diabetes mellitus")),
    # A four-month-old discharged on an adult's observations.
    "EV000096": ((1, "to BP 112/74, PR 70 by day 5", "to BP 86/52, PR 128 by day 5"),),
    # The summary of the visit above, which states the missed insulin twice.
    "EV000250": ((1, "insulin doses missed during illness",
                  "diabetes tablets stopped during illness"),
                 (1, "infection or missed insulin most likely",
                  "infection or the stopped tablets most likely")),
    # Infant wording and a centile his own weight denies, on an eight-year-old.
    "PT000241": ((3, "fast breathing and sweating during feeds with poor weight gain for "
                  "2 weeks",
                  "fast breathing and sweating on exertion, tiring quickly at play, for "
                  "2 weeks"),
                 (3, "Tachypnoeic, weight below the 3rd centile, pansystolic murmur",
                  "Tachypnoeic, weight on the 50th centile, pansystolic murmur"),
                 (3, "furosemide, high-calorie feeds, echocardiogram",
                  "furosemide, a high-calorie diet, echocardiogram")),
    # Menopause as the account of amenorrhoea in a woman under palliative care for a cervical
    # carcinoma, and the hormones another pass withdrew from her orders.
    "PT000197": ((18, "with periods stopping 6 weeks ago",
                  "with periods that stopped after her cancer treatment"),
                 (20, "with periods stopping 3 months ago",
                  "with three months of symptoms despite venlafaxine, her periods having stopped "
                  "after her cancer treatment"),
                 (18, "hormone replacement therapy with lowest effective dose and review, bone "
                  "health with calcium and vitamin D, cervical and breast screening",
                  "venlafaxine rather than the hormone replacement her metastatic cancer and "
                  "anticoagulation rule out, and bone health with calcium and vitamin D"),
                 (20, "hormone replacement therapy with lowest effective dose and review, bone "
                  "health with calcium and vitamin D, cervical and breast screening",
                  "venlafaxine continued with sleep hygiene, hormone replacement still ruled out "
                  "by her metastatic cancer and her anticoagulation, and bone health with calcium "
                  "and vitamin D"),
                 (18, "estradiol transdermal patch 50 mcg once weekly",
                  "venlafaxine 37.5 mg once daily"),
                 (20, "estradiol transdermal patch 50 mcg once weekly",
                  "venlafaxine 37.5 mg once daily"),
                 (18, "micronised progesterone 200 mg once daily", ""),
                 (20, "micronised progesterone 200 mg once daily", "")),
}


def _the_highlight_settled(highlights: Dict[str, Any], was: str, instead: str) -> int:
    """Correct every highlight of one visit that holds a passage, in place.

    Args:
        highlights: The visit's `key_highlights`, corrected in place.
        was: The passage as the highlight holds it.
        instead: What it should read, or the empty string to drop the highlight.

    Returns:
        How many highlights changed.
    """
    changed = 0
    for kind, listed in highlights.items():
        if not isinstance(listed, list):
            continue
        settled = [the_passage_settled(str(one), was, instead) for one in listed]
        kept = [one for one in settled if one.strip()]
        if kept != listed:
            changed += sum(1 for before, after in zip(listed, settled) if before != after)
            highlights[kind] = kept
    return changed


def the_timeline_settled(patient: Dict[str, Any]) -> int:
    """Bring one record's planned timeline to what the notes beneath it now say, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.

    Returns:
        How many summaries and highlights changed.
    """
    changed = 0
    for event, was, instead in AS_THE_TIMELINE_SHOULD_READ.get(patient["mrn_no"]) or ():
        for entry in patient.get("expected_event_timeline") or ():
            if entry.get("event_index") != event:
                continue
            written = str(entry.get("encounter_summary") or "")
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                entry["encounter_summary"] = settled
                changed += 1
            changed += _the_highlight_settled(entry.get("key_highlights") or {}, was, instead)
    return changed


# A coded diagnosis whose own name or classification says the wrong disease, as
# (visit, the name it carries, the name it should read, the WHO code it should carry).
AS_THE_CODE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    # G30.9 is Alzheimer's disease, on a record whose other visit diagnoses Parkinson's disease
    # four months earlier. F02.80 is the dementia of that illness.
    "PT000715": ((2, "Alzheimer's disease dementia", "Dementia in Parkinson's disease", "F02.80"),),
    # The note beside it says she is six weeks pregnant by dates, not eight.
    "PT001412": ((1, "Pregnant state, incidental (8 weeks' gestation)",
                  "Pregnant state, incidental (6 weeks' gestation)", "Z33.1"),),
    # The same miscoding on a man of seventy-two: E10.1 is ketoacidosis in type 1 diabetes, and
    # his own note lists type 2 in the past medical history two sentences above the assessment.
    "PT000124": ((15, "Type 1 Diabetes Mellitus with Diabetic Ketoacidosis",
                  "Diabetic ketoacidosis in type 2 diabetes mellitus", "E11.1"),),
    # E10.1 is ketoacidosis in type 1 diabetes. Every other visit in this record codes E11, the
    # note calls the diabetes type 2 in as many words, and he is seventy-four.
    "EV000250": ((1, "Diabetic ketoacidosis", "Diabetic ketoacidosis in type 2 diabetes mellitus",
                  "E11.1"),),
}


def the_codes_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Give one record's miscoded diagnoses the name and the code they should carry, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many codes changed.
    """
    changed = 0
    for event, was, instead, code in AS_THE_CODE_READS.get(mrn) or ():
        for encounter in _at(encounters, event):
            for diagnosis in encounter["metadata"].get("diagnoses") or []:
                if diagnosis.get("name") != was:
                    continue
                diagnosis["name"] = instead
                diagnosis["icd10_code"] = code
                changed += 1
    return changed


# A figure a panel records that the record around it denies, as (visit, panel, the indication that
# tells one run of it from another or `None` where there is only one, metric, what it reads, what
# it should read). The note quoting it is corrected by `AS_THE_NOTE_SHOULD_READ`.
AS_THE_PANEL_READS: Dict[str, Tuple[Tuple[int, str, Optional[str], str, str, str], ...]] = {
    # The admission screen and the metabolic panel beside it report two different creatinines on
    # the same morning, and the days after drop the figure to 60 and the urea to 2 overnight. The
    # metabolic panel is the side the narrative and the eGFR agree with, so the screen comes to
    # it and the days after settle towards it instead of undershooting it.
    "PT000715": ((1, "Admission Screen", "Baseline assessment", "Creatinine",
                  "60 umol/L", "105 umol/L"),
                 (1, "Electrolytes and Renal Function", "Daily monitoring", "Creatinine",
                  "60 umol/L", "88 umol/L"),
                 (1, "Electrolytes and Renal Function", "Pre\u2011discharge assessment",
                  "Creatinine", "60 umol/L", "82 umol/L"),
                 (1, "Electrolytes and Renal Function", "Daily monitoring",
                  "Estimated Glomerular Filtration Rate",
                  "98 mL/min/1.73m2", "79 mL/min/1.73m2"),
                 (1, "Electrolytes and Renal Function", "Pre\u2011discharge assessment",
                  "Estimated Glomerular Filtration Rate",
                  "98 mL/min/1.73m2", "85 mL/min/1.73m2"),
                 (1, "Electrolytes and Renal Function", "Daily monitoring", "Urea",
                  "2 mmol/L", "6 mmol/L"),
                 (1, "Electrolytes and Renal Function", "Pre\u2011discharge assessment", "Urea",
                  "2 mmol/L", "5 mmol/L")),
    # A stool antigen that alternates with the visit it is run at: negative at three and a half
    # years and at two, then positive at every bleeding ulcer from fifteen months on -- seven of
    # them -- and negative again at the three gastritis reviews wedged between those bleeds, with
    # no eradication given anywhere in between. An untreated infection does not clear itself three
    # times, so the three reviews read as the bleeds either side of them do. The negative a month
    # ago is left standing: by then the course promised at the last bleed had been given, and it is
    # what a cleared infection looks like.
    "PT000053": ((8, "Helicobacter pylori Stool Antigen", None, "H. pylori antigen",
                  "Negative", "Positive"),
                 (16, "Helicobacter pylori Stool Antigen", None, "H. pylori antigen",
                  "Negative", "Positive"),
                 (18, "Helicobacter pylori Stool Antigen", None, "H. pylori antigen",
                  "Negative", "Positive"),
                 # Visit 25 runs the stool antigen twice and reports it both ways. Its own note
                 # says the test is negative and no eradication is required, and the other panel
                 # of the pair reads not detected.
                 (25, "Helicobacter pylori Stool Antigen", None, "H. pylori antigen",
                  "Positive", "Negative")),
    # An admission screen reporting a well man, under a narrative that reads his day as a sick one:
    # anaemia at 8.4, white cells at 16.8, a sodium of 131, a potassium of 3.2, a creatinine of 155
    # and a glucose of 3.1, none of which the panels hold. The days after decide it -- the second
    # day's sodium of 134 and potassium of 3.6 are an improvement on 131 and 3.2 and a worsening on
    # 136 and 3.9, the fifth day's haemoglobin of 8.0 is the narrative's anaemia and not the
    # panel's 10.4 -- so the screen comes to the narrative, and the counts either side of it with
    # their haematocrit and cell count recomputed from the haemoglobin they now report.
    "PT000330": ((12, "Admission Screen", "Admission baseline", "Haemoglobin",
                  "10.4 g/dL", "8.4 g/dL"),
                 (12, "Admission Screen", "Admission baseline", "White cell count",
                  "4.6 x10^9/L", "16.8 x10^9/L"),
                 (12, "Admission Screen", "Admission baseline", "Sodium",
                  "136 mmol/L", "131 mmol/L"),
                 (12, "Admission Screen", "Admission baseline", "Potassium",
                  "3.9 mmol/L", "3.2 mmol/L"),
                 (12, "Admission Screen", "Admission baseline", "Creatinine",
                  "44 umol/L", "155 umol/L"),
                 (12, "Admission Screen", "Admission baseline", "Random blood glucose",
                  "7.1 mmol/L", "3.1 mmol/L"),
                 (12, "Full Blood Count", "Admission baseline", "Haemoglobin",
                  "10.2 g/dL", "8.4 g/dL"),
                 (12, "Full Blood Count", "Admission baseline", "White cell count",
                  "4.6 x10^9/L", "16.8 x10^9/L"),
                 (12, "Full Blood Count", "Admission baseline", "Haematocrit",
                  "28.9 %", "23.8 %"),
                 (12, "Full Blood Count", "Admission baseline", "Red Blood Cell Count",
                  "3.1 x10^12/L", "2.6 x10^12/L"),
                 (12, "Full Blood Count", "Every second day monitoring", "Haemoglobin",
                  "10.1 g/dL", "8.1 g/dL"),
                 (12, "Full Blood Count", "Every second day monitoring", "White cell count",
                  "10.0 x10^9/L", "12.5 x10^9/L"),
                 (12, "Full Blood Count", "Every second day monitoring", "Haematocrit",
                  "30.1 %", "24.1 %"),
                 (12, "Full Blood Count", "Every second day monitoring", "Red Blood Cell Count",
                  "3.3 x10^12/L", "2.6 x10^12/L")),
    # The glycated haemoglobin averages three months, so it cannot be 7.6% at a visit a fortnight
    # earlier and 10.0% here; the fasting glucose of 150 mg/dL in the same panel says near eight.
    "PT000342": ((27, "Hemoglobin A1c", None, "HbA1c", "10.0 %", "7.9 %"),),
    # A four-month-old whose creatinine climbs from 17 to 60 over the three days he spends feeding
    # well and going home. The dehydration was corrected by hour twelve and the figures say so
    # until hour forty-eight, where they turn around for no reason the record gives.
    "EV000096": ((1, "Electrolytes and Renal Function", "48 h after admission",
                  "Creatinine", "60 umol/L", "16 umol/L"),
                 (1, "Electrolytes and Renal Function", "48 h after admission",
                  "Estimated Glomerular Filtration Rate", "34 mL/min/1.73m2",
                  "120 mL/min/1.73m2"),
                 (1, "Electrolytes and Renal Function", "72 h after admission",
                  "Creatinine", "52 umol/L", "15 umol/L"),
                 (1, "Electrolytes and Renal Function", "72 h after admission",
                  "Estimated Glomerular Filtration Rate", "39 mL/min/1.73m2",
                  "120 mL/min/1.73m2"),
                 (1, "Electrolytes and Renal Function", "96 h after admission",
                  "Creatinine", "49 umol/L", "14 umol/L"),
                 (1, "Electrolytes and Renal Function", "96 h after admission",
                  "Estimated Glomerular Filtration Rate", "41 mL/min/1.73m2",
                  "120 mL/min/1.73m2")),
    # A kidney that reads 90 mL/min at twenty-two months and 7 at fourteen, with no visit between
    # them and no acute event in either note. The record asserts the failure seven times over --
    # three visits code stage 5, two notes call it his usual raised baseline, the problem list
    # carries it -- so the earlier figures are the half that moves, and they move onto the path
    # that gets there: a diabetic nephropathy at stage 2, then 3a, then 3b.
    "EV000018": ((4, "Electrolytes and Renal Function", None, "Creatinine",
                  "70 umol/L", "100 umol/L"),
                 (4, "Electrolytes and Renal Function", None,
                  "Estimated Glomerular Filtration Rate", "91 mL/min/1.73m2",
                  "68 mL/min/1.73m2"),
                 (8, "Electrolytes and Renal Function", None, "Creatinine",
                  "74 µmol/L", "145 µmol/L"),
                 (8, "Electrolytes and Renal Function", None,
                  "Estimated Glomerular Filtration Rate", "90 mL/min/1.73m2",
                  "44 mL/min/1.73m2")),
}

# A reference range belonging to a different body, as (visit, panel, metric, what it reads, what it
# should read). The flag beside it is `let_each_result_be_flagged_by_its_own_range`'s to recompute.
AS_THE_RANGE_READS: Dict[str, Tuple[Tuple[int, str, str, str, str], ...]] = {
    # An adult's blood counts judging a three-week-old's. A newborn's haemoglobin, haematocrit,
    # cell volume and cell haemoglobin are all higher than an adult's, and the range beside each of
    # his was the adult one -- the haemoglobin's in g/L against a value in g/dL -- so four results
    # that are ordinary for his age were marked abnormal and one that is raised was marked against
    # the wrong scale.
    "EV000096": ((1, "Full Blood Count", "Haemoglobin", "130-170 g/L", "12.7-18.0 g/dL"),
                 (1, "Full Blood Count", "Hematocrit", "40-50 %", "42-62 %"),
                 (1, "Full Blood Count", "Mean Cell Volume", "80-100 fL", "88-110 fL"),
                 (1, "Full Blood Count", "Mean Cell Haemoglobin", "27-33 pg", "29-37 pg")),
}


def the_ranges_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Judge one record's results against the ranges its own body has, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many ranges changed.
    """
    changed = 0
    for event, panel, metric, was, instead in AS_THE_RANGE_READS.get(mrn) or ():
        for encounter in _at(encounters, event):
            for result in encounter.get("lab_results") or []:
                if result.get("panel_name") != panel:
                    continue
                for reading in result.get("metrics") or []:
                    if reading.get("name") == metric and reading.get("reference_range") == was:
                        reading["reference_range"] = instead
                        changed += 1
    return changed


def the_panels_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Correct one record's recorded figures, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many figures changed.
    """
    changed = 0
    for event, panel, indication, metric, was, instead in AS_THE_PANEL_READS.get(mrn) or ():
        for encounter in _at(encounters, event):
            for result in encounter.get("lab_results") or []:
                if result.get("panel_name") != panel:
                    continue
                if indication is not None and result.get("indication") != indication:
                    continue
                for reading in result.get("metrics") or []:
                    if reading.get("name") == metric and reading.get("observed_value") == was:
                        reading["observed_value"] = instead
                        changed += 1
    return changed


# A panel whose name misspells the test it ran, as (visit, the name it carries, the name it should
# read). The corpus names this test two hundred and sixty-six times; these three spell it wrong, and
# a highlight quoting the test by its own name then finds nothing in the visit to be read against.
AS_THE_PANEL_IS_NAMED: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000008": ((9, "Urine Albumine-Creatinine Ratio", "Urine Albumin-Creatinine Ratio"),),
    "PT000051": ((14, "Urine Albumine-Creatinine Ratio", "Urine Albumin-Creatinine Ratio"),),
    "PT000061": ((23, "Urine Album\u2011Creatinine Ratio", "Urine Albumin\u2011Creatinine Ratio"),),
}


def the_panel_names_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Give one record's panels the name the corpus calls the test they ran, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many panel names changed.
    """
    changed = 0
    for event, was, instead in AS_THE_PANEL_IS_NAMED.get(mrn) or ():
        for encounter in _at(encounters, event):
            for result in encounter.get("lab_results") or []:
                if result.get("panel_name") == was:
                    result["panel_name"] = instead
                    changed += 1
    return changed


# A diagnosis a visit should carry and does not, as (visit, name, WHO code). A code list enumerates
# what the visit is about, so a cancer found and handed to an oncology service belongs on the
# reviews that follow it.
AS_THE_CODE_IS_CARRIED: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    # The hepatocellular carcinoma found at the admission 210 days ago, absent from all three of
    # the chronic-disease reviews since. Nothing in their prose names it either way.
    "PT000428": ((26, "Hepatocellular carcinoma", "C22.0"),
                 (28, "Hepatocellular carcinoma", "C22.0"),
                 (29, "Hepatocellular carcinoma", "C22.0")),
}


def the_codes_carried(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Give one record's visits the diagnoses they should carry, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many codes were added.
    """
    added = 0
    for event, name, code in AS_THE_CODE_IS_CARRIED.get(mrn) or ():
        for encounter in _at(encounters, event):
            coded = encounter["metadata"].setdefault("diagnoses", [])
            if any(str(one.get("name") or "") == name for one in coded):
                continue
            coded.append({"name": name, "icd10_code": code})
            added += 1
    return added


# A note written in the wrong shape for the visit it belongs to: an outpatient review, in the four
# headings of a clinic note, on a five-night admission whose panels run Day 1 to Day 5. Fifteen
# notes in the corpus carry a type their own headings contradict; this one also quotes a
# haemoglobin, a potassium and a creatinine none of its panels hold, and its planned summary and
# highlights are the previous admission's copied word for word. The stay is what the record can
# show -- the panels, the radiograph, the drug and the coded diagnosis are all its own -- so the
# note is written again as the discharge summary it says it is, from those.
AS_THE_NOTE_IS_WRITTEN: Dict[str, Tuple[Tuple[int, Dict[str, str]], ...]] = {
    "EV000394": ((2, {
        "reason": "Severe cholera with life\u2011threatening dehydration, the fourth such "
                  "episode, on a background of type 2 diabetes mellitus and alcohol dependence. "
                  "Treatment started: Ringer\u2019s lactate by protocol until euvolaemic, oral "
                  "rehydration salts once able to drink, a single dose of doxycycline on "
                  "admission, four\u2011hourly glucose with a review of the home diabetic "
                  "regimen, and thiamine with watch for alcohol withdrawal.",
        "daily_notes":
            "Day\u202f1: Momoh Koroma arrived with sudden profuse watery rice\u2011water "
            "diarrhoea and leg cramps, with very poor skin turgor and signs of severe "
            "dehydration. Vitals were BP 85/50\u202fmmHg, pulse 150\u202fbpm, temperature "
            "36.7\u202f\u00b0C, respiratory rate 18\u202f/min and oxygen saturation "
            "96\u202f%, at 65.6\u202fkg and 178\u202fcm; he was isolated to prevent "
            "transmission. The stool culture isolated Vibrio cholerae. The first panel showed a "
            "sodium of 130\u202fmmol/L, a potassium of 2.8\u202fmmol/L, a creatinine of "
            "2.0\u202fmg/dL, a chloride of 95\u202fmmol/L, a bicarbonate of 14\u202fmmol/L, a "
            "urea of 14\u202fmmol/L and a filtration rate of 32\u202fmL/min/1.73m2, and the "
            "arterial gas a pH of 7.28 with a pCO\u2082 of 30\u202fmmHg, a bicarbonate of "
            "14\u202fmmol/L, a base excess of \u221210\u202fmmol/L, a lactate of "
            "3.8\u202fmmol/L and a pO\u2082 of 80\u202fmmHg. The full blood count read a "
            "haemoglobin of 13.1\u202fg/dL, a haematocrit of 40.8\u202f%, white cells of "
            "11,274/\u00b5L and platelets of 250,000/\u00b5L, with a mean cell volume of "
            "72\u202ffL, a mean cell haemoglobin of 24\u202fpg, a mean cell haemoglobin "
            "concentration of 34\u202fg/dL and 60\u202f% neutrophils to 30\u202f% "
            "lymphocytes. Ringer\u2019s lactate was run "
            "by protocol and doxycycline 300\u202fmg given as a single dose. The two repeat "
            "panels that day brought the sodium to 132 and then 135\u202fmmol/L, the potassium "
            "to 3.0 and then 3.4\u202fmmol/L, the creatinine to 1.5\u202fmg/dL and the "
            "filtration rate to 45\u202fmL/min/1.73m2, and the six\u2011hour gas had "
            "corrected to a pH of 7.40 with a bicarbonate of 18\u202fmmol/L and a lactate of "
            "1.5\u202fmmol/L.\n"
            "Day\u202f2: the diarrhoea decreased in frequency and he began tolerating oral "
            "fluids, with no further vomiting or abdominal pain. The sodium rose to 136 and then "
            "138\u202fmmol/L, the potassium to 3.5 and then 3.8\u202fmmol/L, the bicarbonate "
            "to 20 and then 22\u202fmmol/L, and the creatinine fell to 0.6\u202fmg/dL with a "
            "filtration rate of 116\u202fmL/min/1.73m2.\n"
            "Day\u202f3: the sodium was 138\u202fmmol/L, the potassium 4.0\u202fmmol/L, the "
            "bicarbonate 24\u202fmmol/L and the creatinine 1.1\u202fmg/dL with a filtration "
            "rate of 65\u202fmL/min/1.73m2. The repeat full blood count showed white cells of "
            "8,455/\u00b5L with the haemoglobin steady at 13.0\u202fg/dL, the haematocrit at "
            "40.8\u202f%, a mean cell volume of 73\u202ffL, a mean cell haemoglobin of "
            "25.1\u202fpg, a mean cell haemoglobin concentration of 34.4\u202fg/dL, "
            "platelets of 260,000/\u00b5L and 58\u202f% neutrophils to 32\u202f% "
            "lymphocytes.\n"
            "Day\u202f4: the sodium was 139\u202fmmol/L, the potassium 4.1\u202fmmol/L, the "
            "bicarbonate 25\u202fmmol/L, the urea 4.2\u202fmmol/L and the creatinine "
            "1.05\u202fmg/dL with a filtration rate of 69\u202fmL/min/1.73m2. He showed no "
            "sign of withdrawal and his glucose stayed in range on the four\u2011hourly "
            "checks.\n"
            "Days\u202f5 and 6: the pre\u2011discharge panel read a sodium of "
            "140\u202fmmol/L, a potassium of 4.2\u202fmmol/L, a bicarbonate of "
            "26\u202fmmol/L and a creatinine of 1.01\u202fmg/dL with a filtration rate of "
            "72\u202fmL/min/1.73m2. Oral intake was adequate, the urine output was above half a "
            "millilitre per kilogram per hour, and the discharge brief was completed.",
        "assessment":
            "Severe cholera with life\u2011threatening dehydration, responding to aggressive "
            "fluid replacement. The hyponatraemia, hypokalaemia and metabolic acidosis have "
            "corrected in turn, the acid\u2011base status is normal at a pH of 7.40 with a "
            "bicarbonate of 26\u202fmmol/L, and the filtration rate has come back from 32 to "
            "72\u202fmL/min/1.73m2, close to his own baseline. There is no secondary infection. "
            "The course mirrors his three earlier cholera admissions, sixteen, fourteen and "
            "twelve months ago, each "
            "treated with the same Ringer\u2019s lactate, oral rehydration salts and "
            "single\u2011dose doxycycline; four episodes in sixteen months is what makes the "
            "household water source, rather than this admission, the thing that has to change. "
            "His type 2 diabetes was reviewed on the four\u2011hourly glucose and his home "
            "regimen confirmed before discharge, and he was watched for alcohol withdrawal "
            "throughout with thiamine cover.",
        "operative_log": None,
        "observations":
            "Admission observations were BP 85/50\u202fmmHg, pulse 150\u202fbpm, temperature "
            "36.7\u202f\u00b0C, respiratory rate 18\u202f/min and oxygen saturation "
            "96\u202f%, the pulse and pressure of a gastrointestinal fluid loss in the "
            "life\u2011threatening range. Serial observations showed the pulse falling to "
            "65\u202fbpm and the blood pressure rising to 130/90\u202fmmHg by day\u202f6 as "
            "the deficit was replaced. Stool frequency and volume, urine output and "
            "four\u2011hourly capillary glucose were charted throughout; isolation precautions "
            "were kept for the duration of the diarrhoea."}),),
    "EV000442": ((2, {
        "admission_diagnosis": "Enteric fever relapse (severe)",
        "discharge_diagnosis": "Enteric fever relapse",
        "hospital_course_narrative":
            "Bereket Alemayehu, 88 years old and retired from government service, was admitted "
            "with five days of step\u2011wise rising fever, frontal headache, abdominal "
            "discomfort, constipation and loss of appetite. He had been treated for enteric "
            "fever four years earlier in the outpatient clinic with seven days of azithromycin "
            "and three of paracetamol, and again 21 months ago in the emergency department for a "
            "complicated episode with suspected perforation, with seven days of ceftriaxone; "
            "both courses were completed.\n\n"
            "Day\u202f1: he was febrile at 38.9\u202f\u00b0C, toxic\u2011looking and "
            "dehydrated, with a distended tender abdomen and guarding and a mental state "
            "fluctuating between alert and occasionally confused, at an early warning score of "
            "4. His blood pressure was 116/76\u202fmmHg, his pulse 85\u202fbpm, his "
            "respiratory rate 18\u202f/min and his oxygen saturation 97\u202f% on room air, at "
            "70.1\u202fkg and 152.9\u202fcm. The malaria rapid test was negative for P. "
            "falciparum HRP2 antigen. The full blood count showed a haemoglobin of "
            "16.1\u202fg/dL, a white cell count of 2.1\u202f\u00d710\u2079/L \u2013 the "
            "leucopenia of typhoid \u2013 platelets of 211\u202f\u00d710\u2079/L and a red "
            "cell count of 5.95\u202f\u00d710\u00b9\u00b2/L. Liver function was normal with "
            "an alanine aminotransferase of 44\u202fU/L and a bilirubin of "
            "18\u202f\u00b5mol/L, and the renal panel read a sodium of 138\u202fmmol/L, a "
            "potassium of 4.2\u202fmmol/L and a filtration rate of "
            "120\u202fmL/min/1.73m2. Intravenous ceftriaxone 2\u202fg once daily was started "
            "with paracetamol 1000\u202fmg four times daily, and the abdomen was examined "
            "serially with surgical review booked for the suspected perforation.\n\n"
            "Day\u202f2: the blood culture grew Salmonella Typhi at 48 hours and the isolate "
            "was sent for antimicrobial susceptibility testing. The renal and liver panels were "
            "unchanged.\n\n"
            "Day\u202f3: the fever began to settle and the abdominal distension and guarding "
            "eased; no perforation declared itself on serial examination and the surgical review "
            "found none. The repeat full blood count showed the white cell count recovered to "
            "8.7\u202f\u00d710\u2079/L with the haemoglobin and platelets stable, and the "
            "renal panel held with a sodium of 139\u202fmmol/L and a potassium of "
            "4.1\u202fmmol/L.\n\n"
            "Days\u202f4 and 5: he was afebrile, eating, no longer confused and walking with "
            "help, having completed five of the seven ceftriaxone days in hospital. He was "
            "counselled on hand hygiene, safe drinking water and adherence, the likely sources "
            "of reinfection were gone through with him, and the discharge was completed. "
            "Observations on admission: BP 116/76\u202fmmHg, PR 85\u202fbpm, Temp "
            "38.9\u202f\u00b0C, RR 18\u202f/min, SpO\u2082 97\u202f%. Observations on "
            "discharge (Day\u202f5): BP 134/94\u202fmmHg, PR 66\u202fbpm.",
        "discharge_condition":
            "Afebrile, no longer confused, abdomen soft and no longer guarding, eating and "
            "walking with help, white cell count recovered to "
            "8.7\u202f\u00d710\u2079/L",
        "post_discharge_plan":
            "1. Complete the remaining two days of the seven\u2011day ceftriaxone course, then "
            "the standard oral azithromycin course per national guidelines to finish "
            "treatment.\n"
            "2. Paracetamol 1000\u202fmg orally four times daily as needed for fever, for up to "
            "three days.\n"
            "3. Follow up the antimicrobial susceptibility result on the Salmonella Typhi "
            "isolate; a resistant organism changes the oral drug.\n"
            "4. Strict hand hygiene and safe drinking water, with the household source "
            "reviewed.\n"
            "5. Return at once with a return of fever, severe abdominal pain, vomiting, melaena "
            "or any change in mental state.\n"
            "6. District health centre review in seven days."}),),
    "EV000039": ((7, {
        "admission_diagnosis": "Neck lymphadenopathy suspicious for malignancy or tuberculosis "
                               "(severe)",
        "discharge_diagnosis": "Neck lymphadenopathy suspicious for malignancy or tuberculosis",
        "hospital_course_narrative":
            "Background: osteoarthritis, obesity, hypertension, chronic lower back pain and type "
            "2 diabetes, all stable, with the home medication continued unchanged through the "
            "stay. Baraka Mwakasege, a 57\u2011year\u2011old civil servant, was admitted for "
            "the investigation of a lump in the neck he had noticed two weeks earlier.\n\n"
            "Day\u202f1 (06:00): a 3\u202fcm hard, fixed, painless cervical node was palpable "
            "with a supraclavicular node beside it; he was comfortable, with a pain score of 5 "
            "over the node and an early warning score of 1. His blood pressure was "
            "120/72\u202fmmHg, his pulse 79\u202fbpm, his temperature 36.9\u202f\u00b0C, his "
            "respiratory rate 15\u202f/min and his oxygen saturation 97\u202f% on room air, at "
            "109.6\u202fkg and 176.5\u202fcm. He had no fever, no night sweats, no weight loss "
            "and no dysphagia. The HIV rapid test was non\u2011reactive. The full blood count read "
            "a haemoglobin of 14.2\u202fg/dL, white cells 7.6\u202f\u00d710\u2079/L, "
            "platelets 240\u202f\u00d710\u2079/L, a haematocrit of 43.0\u202f%, a red "
            "cell count of 4.48\u202f\u00d710\u00b9\u00b2/L just outside its range, a "
            "mean cell volume of 96\u202ffL, a mean cell haemoglobin of 31.7\u202fpg, a "
            "mean cell haemoglobin concentration of 33.0\u202fg/dL and a red cell "
            "distribution width of 13.3\u202f%, with 60\u202f% neutrophils, 30\u202f% "
            "lymphocytes, 6\u202f% monocytes, 3\u202f% eosinophils and 1\u202f% "
            "basophils. The renal panel was "
            "normal \u2013 sodium 138\u202fmmol/L, potassium 4.2\u202fmmol/L, creatinine "
            "0.9\u202fmg/dL, filtration rate 100\u202fmL/min/1.73m2. Neck ultrasound showed a "
            "round 33\u202fmm hypoechoic node with loss of the fatty hilum and necrosis, "
            "reported as reactive and flagged for further evaluation; an "
            "ultrasound\u2011guided fine needle aspiration was taken and sent for cytology and "
            "GeneXpert, and an ENT examination was arranged to look for a primary tumour.\n\n"
            "Days\u202f2 to 4: he remained afebrile and comfortable, the node unchanged on "
            "serial examination. The daily renal panels stayed within normal limits across the "
            "stay \u2013 sodium 138\u2013140\u202fmmol/L, potassium "
            "3.9\u20134.2\u202fmmol/L, creatinine 0.8\u20130.9\u202fmg/dL, chloride "
            "100\u2013102\u202fmmol/L, bicarbonate 24\u201326\u202fmmol/L and a "
            "filtration rate of 100\u2013103\u202fmL/min/1.73m2, with the urea running "
            "4.8\u20136\u202fmg/dL and dipping just below its range on day\u202f5. The "
            "day\u2011three count read a haemoglobin of 13.9\u202fg/dL, white cells "
            "7.3\u202f\u00d710\u2079/L, platelets 245\u202f\u00d710\u2079/L, a "
            "haematocrit of 39.8\u202f%, a red cell count of "
            "4.23\u202f\u00d710\u00b9\u00b2/L and a red cell distribution width of "
            "12.7\u202f%, with the differential unchanged. The ENT "
            "examination found no primary tumour.\n\n"
            "Day\u202f5: the count held steady \u2013 haemoglobin 13.7\u202fg/dL, white cells "
            "7.1\u202f\u00d710\u2079/L, platelets 250\u202f\u00d710\u2079/L, "
            "haematocrit 40.2\u202f%, red cell count "
            "4.32\u202f\u00d710\u00b9\u00b2/L, red cell distribution width "
            "14.0\u202f% \u2013 the red cell count marginally outside range at each of "
            "the three counts and of no clinical consequence. The repeat ultrasound showed "
            "the node persistent at 30\u202fmm with "
            "central necrosis and stable in size, with the recommendation that tissue diagnosis "
            "be obtained if it persisted beyond six weeks. No antituberculous or other new drug "
            "was started, because neither the cytology nor the GeneXpert had returned; he was "
            "educated on the result he is waiting for and on what would bring him back sooner, "
            "and was discharged stable with his usual medication. Observations on admission: BP "
            "120/72\u202fmmHg, PR 79\u202fbpm, Temp 36.9\u202f\u00b0C, RR 15\u202f/min, "
            "SpO\u2082 97\u202f%. Observations on discharge (Day\u202f5): BP "
            "117/70\u202fmmHg, PR 73\u202fbpm, pain score 0.",
        "discharge_condition":
            "Afebrile and comfortable, pain score 0, node unchanged and painless, eating and "
            "walking normally, awaiting cytology and GeneXpert on the aspirate",
        "post_discharge_plan":
            "1. Follow up the fine needle aspiration cytology and GeneXpert result; a positive "
            "GeneXpert starts antituberculous treatment and a malignant cytology goes straight "
            "to oncology.\n"
            "2. Repeat the neck ultrasound in six weeks if the node persists, or sooner if it "
            "grows, with a full blood count weekly and the marginal red cell count "
            "rechecked at the next visit.\n"
            "3. Return urgently with new fever, night sweats, a rapid increase in the size of "
            "the node, new dysphagia or weight loss.\n"
            "4. Continue the existing antihypertensive and antidiabetic medication; reinforce "
            "adherence and the lifestyle counselling for his weight.\n"
            "5. Primary health centre review in four weeks for reassessment and a medication "
            "refill."}),),
    "EV000090": ((3, {
        "admission_diagnosis": "Infective exacerbation of post-tuberculosis lung disease with "
                               "haemoptysis (severe)",
        "discharge_diagnosis": "Infective exacerbation of post-tuberculosis lung disease with "
                               "haemoptysis",
        "hospital_course_narrative":
            "Njoroge Njuguna, a 29\u2011year\u2011old motorcycle taxi rider, was admitted with "
            "three days of fever, increasing breathlessness and coughing blood. He had been on "
            "the standard anti\u2011tuberculosis regimen \u2013 rifampicin, isoniazid, "
            "pyrazinamide and ethambutol with pyridoxine \u2013 since treatment began 25 months "
            "earlier and believed he had taken it regularly, and he uses a salbutamol inhaler as "
            "needed for wheeze. He reported no chest pain and no change of medication.\n\n"
            "Day\u202f1 (06:00): he was dyspnoeic at rest with bilateral crackles and active "
            "haemoptysis, with a pain score of 3 and an early warning score of 4. His blood "
            "pressure was 119/76\u202fmmHg, his pulse 85\u202fbpm, his temperature "
            "37.2\u202f\u00b0C, his respiratory rate 26\u202f/min and his oxygen saturation "
            "88\u202f% on room air, at 56.3\u202fkg and 176.8\u202fcm. Sputum GeneXpert did "
            "not detect M. tuberculosis. The full blood count showed a haemoglobin of "
            "16.0\u202fg/dL, white cells 14.1\u202f\u00d710\u2079/L with 75\u202f% "
            "neutrophils and 18\u202f% lymphocytes, platelets "
            "250\u202f\u00d710\u2079/L, a haematocrit of 39.8\u202f%, a red cell count of "
            "4.5\u202f\u00d710\u00b9\u00b2/L, a mean cell volume of 89\u202ffL, a "
            "mean cell haemoglobin of 31\u202fpg, a mean cell haemoglobin concentration "
            "of 34.4\u202fg/dL and a red cell distribution width of 14\u202f%. The renal "
            "panel read a sodium of "
            "138\u202fmmol/L, a potassium of 4.2\u202fmmol/L, a creatinine of "
            "1.2\u202fmg/dL, a urea of 3\u202fmmol/L and a filtration rate of "
            "84\u202fmL/min/1.73m2. The chest radiograph showed right upper\u2011lobe fibrosis "
            "with volume loss and traction bronchiectasis, the post\u2011tuberculous change an "
            "aspergilloma would have to be looked for against. Supplemental oxygen and "
            "antibiotics for the infective exacerbation were started.\n\n"
            "Day\u202f3: the haemoptysis had ceased and the neutrophilia resolved. The "
            "creatinine was 1.1\u202fmg/dL with a filtration rate of "
            "93\u202fmL/min/1.73m2.\n\n"
            "Day\u202f5: he was saturating 98\u202f% on room air with the oxygen weaned, the "
            "respiratory rate down to 16\u202f/min and the pain score 0, walking "
            "independently. The sodium was 141\u202fmmol/L, the potassium 3.9\u202fmmol/L, the "
            "creatinine 1.07\u202fmg/dL and the filtration rate 96\u202fmL/min/1.73m2. "
            "Pneumococcal and influenza vaccination were given, airway\u2011clearance technique "
            "and physiotherapy were taught, adherence was reinforced, and he was discharged "
            "after that education. Observations on admission: BP 119/76\u202fmmHg, PR "
            "85\u202fbpm, Temp 37.2\u202f\u00b0C, RR 26\u202f/min, SpO\u2082 88\u202f%. "
            "Observations on discharge (Day\u202f5): BP 130/86\u202fmmHg, PR 70\u202fbpm, "
            "Temp 36.5\u202f\u00b0C, RR 16\u202f/min, SpO\u2082 98\u202f%.",
        "discharge_condition":
            "Haemoptysis ceased, saturating 98\u202f% on room air off oxygen, respiratory rate "
            "settled, pain score 0, ambulating independently, vaccinated before discharge",
        "post_discharge_plan":
            "1. Continue rifampicin, isoniazid, pyrazinamide and ethambutol with pyridoxine as "
            "prescribed; reinforce adherence.\n"
            "2. Salbutamol 200\u202fmcg by inhalation as needed for wheeze.\n"
            "3. Daily physiotherapy and airway\u2011clearance technique at home.\n"
            "4. Tuberculosis clinic review in two weeks and pulmonary clinic in four weeks.\n"
            "5. Return sooner if the haemoptysis recurs, a fever develops or the breathlessness "
            "worsens."}),),
    "EV000212": ((21, {
        "admission_diagnosis": "Recurrent cholera with severe dehydration (severe)",
        "discharge_diagnosis": "Recurrent cholera with severe dehydration",
        "hospital_course_narrative":
            "Njoroge Kamau, 94 years old and retired from teaching, with chronic kidney disease "
            "and hypertension, was admitted after two days of profuse rice\u2011water "
            "diarrhoea, vomiting and leg cramps. This was his third episode: a severe one about "
            "nine months earlier needed a rapid bolus of Ringer\u2019s lactate, a "
            "three\u2011hour infusion, single\u2011dose doxycycline, ondansetron as needed and "
            "his lisinopril continued, and a further episode six months ago was rehydrated to "
            "euvolaemia with a single dose of doxycycline. He had no fever, and was asked about "
            "the household water source, recent travel, funeral attendance and any known "
            "community outbreak.\n\n"
            "Day\u202f1: he had a thready pulse, sunken eyes and a delayed skin pinch. His "
            "blood pressure was 87/53\u202fmmHg, his pulse 85\u202fbpm, his temperature "
            "37.2\u202f\u00b0C, his respiratory rate 18\u202f/min and his oxygen saturation "
            "97\u202f% on room air, at 45.8\u202fkg. The stool rapid antigen was positive for "
            "V. cholerae O1 and the culture grew Vibrio cholerae O1 Ogawa. The first panel "
            "showed a sodium of 129\u202fmmol/L, a potassium of 2.8\u202fmmol/L, a chloride of "
            "112\u202fmmol/L, a bicarbonate of 18\u202fmmol/L, a urea of 19.7\u202fmmol/L, a "
            "creatinine of 201\u202f\u00b5mol/L and a filtration rate of "
            "26\u202fmL/min/1.73m2; the arterial gas showed a pH of 7.29, a pCO\u2082 of "
            "30\u202fmmHg, a bicarbonate of 14\u202fmmol/L, a base excess of "
            "\u22128\u202fmmol/L, a lactate of 3.0\u202fmmol/L and a pO\u2082 of "
            "78\u202fmmHg. The full blood count read a haemoglobin of 11.5\u202fg/dL with "
            "white cells at 14.1\u202f\u00d710\u2079/L \u2013 neutrophils "
            "8.4 and lymphocytes 2.4\u202f\u00d710\u2079/L \u2013 platelets "
            "150\u202f\u00d710\u2079/L, a haematocrit of 34\u202f%, a red cell count "
            "of 3.9\u202f\u00d710\u00b9\u00b2/L, a mean cell volume of 84\u202ffL, a "
            "mean cell haemoglobin of 29.1\u202fpg, a mean cell haemoglobin concentration "
            "of 34.7\u202fg/dL and a red cell distribution width of 13\u202f%. "
            "Ringer\u2019s lactate 1000\u202fmL "
            "eight\u2011hourly was started with three litres given that day, doxycycline "
            "300\u202fmg was given as a single dose, and ondansetron was available for the "
            "vomiting. The repeat panels brought the sodium to 132 and then "
            "135\u202fmmol/L, the potassium to 3.2 and then 3.5\u202fmmol/L and the "
            "bicarbonate to 20 and then 22\u202fmmol/L with the urea at 11.8 and then "
            "13.4\u202fmmol/L, and the repeat gas at six hours had "
            "corrected to a pH of 7.36 with a bicarbonate of 20\u202fmmol/L and a lactate of "
            "2.0\u202fmmol/L.\n\n"
            "Day\u202f2: a further litre of Ringer\u2019s lactate was given and he moved onto "
            "oral rehydration salts 200\u202fmL as tolerated. The sodium rose to 136 and then "
            "138\u202fmmol/L, the potassium to 3.6 and then 3.8\u202fmmol/L, the bicarbonate "
            "to 24\u202fmmol/L and the urea fell from 11.7 to 3.1\u202fmmol/L.\n\n"
            "Day\u202f3: the diarrhoea had stopped, he was drinking and passing urine freely, "
            "and the sodium was 140\u202fmmol/L with a potassium of 4.0\u202fmmol/L and a urea "
            "of 3.1\u202fmmol/L. The creatinine stayed at 201\u202f\u00b5mol/L with a "
            "filtration rate of 26\u202fmL/min/1.73m2, which is the chronic kidney disease he "
            "came in with rather than a residual injury \u2013 it was the urea, falling from "
            "19.7 to 3.1\u202fmmol/L, that marked the prerenal component resolving. The repeat "
            "full blood count showed white cells of 10.4\u202f\u00d710\u2079/L with "
            "neutrophils at 5.4\u202f\u00d710\u2079/L, the haemoglobin steady at "
            "11.5\u202fg/dL, a haematocrit of 34.5\u202f%, a red cell count of "
            "3.9\u202f\u00d710\u00b9\u00b2/L, a mean cell haemoglobin concentration of "
            "30.5\u202fg/dL and platelets at 180\u202f\u00d710\u2079/L.\n\n"
            "Days\u202f4 and 5: he remained fully recovered, hydrated on oral intake alone. His "
            "water source was discussed with him, his cholera vaccination status was checked, "
            "and he was discharged. Observations on admission: BP 87/53\u202fmmHg, PR "
            "85\u202fbpm, Temp 37.2\u202f\u00b0C, RR 18\u202f/min, SpO\u2082 97\u202f%. "
            "Observations on discharge (Day\u202f5): BP 135/93\u202fmmHg, PR 66\u202fbpm.",
        "discharge_condition":
            "Fully recovered, diarrhoea and vomiting stopped, hydrated on oral intake alone, "
            "passing urine freely, electrolytes and acid\u2011base normal, creatinine back at "
            "his chronic baseline",
        "post_discharge_plan":
            "1. Oral rehydration salts 200\u202fmL by mouth as needed, and half a litre after "
            "every loose stool; no further intravenous fluid and no repeat doxycycline.\n"
            "2. Boil or chlorinate all drinking water, disinfect the latrine, and report the "
            "household water source to the outbreak team.\n"
            "3. Oral killed cholera vaccine after discharge if he is unvaccinated.\n"
            "4. Continue lisinopril; hypertension clinic in two weeks.\n"
            "5. Renal function in one week, read against his own baseline of about "
            "26\u202fmL/min/1.73m2.\n"
            "6. Return urgently if the diarrhoea increases, the vomiting recurs, or the urine "
            "falls below half a millilitre per kilogram per hour for more than six hours."}),),
    "PT000817": ((2, {
        "admission_diagnosis": "Cholera with severe dehydration (severe)",
        "discharge_diagnosis": "Cholera with severe dehydration",
        "hospital_course_narrative":
            "Josiane Mukandayisenga, 73 years old and still farming a plot, was brought in "
            "during the local cholera outbreak after a few hours of sudden profuse painless "
            "rice\u2011water stools with vomiting and leg cramps \u2013 a second cholera "
            "a month after the episode she was admitted with ten months ago, from the same "
            "outbreak and the same water.\n\n"
            "Day\u202f1 (06:00): she was lethargic with very sunken eyes, unable to drink, a "
            "skin pinch returning very slowly and a weak thready pulse. Her blood pressure was "
            "87/53\u202fmmHg, her pulse 78\u202fbpm, her temperature 37.1\u202f\u00b0C, her "
            "respiratory rate 17\u202f/min and her oxygen saturation 96\u202f% on room air, at "
            "52.7\u202fkg and 164.8\u202fcm. The stool rapid antigen was positive for V. "
            "cholerae O1 and the culture grew Vibrio cholerae O1 Ogawa. The first panel showed a "
            "sodium of 129\u202fmmol/L, a potassium of 2.8\u202fmmol/L, a urea of "
            "27.4\u202fmmol/L, a creatinine of 128\u202f\u00b5mol/L, a bicarbonate of "
            "14\u202fmmol/L and a filtration rate of 38\u202fmL/min/1.73m2, and the arterial "
            "gas a metabolic acidosis with a pH of 7.28, a pCO\u2082 of 30\u202fmmHg, a "
            "bicarbonate of 14\u202fmmol/L, a base excess of \u221210\u202fmmol/L and a "
            "lactate of 3.1\u202fmmol/L; the full blood count read a haemoglobin of "
            "15.3\u202fg/dL with white cells at 14\u202f\u00d710\u2079/L. Ringer\u2019s "
            "lactate 100\u202fmL/kg was run over three hours, 30\u202fmL/kg of it in the first "
            "thirty minutes, with hourly reassessment, and oral rehydration salts were started "
            "once she could drink. The two repeat panels that day showed the sodium at 132 and "
            "then 135\u202fmmol/L, the potassium at 3.2 and then 3.5\u202fmmol/L, the urea at "
            "8.3 and then 13.2\u202fmmol/L, the creatinine at 89\u202f\u00b5mol/L and the "
            "filtration rate at 59\u202fmL/min/1.73m2.\n\n"
            "Day\u202f2: the single\u2011dose antibiotic was completed. The sodium rose to 138 "
            "and then 140\u202fmmol/L, the potassium to 3.8 and then 4.0\u202fmmol/L, the "
            "bicarbonate to 24 and then 26\u202fmmol/L, and the creatinine fell to 71 and then "
            "25\u202f\u00b5mol/L with the filtration rate at 77 and then "
            "114\u202fmL/min/1.73m2.\n\n"
            "Day\u202f3: the diarrhoea had markedly decreased, the vomiting had stopped and she "
            "was drinking without difficulty. The sodium held at 140\u202fmmol/L, the potassium "
            "at 4.1 and then 4.2\u202fmmol/L, the urea at 2.5 and then 4.1\u202fmmol/L and the "
            "creatinine at 23\u202f\u00b5mol/L with a filtration rate of "
            "116\u202fmL/min/1.73m2; the full blood count read a haemoglobin of "
            "15.3\u202fg/dL, white cells 10\u202f\u00d710\u2079/L and platelets "
            "297\u202f\u00d710\u2079/L.\n\n"
            "Days\u202f4 and 5: she had no cramping, felt stronger and was sitting up and "
            "walking unaided. The panels held at a sodium of 140\u202fmmol/L, a potassium of "
            "4.2\u202fmmol/L, a urea falling from 4.1 to 3.6\u202fmmol/L, a creatinine of "
            "23\u202f\u00b5mol/L and a filtration rate of 116\u202fmL/min/1.73m2. She was "
            "counselled on water and hand hygiene and discharged. Observations on admission: BP "
            "87/53\u202fmmHg, PR 78\u202fbpm, Temp 37.1\u202f\u00b0C, RR 17\u202f/min, "
            "SpO\u2082 96\u202f%. Observations on discharge (Day\u202f5): BP "
            "135/93\u202fmmHg, PR 66\u202fbpm.",
        "discharge_condition":
            "Alert and stronger, drinking and eating, walking unaided, stools settled, vomiting "
            "stopped, electrolytes and filtration rate corrected",
        "post_discharge_plan":
            "1. Oral rehydration salts 200\u202fmL by mouth as needed until the stools stop "
            "completely; no further intravenous fluid and no further antibiotic are needed.\n"
            "2. Strict water chlorination or boiling, hand\u2011washing and safe food handling "
            "for the household.\n"
            "3. Return at once if the stools or the vomiting come back, or if she passes less "
            "than 250\u202fmL of urine in six hours.\n"
            "4. Health centre review in three days for a repeat renal panel and a hydration "
            "check."}),),
    "PT001217": ((1, {
        "admission_diagnosis": "Relapse of bacteriologically confirmed drug\u2011susceptible "
                               "pulmonary tuberculosis (severe)",
        "discharge_diagnosis": "Relapse of bacteriologically confirmed drug\u2011susceptible "
                               "pulmonary tuberculosis",
        "hospital_course_narrative":
            "Damilare Yusuf, a 55\u2011year\u2011old retired bank manager, was admitted with a "
            "productive cough that had run for two months, with evening fevers, drenching night "
            "sweats and two kilograms of weight loss. He had been diagnosed with "
            "bacteriologically confirmed drug\u2011susceptible pulmonary tuberculosis 26 months "
            "earlier and completed the full six\u2011month regimen \u2013 two months of RHZE "
            "then four months of RH \u2013 about twelve months ago, with good adherence and no "
            "interruption. He reported no new exposures, no recent travel, no known contact with "
            "active tuberculosis and no HIV risk factors.\n\n"
            "Day\u202f1 (06:00): his blood pressure was 119/76\u202fmmHg, his pulse "
            "85\u202fbpm, his temperature 38.9\u202f\u00b0C, his respiratory rate "
            "18\u202f/min and his oxygen saturation 88\u202f% on room air, at 68.9\u202fkg and "
            "156.3\u202fcm. He had bilateral upper\u2011zone crackles, occasional haemoptysis "
            "and marked muscle wasting. Sputum GeneXpert detected M. tuberculosis with no "
            "rifampicin resistance, and the HIV rapid test was non\u2011reactive. The full blood count read a "
            "haemoglobin of 12.0\u202fg/dL, white cells 7.5\u202f\u00d710\u2079/L, "
            "platelets 240\u202f\u00d710\u2079/L, a haematocrit of 34.3\u202f%, a red "
            "cell count of 4.2\u202f\u00d710\u00b9\u00b2/L, a mean cell volume of "
            "82.4\u202ffL, a mean cell haemoglobin of 28.8\u202fpg, a mean cell "
            "haemoglobin concentration of 35.0\u202fg/dL and a red cell distribution "
            "width of 13.8\u202f%, with 55\u202f% neutrophils, 35\u202f% lymphocytes, "
            "6\u202f% monocytes, 3\u202f% eosinophils and 1\u202f% basophils, all "
            "inside their ranges. Liver function was normal \u2013 alanine "
            "aminotransferase 44\u202fU/L, aspartate aminotransferase 30\u202fU/L, "
            "alkaline phosphatase 80\u202fU/L, total bilirubin 18\u202f\u00b5mol/L, "
            "direct bilirubin 4\u202f\u00b5mol/L, albumin 38\u202fg/L and total protein "
            "70\u202fg/L \u2013 and the renal "
            "panel read a sodium of 138\u202fmmol/L, a potassium of 4.2\u202fmmol/L, a "
            "creatinine of 85\u202f\u00b5mol/L and a urea of 6.9\u202fmmol/L. The chest "
            "radiograph showed bilateral upper lobe cavitation with extensive fibronodular "
            "infiltrates, consistent with pulmonary tuberculosis. Supplemental oxygen was given "
            "to hold the saturation at 94\u202f% or above, sputum was sent for culture and full "
            "drug\u2011susceptibility testing, and he was isolated for infection control. The "
            "WHO retreatment regimen was started \u2013 fixed\u2011dose "
            "rifampicin/isoniazid/pyrazinamide/ethambutol 600\u202fmg once daily for a "
            "two\u2011month intensive phase, with pyridoxine 25\u202fmg once daily "
            "throughout.\n\n"
            "Day\u202f3: the fever had settled and the haemoptysis stopped. Liver function was "
            "repeated and had improved \u2013 alanine aminotransferase 38\u202fU/L, aspartate "
            "aminotransferase 28\u202fU/L \u2013 with the renal panel unchanged.\n\n"
            "Day\u202f5: he was afebrile, saturating on room air, eating and walking "
            "independently, and nutritional rehabilitation had begun. The sodium was "
            "140\u202fmmol/L, the potassium 4.0\u202fmmol/L and the creatinine "
            "79\u202f\u00b5mol/L. He was counselled on strict adherence, on the drug "
            "toxicities to report and on directly observed therapy, household contacts were "
            "booked for screening, and he was discharged home in stable condition. Observations "
            "on admission: BP 119/76\u202fmmHg, PR 85\u202fbpm, Temp 38.9\u202f\u00b0C, RR "
            "18\u202f/min, SpO\u2082 88\u202f%. Observations on discharge (Day\u202f5): BP "
            "112/66\u202fmmHg, PR 68\u202fbpm.",
        "discharge_condition":
            "Afebrile, saturating on room air, haemoptysis stopped, eating and ambulating "
            "independently, established on the retreatment regimen",
        "post_discharge_plan":
            "1. Fixed\u2011dose rifampicin/isoniazid/pyrazinamide/ethambutol 600\u202fmg once "
            "daily to complete the two\u2011month intensive phase, then four months of "
            "rifampicin and isoniazid, with pyridoxine 25\u202fmg once daily throughout.\n"
            "2. Directly observed therapy, with adherence counselling at each visit.\n"
            "3. Follow up the sputum culture and full drug\u2011susceptibility result; a "
            "resistant isolate changes the regimen.\n"
            "4. Screen household contacts and give preventive therapy where indicated.\n"
            "5. Sputum smear and culture at the end of the intensive phase and again at "
            "completion.\n"
            "6. Return urgently with worsening breathlessness, haemoptysis, visual change, "
            "jaundice or persistent fever."}),),
    "PT000393": ((4, {
        "admission_diagnosis": "Pulmonary tuberculosis, unspecified (severe)",
        "discharge_diagnosis": "Pulmonary tuberculosis, unspecified",
        "hospital_course_narrative":
            "Patrick Mbuyi, a 27\u2011year\u2011old graphic designer, was admitted with a cough "
            "that had run for two months, dry at first and later productive, with a "
            "low\u2011grade fever, four kilograms of weight loss and coarse crackles in the "
            "right upper zone. He was already three weeks into the standard "
            "anti\u2011tuberculosis regimen started at his admission eight weeks earlier, and "
            "in the third week of a four\u2011week course of fluticasone nasal spray for "
            "postnasal drip. He confirmed taking the tablets daily and reported no new "
            "exposures and no tobacco use.\n\n"
            "Day\u202f1 (06:00): his blood pressure was 117/76\u202fmmHg, his pulse "
            "85\u202fbpm, his temperature 37.6\u202f\u00b0C, his respiratory rate "
            "18\u202f/min and his oxygen saturation 96\u202f% on room air, at 91.4\u202fkg and "
            "175.8\u202fcm; the cough was severe on arrival. Sputum GeneXpert did not detect M. "
            "tuberculosis. The full blood count read a haemoglobin of 13.0\u202fg/dL, white "
            "cells 8.9\u202f\u00d710\u2079/L, platelets 240\u202f\u00d710\u2079/L and a "
            "haematocrit of 39.5\u202f%, with a red cell count of "
            "4.25\u202f\u00d710\u00b9\u00b2/L, marginally below range and of no clinical "
            "consequence. Electrolytes and renal function were normal with a filtration rate of "
            "120\u202fmL/min/1.73m2, and the HIV rapid test was non\u2011reactive. The chest "
            "radiograph showed clear lung fields and a normal cardiac silhouette, with no active "
            "lung disease.\n\n"
            "Day\u202f3: the cough had become less frequent and milder. The full blood count "
            "was unchanged \u2013 haemoglobin 13.8\u202fg/dL, white cells "
            "8.5\u202f\u00d710\u2079/L, red cells 4.45\u202f\u00d710\u00b9\u00b2/L "
            "\u2013 and the renal panel again normal.\n\n"
            "Day\u202f5: he denied fever, night sweats, further weight loss, haemoptysis and "
            "breathlessness. The full blood count read a haemoglobin of 13.8\u202fg/dL, white "
            "cells 8.2\u202f\u00d710\u2079/L and a red cell count of "
            "4.57\u202f\u00d710\u00b9\u00b2/L, back inside range, and the electrolytes and "
            "filtration rate were normal. With a negative GeneXpert, a clear film and a settling "
            "cough three weeks into treatment, the early response was taken as good; he was "
            "counselled on adherence, on the drug toxicities to watch for, and on reporting "
            "visual change, jaundice or persistent fever, and the discharge was completed. "
            "Observations on admission: BP 117/76\u202fmmHg, PR 85\u202fbpm, Temp "
            "37.6\u202f\u00b0C, RR 18\u202f/min, SpO\u2082 96\u202f%. Observations on "
            "discharge (Day\u202f5): BP 132/90\u202fmmHg, PR 70\u202fbpm, Temp "
            "36.6\u202f\u00b0C, RR 15\u202f/min, SpO\u2082 99\u202f%.",
        "discharge_condition":
            "Cough mild and less frequent, afebrile, no night sweats or haemoptysis, eating and "
            "walking normally, tolerating the full anti\u2011tuberculosis regimen",
        "post_discharge_plan":
            "1. Continue isoniazid 300\u202fmg, rifampicin 600\u202fmg, pyrazinamide "
            "1500\u202fmg and ethambutol 1200\u202fmg by mouth once daily to complete the "
            "course as prescribed.\n"
            "2. Complete the remaining week of fluticasone nasal spray 100\u202fmcg once "
            "daily.\n"
            "3. Full blood count and renal panel twice weekly while on therapy, with a repeat "
            "sputum GeneXpert if symptoms recur.\n"
            "4. Adherence counselling, and report visual change, jaundice or persistent fever at "
            "once.\n"
            "5. Tuberculosis clinic review in two weeks, and sooner with haemoptysis, weight "
            "loss, night sweats or a worsening cough."}),),
    "PT000530": ((1, {
        "reason": "Decompensated thyrotoxicosis of Graves\u2019 disease, life\u2011threatening, "
                  "after an abrupt interruption of antithyroid medication two days before "
                  "arrival. Treatment started: propylthiouracil 200\u202fmg six\u2011hourly, "
                  "propranolol 60\u202fmg six\u2011hourly, intravenous hydrocortisone "
                  "100\u202fmg eight\u2011hourly, intravenous fluids, cooling and cardiac "
                  "monitoring.",
        "daily_notes":
            "Day\u202f1 (02:00): Immaculee arrived with high fever, palpitations, vomiting and "
            "confusion two days after stopping her antithyroid medication. Vitals were BP "
            "101/67\u202fmmHg, PR 109\u202fbpm, Temp 39.1\u202f\u00b0C, RR 18\u202f/min and "
            "SpO\u2082 96\u202f%, at 70.1\u202fkg and 161.1\u202fcm; she was confused, with "
            "an early warning score of 5. The thyroid panel showed a TSH below "
            "0.01\u202fmIU/L, a free T4 of 71\u202fpmol/L and a free T3 of "
            "45\u202fpmol/L against reference ranges of 0.4\u20134.0, 12\u201322 and "
            "3.5\u20136.5. The full blood count read a haemoglobin of 14.0\u202fg/dL with a "
            "mean cell haemoglobin of 27.3\u202fpg at the bottom of its range; liver function "
            "was normal; the sodium was 138\u202fmmol/L, the potassium 4.2\u202fmmol/L and the "
            "filtration rate 74\u202fmL/min/1.73m2. Propylthiouracil, propranolol and "
            "hydrocortisone were started with fluids and cooling.\n"
            "Day\u202f2: the fever settled and the confusion lifted; the electrolytes were "
            "unchanged.\n"
            "Day\u202f3: she was alert and taking oral intake, with the pulse falling as the "
            "beta\u2011blockade took hold.\n"
            "Day\u202f4: the thyroid panel showed a TSH of 0.05\u202fmIU/L, a free T4 of "
            "25\u202fpmol/L and a free T3 of 12\u202fpmol/L, a clear move towards "
            "euthyroidism, and the liver function tests were repeated and remained normal.\n"
            "Day\u202f5: the full blood count showed a haemoglobin fallen to 11.8\u202fg/dL "
            "with a haematocrit of 33.2\u202f% and a red cell count of "
            "3.8\u202f\u00d710\u00b9\u00b2/L \u2013 a dilutional anaemia after "
            "resuscitation, to be rechecked rather than transfused. Observations were stable, "
            "definitive therapy was discussed with her, and discharge planning began.",
        "assessment":
            "Decompensated thyrotoxicosis of Graves\u2019 disease, precipitated by abrupt "
            "cessation of antithyroid therapy. The fever, tachycardia and altered mental status "
            "with a suppressed TSH and markedly raised free T4 and T3 meet the criteria for "
            "severe thyrotoxic decompensation, but the rapid response to treatment and the move "
            "towards euthyroidism by day\u202f4 argue against a repeat of the full thyroid "
            "storms documented fourteen months and 330 days ago, the first in intensive care and "
            "the second in the emergency department with atrial fibrillation. The filtration "
            "rate of 74\u202fmL/min/1.73m2 held throughout and is her own level. Definitive "
            "therapy \u2013 radioiodine ablation or total thyroidectomy \u2013 is the question "
            "this third decompensation settles, and an endocrine referral has been made before "
            "discharge.",
        "operative_log": None,
        "observations":
            "Admission observations (Day\u202f1, 02:00) were BP 101/67\u202fmmHg, PR "
            "109\u202fbpm, Temp 39.1\u202f\u00b0C, RR 18\u202f/min and SpO\u2082 "
            "96\u202f%, with an early warning score of 5 and confusion recorded at the first "
            "assessment. Serial observations showed defervescence to 36.5\u202f\u00b0C, a "
            "pulse falling to 66\u202fbpm and a blood pressure of 126/86\u202fmmHg by "
            "day\u202f5, with the early warning score down to 0 and consciousness back to "
            "alert. Cooling measures and intravenous fluids were tapered as the temperature and "
            "the pulse came down, and cardiac monitoring recorded no arrhythmia after the first "
            "day."}),),
    "PT000740": ((2, {
        "admission_diagnosis": "Cholera with severe dehydration (severe)",
        "discharge_diagnosis": "Cholera with severe dehydration",
        "hospital_course_narrative":
            "Katleho Mofokeng, a seven\u2011year\u2011old schoolboy with nothing else on his "
            "record, was brought in during the local cholera outbreak with sudden profuse "
            "painless rice\u2011water stools, vomiting and leg cramps that had begun that "
            "morning.\n\n"
            "Day\u202f1 (06:00): he was lethargic with very sunken eyes, unable to drink, a "
            "skin pinch returning very slowly and a weak thready pulse. His blood pressure was "
            "88/54\u202fmmHg, his pulse 104\u202fbpm, his temperature 37.2\u202f\u00b0C, his "
            "respiratory rate 24\u202f/min and his oxygen saturation 97\u202f% on room air, at "
            "21.4\u202fkg, 121.4\u202fcm and a mid\u2011upper arm circumference of "
            "14.8\u202fcm. The stool rapid antigen was positive for V. cholerae O1 and the "
            "culture grew Vibrio cholerae O1 Ogawa. The first electrolytes showed a sodium of "
            "136\u202fmmol/L, a potassium of 2.8\u202fmmol/L, a urea of 11.2\u202fmmol/L, a "
            "creatinine of 135\u202f\u00b5mol/L and a filtration rate of "
            "33\u202fmL/min/1.73m2, and the arterial gas showed a metabolic acidosis with a pH "
            "of 7.31, a bicarbonate of 14\u202fmmol/L, a base excess of "
            "\u221210\u202fmmol/L and a lactate of 3.0\u202fmmol/L. Ringer\u2019s lactate "
            "100\u202fmL/kg was run over three hours with 30\u202fmL/kg in the first thirty "
            "minutes and hourly reassessment; oral rehydration salts were started once he could "
            "drink. By the repeat panels that day the potassium was 3.2 and then "
            "3.5\u202fmmol/L, the creatinine 77 and then 70\u202f\u00b5mol/L and the "
            "filtration rate 58 and then 64\u202fmL/min/1.73m2, and the repeat gas had "
            "corrected to a pH of 7.36 with a bicarbonate of 24\u202fmmol/L and a lactate of "
            "0.7\u202fmmol/L. Urine output rose from 200\u202fmL on day\u202f1 to over "
            "800\u202fmL by day\u202f2.\n\n"
            "Day\u202f2: the single\u2011dose antibiotic was given and completed. The sodium "
            "was 141\u202fmmol/L, the potassium 3.6\u202fmmol/L and the creatinine "
            "64\u202f\u00b5mol/L.\n\n"
            "Day\u202f3: the watery diarrhoea had markedly decreased and he was drinking oral "
            "rehydration solution without vomiting. The full blood count showed a haemoglobin of "
            "16.0\u202fg/dL and white cells of 14\u202f\u00d710\u2079/L with 70\u202f% "
            "neutrophils and 24\u202f% lymphocytes; the creatinine was 40\u202f\u00b5mol/L "
            "with a filtration rate of 111\u202fmL/min/1.73m2.\n\n"
            "Days\u202f4 to 6: skin turgor recovered, the sunken eyes resolved and he was alert, "
            "sitting up and walking unaided. The sodium settled at 142\u202fmmol/L, the "
            "potassium at 4.0 and then 4.1\u202fmmol/L, the urea at 6\u202fmmol/L and the "
            "creatinine at 37\u202f\u00b5mol/L with a filtration rate of "
            "120\u202fmL/min/1.73m2. The household\u2019s water source was traced with the "
            "outbreak team and the caregiver was counselled before he was discharged in stable "
            "condition. Observations on admission: BP 88/54\u202fmmHg, PR 104\u202fbpm, Temp "
            "37.2\u202f\u00b0C, RR 24\u202f/min, SpO\u2082 97\u202f%. Observations on "
            "discharge (Day\u202f6): BP 130/104\u202fmmHg, PR 65\u202fbpm, Temp "
            "36.4\u202f\u00b0C, RR 14\u202f/min, SpO\u2082 99\u202f%.",
        "discharge_condition":
            "Alert, drinking and eating, walking unaided, stools formed, skin turgor and eyes "
            "normal, electrolytes and filtration rate corrected",
        "post_discharge_plan":
            "1. Oral rehydration salts 100\u202fmL by mouth as needed until the stools stop, "
            "and 75\u202fmL/kg over four hours after any further loose stool.\n"
            "2. Safe drinking water \u2013 boiled or chlorinated \u2013 for the whole "
            "household.\n"
            "3. Caregiver education to return at once with a return of diarrhoea or vomiting, or "
            "if he passes little urine.\n"
            "4. Review at the cholera treatment unit in three days.\n"
            "5. No further antibiotic: the single dose given on day\u202f2 completes the "
            "course."}),),
    # Eleven notes declare themselves a hospital discharge summary, one an inpatient note and two
    # an ICU daily progress note, and all fourteen carry the four fields of an outpatient SOAP
    # note instead -- a subjective, an objective, an assessment and a plan. Each is a real
    # five-day admission: the bodies narrate day-one arrival observations, day-three and day-five
    # panels and a stay, and every one of the fourteen observation charts runs from day 1 to
    # discharge. So the declared type is right and the shape is what is wrong, and each body is
    # written again in the shape its own type takes. Nothing clinical is dropped; where a figure
    # in the old body contradicted a panel in its own visit, the panel's figure is written, which
    # is what this module does everywhere else.
    "PT000085": ((15, {
        "admission_diagnosis": "Severe thyrotoxicosis (Graves\u2019 disease) \u2013 "
                               "decompensation (severe)",
        "discharge_diagnosis": "Severe thyrotoxicosis (Graves\u2019 disease) \u2013 "
                               "decompensation",
        "hospital_course_narrative":
            "Bukola Fashola, a 49\u2011year\u2011old school principal with Graves\u2019 "
            "disease, was admitted with a three\u2011day history of worsening heat intolerance, "
            "palpitations, tremor and occasional nausea after abruptly stopping carbimazole when "
            "the pharmacy ran out, believing herself stable. She denied recent infection, "
            "vomiting and the use of herbal remedies. She had had two episodes of thyroid storm, "
            "fourteen and thirteen months earlier, both treated with propylthiouracil, "
            "propranolol and hydrocortisone and resolved without sequelae.\n\n"
            "Day\u202f1 (06:00): she arrived febrile at 38.9\u202f\u00b0C, with a blood "
            "pressure of 103/69\u202fmmHg, a pulse of 105\u202fbpm in atrial fibrillation, a "
            "respiratory rate of 18\u202f/min and SpO\u2082 96\u202f% on room air, confused "
            "but oriented to person. The thyroid panel showed a TSH below 0.01\u202fmIU/L, a "
            "free T4 of 75\u202fpmol/L and a free T3 of 30\u202fpmol/L. The full blood count "
            "was unremarkable apart from a haematocrit of 49.4\u202f% and a red cell count of "
            "6.8\u202f\u00d710\u00b9\u00b2/L; the aspartate aminotransferase was mildly "
            "raised at 45\u202fU/L with an alanine aminotransferase of 47\u202fU/L; "
            "electrolytes were normal and the filtration rate was 68\u202fmL/min/1.73m2, her "
            "known level. Propylthiouracil 200\u202fmg six\u2011hourly was started as a bridge, "
            "with propranolol 60\u202fmg six\u2011hourly for rate control, intravenous "
            "hydrocortisone 100\u202fmg eight\u2011hourly for adrenal cover, and carbimazole "
            "restarted at her previous 30\u202fmg a day in two divided doses.\n\n"
            "Day\u202f2: she was afebrile at 37.2\u202f\u00b0C, the heart rate had settled to "
            "66\u202fbpm in sinus rhythm, she was fully alert and tolerating oral intake.\n\n"
            "Day\u202f3: liver function tests were repeated and showed no hepatotoxicity on "
            "propylthiouracil, with an alanine aminotransferase of 45\u202fU/L and an aspartate "
            "aminotransferase of 44\u202fU/L.\n\n"
            "Day\u202f4: the thyroid panel showed biochemical improvement \u2013 TSH "
            "0.05\u202fmIU/L, free T4 30\u202fpmol/L, free T3 8\u202fpmol/L.\n\n"
            "Day\u202f5: the full blood count showed a white cell count of "
            "4.9\u202f\u00d710\u2079/L with a haemoglobin of 14.7\u202fg/dL and platelets of "
            "155\u202f\u00d710\u2079/L, with no agranulocytosis on propylthiouracil. The "
            "filtration rate was unchanged at 68\u202fmL/min/1.73m2. Hydrocortisone was switched "
            "to oral prednisone 40\u202fmg daily for three days and then a taper, definitive "
            "therapy \u2013 radioiodine ablation or total thyroidectomy \u2013 was discussed "
            "with her, and she was discharged after the final checks. Observations on admission: "
            "BP 103/69\u202fmmHg, PR 105\u202fbpm, Temp 38.9\u202f\u00b0C, RR "
            "18\u202f/min, SpO\u2082 96\u202f%. Observations on discharge (Day\u202f5): BP "
            "124/82\u202fmmHg, PR 66\u202fbpm, Temp 36.5\u202f\u00b0C, RR 16\u202f/min, "
            "SpO\u2082 99\u202f%.",
        "discharge_condition":
            "Afebrile, heart rate 66\u202fbpm in sinus rhythm, fully alert, tolerating oral "
            "intake and ambulating independently; no agranulocytosis on the day\u2011five count",
        "post_discharge_plan":
            "1. Carbimazole 30\u202fmg daily in two divided doses for at least four weeks, with "
            "education on never stopping it abruptly.\n"
            "2. Propylthiouracil 200\u202fmg six\u2011hourly for a further 48\u202fhours as a "
            "bridge while the carbimazole reaches therapeutic level, then taper and stop.\n"
            "3. Propranolol 60\u202fmg six\u2011hourly for rate control, tapering to "
            "40\u202fmg eight\u2011hourly once the heart rate stays below 80\u202fbpm.\n"
            "4. Prednisone 40\u202fmg daily for three days, then taper.\n"
            "5. Repeat the thyroid panel in four to six weeks, and sooner if symptoms recur.\n"
            "6. Written education on the signs of agranulocytosis and on adherence; return "
            "immediately with fever or sore throat.\n"
            "7. Endocrine clinic review in two weeks to settle definitive therapy."}),),
    "PT000252": ((10, {
        "reason": "Meningococcal meningitis, life\u2011threatening presentation, in a "
                  "six\u2011year\u2011old with a documented episode behind her. Treatment "
                  "started: intravenous ceftriaxone 1\u202fg twelve\u2011hourly for a "
                  "seven\u2011day course, fluid resuscitation, antipyresis, seizure precautions "
                  "and droplet isolation, with close contacts offered chemoprophylaxis and public "
                  "health notified.",
        "daily_notes":
            "Day\u202f1 (06:00): Zuhura arrived with high fever, severe headache, neck "
            "stiffness, vomiting and photophobia of acute onset. Vitals were BP "
            "86/52\u202fmmHg, PR 110\u202fbpm, RR 26\u202f/min, SpO\u2082 96\u202f%, Temp "
            "39.2\u202f\u00b0C, weight 20.0\u202fkg, height 107.7\u202fcm. She was drowsy, "
            "with marked neck stiffness, a positive Kernig\u2019s sign and a petechial rash. "
            "The cerebrospinal fluid was purulent with 5,908 white cells/\u00b5L at "
            "95\u202f% neutrophils, a protein of 3.7\u202fg/L and a glucose of "
            "0.4\u202fmmol/L, and the Gram stain showed gram\u2011negative diplococci; latex "
            "agglutination identified N. meningitidis serogroup W135. The white cell count was "
            "18.3\u202f\u00d710\u2079/L with 87\u202f% neutrophils and 8\u202f% lymphocytes, "
            "the haemoglobin 13.9\u202fg/dL, the CRP 391\u202fmg/L and the lactate "
            "2.6\u202fmmol/L, falling to 2.1\u202fmmol/L six hours after resuscitation. "
            "Ceftriaxone and paracetamol 300\u202fmg four times daily were started before the "
            "blood culture returned.\n"
            "Day\u202f2: the fever settled and the drowsiness lifted; the white cell count fell "
            "to 13.2\u202f\u00d710\u2079/L.\n"
            "Day\u202f3: the blood culture grew Neisseria meningitidis susceptible to "
            "ceftriaxone and to penicillin, and ceftriaxone was continued. The white cell count "
            "was 9.6\u202f\u00d710\u2079/L and the CRP 95\u202fmg/L.\n"
            "Day\u202f4: she was alert, taking oral fluids, with no seizures and a white cell "
            "count of 7.4\u202f\u00d710\u2079/L.\n"
            "Day\u202f5: the white cell count was 6.1\u202f\u00d710\u2079/L and the CRP "
            "37\u202fmg/L; droplet isolation had been lifted after the first 24\u202fhours and "
            "discharge planning was completed.",
        "assessment":
            "Acute meningococcal meningitis, life\u2011threatening. The purulent cerebrospinal "
            "fluid with a neutrophilic pleocytosis, a markedly raised protein, a low glucose and "
            "gram\u2011negative diplococci, together with the latex agglutination and a blood "
            "culture growing Neisseria meningitidis serogroup W135, confirm the diagnosis. The "
            "response to ceftriaxone has been rapid, with defervescence, a normalising white cell "
            "count and a CRP falling from 391 to 37\u202fmg/L. A second episode of meningococcal "
            "disease in one child raises the question of a predisposing factor, so complement "
            "pathway screening (CH50, AH50) and terminal complement components, an abdominal "
            "ultrasound for asplenia, a haemoglobin electrophoresis, an MRI of the skull base for "
            "a cerebrospinal fluid leak, an HIV test and a review of her meningococcal "
            "immunisation record have all been requested, to be followed up with infectious "
            "diseases and haematology.",
        "operative_log": None,
        "observations":
            "Admission observations (Day\u202f1, 06:00) were BP 86/52\u202fmmHg, PR "
            "110\u202fbpm, Temp 39.2\u202f\u00b0C, RR 26\u202f/min and SpO\u2082 "
            "96\u202f%. Serial observations showed progressive defervescence and a blood "
            "pressure rising to 124/88\u202fmmHg with a pulse of 68\u202fbpm by day\u202f5. "
            "Consciousness returned to alert by day\u202f2 and neck stiffness resolved. "
            "Electrolytes and renal function stayed within normal limits throughout, with a "
            "sodium of 138\u2013141\u202fmmol/L, a potassium of 3.9\u20134.2\u202fmmol/L, a "
            "creatinine of 46\u202f\u00b5mol/L and a urea of 2.6\u2013"
            "4.2\u202fmmol/L, and the random blood glucose on arrival was 4.9\u202fmmol/L. "
            "Oral intake was re\u2011established from day\u202f4."}),
                 (11, {
        "admission_diagnosis": "Meningococcal meningitis (severe)",
        "discharge_diagnosis": "Meningococcal meningitis",
        "hospital_course_narrative":
            "Zuhura Mnyonge, six years old, was admitted with a return of fever, headache and "
            "mild neck stiffness alongside pain on chewing and swelling in front of both ears, "
            "three months after the meningococcal meningitis for which she had completed "
            "intravenous ceftriaxone. On arrival her blood pressure was 99/62\u202fmmHg, her "
            "pulse 110\u202fbpm, her temperature 38.9\u202f\u00b0C, her respiratory rate "
            "26\u202f/min and her oxygen saturation 97\u202f% on room air, at 20.0\u202fkg and "
            "108.3\u202fcm.\n\n"
            "Day\u202f1: the admission screen showed a haemoglobin of 8.6\u202fg/dL, a white "
            "cell count of 38.8\u202f\u00d710\u2079/L, a sodium of 131\u202fmmol/L, a "
            "potassium of 3.2\u202fmmol/L, a creatinine of 155\u202f\u00b5mol/L and a random "
            "glucose of 3.6\u202fmmol/L, with the full blood count reading a haemoglobin of "
            "9.2\u202fg/dL, a CRP of 86\u202fmg/L and a lactate of 2.8\u202fmmol/L. The blood "
            "culture was sterile. She was given paracetamol 300\u202fmg four times daily, fluids "
            "and analgesia, and was observed for progression of the meningism.\n\n"
            "Day\u202f2: the white cell count fell to 18.6\u202f\u00d710\u2079/L, the sodium "
            "rose to 134\u202fmmol/L and the creatinine to 112\u202f\u00b5mol/L.\n\n"
            "Day\u202f3: the white cell count was 18.1\u202f\u00d710\u2079/L, the sodium "
            "135\u202fmmol/L, the potassium 3.6\u202fmmol/L and the CRP 49\u202fmg/L. The "
            "blood culture was reported finally sterile and the viral PCR was positive for mumps, "
            "which accounts for the parotitis and for the meningism without a bacterial "
            "growth.\n\n"
            "Day\u202f4: the white cell count was 11.6\u202f\u00d710\u2079/L, the sodium "
            "136\u202fmmol/L, the potassium 3.8\u202fmmol/L, the creatinine back to "
            "60\u202f\u00b5mol/L and the CRP 39\u202fmg/L.\n\n"
            "Day\u202f5: the white cell count was 9.4\u202f\u00d710\u2079/L with a sodium of "
            "138\u202fmmol/L and a potassium of 4.0\u202fmmol/L; the haemoglobin remained "
            "9.2\u202fg/dL. She had been afebrile for 24\u202fhours, was taking oral fluids and "
            "medication and was walking unaided, and the discharge was completed with caregiver "
            "education on the signs of relapse and when to return. Observations on admission: BP "
            "99/62\u202fmmHg, PR 110\u202fbpm, Temp 38.9\u202f\u00b0C, RR 26\u202f/min, "
            "SpO\u2082 97\u202f%. Observations on discharge (Day\u202f5): BP "
            "108/76\u202fmmHg, PR 76\u202fbpm.",
        "discharge_condition":
            "Afebrile for 24\u202fhours, walking unaided, taking oral fluids and medication, "
            "parotid swelling settling, neck stiffness resolved; a stable anaemia at "
            "9.2\u202fg/dL",
        "post_discharge_plan":
            "1. Paracetamol 300\u202fmg orally four times daily as needed for fever or "
            "discomfort.\n"
            "2. Soft diet and encouraged oral fluids while the parotid swelling settles.\n"
            "3. Repeat the full blood count in two weeks to re\u2011evaluate the anaemia; "
            "transfusion only if she becomes symptomatic.\n"
            "4. Caregiver education on the signs of relapse \u2013 fever, headache, vomiting, "
            "drowsiness or a rash \u2013 and on returning immediately if any appear.\n"
            "5. Paediatric review in two weeks, with the complement and immunisation work\u2011"
            "up from the earlier admission followed up at that visit."})),
    "PT000371": ((18, {
        "admission_diagnosis": "Infective exacerbation of post\u2011tuberculosis lung disease "
                               "with haemoptysis (severe)",
        "discharge_diagnosis": "Infective exacerbation of post\u2011tuberculosis lung disease "
                               "with haemoptysis",
        "hospital_course_narrative":
            "Esther Muthoni, 40 years old, was admitted three days after noticing bright red "
            "blood in her sputum, with increasing shortness of breath and a low\u2011grade "
            "fever. Her pulmonary tuberculosis had been bacteriologically confirmed and "
            "drug\u2011susceptible thirteen months earlier and treated with rifampicin, "
            "isoniazid, pyrazinamide, ethambutol and pyridoxine; she finished the two\u2011month "
            "intensive phase five months ago and has been taking rifampicin, isoniazid and "
            "pyridoxine daily since. An earlier episode forty\u2011nine months ago was treated "
            "and completed in the same way. She reported no new exposures and no change of "
            "medication beyond her salbutamol inhaler as needed.\n\n"
            "Day\u202f1: on arrival her blood pressure was 117/76\u202fmmHg, her pulse "
            "85\u202fbpm, her temperature 37.2\u202f\u00b0C, her respiratory rate "
            "26\u202fbreaths/min and her oxygen saturation 88\u202f% on room air, at "
            "68.0\u202fkg and 156.5\u202fcm. She was markedly dyspnoeic at rest with bilateral "
            "crackles and ongoing haemoptysis. The full blood count was normal \u2013 "
            "haemoglobin 14.9\u202fg/dL, white cells 7.3\u202f\u00d710\u2079/L, platelets "
            "250\u202f\u00d710\u2079/L, neutrophils 60\u202f%, lymphocytes 30\u202f%. The "
            "renal panel read a sodium of 138\u202fmmol/L and a potassium of "
            "4.2\u202fmmol/L with a creatinine of 568\u202f\u00b5mol/L and a filtration rate "
            "of 8\u202fmL/min/1.73m2, which is her established level and not a new injury; the "
            "continuation\u2011phase regimen she is on is the one that needs no adjustment for "
            "it, and the pyrazinamide and ethambutol that would have were stopped months ago. "
            "Supplemental oxygen was started and titrated to a saturation of 94\u202f% or "
            "above, with antibiotics for the infective exacerbation. Sputum GeneXpert was "
            "negative for M. tuberculosis, and the chest radiograph showed right upper lobe "
            "fibrosis with volume loss and traction bronchiectasis, the post\u2011tuberculous "
            "changes an aspergilloma would have to be looked for against.\n\n"
            "Days\u202f2 to 5: the haemoptysis stopped, the respiratory rate came down and the "
            "saturation held on room air as the oxygen was weaned. Electrolytes stayed stable and "
            "the blood counts remained within normal limits. Airway\u2011clearance technique and "
            "daily pulmonary rehabilitation were taught, and she was walking unaided by the time "
            "the discharge vitals were recorded. Observations on admission: BP "
            "117/76\u202fmmHg, PR 85\u202fbpm, Temp 37.2\u202f\u00b0C, RR "
            "26\u202fbreaths/min, SpO\u2082 88\u202f%. Observations on discharge "
            "(Day\u202f5): BP 110/70\u202fmmHg, PR 70\u202fbpm.",
        "discharge_condition":
            "No haemoptysis for 48\u202fhours, oxygen saturation stable on room air, "
            "respiratory rate settled, ambulating unaided, airway\u2011clearance technique "
            "taught",
        "post_discharge_plan":
            "1. Continue rifampicin, isoniazid and pyridoxine to complete the planned "
            "continuation phase.\n"
            "2. Salbutamol 200\u202fmcg by inhalation as needed for bronchospasm.\n"
            "3. Daily pulmonary rehabilitation and airway\u2011clearance techniques at home.\n"
            "4. Pneumococcal and influenza vaccination as per schedule.\n"
            "5. Liver function tests weekly while on treatment, with a full blood count and renal "
            "panel if clinically indicated; the filtration rate of 8\u202fmL/min/1.73m2 is "
            "followed by the renal team.\n"
            "6. Clinical review in two weeks, with spirometry if indicated, and a return sooner "
            "if the haemoptysis recurs, a fever develops or the breathlessness worsens."}),),
    "PT000932": ((2, {
        "admission_diagnosis": "Persistent chronic cough, for repeat tuberculosis evaluation "
                               "(severe)",
        "discharge_diagnosis": "Chronic cough, tuberculosis excluded",
        "hospital_course_narrative":
            "Neema Kilimba, a 77\u2011year\u2011old woman with albinism followed in the "
            "dermatology clinic for skin surveillance, was readmitted three months after her "
            "first admission with a cough that had never fully settled. On arrival (Day 1, "
            "06:00) her vitals were BP 117/76 mmHg, PR 85 bpm, Temp 37.6 \u00b0C, RR 18/min, "
            "SpO2 96% on room air, weight 63.3 kg. She reported no night sweats, no haemoptysis "
            "and no further weight loss, and said the cough had become less frequent on the "
            "intranasal fluticasone started at the first admission.\n\n"
            "Sputum GeneXpert was negative for M. tuberculosis as it had been three months "
            "earlier, and the chest radiograph showed clear lung fields with a normal cardiac "
            "silhouette, so tuberculosis was excluded as the cause. The baseline full blood count was unremarkable (Hb 13.5 "
            "g/dL, WBC 8.5 x10^9/L, platelets 250 x10^9/L) and the HIV rapid test was "
            "non\u2011reactive. Electrolytes were normal on admission (Na 138 mmol/L, K 4.2 "
            "mmol/L, bicarbonate 24 mmol/L) and on each daily check to discharge.\n\n"
            "She was afebrile from Day 2, ate and walked independently throughout and needed no "
            "oxygen. The cough was attributed to post\u2011nasal drip, and the fluticasone "
            "course was continued to completion. She was discharged on Day 5.",
        "discharge_condition":
            "Alert, afebrile, eating well, walking independently, no respiratory distress; the "
            "cough is present but less frequent.",
        "post_discharge_plan":
            "Complete the remaining fluticasone nasal spray 100 mcg intranasally once daily. "
            "Attend outpatient review in two weeks to reassess the cough and her weight. Repeat "
            "the chest radiograph only if the cough does not improve. Avoid smoke from cooking "
            "fires. Return urgently if haemoptysis, fever, night sweats, further weight loss or "
            "breathlessness develop.",
    }),),
}


# What a picture should be reported as, where the record around it has been corrected under it, as
# (visit, field, what it reads, what it should read).
AS_THE_PICTURE_IS_READ: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    # Seven chest films describing bilateral peripheral ground-glass opacities, every one of them
    # taken to assess the pulmonary involvement of a COVID-19 pneumonia with hypoxaemia, and every
    # one of them read as "No pneumonia" -- a template default, which the same corpus writes
    # correctly elsewhere as "Viral pneumonitis consistent with COVID-19". The reading follows the
    # film, in the house phrasing, which varies from report to report.
    "PT000030": ((11, "clinical_impression", "No pneumonia",
                  "Bilateral peripheral ground\u2011glass change consistent with COVID\u201119 "
                  "pneumonia"),),
    "PT000625": ((1, "clinical_impression", "No pneumonia",
                  "Peripheral lower\u2011zone infiltrates in keeping with COVID\u201119 "
                  "pneumonia"),),
    "PT000752": ((1, "clinical_impression", "No pneumonia",
                  "Viral pneumonia consistent with COVID\u201119, no bacterial consolidation"),),
    "PT001052": ((1, "clinical_impression", "No pneumonia",
                  "COVID\u201119 pneumonia at presentation"),),
    "PT001261": ((1, "clinical_impression", "No pneumonia",
                  "Bilateral peripheral infiltrates compatible with COVID\u201119 pneumonia"),),
    "PT001281": ((1, "clinical_impression", "No pneumonia",
                  "Ground\u2011glass opacification in keeping with acute COVID\u201119 "
                  "pneumonia"),),
    "EV000023": ((14, "clinical_impression", "No pneumonia",
                  "Extent of pulmonary involvement consistent with COVID\u201119 pneumonia"),),
    # A head CT read as Alzheimer's disease on a man whose dementia belongs to his Parkinson's.
    "PT000715": ((2, "description",
                  "Generalised atrophy with disproportionate medial temporal lobe volume loss, "
                  "no infarcts",
                  "Generalised cortical atrophy, no infarcts and no disproportionate medial "
                  "temporal lobe volume loss"),
                 (2, "clinical_impression", "Features consistent with Alzheimer's disease",
                  "Atrophy in keeping with a neurodegenerative dementia, with no vascular or "
                  "structural cause"),
                 (2, "indication",
                  "Structural imaging to support the diagnosis of Alzheimer\u2019s disease and "
                  "exclude other intracranial pathology.",
                  "Structural imaging to exclude a vascular or structural cause for the "
                  "cognitive decline.")),
}


def the_pictures_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Report one record's pictures as the record around them now reads, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many reports changed.
    """
    changed = 0
    for event, field, was, instead in AS_THE_PICTURE_IS_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            for picture in encounter.get("imaging_results") or ():
                written = picture.get(field)
                if not isinstance(written, str):
                    continue
                settled = the_passage_settled(written, was, instead)
                if settled != written:
                    picture[field] = settled
                    changed += 1
    return changed


# A long-term drug a visit should still be carrying, as (visit, drug, dose, unit, route,
# frequency, how long). A review that writes a new drug into its plan and drops the one the
# patient has been on since the admission reads as a drug stopped without anybody saying so.
AS_THE_ORDER_IS_CONTINUED: Dict[str, Tuple[Tuple[int, str, float, str, str, str, str], ...]] = {
    # The levodopa his own plan says continues, absent from the orders of the review that says it.
    "PT000715": ((2, "levodopa/carbidopa", 100.0, "mg", "oral", "three times daily",
                  "long-term"),),
}


def the_orders_continued(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Give one record's visits back the long-term orders they should still carry, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many orders were written back.
    """
    changed = 0
    for event, drug, dose, unit, route, frequency, duration in AS_THE_ORDER_IS_CONTINUED.get(mrn) or ():
        for encounter in _at(encounters, event):
            held = encounter.setdefault("medications", [])
            if any(drug.lower() in str(order.get("drug_name") or "").lower() for order in held):
                continue
            held.append({"drug_name": drug, "dosage": dose, "dosage_unit": unit, "route": route,
                         "frequency": frequency, "duration": duration,
                         "adherence_status_verified": True})
            changed += 1
    return changed


# An observation a visit should record, as (visit, the readings it should carry). An admission
# that repeats the blood pressure, pulse and temperature of a different illness seen the day
# before is reading one set of observations for two days. The arrival row of the observation
# chart states the same readings, so it is corrected with them.
AS_THE_OBSERVATIONS_READ: Dict[str, Tuple[Tuple[int, Dict[str, Any]], ...]] = {
    # A ward admission for a tuberculous pleural effusion carrying the emergency department's
    # observations from the day before, down to the pulse.
    "PT000335": ((2, {"BP": "112/70", "PR": 98}),),
    # A low-grade fever named three times over a temperature of 37.4, which is below the 37.6 the
    # corpus puts the band at. The reading comes to the band its own note and plan describe.
    "PT000289": ((5, {"Temp_celsius": 37.7}),),
}


def the_observations_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Give one record's visits the observations they should carry, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many readings changed.
    """
    changed = 0
    for event, readings in AS_THE_OBSERVATIONS_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            arrival = the_arrival_row(encounter.get("observation_chart") or [])
            charted = (arrival or {}).get("vitals")
            for observed in (encounter.setdefault("vitals", {}), charted):
                if not isinstance(observed, dict):
                    continue
                for field, value in readings.items():
                    if field in observed and observed[field] != value:
                        observed[field] = value
                        changed += 1
    return changed


def the_notes_settled(mrn: str, encounters: Sequence[Dict[str, Any]]) -> int:
    """Correct one record's notes, diagnoses and orders, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many pieces changed.
    """
    changed = 0
    for event, written in AS_THE_NOTE_IS_WRITTEN.get(mrn) or ():
        for encounter in _at(encounters, event):
            if (encounter.get("note") or {}).get("note") != written:
                encounter["note"]["note"] = dict(written)
                changed += 1
    for event, field, was, instead in AS_THE_NOTE_SHOULD_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str):
                continue
            # The notes join a figure to its unit with a narrow no-break space and write a minus
            # as a non-breaking hyphen, so the passage is looked for in each of those spellings.
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                body[field] = settled
                changed += 1
    changed += the_codes_settled(mrn, encounters)
    changed += the_panels_settled(mrn, encounters)
    changed += the_panel_names_settled(mrn, encounters)
    changed += the_codes_carried(mrn, encounters)
    changed += the_pictures_settled(mrn, encounters)
    changed += the_observations_settled(mrn, encounters)
    changed += the_orders_continued(mrn, encounters)
    changed += the_ranges_settled(mrn, encounters)
    for table in (AS_THE_BODY_IS_DESCRIBED, AS_THE_RECORD_ALLOWS):
        changed += _the_readings_applied(encounters, table.get(mrn) or ())
    for event, field, marker, opening in AS_THE_FIELD_IS_REBUILT.get(mrn) or ():
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str) or marker not in written:
                continue
            settled = opening + written[written.index(marker):]
            if settled != written:
                body[field] = settled
                changed += 1
    for event, instead in AS_THE_VISIT_IS_FILED.get(mrn) or ():
        for encounter in _at(encounters, event):
            if encounter["metadata"].get("linked_condition") != instead:
                encounter["metadata"]["linked_condition"] = instead
                changed += 1
    for event, was, instead in AS_THE_DIAGNOSIS_READS.get(mrn) or ():
        for encounter in _at(encounters, event):
            for diagnosis in encounter["metadata"].get("diagnoses") or []:
                if diagnosis.get("name") == was:
                    diagnosis["name"] = instead
                    changed += 1
    for event, field, instead in AS_THE_FIELD_SHOULD_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            if body.get(field) != instead:
                body[field] = instead
                changed += 1
    for event, drug, named, dose, unit, route, frequency in AS_THE_ORDER_IS_PRESCRIBED.get(mrn) or ():
        for encounter in _at(encounters, event):
            for order in encounter.get("medications") or ():
                if drug.lower() not in str(order.get("drug_name") or "").lower():
                    continue
                settled = {"drug_name": named, "dosage": dose, "dosage_unit": unit,
                           "route": route, "frequency": frequency}
                if any(order.get(field) != value for field, value in settled.items()):
                    order.update(settled)
                    changed += 1
    for event, drug, dose in AS_THE_DOSE_READS.get(mrn) or ():
        for encounter in _at(encounters, event):
            for order in encounter.get("medications") or ():
                if drug.lower() in str(order.get("drug_name") or "").lower() and order["dosage"] != dose:
                    order["dosage"] = dose
                    changed += 1
    for event, drug in AS_THE_ORDERS_READ.get(mrn) or ():
        for encounter in _at(encounters, event):
            held = encounter.get("medications") or []
            kept = [order for order in held
                    if drug.lower() not in str(order.get("drug_name") or "").lower()]
            if len(kept) != len(held):
                encounter["medications"] = kept
                changed += 1
    return changed


def _the_readings_applied(encounters: Sequence[Dict[str, Any]],
                          readings: Sequence[Tuple[int, str, str, str]]) -> int:
    """Replace one passage per reading, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        readings: Event, field, the passage as written, and what it should read.

    Returns:
        How many fields changed.
    """
    changed = 0
    for event, field, was, instead in readings:
        for encounter in _at(encounters, event):
            body = (encounter.get("note") or {}).get("note") or {}
            written = body.get(field)
            if not isinstance(written, str):
                continue
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                body[field] = settled
                changed += 1
    return changed


def _at(encounters: Sequence[Dict[str, Any]], event: int) -> Sequence[Dict[str, Any]]:
    """The visits in a record at one event index."""
    return [encounter for encounter in encounters
            if encounter["metadata"]["event_index"] == event]


def the_header_settled(patient: Dict[str, Any]) -> int:
    """Correct one patient's biodata, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many fields changed.
    """
    mrn = patient["mrn_no"]
    changed = 0
    for field, instead in (AS_THE_HEADER_READS.get(mrn) or {}).items():
        if patient.get(field) != instead:
            patient[field] = instead
            changed += 1
    for event, instead in AS_THE_VISIT_IS_FILED.get(mrn) or ():
        for entry in patient.get("expected_event_timeline") or ():
            if entry.get("event_index") == event and entry.get("linked_condition") != instead:
                entry["linked_condition"] = instead
                changed += 1
    household = AS_THE_HOUSEHOLD_READS.get(mrn)
    culture = patient.get("sociocultural") or {}
    if household and culture.get("household_structure") != household:
        culture["household_structure"] = household
        changed += 1
    if mrn in AS_THE_LIST_READS:
        carried = list(AS_THE_LIST_READS[mrn])
        if carried != list(patient.get("medical_conditions") or []):
            patient["medical_conditions"] = carried
            patient["baseline_comorbidity_burden"] = the_burden_of(carried)
            patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's named records."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    notes = sum(the_notes_settled(patient["mrn_no"], emr.get(patient["mrn_no"]) or [])
                for patient in patients)
    headers = sum(the_header_settled(patient) for patient in patients)
    timelines = sum(the_timeline_settled(patient) for patient in patients)
    counted = {"a note, a code or an order corrected": notes,
               "a biodata field brought to the record around it": headers,
               "a planned summary or highlight brought to its note": timelines}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        if headers or timelines:
            write(DATA_DIR / patients_file, patients)
        if notes:
            write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let each named record say one thing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
