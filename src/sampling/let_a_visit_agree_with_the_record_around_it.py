"""Let a visit agree with the record around it.

Twelve visits state the opposite of what their own records hold, and in each the neighbours settle
it.

**PT000223's visit 14 is suppressed in the middle of a treatment failure.** His viral load and CD4
count run 86,000 with 142 cells at visit 12, 82,000 with 145 at visit 13, and 90,000 with 141 at
visit 15, across three months in which two emergency attendances are coded "HIV infection with
suspected antiretroviral treatment failure", he loses six kilograms, and he admits missing doses.
Visit 14, one month after the second and one month before the third, reports a load under 20 copies
and a CD4 of 620, and its assessment calls him "virologically suppressed" and "immunologically
stable". No CD4 goes from 145 to 620 and back to 141 in two months, and no viral load from 82,000 to
undetectable to 90,000. `let_the_virus_stay_suppressed_as_the_record_says` settled PT000173 on that
same arithmetic, in the other direction: there seven visits said suppressed and two said failure, so
the two moved. Here three say failure and one says suppressed, so the one moves, to a load of 84,000
and a CD4 of 148 -- between the readings that bracket it.

Visit 14 is also the only one of the four that gives efavirenz. Visits 12, 13 and 15 all prescribe
tenofovir alafenamide, lamivudine and dolutegravir, and all three order co-trimoxazole "until
CD4 >350 cells/µL and viral load suppressed", which at a CD4 of 148 is still running. The third drug
becomes dolutegravir and the prophylaxis is ordered beside it, which is what a refill visit in the
middle of that episode dispenses.

**PT000297's visit 12 is diabetic in a record that is not.** His registered conditions name
"Peripheral neuropathy, non-diabetic", and visit 4 diagnoses it as G62.9 with the words "He reports
no known diabetes on recent testing" and "symmetrical sensory loss with normal glucose", naming a
vitamin B12 deficiency as the treatable contributor. Four random glucoses across five years read
5.4, 5.5, 5.2 and 5.7 mmol/L, bracketing visit 12 on both sides, and a urine dipstick two months ago
reads glucose negative. Visit 12 alone codes E11.4, reports a random glucose of 13.3 with an HbA1c
of 9.6%, calls the glycaemic control suboptimal and starts metformin. An HbA1c of 9.6% is three
months of hyperglycaemia, which a 5.2 four months earlier and a 5.7 thirteen months later both
refute.

The examination at visit 12 is the same examination as visit 4 -- stocking-distribution sensory
loss, absent ankle reflexes, intact skin -- so the visit is the neuropathy its record registers,
reviewed eight years on. It takes visit 4's own diagnosis and code, its glucose and HbA1c come back
normal, and the metformin and the glycaemic-control instruction go with the diabetes. Three chat
segments cite this visit and two of them already call it "Peripheral neuropathy, non-diabetic"; the
third follows them.

**Three records date a condition against their own figures.** PT000494's chronic kidney disease is
registered at visit 14, whose own subjective says the creatinine of 156 turned up "where every
earlier panel had been normal", and whose eleven earlier panels read a filtration of 107 to 111 at a
creatinine of 53 micromoles. Visit 7 says so outright -- "her renal function tests are still normal,
so this is the earliest change rather than established kidney disease". Three earlier notes
nonetheless call the disease hers already: visit 1 monitors renal function "given comorbid chronic
kidney disease", visit 8 orders a panel "to monitor chronic kidney disease", and visit 12 opens
"with known bipolar disorder, chronic kidney disease and type 2 diabetes". She is on lithium from
visit 1, which is the reason those panels are drawn, so the monitoring stays and the disease goes.

PT000495's epilepsy is registered at visit 2, which presents a first seizure -- "no prior history of
seizures" -- and starts the carbamazepine every later visit continues. Visit 1, six months earlier,
opens "with known epilepsy, COPD and chronic hepatitis C-related cirrhosis" and calls the epilepsy
stable, and prescribes no antiepileptic. The epilepsy goes from both clauses; the COPD stays,
because ten places across her record describe it even though her problem list does not carry it.

PT000428's atrial fibrillation runs the other way. Visit 9 calls it a "new diagnosis", "newly
recognised", and "a fourth chronic condition", and says he "was started on rate control and
anticoagulation". Visits 4 and 7, forty-eight and thirty months back, both code "Unspecified atrial
fibrillation", and warfarin has been prescribed since visit 4. Nobody anticoagulates an
undiagnosed rhythm for twenty-two months, so visit 9 reviews a rhythm he already has. An INR of
2.9 was drawn on that warfarin at visit 4, which is what an established anticoagulation looks like,
so nothing beyond the three phrases needs moving -- `let_the_diagnosis_not_precede_itself` left this
record whole for fear that the anticoagulation and its INR panels would have to be unwound with it,
and they do not.

Measured and left: the twelve notes a census of this shape turned up are nine records, and six are
the detector reading a denial or a different illness -- "She denies known kidney stones", "No known
sick contacts" against a contact dermatitis, "no known contacts with infection" against a urinary
tract infection. PT000088, which an earlier reading of mine recorded as having the same fault,
mentions chronic kidney disease nowhere at all.

**Five more visits state what their own figures deny.** PT000007's kidney is staged 4 at an eGFR of
24 fifteen months back and staged 3 thirty-two months back, and the visit one month after the stage
4 calls it "mild stage"; a stage does not go back. PT001136's ketoacidosis rests "on a background of
known Type 1 Diabetes Mellitus" in a man whose registered condition is type 2. PT000050's faint is a
textbook vasovagal one -- "a brief loss of consciousness while standing in a hot, crowded place",
nausea, sweating, tunnel vision, full recovery in minutes -- and its assessment and summary both
call the trigger exertional, which is the one history that would refute the diagnosis the same
sentence makes. PT000395 is twenty-five, and the visit that finds a blood pressure of 148/94 reads
it as "sustained hypertension" and the kidney disease as "secondary to longstanding hypertension",
against her own nine earlier readings of 112/70 to 136/85 and the 119/76 and 110/70 that follow.
PT000369 has twenty-five visits and no urinary infection among them -- her appendicitis records "No
evidence of urinary infection" outright -- and her visit 19 reports recovery from one in both its
note and its summary.

**One header and one citation.** PT001354's two ward narratives both open "Agnes Chebet, a
45-year-old physiotherapist" while her header calls her a business consultant; her education is
already the tertiary one `education_for_occupation` asks a physiotherapist for, so the header is the
single place the other trade is written. And PT000097 holds both schistosomiases -- the intestinal
S. mansoni at visit 3 and the urogenital one at visit 7 -- and a segment about the urinary disease
cites the intestinal visit, while its sibling, about schistosomiasis in general, cites visit 3
correctly and stays.

Measured and left alone:

* **PT000784's syncope**, offered as the same template as PT000050's: its assessment reads "severe
  presentation but low-risk features (rapid full recovery, normal ECG)" and its murmur is "newly
  noted, for transthoracic echocardiography". Nothing in it is exertional. Two other records
  mention exertion beside a reflex syncope, and both are return precautions or an explicit
  exclusion -- "no features suggestive of a cardiac or exertional cause".
* **PT000395's ibuprofen and nitrofurantoin.** `let_the_drug_be_one_the_patient_can_take` sets the
  threshold for both at a filtration rate under 30, with a census behind it; hers is 52 eleven
  months before and 30 at the visit that measures it, so the corpus's own rule permits them. Moving
  that threshold would move twenty-one other records and is the owner's call, not a quiet edit here.
* **PT000942's two pedestrian injuries.** Visit 1 is its own admission -- "Patient arrived after a
  pedestrian-vehicle collision... Emergency four-compartment fasciotomy and reamed intramedullary
  tibial nailing performed" -- and visit 2, four months later, opens "four months after a previous
  pedestrian injury". The dates agree.
* **PT001146's and PT001187's occupation**, as an *education* complaint:
  `education_for_occupation` accepts secondary schooling for a human-resources officer, and the
  corpus writes six of its thirteen human-resources patients that way. The *income* half of the
  complaint was right and was a class rather than a pair:
  `let_the_label_match_the_life_it_describes` now reads twenty-one salaried posts out of the
  subsistence bracket, these two among them. PT000942, the third record a review named, already
  sits at Lower-Middle Income.
* **PT000031's and PT000200's Down syndrome**, which a reviewer asked to remove as "adult-onset".
  Nothing is adult-onset: the surveillance is. Both carry `has_disability`, low health literacy,
  levothyroxine for the hypothyroidism adult Down syndrome brings, short stature and the facial
  features in their examinations, an unchanged ejection murmur, and the audiometry, ophthalmology,
  sleep-apnoea, dental and cognitive schedule the adult guidelines specify.
* **EV000165's pregnancy.** An antenatal visit ten months ago, dysmenorrhoea three months ago and a
  current pregnancy need that first pregnancy to have ended and a second to have begun, which ten
  months allows; nothing in the record claims one continuous gestation, and
  `let_the_pregnancy_reach_its_delivery` writes in no birth for her. What the record lacks is the
  end of the first pregnancy, which is a gap rather than a contradiction.
* **Six records a review named whose own notes answer the objection.** A nurse aide with silicosis,
  whose note says he spent "years quarrying and crushing stone without respiratory protection"
  before the aide job. A left-middle-cerebral-artery infarct read as having a left-sided deficit:
  the record says right-sided weakness, a right facial droop and a right arm at the stroke visit
  and a right hemiparesis at the rehabilitation visit sixteen months later, and the left arm
  belongs to a different visit's acute coronary syndrome. A header said to make her husband speak
  for her, whose `health_decision_maker` is "Self". A dyslipidaemia on a two-year-old's list,
  which visit 17 names as familial hypercholesterolaemia -- the one dyslipidaemia that does present
  in infancy -- and which twelve of his visits follow. A dyslipidaemia segment citing a
  hypertension visit, where that visit discusses the lipids eight times. And the
  human-resources-at-a-mining-company occupation, already measured below.
* **Eighty-nine of the ninety-five segments linking a visit that does not carry their topic.** A
  chronic-disease segment legitimately cites every visit where the illness was managed, and a visit
  coded only for the hypertension still measures the lipids. Four are categorically wrong and move:
  an upper-respiratory segment citing a lower urinary tract infection and the reverse, twice each,
  and an asthma segment citing an intensive-care admission for falciparum malaria whose only
  mention of asthma is a discharge line continuing her inhalers.
* **Eleven of the twelve segments whose topic is absent from the visit they cite.** Reading the
  cited visit's note rather than its codes alone, stemming the words so "tuberculous pleural
  effusion" answers "tuberculosis", and exempting an educational inquiry and an explicitly
  previously-unreported presentation take that detector from fifteen hits to PT000097 alone.

A renamed condition has three more copies to reach, and no pass that owns them moved: three
segments quote visit 12's summary verbatim inside their `details`, two more name "SEG-01 (Diabetic
Peripheral Neuropathy)" in the clause that lists their session's other topics, and session S-009's
entry in `past_session_summaries` lists it again. Every other session of that record lists exactly
its own segments' conditions, so all three follow here.

Dependency: `let_each_result_be_flagged_by_its_own_range` owns `is_abnormal`.

Usage:
    python src/sampling/let_a_visit_agree_with_the_record_around_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
CHART_FILE = "emr.json"
RECORD_FILE = "patients.json"
SEED_FILE = "session_seeds.json"
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
# The neuropathy PT000297's own registered conditions and visit 4 both name.
A_NEUROPATHY_THE_RECORD_REGISTERS = "Peripheral neuropathy, non-diabetic"
AS_VISIT_FOUR_DIAGNOSED_IT = {"name": "Peripheral sensory neuropathy, non-diabetic",
                              "icd10_code": "G62.9"}
# The prophylaxis visits 12, 13 and 15 order while the CD4 count is under 350.
AS_THE_PROPHYLAXIS_IS_ORDERED = {
    "drug_name": "co-trimoxazole", "dosage": 960.0, "dosage_unit": "mg", "route": "oral",
    "frequency": "once daily",
    "duration": "until CD4 >350 cells/uL and viral load suppressed",
    "adherence_status_verified": True}


class AsThePassageReads(NamedTuple):
    """One passage of a note, or of a plan item's summary, and the two readings of it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    # Four records assert an illness once and nowhere else, so the sentence is what is wrong
    # rather than the problem list. The eleven whose records do carry the illness go on their
    # lists instead, in let_the_problem_list_say_what_they_have.
    #
    # A depression review that orders a sertraline and nothing else calls two illnesses
    # "currently managed". Neither is measured, dosed or mentioned at any other visit.
    AsThePassageReads(
        "PT000686", 1, "assessment",
        "His presentation remains stable in the context of his known type 2 diabetes mellitus "
        "and atrial fibrillation, both of which are currently managed.",
        "His presentation remains stable and his mood is the only active problem."),
    AsThePassageReads(
        "PT000686", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "stable presentation on a background of Type 2 Diabetes Mellitus, Atrial Fibrillation.",
        "stable presentation."),
    # An irregularly irregular pulse is what a fibrillation is examined by, and this examination
    # found a regular one. The rhythm it found stands; the illness it names is in no other line.
    AsThePassageReads("PT000713", 1, "objective",
                      "heart rhythm regular with known atrial fibrillation",
                      "heart rhythm regular"),
    # A chronic pancreatitis in a record whose only illness is an epilepsy.
    AsThePassageReads("PT001079", 1, "assessment",
                      "with known epilepsy and chronic pancreatitis",
                      "with known epilepsy"),
    # The same illness in a record that lists nothing, in a sentence that also calls a woman of
    # eighty-two young. Her age is the one figure the header is sure of, so the sentence takes it.
    AsThePassageReads("PT001083", 1, "assessment",
                      "in a young woman with known chronic pancreatitis",
                      "in a woman of eighty-two"),
    # His one visit recites another record's problem list: the eighty-nine-year-old retired
    # teacher two hundred records away carries the vitiligo, the obstruction and the depression,
    # and shares this man's ethnicity and his church. His own notes examine the first two and
    # reason from them; of the depression they say nothing else, so it leaves the sentence.
    AsThePassageReads("EV000385", 1, "subjective",
                      "His chronic conditions – COPD, major depressive disorder and vitiligo "
                      "– are unchanged",
                      "His chronic conditions – COPD and vitiligo – are unchanged"),
    # Her visit 11 calls her suppressed on a result 396 days old, thirty days before the 86,000
    # that found the failure. The clinic could not have known, so the claim keeps its tense.
    AsThePassageReads("PT000223", 11, "assessment",
                      "virologically suppressed, no opportunistic infection",
                      "virologically suppressed at last testing, no opportunistic infection"),
    # The eight passages that name her third agent, following the regimen her loads decide.
    AsThePassageReads("PT000223", 6, "assessment",
                      "lamivudine and dolutegravir", "lamivudine and efavirenz"),
    AsThePassageReads("PT000223", 6, "plan",
                      "dolutegravir 50 mg)", "efavirenz 600 mg)"),
    AsThePassageReads("PT000223", 17, "assessment",
                      "lamivudine and efavirenz", "lamivudine and dolutegravir"),
    AsThePassageReads("PT000223", 19, "assessment",
                      "lamivudine and efavirenz", "lamivudine and dolutegravir"),
    AsThePassageReads("PT000223", 19, "plan",
                      "efavirenz 600 mg)", "dolutegravir 50 mg)"),
    AsThePassageReads("PT000223", 21, "plan",
                      "lamivudine and efavirenz as previously prescribed",
                      "lamivudine and dolutegravir as previously prescribed"),
    AsThePassageReads("PT000223", 23, "plan",
                      "lamivudine and efavirenz at the current doses",
                      "lamivudine and dolutegravir at the current doses"),
    AsThePassageReads("PT000223", 25, "plan",
                      "efavirenz 600 mg PO daily", "dolutegravir 50 mg PO daily"),
    # PT000034's visit 12 raises the inhibitor at a potassium of 5.8 and a filtration rate of 7,
    # with amlodipine already ordered beside it.
    AsThePassageReads("PT000034", 12, "plan",
                      "Adjust antihypertensive: increase lisinopril from 5 mg to 10 mg PO daily",
                      "Adjust antihypertensive: hold lisinopril while the potassium is 5.8 and"
                      " continue amlodipine 5 mg PO daily"),
    # PT000260 is stage 4 at a potassium of 5.6, and PT000182 stage 5 with a 6.4 nine days before.
    AsThePassageReads("PT000260", 7, "assessment",
                      "currently on lisinopril 10 mg daily",
                      "currently on amlodipine 5 mg daily"),
    AsThePassageReads("PT000260", 7, "plan",
                      "Continue lisinopril 10 mg PO once daily",
                      "Continue amlodipine 5 mg PO once daily"),
    AsThePassageReads("PT000182", 14, "assessment",
                      "well controlled on lisinopril 10 mg daily",
                      "well controlled on amlodipine 10 mg daily"),
    AsThePassageReads("PT000182", 14, "plan",
                      "Continue lisinopril 10 mg oral once daily for hypertension",
                      "Continue amlodipine 10 mg oral once daily for hypertension"),
    # PT000298's hepatitis C course runs backwards. Her visit 1, three years ago, has her adherent
    # to a twelve-week course of sofosbuvir/daclatasvir -- while ordering no drug at all -- where
    # visit 2 two years ago says she is "not yet on antiviral treatment", visit 7 has her waiting
    # for it and visit 9 starts it. One visit against three, and against its own empty order list.
    AsThePassageReads("PT000298", 1, "subjective",
                      "She has been taking the prescribed sofosbuvir/daclatasvir once daily and"
                      " says she tolerates it well with no side‑effects",
                      "She has not started antiviral treatment and says she has had no new"
                      " symptoms"),
    AsThePassageReads("PT000298", 1, "assessment",
                      "The patient is adherent to a 12‑week course of sofosbuvir/daclatasvir and",
                      "The patient is not yet on antiviral treatment and"),
    # The same visit's plan says so itself -- "Antiviral treatment is not started yet" -- and then
    # asks hepatology about a response to a treatment she has not had.
    AsThePassageReads("PT000298", 1, "plan",
                      "Refer to hepatology for assessment of treatment response and consideration"
                      " of treatment completion testing",
                      "Refer to hepatology for assessment of treatment eligibility and"
                      " consideration of when to start"),
    # Visit 9 started that course 331 days ago and it runs twelve weeks, so visit 11 at 274 days
    # is inside it and continues it rather than beginning it again.
    AsThePassageReads("PT000298", 11, "hospital_course_narrative",
                      "the multidisciplinary team initiated sofosbuvir/daclatasvir",
                      "the multidisciplinary team continued sofosbuvir/daclatasvir"),
    # The course visits 9 and 11 both write is twelve weeks long, and two sentences of hers call it
    # twenty-four. `let_a_note_claim_only_what_its_record_holds` authored both and now writes the
    # length right, which settles visit 15; visit 18's copy is already in the chart and comes here.
    # Ending the course 247 days ago does put it five months before visit 15, so the month it
    # states was right and only the length was not.
    AsThePassageReads("PT000298", 18, "plan",
                      "the twenty-four week course was completed",
                      "the twelve-week course was completed"),
    # EV000309's two visits score the Edinburgh scale at 14 and at 16 and called the lower one
    # moderate and the higher one mild. Thirteen to fourteen is the mild band and fifteen to
    # nineteen the moderate one, so the labels follow their own figures. The two consultations
    # have since been uncrossed -- each was filed under the other's day and severity -- so the
    # scores, and these labels with them, moved to the other visit.
    AsThePassageReads("EV000309", 2, "assessment",
                      "Post‑partum depression, moderate severity",
                      "Post‑partum depression, mild severity"),
    AsThePassageReads("EV000309", 1, "objective",
                      "score is 16, consistent with mild postpartum depress",
                      "score is 16, consistent with moderate postpartum depress"),
    AsThePassageReads("EV000309", 1, "assessment",
                      "consistent with mild postpartum depression",
                      "consistent with moderate postpartum depression"),
    # EV000228 holds one visit, and its own subjective says "This is her first such illness".
    # Four templated phrases around it look back at a visit the record does not have.
    AsThePassageReads("EV000228", 1, "assessment",
                      "Repeat presentation of coryzal symptoms",
                      "Presentation of coryzal symptoms"),
    AsThePassageReads("EV000228", 1, "assessment",
                      "Impression unchanged: Acute viral", "Impression: Acute viral"),
    AsThePassageReads("EV000228", 1, "objective",
                      "Weight 2.9 kg (unchanged since the last visit)", "Weight 2.9 kg"),
    AsThePassageReads("EV000228", 1, "plan",
                      "1. Continue paracetamol 45 mg orally four times daily for three days"
                      " (as previously prescribed).",
                      "1. Give paracetamol 45 mg orally four times daily for three days."),
    # EV000221 is twelve days old at her only visit with a five-day rash, and its diagnosis reads
    # "Atopic dermatitis (flare)" where a flare is a return of something that has gone before. The
    # word has four homes -- the diagnosis, the assessment, the timeline's own highlight and the
    # summary a chat segment quotes -- and that segment is itself built on "a past visit" this
    # record does not hold, so the word is the smaller half of the fault and it is left for the
    # pass that can reach a segment's premise.
    # EV000380's registered conditions are asthma alone and her header has her pregnant, so the
    # HIV and the diabetes this assessment lists are the two nothing else in her record holds.
    AsThePassageReads("EV000380", 1, "assessment",
                      "chronic asthma, HIV infection, type\u20112 diabetes and pregnancy",
                      "chronic asthma and pregnancy"),
    # The two Down syndrome records whose working life is written out in prose as well.
    AsThePassageReads("PT000200", 1, "subjective",
                      "a 51‑year‑old retired government worker",
                      "a 51‑year‑old man retired from a sheltered workshop"),
    AsThePassageReads("PT000031", 3, WHERE_THE_PLAN_SUMS_IT_UP,
                      "since retiring from her food stall",
                      "since retiring from the sheltered workshop"),
    # Insulin is given in units. Two passages give PT000134's glargine a milligram dose and the
    # gastrointestinal counselling that belongs to metformin; her own orders read 8 units once
    # daily at this visit and 10 units once daily at visit 10.
    AsThePassageReads("PT000134", 4, "assessment",
                      "(insulin glargine 1 g BID)",
                      "(insulin glargine 8 units once daily)"),
    AsThePassageReads("PT000134", 4, "plan",
                      "Increase insulin glargine to 1000 mg twice daily (max tolerated) with"
                      " counselling on gastrointestinal side‑effects.",
                      "Increase insulin glargine to 10 units once daily, with counselling on"
                      " recognising and treating hypoglycaemia."),
    # Early-onset schizophrenia begins in childhood or adolescence; PT001435 is thirty-three. And
    # the risperidone his notes call reduced runs 0.5 mg once daily at visit 1 and 1 mg once daily
    # at visit 2, which is the increase the side effects beside it follow from.
    AsThePassageReads("PT001435", 1, "assessment",
                      "Early‑onset schizophrenia", "Schizophrenia"),
    AsThePassageReads("PT001435", 2, "subjective",
                      "the clinician reduced the risperidone dose",
                      "the clinician raised the risperidone dose"),
    AsThePassageReads("PT001435", 2, "assessment",
                      "after the recent reduction in risperidone dose",
                      "after the recent increase in risperidone dose"),
    # PT001279 is fifty-eight, and her own discharge advice is on smoking cessation, so the word
    # that does not fit is the age one.
    AsThePassageReads("PT001279", 1, "assessment", "in a young smoker", "in a smoker"),
    # PT001234 was bitten on the lower leg, which is where her note records the lacerations.
    AsThePassageReads("PT001234", 1, WHERE_THE_PLAN_SUMS_IT_UP,
                      "lacerations to the face and hands",
                      "lacerations to the lower leg"),
    # PT000313's own visit 7 states what suppression is for hepatitis B -- a DNA load under 20 --
    # and the panel this passage reads from records 1,500. The corpus calls that low-level
    # viraemia, in those words, for a hepatitis B load of 1,800.
    AsThePassageReads("PT000313", 20, "assessment",
                      "is virologically suppressed with a DNA load of 1,500 IU per millilitre",
                      "shows low‑level viraemia with a DNA load of 1,500 IU per millilitre"),
    # Three records share one hepatitis C template at 840,000 IU/mL. PT000210 calls that figure
    # high-level viraemia, which is what it is; this one calls it the opposite.
    AsThePassageReads("PT000273", 10, "assessment",
                      "with a low‑level viraemia (HCV RNA 840,000 IU/mL)",
                      "with a high‑level viraemia (HCV RNA 840,000 IU/mL)"),
    AsThePassageReads(
        "PT000223", 14, "assessment",
        "who remains virologically suppressed (viral load <20 copies/mL) and immunologically "
        "stable (CD4 count 620 cells/mm³)",
        "whose viral load remains high at 84,000 copies/mL with a CD4 count of 148 cells/mm³"),
    AsThePassageReads(
        "PT000223", 14, "assessment",
        "Adherence to antiretroviral therapy has been verified.",
        "Adherence remains the central concern, and enhanced counselling continues."),
    AsThePassageReads(
        "PT000223", 14, "plan",
        "maintain his current antiretroviral regimen of tenofovir alafenamide, lamivudine and "
        "efavirenz",
        "maintain his current antiretroviral regimen of tenofovir alafenamide, lamivudine and "
        "dolutegravir, with co-trimoxazole 960 mg once daily continued while the CD4 count is "
        "under 350"),
    AsThePassageReads(
        "PT000223", 14, WHERE_THE_PLAN_SUMS_IT_UP,
        "Routine quarterly follow-up showed both his HIV and kidney disease holding steady.",
        "Routine quarterly follow-up found his viral load still high and his CD4 count low, while "
        "his kidney disease held steady."),
    AsThePassageReads(
        "PT000297", 12, "assessment",
        "1. Diabetic peripheral neuropathy, mild, on a background of epilepsy, cerebral palsy. "
        "2. Symmetrical length‑dependent sensory neuropathy consistent with long‑standing "
        "diabetes; B12 deficiency excluded by laboratory testing. 3. Glycaemic control suboptimal "
        "(HbA1c 9.6%).",
        "1. Peripheral sensory neuropathy, non‑diabetic, mild, on a background of epilepsy, "
        "cerebral palsy. 2. Symmetrical length‑dependent sensory neuropathy unchanged from the "
        "original presentation; diabetes and B12 deficiency both excluded by laboratory testing. "
        "3. Random glucose and HbA1c normal, so a diabetic cause remains excluded."),
    AsThePassageReads(
        "PT000297", 12, "plan",
        "repeat Blood Glucose and HbA1c, Vitamin B12, and Renal Function Panel to monitor control "
        "and medication safety.",
        "repeat Blood Glucose and HbA1c, Vitamin B12, and Renal Function Panel to keep a diabetic "
        "and a B12 cause excluded and to monitor medication safety."),
    AsThePassageReads(
        "PT000297", 12, "plan",
        "for neuropathic pain; metformin 1000 mg oral twice daily, long‑term for glucose "
        "control.",
        "for neuropathic pain."),
    AsThePassageReads(
        "PT000297", 12, "plan",
        "3. Lifestyle: enforce tighter glycaemic control, daily foot inspection",
        "3. Lifestyle: daily foot inspection"),
    AsThePassageReads(
        "PT000297", 12, "plan",
        "titration of amitriptyline, and repeat HbA1c in 3 months.",
        "titration of amitriptyline, and repeat vitamin B12 in 3 months."),
    # PT000007's kidney is staged 4 at an eGFR of 24 one month before this visit calls it mild, and
    # staged 3 thirty-two months before that. A stage does not go back.
    AsThePassageReads("PT000007", 5, "assessment",
                      "3. Chronic kidney disease, mild stage, stable renal function.",
                      "3. Chronic kidney disease, stage 4, stable renal function."),
    # PT001136's registered condition is type 2 diabetes, and his ketoacidosis says type 1 once.
    AsThePassageReads("PT001136", 1, "assessment",
                      "on a background of known Type 1 Diabetes Mellitus",
                      "on a background of known Type 2 Diabetes Mellitus"),
    # PT000050's own history is a textbook faint: "a brief loss of consciousness while standing in
    # a hot, crowded place", with nausea, sweating and tunnel vision and full recovery in minutes.
    # Nothing in it is exertional, and an exertional faint is what would refute the diagnosis.
    AsThePassageReads("PT000050", 9, "assessment",
                      "Vasovagal (reflex) syncope, severe presentation due to exertional trigger "
                      "and presence of a systolic murmur.",
                      "Vasovagal (reflex) syncope, severe presentation given the systolic murmur "
                      "found alongside it."),
    AsThePassageReads("PT000050", 9, WHERE_THE_PLAN_SUMS_IT_UP,
                      "Syncope during exertion with an ejection systolic murmur",
                      "Syncope on standing in the heat, with an ejection systolic murmur"),
    # PT000395 is twenty-five, and her nine readings before this visit run 112/70 to 136/85. The
    # 148/94 found here is the first raised one, and the next two visits read 119/76 and 110/70.
    AsThePassageReads("PT000395", 10, "objective",
                      "Cardiovascular: sustained hypertension, no murmurs.",
                      "Cardiovascular: blood pressure raised today at 148/94, no murmurs."),
    AsThePassageReads("PT000395", 10, "assessment",
                      "Findings are consistent with progressive CKD secondary to longstanding "
                      "hypertension.",
                      "Findings are consistent with progressive chronic kidney disease of "
                      "undetermined cause; the blood pressure raised today is new and more likely "
                      "a consequence than the origin."),
    AsThePassageReads("PT000395", 10, WHERE_THE_PLAN_SUMS_IT_UP,
                      "Pale, hypertensive, mild pitting ankle oedema",
                      "Pale, blood pressure raised today, mild pitting ankle oedema"),
    # PT000369 has twenty-five visits and no urinary infection among them: the appendicitis at
    # visit 11 records "No evidence of urinary infection" outright.
    AsThePassageReads("PT000369", 19, "subjective",
                      "She has had no new complaints and no recent illness since the urinary tract "
                      "infection resolved",
                      "She has had no new complaints and no recent illness since her last review"),
    AsThePassageReads("PT000369", 19, WHERE_THE_PLAN_SUMS_IT_UP,
                      "Routine follow-up showed all four conditions stable following her recovery "
                      "from the urinary infection.",
                      "Routine follow-up showed all four conditions stable since her last review."),
    AsThePassageReads(
        "PT000494", 1, "plan",
        "given comorbid chronic kidney disease and diabetes",
        "given the lithium she is starting and her diabetes"),
    AsThePassageReads(
        "PT000494", 8, "plan",
        "renal function panel to monitor chronic kidney disease and medication safety",
        "renal function panel to monitor lithium safety"),
    AsThePassageReads(
        "PT000494", 12, "subjective",
        "with known bipolar disorder, chronic kidney disease and type 2 diabetes",
        "with known bipolar disorder and type 2 diabetes"),
    # The hepatitis is a C, not a B: the chart runs sofosbuvir/daclatasvir, which treats hepatitis C
    # and nothing else, and `let_a_detail_agree_with_the_record_that_holds_it` moved the letter on
    # that evidence. The epilepsy is still what this row is for; the letter travels with it so the
    # sentence has one reading rather than two passes each asserting their own.
    AsThePassageReads(
        "PT000495", 1, "subjective",
        "with known epilepsy, COPD and chronic hepatitis C‑related cirrhosis",
        "with known COPD and chronic hepatitis C‑related cirrhosis"),
    AsThePassageReads(
        "PT000495", 1, "assessment",
        "Co‑existent epilepsy and COPD are stable and do not contribute to the acute "
        "presentation.",
        "Co‑existent COPD is stable and does not contribute to the acute presentation."),
    AsThePassageReads(
        "PT000428", 9, "subjective",
        "He is very anxious about the new diagnosis and the added cost of medications.",
        "He is very anxious about the palpitations and the added cost of medications."),
    AsThePassageReads(
        "PT000428", 9, "assessment",
        "The patient has newly recognised atrial fibrillation with a controlled ventricular rate",
        "The patient's known atrial fibrillation has a controlled ventricular rate"),
    AsThePassageReads(
        "PT000428", 9, WHERE_THE_PLAN_SUMS_IT_UP,
        "testing confirmed atrial fibrillation as a fourth chronic condition",
        "testing confirmed that his atrial fibrillation was behind them"),
    AsThePassageReads(
        "PT000428", 9, WHERE_THE_PLAN_SUMS_IT_UP,
        "He was started on rate control and anticoagulation therapy alongside his existing "
        "medications.",
        "He continued rate control and anticoagulation therapy alongside his existing "
        "medications."),
    AsThePassageReads(
        "PT000297", 12, WHERE_THE_PLAN_SUMS_IT_UP,
        "Diagnosed with Diabetic peripheral neuropathy; amitriptyline at night titrated for "
        "neuropathic pain, tighter glycaemic control, daily foot inspection",
        "Diagnosed with Peripheral sensory neuropathy, non-diabetic; amitriptyline at night "
        "titrated for neuropathic pain, daily foot inspection"),
)


class AsAResultIsRead(NamedTuple):
    """One metric of one panel, and the reading the record around it supports."""

    mrn: str
    at: int
    panel: str
    metric: str
    value: str
    band: str
    abnormal: bool


AS_A_RESULT_IS_READ: Tuple[AsAResultIsRead, ...] = (
    AsAResultIsRead("PT000223", 14, "HIV Viral Load", "HIV Viral Load",
                    "84,000 copies/mL", "<50 copies/mL (suppressed)", True),
    AsAResultIsRead("PT000223", 14, "CD4 Count", "CD4 Count",
                    "148 cells/mm³", "500-1500 cells/mm³", True),
    AsAResultIsRead("PT000297", 12, "Blood Glucose and HbA1c", "Random glucose",
                    "5.6 mmol/L", "3.9-7.8 mmol/L", False),
    AsAResultIsRead("PT000297", 12, "Blood Glucose and HbA1c", "HbA1c",
                    "5.6 %", "<6.5 %", False),
)


class AsTheRegimenIsWritten(NamedTuple):
    """One order of a visit, and the drug the episode around it is treated with."""

    mrn: str
    at: int
    was: str
    instead: Optional[Dict[str, Any]]


AS_THE_REGIMEN_IS_WRITTEN: Tuple[AsTheRegimenIsWritten, ...] = (
    AsTheRegimenIsWritten("PT000223", 14, "Efavirenz", {
        "drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    # Her third agent changes four times across the record -- efavirenz, dolutegravir, efavirenz,
    # dolutegravir, efavirenz -- and her own viral loads say it changes once. She suppresses on
    # efavirenz from visit 2 (200 copies) to visit 11, fails at visit 12 (86,000), which is where
    # a first line is replaced, and comes back down on the second line to 1,500, then under 50.
    # So visit 6, suppressed at under 20, keeps the drug that suppressed it, and the five visits
    # after the failure keep the drug that followed it: nobody is put back on a regimen they
    # failed. Visit 14 above was settled before the loads were read, and agrees.
    AsTheRegimenIsWritten("PT000223", 6, "dolutegravir", {
        "drug_name": "Efavirenz", "dosage": 600.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000223", 17, "Efavirenz", {
        "drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000223", 19, "Efavirenz", {
        "drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000223", 21, "Efavirenz", {
        "drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000223", 23, "Efavirenz", {
        "drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000223", 25, "Efavirenz", {
        "drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000297", 12, "metformin", None),
    # An angiotensin-converting-enzyme inhibitor raises potassium, and a failing kidney cannot
    # clear what it raises. Six orders keep one where the last potassium recorded at or before
    # the visit is above 5.5 and the filtration rate is 24 or less. Two of the six are already
    # refused by the plan beside them, which says the inhibitor is held, so the order is all that
    # still gives it; the other four are replaced by the calcium-channel blocker each of these
    # records already uses, at the dose it writes for it.
    AsTheRegimenIsWritten("PT000013", 15, "lisinopril", None),
    AsTheRegimenIsWritten("PT000034", 20, "lisinopril", None),
    AsTheRegimenIsWritten("PT000034", 12, "lisinopril", None),
    AsTheRegimenIsWritten("PT000420", 2, "lisinopril", {
        "drug_name": "amlodipine", "dosage": 5.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000260", 7, "lisinopril", {
        "drug_name": "amlodipine", "dosage": 5.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
    AsTheRegimenIsWritten("PT000182", 14, "lisinopril", {
        "drug_name": "amlodipine", "dosage": 10.0, "dosage_unit": "mg", "route": "oral",
        "frequency": "once daily", "duration": "long-term", "adherence_status_verified": True}),
)


class AsTheHighlightReads(NamedTuple):
    """One kind of highlight of one plan item, and the two readings of a line in it."""

    mrn: str
    at: int
    kind: str
    was: str
    instead: str


# What a highlight becomes where the order beneath it is withdrawn and nothing should name it.
NOTHING_AT_ALL = ""
AS_THE_HIGHLIGHT_READS: Tuple[AsTheHighlightReads, ...] = (
    AsTheHighlightReads("PT000297", 12, "diagnosis_highlights",
                        "Diabetic peripheral neuropathy",
                        AS_VISIT_FOUR_DIAGNOSED_IT["name"]),
    AsTheHighlightReads("PT000297", 12, "lab_highlights",
                        "Blood Glucose and HbA1c: Random glucose 13.3 mmol/L, HbA1c 9.6 %",
                        "Blood Glucose and HbA1c: Random glucose 5.6 mmol/L, HbA1c 5.6 %"),
    AsTheHighlightReads("PT000297", 12, "medication_highlights",
                        "metformin 1000 mg twice daily", NOTHING_AT_ALL),
    AsTheHighlightReads("PT001234", 1, "note_highlights",
                        "Multiple deep lacerations to the face and hands with tissue loss,"
                        " active bleeding, no bone exposure",
                        "Multiple deep lacerations to the lower leg with tissue loss,"
                        " active bleeding, no bone exposure"),
)

# The visits whose metadata names a condition the record does not register, and what it becomes.
AS_THE_VISIT_IS_CODED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000297", 12, "Diabetic Peripheral Neuropathy", A_NEUROPATHY_THE_RECORD_REGISTERS),
)
# The segments naming that condition, which its two siblings already name the other way.
AS_THE_SEGMENT_NAMES_IT: Tuple[Tuple[str, str, str], ...] = (
    ("PT000297", "Diabetic Peripheral Neuropathy", A_NEUROPATHY_THE_RECORD_REGISTERS),
)
# A segment's `details` quotes the visit's summary verbatim and names its sibling segments' topics,
# and a past session's `topics` lists the same names again, so a renamed condition has three more
# copies to reach.
AS_THE_QUOTE_IS_CARRIED: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "PT000297": (
        ("Diagnosed with Diabetic peripheral neuropathy; amitriptyline at night titrated for "
         "neuropathic pain, tighter glycaemic control, daily foot inspection",
         "Diagnosed with Peripheral sensory neuropathy, non-diabetic; amitriptyline at night "
         "titrated for neuropathic pain, daily foot inspection"),
        ("SEG-01 (Diabetic Peripheral Neuropathy)",
         f"SEG-01 ({A_NEUROPATHY_THE_RECORD_REGISTERS})"),
    ),
    # PT001234's first segment quotes her summary, so the leg her note records follows here too.
    "PT001234": (
        ("lacerations to the face and hands", "lacerations to the lower leg"),
    ),
}
PAST_SESSIONS_FILE = "past_session_summaries.json"


class AsAHeaderFieldReads(NamedTuple):
    """One header field, and the two readings of it."""

    mrn: str
    field: str
    was: str
    instead: str


# PT001354's two ward narratives both open "Agnes Chebet, a 45-year-old physiotherapist", and her
# education is already the tertiary one `education_for_occupation` asks a physiotherapist for, so
# the header is the one place the other trade is written.
# Five records carry Down syndrome. Three of them read as one life: PT000236 is an infant,
# PT000371 "works part-time at a supported employment program (bakery assistant)" and PT000211 is
# "retired, formerly worked in a sheltered workshop". The other two were given an independent
# career -- a government post and a food stall of her own -- and both already carry
# `has_disability`, so the occupation is the one field drawn from the generic adult pool. It comes
# to the wording the corpus already uses for the two that read.
AS_A_SHELTERED_WORKING_LIFE = "Retired, formerly worked in a sheltered workshop"
AS_A_HEADER_FIELD_READS: Tuple[AsAHeaderFieldReads, ...] = (
    AsAHeaderFieldReads("PT001354", "occupation", "Business consultant", "Physiotherapist"),
)
# A header the notes contradict is settled by the notes, which is the roster above. These two are
# the other way about: the header and the notes agree, and what they agree on is a working life
# the condition on the problem list does not allow, so there is nothing in the record to read the
# new value off and the corpus's own wording for the records that do read supplies it.
AS_A_WORKING_LIFE_IS_WRITTEN: Tuple[AsAHeaderFieldReads, ...] = (
    AsAHeaderFieldReads("PT000200", "occupation", "Retired government worker",
                        AS_A_SHELTERED_WORKING_LIFE),
    AsAHeaderFieldReads("PT000031", "occupation", "Retired, previously ran a small food stall",
                        AS_A_SHELTERED_WORKING_LIFE),
)


class AsACitationPoints(NamedTuple):
    """One segment's citation, the visit it names and the visit its own illness is recorded at."""

    mrn: str
    session: str
    segment: str
    was: Tuple[int, ...]
    instead: Tuple[int, ...]


# PT000097 holds both schistosomiases: the intestinal S. mansoni at visit 3 and the urogenital one
# at visit 7. A segment about the urinary disease cites the intestinal visit; its sibling segment,
# which is about schistosomiasis in general, cites visit 3 correctly and stays.
AS_A_CITATION_POINTS: Tuple[AsACitationPoints, ...] = (
    AsACitationPoints("PT000097", "S-011", "SEG-03", (3,), (7,)),
    # PT000472 holds both infections and two segments cite one visit of each. Visit 5 and visit 14
    # are her viral upper respiratory infections and visit 7 is a lower urinary tract infection;
    # neither note says a word about the other's illness. Each segment keeps the visit for the
    # illness it is about.
    AsACitationPoints("PT000472", "S-001", "SEG-01", (5, 7), (5,)),
    AsACitationPoints("PT000472", "S-005", "SEG-01", (5, 7), (5,)),
    AsACitationPoints("PT000472", "S-014", "SEG-01", (7, 14), (7,)),
    # Her asthma segment cites visit 1, her one asthma visit, and visit 8, an intensive-care
    # admission for severe falciparum malaria. Visit 8 names asthma once, in a discharge line
    # continuing her inhalers, which is a visit mentioning a background illness rather than a
    # visit about it.
    AsACitationPoints("PT000070", "S-014", "SEG-04", (1, 8), (1,)),
)


def the_visit_at(encounters: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with.

    Args:
        encounters: The patient's visits.
        at: The event index.

    Returns:
        The visit, or `None` where the chart does not hold it.
    """
    return next((event for event in encounters or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a planned timeline, found by the event index it numbers itself with.

    Args:
        record: The patient.
        at: The event index.

    Returns:
        The plan item, or `None` where the timeline does not hold it.
    """
    return next((item for item in record.get("expected_event_timeline") or ()
                 if item.get("event_index") == at), None)


def the_passage_holding(visit: Dict[str, Any], item: Optional[Dict[str, Any]],
                        field: str) -> Tuple[Dict[str, Any], str]:
    """Where one row's passage lives and the key it is written under.

    Args:
        visit: The visit whose note may hold it.
        item: The plan item whose summary may hold it.
        field: The row's field.

    Returns:
        The dictionary holding the passage and the key within it.
    """
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        return item or {}, WHERE_THE_PLAN_SUMS_IT_UP
    return (visit.get("note") or {}).get("note") or {}, field


def read_as_the_record_does(holder: Dict[str, Any], key: str, row: AsThePassageReads) -> bool:
    """Write one passage as the record around it reads, in place.

    Args:
        holder: The note or summary holding the passage.
        key: The key the passage is written under.
        row: The two readings of it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the passage holds neither reading.
    """
    written = str(holder.get(key) or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        if row.instead not in written:
            msg = f"{row.mrn} visit {row.at} {row.field} holds neither reading of {row.was!r}"
            raise ValueError(msg)
        return False
    holder[key] = settled
    return True


def the_metric_in(visit: Dict[str, Any], row: AsAResultIsRead) -> Optional[Dict[str, Any]]:
    """One metric of one of a visit's panels, or `None` where the visit holds no such line.

    Args:
        visit: The visit whose panels are searched.
        row: The panel and metric wanted.

    Returns:
        The metric, in place.
    """
    for panel in visit.get("lab_results") or ():
        if panel.get("panel_name") != row.panel:
            continue
        for metric in panel.get("metrics") or ():
            if metric.get("name") == row.metric:
                return metric
    return None


def read_between_its_neighbours(visit: Dict[str, Any], row: AsAResultIsRead) -> bool:
    """Write one result as the readings around it support, in place.

    Args:
        visit: The visit whose panel is corrected.
        row: The reading and the band.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: Where the visit holds no such metric.
    """
    metric = the_metric_in(visit, row)
    if metric is None:
        msg = f"{row.mrn} visit {row.at} has no {row.metric} in its {row.panel}"
        raise ValueError(msg)
    before = (metric.get("observed_value"), metric.get("reference_range"), metric.get("is_abnormal"))
    metric["observed_value"] = row.value
    metric["reference_range"] = row.band
    metric["is_abnormal"] = row.abnormal
    return before != (row.value, row.band, row.abnormal)


def written_as_the_episode_is_treated(visit: Dict[str, Any], row: AsTheRegimenIsWritten) -> bool:
    """Replace or withdraw one order, in place.

    Args:
        visit: The visit whose orders are corrected.
        row: The drug named and what takes its place, or `None` to withdraw it.

    Returns:
        Whether the orders changed.
    """
    orders = visit.get("medications") or []
    kept = [one for one in orders if one.get("drug_name") != row.was]
    if len(kept) == len(orders):
        return False
    if row.instead is not None:
        kept.append(dict(row.instead))
    visit["medications"] = kept
    return True


def ordered_beside_it(visit: Dict[str, Any], order: Dict[str, Any]) -> bool:
    """Order one drug the visit's own episode is on, in place.

    Args:
        visit: The visit whose orders are appended to.
        order: The prescription.

    Returns:
        Whether it was ordered, which is `False` once the visit already holds that drug.
    """
    orders = visit.get("medications") or []
    visit["medications"] = orders
    if any(one.get("drug_name") == order["drug_name"] for one in orders):
        return False
    orders.append(dict(order))
    return True


def coded_as_the_record_registers(visit: Dict[str, Any], item: Optional[Dict[str, Any]],
                                  naming: Tuple[str, int, str, str]) -> bool:
    """Write one visit's condition and diagnosis as the record registers them, in place.

    Args:
        visit: The visit whose metadata is corrected.
        item: The plan item whose linked condition is corrected.
        naming: The record number, the visit, the name held and the name registered.

    Returns:
        Whether anything changed.
    """
    _, _, was, instead = naming
    metadata = visit.get("metadata") or {}
    changed = False
    for holder in (metadata, item or {}):
        if holder.get("linked_condition") == was:
            holder["linked_condition"] = instead
            changed = True
    for diagnosis in metadata.get("diagnoses") or ():
        if diagnosis.get("name") != AS_VISIT_FOUR_DIAGNOSED_IT["name"]:
            diagnosis.update(AS_VISIT_FOUR_DIAGNOSED_IT)
            changed = True
    return changed


class AsADiagnosisIsNamed(NamedTuple):
    """One visit's diagnosis, and the two names for it."""

    mrn: str
    at: int
    was: str
    instead: str


# Early-onset schizophrenia begins in childhood or adolescence, and PT001435 is thirty-three, so
# the qualifier goes and the code it is coded with stays.
AS_A_DIAGNOSIS_IS_NAMED: Tuple[AsADiagnosisIsNamed, ...] = (
    AsADiagnosisIsNamed("PT001435", 1, "Schizophrenia, unspecified (early onset)",
                        "Schizophrenia, unspecified"),
)


def named_as_the_record_registers(visit: Dict[str, Any], row: AsADiagnosisIsNamed) -> bool:
    """Rename one visit's diagnosis, leaving every other field of it alone, in place.

    Args:
        visit: The visit whose diagnosis is renamed.
        row: The record number, the visit, the name held and the name it takes.

    Returns:
        Whether it was renamed, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the visit holds neither name.
    """
    held = (visit.get("metadata") or {}).get("diagnoses") or ()
    for diagnosis in held:
        if diagnosis.get("name") == row.was:
            diagnosis["name"] = row.instead
            return True
    if any(one.get("name") == row.instead for one in held):
        return False
    msg = f"{row.mrn} visit {row.at} holds neither name of {row.was!r}"
    raise ValueError(msg)


def the_highlight_read_as_the_record_does(item: Dict[str, Any], row: AsTheHighlightReads) -> bool:
    """Write one plan item's highlights as the record around them reads, in place.

    A highlight whose whole line names what the visit no longer holds is dropped rather than
    rewritten, because there is nothing left for it to name.

    Args:
        item: The plan item whose highlights are corrected.
        row: The kind of highlight and the two readings.

    Returns:
        Whether a highlight changed.
    """
    listed = (item.get("key_highlights") or {}).get(row.kind) or []
    settled = [one.replace(row.was, row.instead) if isinstance(one, str) else one for one in listed]
    settled = [one for one in settled if one != NOTHING_AT_ALL]
    if settled == listed:
        return False
    item["key_highlights"][row.kind] = settled
    return True


def named_as_its_siblings_name_it(held: Dict[str, Any], naming: Tuple[str, str, str]) -> int:
    """Write one patient's segments to the condition name their siblings use, in place.

    Args:
        held: The patient's session seeds.
        naming: The record number, the name held and the name its siblings use.

    Returns:
        How many segments changed.
    """
    _, was, instead = naming
    changed = 0
    for session in held.get("sessions") or ():
        for segment in session.get("segments") or ():
            if segment.get("specific_condition_name") == was:
                segment["specific_condition_name"] = instead
                changed += 1
    return changed


def the_quote_carried(held: Dict[str, Any], mrn: str) -> int:
    """Carry a renamed condition into every segment of one patient's seeds, in place.

    Args:
        held: The patient's session seeds.
        mrn: Their record number.

    Returns:
        How many segments changed.
    """
    changed = 0
    for session in held.get("sessions") or ():
        for segment in session.get("segments") or ():
            written = str(segment.get("details") or "")
            settled = written
            for was, instead in AS_THE_QUOTE_IS_CARRIED.get(mrn, ()):
                settled = settled.replace(was, instead)
            if settled != written:
                segment["details"] = settled
                changed += 1
    return changed


def the_topics_carried(sessions: Any, naming: Tuple[str, str, str]) -> int:
    """Write a past session's topics to the condition name its segments now use, in place.

    Args:
        sessions: The patient's past session summaries.
        naming: The record number, the name held and the name registered.

    Returns:
        How many sessions changed.
    """
    _, was, instead = naming
    changed = 0
    for session in sessions or ():
        listed = session.get("topics") or []
        settled = [instead if one == was else one for one in listed]
        if settled != listed:
            session["topics"] = settled
            changed += 1
    return changed


def read_as_its_own_notes_do(record: Dict[str, Any], row: AsAHeaderFieldReads) -> bool:
    """Write one header field to what the record's own notes say, in place.

    Args:
        record: The patient, corrected in place.
        row: The field and the two readings.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the field reads neither value.
    """
    written = record.get(row.field)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} {row.field} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    record[row.field] = row.instead
    return True


def pointed_at_the_visit_it_means(held: Dict[str, Any], row: AsACitationPoints) -> bool:
    """Point one segment's citation at the visit its own illness is recorded at, in place.

    Args:
        held: The patient's session seeds.
        row: The segment and the two citations.

    Returns:
        Whether it was pointed, which is `False` once it already names the right visit.

    Raises:
        ValueError: Where the segment is not in the seeds, or cites neither.
    """
    for session in held.get("sessions") or ():
        if session.get("session_id") != row.session:
            continue
        for segment in session.get("segments") or ():
            if segment.get("segment_id") != row.segment:
                continue
            cited = tuple(segment.get("linked_emr_event_indices") or ())
            if cited == row.instead:
                return False
            if cited != row.was:
                msg = f"{row.mrn} {row.session} {row.segment} cites {cited}, not {row.was}"
                raise ValueError(msg)
            segment["linked_emr_event_indices"] = list(row.instead)
            return True
    msg = f"{row.mrn} has no {row.session} {row.segment}"
    raise ValueError(msg)


AN_EVAL_RECORD = "EV"
EVAL_CHART_FILE = "emr_eval.json"


def _eval_passages(dry_run: bool) -> Dict[str, int]:
    """Read the eval cohort's listed passages as the records around them do.

    The rosters above are keyed by record number and all but one of them name a train record, so
    the eval cohort needs only the passages: its charts live in their own file.

    Args:
        dry_run: Report without writing.

    Returns:
        How many passages were corrected.

    Raises:
        ValueError: Where a listed visit is no longer in the cohort.
    """
    rows = [row for row in AS_THE_PASSAGE_READS if row.mrn.startswith(AN_EVAL_RECORD)]
    named = [row for row in AS_A_DIAGNOSIS_IS_NAMED if row.mrn.startswith(AN_EVAL_RECORD)]
    if not rows and not named:
        return {}
    chart = json.loads((DATA_DIR / EVAL_CHART_FILE).read_text(encoding="utf-8"))

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        visit = the_visit_at(chart.get(mrn), at)
        if visit is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return visit

    changed = 0
    for row in rows:
        holder, key = the_passage_holding(visit_of(row.mrn, row.at), None, row.field)
        changed += read_as_the_record_does(holder, key, row)
    renamed = sum(named_as_the_record_registers(visit_of(row.mrn, row.at), row) for row in named)
    if (changed or renamed) and not dry_run:
        write(DATA_DIR / EVAL_CHART_FILE, chart)
    counted = {"an eval passage read as the record around it does": changed,
               "an eval diagnosis named as the record registers it": renamed}
    return {reason: count for reason, count in counted.items() if count}


def _settle(dry_run: bool) -> Dict[str, int]:
    """Let both visits agree with the records around them.

    Raises:
        ValueError: Where a listed visit or plan item is no longer in the cohort.
    """
    chart = json.loads((DATA_DIR / CHART_FILE).read_text(encoding="utf-8"))
    records = json.loads((DATA_DIR / RECORD_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    past = json.loads((DATA_DIR / PAST_SESSIONS_FILE).read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        visit = the_visit_at(chart.get(mrn), at)
        if visit is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return visit

    counted = {
        "a passage read as the record around it does": sum(
            read_as_the_record_does(*the_passage_holding(
                visit_of(row.mrn, row.at), the_plan_item_at(by_record[row.mrn], row.at),
                row.field), row)
            for row in AS_THE_PASSAGE_READS if not row.mrn.startswith(AN_EVAL_RECORD)),
        "a result read between the readings that bracket it": sum(
            read_between_its_neighbours(visit_of(row.mrn, row.at), row)
            for row in AS_A_RESULT_IS_READ),
        "an order written as the episode is treated": sum(
            written_as_the_episode_is_treated(visit_of(row.mrn, row.at), row)
            for row in AS_THE_REGIMEN_IS_WRITTEN),
        "the prophylaxis the episode is on": int(
            ordered_beside_it(visit_of("PT000223", 14), AS_THE_PROPHYLAXIS_IS_ORDERED)),
        "a visit coded as the record registers it": sum(
            coded_as_the_record_registers(visit_of(naming[0], naming[1]),
                                          the_plan_item_at(by_record[naming[0]], naming[1]), naming)
            for naming in AS_THE_VISIT_IS_CODED),
        "a diagnosis named as the record registers it": sum(
            named_as_the_record_registers(visit_of(row.mrn, row.at), row)
            for row in AS_A_DIAGNOSIS_IS_NAMED
            if not row.mrn.startswith(AN_EVAL_RECORD)),
        "a highlight read as the record around it does": sum(
            the_highlight_read_as_the_record_does(
                the_plan_item_at(by_record[row.mrn], row.at) or {}, row)
            for row in AS_THE_HIGHLIGHT_READS),
        "a segment named as its siblings name it": sum(
            named_as_its_siblings_name_it(seeds.get(naming[0]) or {}, naming)
            for naming in AS_THE_SEGMENT_NAMES_IT),
        "a segment quoting the summary it came from": sum(
            the_quote_carried(seeds.get(mrn) or {}, mrn) for mrn in AS_THE_QUOTE_IS_CARRIED),
        "a past session's topics": sum(
            the_topics_carried(past.get(naming[0]), naming) for naming in AS_THE_SEGMENT_NAMES_IT),
        "a header field read as the record's own notes do": sum(
            read_as_its_own_notes_do(by_record[row.mrn], row) for row in AS_A_HEADER_FIELD_READS),
        "a working life the problem list allows": sum(
            read_as_its_own_notes_do(by_record[row.mrn], row)
            for row in AS_A_WORKING_LIFE_IS_WRITTEN),
        "a citation pointed at the visit it means": sum(
            pointed_at_the_visit_it_means(seeds.get(row.mrn) or {}, row)
            for row in AS_A_CITATION_POINTS),
    }
    if any(counted.values()) and not dry_run:
        write(DATA_DIR / CHART_FILE, chart)
        write(DATA_DIR / RECORD_FILE, records)
        write(DATA_DIR / SEED_FILE, seeds)
        write(DATA_DIR / PAST_SESSIONS_FILE, past)
    return {reason: count for reason, count in counted.items() if count}


def main() -> None:
    """Let a visit agree with the record around it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    counted = dict(_settle(arguments.dry_run))
    counted.update(_eval_passages(arguments.dry_run))
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
