"""Let a history come from someone the patient could actually have.

Thirty-three records take a visit's history from the patient's mother or father, in patients the
header puts between thirty-three and ninety-two. A ninety-two-year-old has no mother to bring him, and
eleven of the thirty-three carry the rest of the frame with her: "The child was brought in by his
mother", "Girma's mother reports that the boy woke with a painful, swollen left eye", "The child
missed school because of the discomfort", "Mother reports Ian fell while playing football at
school", "Mother brought Harriet (2 y, 54.8 kg) to the Emergency Department", and PT001406's
"Mother reports that Efua, a 33-year-old Ghanaian girl, has had crampy lower abdominal pain".

Who should be there instead is in the header. Every one of the thirty-three records has a household
of "Lives with family in a shared household", and their consultation types divide them: fourteen
are "Friend, colleague or neighbor acting as a proxy", so a neighbour brings them; the other
nineteen take a relative, which is what their household gives. A relative rather than a named child
because every woman among the thirty-three has a pregnancy status of "No current or prior
pregnancy", and `let_the_header_say_what_the_record_treats` reads "her daughter" or "her adult
child" as evidence that the status is wrong and rewrites the status from the prose.

A thirty-fourth record is a different informant and the same fault. PT001186's hypoglycaemia takes
its history from a wife, in a forty-two-year-old woman whose record names no spouse anywhere: her
household is the same "Lives with family in a shared household" and she makes her own health
decisions. The plan speaks to the same person -- "instructed wife to give carbohydrate snack" -- so
both sentences take the relative the household gives.

Where the parent is only reporting at a routine review, the patient reports for themselves, which is
what an adult does. Where the sentence says the patient was brought in -- a diabetic ketoacidosis, a
dislocated shoulder, a hypoglycaemic coma, a collapse from cholera -- the companion stays, because
somebody did bring them.

The frame that came with her moves too: "the child", "the boy" and "a 33-year-old Ghanaian girl"
become the patient; school becomes the work or the day centre the header gives -- a long-haul truck
driver, a winery farm manager, a retired factory worker, a pharmacist; and "while playing" becomes
what a grown man was doing. PT001207's hypoglycaemic coma keeps its missed meal and its relative's
tablets, but the strip is the relative's rather than a grandmother's, which is two generations above
a fifty-seven-year-old.

Five of the thirty-three also work a dose out for a child's weight, which the four dose passes miss
because each of them is gated to patients under twelve. PT000999's scorpion envenomation assesses
"2 x 500 mg tablets (1000 mg total) in a 11-kg child; dose approximates 90 mg/kg" in a man of 59.6
kg, for whom a gram of paracetamol is an ordinary dose, and orders a milligram of morphine and 220
mL of saline where its own plan works out six milligrams and 1,190 mL from his weight. PT001438
orders nitrofurantoin at 25 mg and paracetamol at 260 mg "(about 15 mg/kg per dose)" in a woman of
55.2 kg; PT001444 orders paracetamol at 180 mg and changes to "flucloxacillin 30 mg/kg q6h", which
at 64.9 kg would be nearly two grams a dose, where its own order is cloxacillin 600 mg; PT001095
asks for every dose to be documented in mg/kg; and PT001425 arranges "seating near the board,
enlarged textbooks" for a pharmacist of forty-four.

Measured and left alone:

* Six visits where the historian is the patient's own adult child, which is how an elderly patient
  attends -- "The son reports that his father says", "accompanied by her adult child. The child
  reports that".
* PT001322's "arrived at the primary health centre emergency department accompanied by his mother.
  He reports a 48-hour history", where the mother only accompanies and the patient gives the
  history, and PT000230, EV000154, PT000084 and PT001045, who are twenty-five to twenty-nine and
  young enough for a parent to be there -- the last brought in by her parents half an hour after a
  gunshot.
* The twenty-nine never-pregnant women in the corpus whose consultation type is nonetheless an
  adult child's. Those two header fields disagree, and the invariant reads neither of them, so it
  is not this pass's business; not writing a child into the chart is.

One hundred and one passages move, across thirty-seven visits of those thirty-three records, and
five orders with them. Sixteen of the passages were found only by testing the repair: a parent who
reports at a visit's sibling rather than the visit itself -- "Parent reports that Tolosa has felt
generally unwell", "Mother (collateral) reports" -- a clause that outlasts the sentence naming her
-- "Counsel mother on continued observation", "Educate caregivers on keeping the grandmother's
tablets locked away" -- and a second copy of a per-kilogram dose in a discharge plan. A detector
built on the sentence that names the parent finds neither.

Usage:
    python src/sampling/let_a_history_come_from_someone_the_patient_has.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
CHART_FILE = "emr.json"
RECORD_FILE = "patients.json"
# The companion a record's own household and consultation type give it.
A_NEIGHBOUR_BRINGS_THEM = "Friend, colleague or neighbor acting as a proxy"


class AsTheHistoryReads(NamedTuple):
    """One passage of a note, and the two readings of who gave the history."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_HISTORY_READS: Tuple[AsTheHistoryReads, ...] = (
    # PT001136, ninety-two, brought in with ketoacidosis.
    AsTheHistoryReads("PT001136", 1, "subjective",
                      "The child was brought to the emergency department by his mother who reported",
                      "The patient was brought to the emergency department by a relative who reported"),
    AsTheHistoryReads("PT001136", 1, "subjective",
                      "Mother reports that after the initial IV fluids the child was able to keep",
                      "The relative reports that after the initial IV fluids the patient was able to keep"),
    AsTheHistoryReads("PT001136", 1, "objective",
                      "The child appears moderately dehydrated",
                      "The patient appears moderately dehydrated"),
    AsTheHistoryReads("PT001136", 1, "plan",
                      "and the child is able to tolerate oral fluids and insulin",
                      "and the patient is able to tolerate oral fluids and insulin"),
    # PT001186, forty-two, a woman found at home hypoglycaemic. Her record names no spouse -- her
    # household is a shared family one and she makes her own health decisions -- and a wife is not
    # the informant a woman's record gives, so the informant is the relative this pass already
    # writes where the record names nobody in particular.
    AsTheHistoryReads("PT001186", 1, "subjective",
                      "Wife reports that Mwansa was found at home disoriented",
                      "A relative reports that Mwansa was found at home disoriented"),
    AsTheHistoryReads("PT001186", 1, "plan",
                      "instructed wife to give carbohydrate snack",
                      "instructed a relative to give carbohydrate snack"),
    # PT001436, ninety, a retired factory worker whose schizophrenia is reviewed at a day centre.
    AsTheHistoryReads("PT001436", 2, "subjective",
                      "Mother reports that Zanele has been attending school on a reduced schedule",
                      "Zanele reports that she has been attending the community day centre on a "
                      "reduced schedule"),
    AsTheHistoryReads("PT001436", 2, "subjective",
                      "She notes that Zanele feels more confident and is engaging with peers, but "
                      "the mother remains anxious about possible teasing or misunderstanding from "
                      "classmates and teachers",
                      "She says she feels more confident and is engaging with the other members, "
                      "but remains anxious about possible teasing or misunderstanding from them "
                      "and from the staff"),
    AsTheHistoryReads("PT001436", 2, "assessment",
                      "School reintegration – reduced attendance schedule is functioning well, "
                      "but caregiver anxiety persists regarding stigma",
                      "Day‑centre reintegration – reduced attendance schedule is "
                      "functioning well, but anxiety about stigma persists"),
    AsTheHistoryReads("PT001436", 2, "plan",
                      "Provide school reintegration counselling: advise a staggered attendance "
                      "plan, classroom accommodations and peer‑education strategies to reduce "
                      "stigma",
                      "Provide day‑centre reintegration counselling: advise a staggered "
                      "attendance plan, accommodations at the centre and peer‑education "
                      "strategies to reduce stigma"),
    AsTheHistoryReads("PT001436", 2, "plan",
                      "Educate mother and patient in Southern Sotho",
                      "Educate the patient and her family in Southern Sotho"),
    # PT000887, eighty-eight, brought in with a dental abscess.
    AsTheHistoryReads("PT000887", 1, "hospital_course_narrative",
                      "Godwin was brought in by his parents with a 2‑day history",
                      "Godwin was brought in by a relative with a 2‑day history"),
    # PT000796, eighty-seven, collapsed with cholera.
    AsTheHistoryReads("PT000796", 1, "daily_notes",
                      "Emmanuel was brought in by his mother with six hours",
                      "Emmanuel was brought in by a relative with six hours"),
    # PT000930, eighty-seven, admitted with post-traumatic stress disorder.
    AsTheHistoryReads("PT000930", 1, "hospital_course_narrative",
                      "Marie-Claire was admitted after her mother described a six‑week history",
                      "Marie-Claire was admitted after a relative described a six‑week history"),
    # PT001051, eighty-one, a dislocated shoulder.
    AsTheHistoryReads("PT001051", 1, "subjective",
                      "Abebe was brought to the emergency department by his mother.",
                      "Abebe was brought to the emergency department by a relative."),
    AsTheHistoryReads("PT001051", 1, "subjective",
                      "The mother reports that about six hours ago Abebe fell or was tackled while "
                      "playing, after which",
                      "The relative reports that about six hours ago Abebe fell while carrying a "
                      "load of firewood, after which"),
    AsTheHistoryReads("PT001051", 1, "objective",
                      "On examination the child was alert and in moderate distress from pain",
                      "On examination the patient was alert and in moderate distress from pain"),
    AsTheHistoryReads("PT001051", 1, "plan",
                      "Education and safety: Advise parents on signs of neurovascular compromise",
                      "Education and safety: Advise the patient and the relative with him on signs "
                      "of neurovascular compromise"),
    # PT001446, seventy-eight, soil-transmitted helminthiasis.
    AsTheHistoryReads("PT001446", 1, "subjective",
                      "The child was brought in by his mother (6 weeks ago) with a history",
                      "The patient attended (6 weeks ago) with a history"),
    AsTheHistoryReads("PT001446", 1, "subjective",
                      "The mother reports that the child passed a visible worm",
                      "He reports that he passed a visible worm"),
    AsTheHistoryReads("PT001446", 1, "subjective",
                      "the child has been otherwise well", "he has been otherwise well"),
    AsTheHistoryReads("PT001446", 1, "plan",
                      "Mother advised to return promptly if the child develops vomiting",
                      "Advised to return promptly if he develops vomiting"),
    # PT001340, seventy-five, acute abdominal pain with HIV he is reluctant to discuss.
    AsTheHistoryReads("PT001340", 2, "subjective",
                      "09:00 – Patient arrived with his mother.",
                      "09:00 – Patient arrived with a relative."),
    AsTheHistoryReads("PT001340", 2, "subjective",
                      "but his mother confirms his recent diagnosis 1 year ago",
                      "but the relative with him confirms his recent diagnosis 1 year ago"),
    # PT001027, sixty-eight, brought in after a road traffic collision.
    AsTheHistoryReads("PT001027", 1, "daily_notes",
                      "Rasheed was brought in by his parents 1 hour after",
                      "Rasheed was brought in by a relative 1 hour after"),
    # PT000919, sixty-seven, orbital cellulitis.
    AsTheHistoryReads("PT000919", 1, "subjective",
                      "Girma’s mother reports that the boy woke with a painful, swollen left eye",
                      "Girma reports that he woke with a painful, swollen left eye"),
    # PT001427, sixty-six, a dental abscess.
    AsTheHistoryReads("PT001427", 2, "subjective",
                      "Mother reports that over the past 24 hours Fikirte has developed",
                      "Fikirte reports that over the past 24 hours she has developed"),
    AsTheHistoryReads("PT001427", 2, "subjective",
                      "The child missed school because of the discomfort",
                      "She has eaten little because of the discomfort"),
    AsTheHistoryReads("PT001427", 2, "plan",
                      "Educate mother to return immediately if fever develops, swelling worsens, "
                      "or the child experiences difficulty swallowing",
                      "Educate the patient to return immediately if fever develops, swelling "
                      "worsens, or she has difficulty swallowing"),
    # PT001417, sixty-two, a retired trader with onchocerciasis.
    AsTheHistoryReads("PT001417", 1, "subjective",
                      "Ivy’s mother reports that the child continues to experience intense "
                      "pruritus",
                      "Ivy reports that she continues to experience intense pruritus"),
    AsTheHistoryReads("PT001417", 1, "subjective",
                      "has caused several missed school days and difficulty concentrating",
                      "has cost her several days at the market and made it hard to concentrate"),
    AsTheHistoryReads("PT001417", 1, "plan",
                      "I advised the mother that continuing the antihistamine",
                      "I advised her that continuing the antihistamine"),
    AsTheHistoryReads("PT001417", 1, "plan",
                      "I encouraged Ivy to attend school regularly and to use gentle skin‑care",
                      "I encouraged Ivy to keep to her usual routine and to use gentle skin‑care"),
    # PT001426, sixty-one, general weakness after a fever.
    AsTheHistoryReads("PT001426", 2, "subjective",
                      "The mother reports that Tolosa has been feeling unusually weak",
                      "Tolosa reports that he has been feeling unusually weak"),
    AsTheHistoryReads("PT001426", 2, "plan",
                      "and asked both mother and child to repeat them back",
                      "and asked him and the relative with him to repeat them back"),
    # PT000999, sixty, a scorpion sting.
    AsTheHistoryReads("PT000999", 1, "subjective",
                      "Mother reports that earlier today Adebayo was stung on the left foot by a "
                      "scorpion while playing outside",
                      "Adebayo reports that earlier today he was stung on the left foot by a "
                      "scorpion while working outside"),
    # PT001438, sixty, a urinary tract infection.
    AsTheHistoryReads("PT001438", 1, "subjective",
                      "The mother reports that Patricia has been experiencing a burning sensation",
                      "Patricia reports that she has been experiencing a burning sensation"),
    AsTheHistoryReads("PT001438", 1, "plan",
                      "and advise the mother to ensure Patricia drinks at least one litre",
                      "and advise Patricia to drink at least one litre"),
    AsTheHistoryReads("PT001438", 1, "plan",
                      "Counsel the mother to return to the clinic if symptoms persist",
                      "Counsel her to return to the clinic if symptoms persist"),
    # PT001443, fifty-seven, a first seizure, whose friend messages on her behalf.
    AsTheHistoryReads("PT001443", 1, "subjective",
                      "Mother brought Harriet (2 y, 54.8 kg) to the Emergency Department",
                      "A neighbour brought Harriet (57 y, 54.8 kg) to the Emergency Department"),
    AsTheHistoryReads("PT001443", 1, "subjective",
                      "Mother is concerned about recurrence and asks what to watch for",
                      "The neighbour is concerned about recurrence and asks what to watch for"),
    # PT001207, fifty-seven, a hypoglycaemic coma from a relative's tablets.
    AsTheHistoryReads("PT001207", 1, "subjective",
                      "Mother brought Fatuma to the Emergency Department reporting",
                      "A neighbour brought Fatuma to the Emergency Department reporting"),
    AsTheHistoryReads("PT001207", 1, "subjective",
                      "and her mother later found her grandmother's glibenclamide strip",
                      "and the neighbour later found a relative's glibenclamide strip"),
    AsTheHistoryReads("PT001207", 1, "subjective",
                      "Mother is anxious and asks how to prevent this happening again",
                      "The neighbour is anxious and asks how to prevent this happening again"),
    # PT000931, fifty-five, dengue fever.
    AsTheHistoryReads("PT000931", 1, "subjective",
                      "Mother reports that Marie-Claire presented with a sudden high fever",
                      "A neighbour reports that Marie-Claire presented with a sudden high fever"),
    AsTheHistoryReads("PT000931", 1, "subjective",
                      "She is concerned because the child is now feeling weak",
                      "She is concerned because Marie-Claire is now feeling weak"),
    # PT001194, fifty-two, brought in with passive suicidal ideation.
    AsTheHistoryReads("PT001194", 1, "hospital_course_narrative",
                      "Dikeledi was brought in by her mother.",
                      "Dikeledi was brought in by a neighbour."),
    # PT001431, fifty-one, an electrician who turned his ankle.
    AsTheHistoryReads("PT001431", 1, "subjective",
                      "Mother reports Ian fell while playing football at school 2 hours ago",
                      "Ian reports that he fell while playing football 2 hours ago"),
    AsTheHistoryReads("PT001431", 1, "plan",
                      "Educate mother on signs of worsening", "Educate him on signs of worsening"),
    # PT001095, fifty-one, reviewed after a hypoglycaemic coma.
    AsTheHistoryReads("PT001095", 2, "subjective",
                      "The mother reports that Litaba has fully recovered from her previous "
                      "hypoglycaemic coma, but over the past two weeks she has been eating less, "
                      "appears less energetic and has not gained weight as expected",
                      "Litaba reports that she has fully recovered from her previous hypoglycaemic "
                      "coma, but over the past two weeks she has been eating less, feels less "
                      "energetic and has not regained the weight she lost"),
    # PT001444, forty-nine, cellulitis of the leg.
    AsTheHistoryReads("PT001444", 1, "hospital_course_narrative",
                      "Fred was brought by his mother with a one‑day history",
                      "Fred was brought by a neighbour with a one‑day history"),
    # PT001422, forty-five, a dyslipidaemia review.
    AsTheHistoryReads("PT001422", 1, "subjective",
                      "Mother reports that Nneka is active, eating well and has no complaints",
                      "Nneka reports that she is active, eating well and has no complaints"),
    AsTheHistoryReads("PT001422", 1, "plan",
                      "and educate mother about signs of possible statin intolerance",
                      "and educate her about signs of possible statin intolerance"),
    # PT001212, forty-four, a urinary tract infection.
    AsTheHistoryReads("PT001212", 1, "hospital_course_narrative",
                      "Peace was brought in by her mother with a 1‑day history",
                      "Peace was brought in by a neighbour with a 1‑day history"),
    # PT001425, forty-four, a pharmacist with long-standing low vision.
    AsTheHistoryReads("PT001425", 1, "subjective",
                      "Dinkinesh was brought in by her mother who reports that the longstanding "
                      "poor vision",
                      "Dinkinesh attended with a neighbour and reports that the longstanding poor "
                      "vision"),
    AsTheHistoryReads("PT001425", 1, "plan",
                      "Liaise with the school’s special‑needs coordinator to obtain "
                      "classroom accommodations",
                      "Liaise with her employer’s occupational health service to obtain "
                      "workplace accommodations"),
    AsTheHistoryReads("PT001425", 1, "plan",
                      "Counsel the mother to return promptly if Dinkinesh experiences",
                      "Counsel her to return promptly if she experiences"),
    # PT001416, forty-two, onchocerciasis.
    AsTheHistoryReads("PT001416", 1, "subjective",
                      "Fred was brought in by his mother who reports a three‑year history",
                      "Fred attended and reports a three‑year history"),
    AsTheHistoryReads("PT001416", 1, "plan",
                      "Advise mother to return promptly if Fred develops eye pain",
                      "Advise Fred to return promptly if he develops eye pain"),
    # PT001437, thirty-nine, a long-haul truck driver whose schizophrenia is reviewed.
    AsTheHistoryReads("PT001437", 1, "subjective",
                      "Mother reports that over the past three weeks Kagiso has not shown any new "
                      "psychotic symptoms",
                      "Kagiso reports that over the past three weeks he has had no new psychotic "
                      "symptoms"),
    AsTheHistoryReads("PT001437", 1, "subjective",
                      "He continues to attend school three days a week on the agreed modified "
                      "schedule and participates in class when present",
                      "He continues to work three days a week on the agreed modified roster and "
                      "takes only local runs"),
    AsTheHistoryReads("PT001437", 1, "subjective",
                      "Mother remains anxious about the long‑term prognosis but notes",
                      "He remains anxious about the long‑term prognosis but notes"),
    AsTheHistoryReads("PT001437", 1, "assessment",
                      "he is attending school on a modified schedule without behavioural incidents",
                      "he is working a modified roster without incident"),
    AsTheHistoryReads("PT001437", 1, "plan",
                      "reinforce adherence with mother", "reinforce adherence with him"),
    AsTheHistoryReads("PT001437", 1, "plan",
                      "Provide counselling to mother on school reintegration, address stigma, and "
                      "supply a letter for teachers outlining necessary accommodations",
                      "Provide counselling on return to work, address stigma, and supply a letter "
                      "for his employer outlining necessary accommodations"),
    # PT001016, thirty-six, dysentery.
    AsTheHistoryReads("PT001016", 1, "hospital_course_narrative",
                      "Beatrice was brought in by her mother with a 2‑day history",
                      "Beatrice was brought in by a neighbour with a 2‑day history"),
    # PT001447, thirty-five, an asthma exacerbation.
    AsTheHistoryReads("PT001447", 1, "subjective",
                      "Robert was brought in by his mother who reports a worsening wheeze",
                      "Robert was brought in by a neighbour and reports a worsening wheeze"),
    AsTheHistoryReads("PT001447", 1, "subjective",
                      "The child has been using his reliever inhaler more often",
                      "He has been using his reliever inhaler more often"),
    # PT001135, thirty-five, cholera.
    AsTheHistoryReads("PT001135", 1, "subjective",
                      "Fatou was brought in by her mother who reports sudden onset",
                      "Fatou was brought in by a neighbour and reports sudden onset"),
    # PT001418, thirty-four, a refractive error.
    AsTheHistoryReads("PT001418", 1, "subjective",
                      "Namutebi was brought in by her mother who reports that over the past three "
                      "months she has experienced",
                      "Namutebi attended and reports that over the past three months she has "
                      "experienced"),
    AsTheHistoryReads("PT001418", 1, "plan",
                      "Educate mother on proper spectacle use",
                      "Educate her on proper spectacle use"),
    # PT001406, thirty-four, abdominal pain triage.
    AsTheHistoryReads("PT001406", 1, "subjective",
                      "Mother reports that Efua, a 33-year-old Ghanaian girl, has had crampy lower "
                      "abdominal pain",
                      "A neighbour reports that Efua, a 33-year-old Ghanaian woman, has had crampy "
                      "lower abdominal pain"),
    # PT001435, thirty-three, a winery farm manager whose schizophrenia is reviewed.
    AsTheHistoryReads("PT001435", 1, "subjective",
                      "Mother reports that over the past 2 months Vusumuzi has become increasingly "
                      "withdrawn, talks to himself, and claims to hear voices telling his what to do",
                      "A neighbour reports that over the past 2 months Vusumuzi has become "
                      "increasingly withdrawn, talks to himself, and claims to hear voices telling "
                      "him what to do"),
    AsTheHistoryReads("PT001435", 1, "subjective",
                      "grades at school have declined",
                      "his work at the winery has slipped"),
    AsTheHistoryReads("PT001435", 1, "subjective",
                      "Mother expresses distress over community members attributing these changes "
                      "to spiritual causes",
                      "The neighbour expresses distress over community members attributing these "
                      "changes to spiritual causes"),
    AsTheHistoryReads("PT001435", 1, "plan",
                      "Provide psycho‑education to mother about medication adherence, "
                      "side‑effect monitoring, and strategies to support school reintegration; "
                      "discuss spiritual/cultural beliefs openly and refer mother to community "
                      "mental‑health counsellor",
                      "Provide psycho‑education about medication adherence, side‑effect "
                      "monitoring, and strategies to support his return to work; discuss "
                      "spiritual/cultural beliefs openly and refer him to a community "
                      "mental‑health counsellor"),
    AsTheHistoryReads("PT001435", 1, "plan",
                      "Problem: School attendance", "Problem: Return to work"),
    AsTheHistoryReads("PT001435", 1, "plan",
                      "Liaise with school to arrange modified attendance and academic support",
                      "Liaise with the winery to arrange modified duties and supervision"),
    # The siblings of those visits, and the clauses that outlast the sentence naming the parent.
    AsTheHistoryReads("PT001051", 1, "plan",
                      "monitor nutritional status at next growth visit.",
                      "monitor nutritional status at the next review."),
    AsTheHistoryReads("PT001095", 1, "subjective",
                      "1. Parent reports that Litaba was found unresponsive",
                      "1. A neighbour reports that Litaba was found unresponsive"),
    AsTheHistoryReads("PT001095", 1, "subjective",
                      "She had been playing near her grandmother's tablets earlier in the day",
                      "She had been in the room where a relative keeps her tablets earlier in the day"),
    AsTheHistoryReads("PT001095", 1, "subjective",
                      "Mother is concerned because this is the first episode of altered consciousness.",
                      "The neighbour is concerned because this is the first episode of altered "
                      "consciousness."),
    AsTheHistoryReads("PT001095", 1, "subjective",
                      "2. No recent illness, immunisations up‑to‑date. Child is normally "
                      "active, eating well and gaining weight.",
                      "2. No recent illness. She is normally active, eating well and keeping a "
                      "steady weight."),
    AsTheHistoryReads("PT001095", 2, "plan",
                      "I counselled the caregiver on providing frequent carbohydrate‑rich meals",
                      "I counselled her on providing frequent carbohydrate‑rich meals"),
    AsTheHistoryReads("PT001095", 2, "plan",
                      "to review her glucose, renal parameters and growth.",
                      "to review her glucose and renal parameters."),
    AsTheHistoryReads("PT001207", 1, "plan",
                      "Educate caregivers on keeping the grandmother's tablets locked away",
                      "Educate the household on keeping the relative's tablets locked away"),
    AsTheHistoryReads("PT001406", 2, "subjective",
                      "Parent reports crampy lower abdominal pain for ~6 h",
                      "Efua reports crampy lower abdominal pain for ~6 h"),
    AsTheHistoryReads("PT001426", 1, "subjective",
                      "Parent reports that Tolosa has felt generally unwell",
                      "Tolosa reports that he has felt generally unwell"),
    AsTheHistoryReads("PT001436", 1, "subjective",
                      "Mother (collateral) reports that over the past three weeks Zanele has been "
                      "less withdrawn, is attending school more regularly",
                      "A relative (collateral) reports that over the past three weeks Zanele has "
                      "been less withdrawn, is attending the day centre more regularly"),
    AsTheHistoryReads("PT001436", 1, "plan",
                      "issue a brief letter to teachers outlining diagnosis, medication, and need "
                      "for occasional monitoring; refer to school counsellor for psychosocial "
                      "support.",
                      "issue a brief letter to the day centre outlining diagnosis, medication, and "
                      "need for occasional monitoring; refer to the centre's counsellor for "
                      "psychosocial support."),
    AsTheHistoryReads("PT001444", 1, "post_discharge_plan",
                      "Oral flucloxacillin 30 mg/kg q6h for 7 days",
                      "Oral cloxacillin 600 mg q6h for 7 days"),
    AsTheHistoryReads("PT001436", 1, "subjective",
                      "Mother remains somewhat anxious about the possibility of relapse but feels "
                      "hopeful given the recent progress.",
                      "She remains somewhat anxious about the possibility of relapse but feels "
                      "hopeful given the recent progress."),
    AsTheHistoryReads("PT001436", 1, "plan",
                      "Counsel mother on continued observation for any return of psychotic symptoms",
                      "Counsel her and the family she lives with on continued observation for any "
                      "return of psychotic symptoms"),
    AsTheHistoryReads("PT001436", 1, "plan",
                      "Mother instructed to return sooner if new symptoms emerge or medication "
                      "side‑effects develop.",
                      "She was instructed to return sooner if new symptoms emerge or medication "
                      "side‑effects develop."),
    AsTheHistoryReads("PT001436", 1, "plan",
                      "5. Provide school reintegration support: issue a brief letter",
                      "5. Provide day‑centre reintegration support: issue a brief letter"),
    # The doses that came with the template, in the five records whose prose still worked them out
    # for a child's weight.
    AsTheHistoryReads("PT000999", 1, "subjective",
                      "She also mentioned that he had taken two leftover acetaminophen tablets",
                      "He also mentioned that he had taken two leftover paracetamol tablets"),
    AsTheHistoryReads("PT000999", 1, "assessment",
                      "2. Possible mild acetaminophen exposure \u2013 2 \u00d7 500 mg "
                      "tablets (1000 mg total) in a 11‑kg child; dose approximates "
                      "90 mg/kg, below toxic threshold but warrants monitoring.",
                      "2. Paracetamol taken before arrival \u2013 2 \u00d7 500 mg tablets "
                      "(1000 mg total), which at 59.6 kg is an ordinary single dose and needs "
                      "no antidote."),
    AsTheHistoryReads("PT000999", 1, "plan",
                      "Document acetaminophen exposure; no antidote needed but continue to monitor "
                      "liver enzymes.",
                      "Document the paracetamol taken before arrival; no antidote is needed."),
    AsTheHistoryReads("PT001438", 1, "plan",
                      "Start nitrofurantoin 25 mg orally twice daily for five days "
                      "(approximately 1.4 mg/kg per dose)",
                      "Start nitrofurantoin 100 mg orally twice daily for five days"),
    AsTheHistoryReads("PT001438", 1, "plan",
                      "Provide paracetamol 260 mg orally as needed for discomfort or fever, up "
                      "to every six hours for a maximum of three days (about 15 mg/kg per dose).",
                      "Provide paracetamol 1000 mg orally as needed for discomfort or fever, up "
                      "to every six hours for a maximum of three days."),
    AsTheHistoryReads("PT001095", 1, "plan",
                      "3.3 Document all doses in mg/kg for future reference.",
                      "3.3 Record the glucose readings and the dextrose given, for the next review."),
    AsTheHistoryReads("PT001444", 1, "hospital_course_narrative",
                      "changed to oral flucloxacillin 30 mg/kg q6h",
                      "changed to oral cloxacillin 600 mg q6h"),
    AsTheHistoryReads("PT001425", 1, "plan",
                      "(e.g., seating near the board, enlarged textbooks, "
                      "audio‑learning tools)",
                      "(e.g., task lighting at the dispensing bench, large‑print labelling and "
                      "screen‑magnification software)"),
)


class AsADoseIsWritten(NamedTuple):
    """One order of a visit, the dose it holds and the dose the patient's own weight needs."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float


AS_A_DOSE_IS_WRITTEN: Tuple[AsADoseIsWritten, ...] = (
    AsADoseIsWritten("PT000999", 1, "morphine", 1.0, 6.0),
    AsADoseIsWritten("PT000999", 1, "normal saline", 220.0, 1190.0),
    AsADoseIsWritten("PT001438", 1, "nitrofurantoin", 25.0, 100.0),
    AsADoseIsWritten("PT001438", 1, "paracetamol", 260.0, 1000.0),
    AsADoseIsWritten("PT001444", 1, "paracetamol", 180.0, 1000.0),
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


def read_as_the_household_allows(note: Dict[str, Any], row: AsTheHistoryReads) -> bool:
    """Write one passage so its history comes from somebody the record has, in place.

    Args:
        note: The body of the visit's note, rewritten in place.
        row: The field and the two readings of it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the passage holds neither reading.
    """
    written = str(note.get(row.field) or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        if row.instead not in written:
            msg = f"{row.mrn} visit {row.at} {row.field} holds neither reading of {row.was!r}"
            raise ValueError(msg)
        return False
    note[row.field] = settled
    return True


def written_for_the_patients_own_weight(visit: Dict[str, Any], row: "AsADoseIsWritten") -> bool:
    """Write one order at the dose the patient's own weight needs, in place.

    Args:
        visit: The visit whose orders are corrected.
        row: The drug and the two doses.

    Returns:
        Whether the order changed.

    Raises:
        ValueError: Where the visit does not order that drug at either dose.
    """
    for order in visit.get("medications") or ():
        if order.get("drug_name") != row.drug:
            continue
        if order.get("dosage") == row.instead:
            return False
        if order.get("dosage") != row.was:
            msg = f"{row.mrn} visit {row.at} orders {row.drug} at {order.get('dosage')}"
            raise ValueError(msg)
        order["dosage"] = row.instead
        return True
    msg = f"{row.mrn} visit {row.at} orders no {row.drug}"
    raise ValueError(msg)


def _settle(dry_run: bool) -> Dict[str, int]:
    """Let every listed history come from somebody the patient has.

    Raises:
        ValueError: Where a listed visit is no longer in the cohort.
    """
    chart = read(DATA_DIR / CHART_FILE)

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        visit = the_visit_at(chart.get(mrn), at)
        if visit is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return visit

    counted = {
        "a passage whose history comes from somebody the record has":
            sum(read_as_the_household_allows(
                (visit_of(row.mrn, row.at).get("note") or {}).get("note") or {}, row)
                for row in AS_THE_HISTORY_READS),
        "an order written for the patient's own weight":
            sum(written_for_the_patients_own_weight(visit_of(row.mrn, row.at), row)
                for row in AS_A_DOSE_IS_WRITTEN),
    }
    if any(counted.values()) and not dry_run:
        write(DATA_DIR / CHART_FILE, chart)
    return {reason: count for reason, count in counted.items() if count}


def main() -> None:
    """Let a history come from someone the patient has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
