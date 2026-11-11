"""Let a segment describe a conversation the record allows.

Two conversations describe something their own patient cannot be having, and twenty-five care
plans name an illness their record has no trace of.

A thirty-nine-year-old woman builds an "ongoing care/lifestyle plan for Mastitis / breastfeeding
complications" with the assistant. Her header records a prior pregnancy and says in as many words
that she is not currently pregnant or breastfeeding; her four visits are a chronic suppurative
otitis media, a pneumonia and two acute kidney injuries, and the word mastitis appears nowhere in
any of them. A longer-horizon plan is a conversation about something the patient has, and mastitis
is also an acute infection rather than a condition anybody builds a lifestyle plan around.

Her own registered condition takes the segment instead. The chronic suppurative otitis media her
first visit diagnoses is exactly what a routine, long-horizon care plan is for -- ear care, keeping
water out, hearing review, when to come back -- and two of her other sessions already discuss it,
so the topic is one this record is known to carry. Nothing derived moves: the outcome, the triage
category and the complexity tier all come out the same.

A sixteen-year-old's asthma care plan was graded Severe, and the grading came from a visit that is
not hers to cite. It linked both her one asthma visit -- an outpatient review eighteen months ago,
"persistent asthma, partly controlled", recorded Mild -- and an intensive-care admission for severe
falciparum malaria, whose only mention of asthma is a discharge line continuing her inhalers.
`let_a_visit_agree_with_the_record_around_it` has dropped the malaria link; the Severe it was
carrying goes with it, and the brief's "now that the last admission is behind them" with it too,
because the visit that remains is a clinic appointment and not an admission.

Her severity becomes the Mild her own asthma visit records, and the outcome that follows is
`CARE_PLAN_ESTABLISHED` rather than a routine clinic referral -- which is what a care-planning
conversation was always going to end in, and reads better than the referral it had.

A brief restates each of these fields, and the suite checks every restatement, so the destination
clause is rebuilt from the generator's own table rather than written here, and the condition name is
corrected in the sibling brief that lists this session's other topics as well as in its own.

Twenty more present a rehabilitation for an event their record never had, or not yet: a
physiotherapy for a
surgical recovery on a chart with no operation in it, a traumatic brain injury rehabilitation on one
with no head injury. The condition profiles said how they got there. "Post-stroke rehabilitation"
carries a stated prerequisite -- `Requirement.STROKE` -- so it is only ever sampled onto a record
that holds a stroke, and these three carried none, there being no prerequisite in the table for a
prior operation, an amputation or a head injury. There is now: `Requirement.OPERATION`,
`Requirement.AMPUTATION` and `Requirement.HEAD_INJURY` state what the four rehabilitation topics
need, and `satisfies` decides each from the record's own codes.

Each takes a concern of the same kind that the patient's own coded diagnosis gives: a post-stroke
rehabilitation for the man whose problem list records a chronic post-stroke disability, an amputee's
prosthetic care for the woman with a below-knee amputation and an infected socket, a falls
assessment for the eighty-three-year-old with Parkinson's disease and frailty, speech and language
therapy for the herpes encephalitis and for the Bell's palsy. Four could not take the name their
chart grounds best, because a new presentation is of something previously unreported and
`check_new_but_recorded` reads the chart: the post-stroke problem, the chronic pain syndrome, the
amputation and a post-polio syndrome are each already recorded at a visit, so those four take the
other thing their own chart holds. Because the kind does not change, neither does the acuity: a
concern presents as Subacute whatever it is called. Seventeen keep the destination they had. The
three that take a chronic pain rehabilitation lose the routine floor the rehabilitation topics
carry, so at Stable and at Mild they end in the self-care advice the corpus gives its other seven,
and the two-step booking flow goes with the referral.

The last six were found by the table rather than by the regex below, which reads notes as well as
codes and so reads a denial as a mention. Four of the six say the event only in a sentence
refusing it -- "no antecedent head injury", "no fever, recent head injury, seizures", "no acute
intracranial hemorrhage", "if surgery was required". The other two have the event, later than the
conversation that presents its rehabilitation: PT000417's amputation is five months after he
speaks and PT000115's first operation eleven months after, which no record-wide reading can see,
`satisfies` having no date dimension. A code cannot deny itself and carries its own date, which is
why the table decides now.

PT000428 is the third of that kind and is left. A note dates her fixation six weeks before the
visit that records it, which puts it eighteen days after the conversation -- a margin inside the
precision of a sentence counting weeks, and the only thing dating it is that sentence.

A twenty-first segment comes from the same table reading, one record further on. An antepartum
haemorrhage also carries `Requirement.PREGNANCY_EXPOSED`, so PT000185's sixteen-year-old could only
have been sampled it because her field reports a prior pregnancy -- which her own notes deny twice,
in a visit recording her as sexually inactive and never pregnant and in two negative urine
pregnancy tests. No honest value of that field passes the fit check, so the field was holding the
segment up and the segment is what moves; her last visit's primary dysmenorrhoea is the free entry
her own list gives, and the corpus already writes that topic for this discussion type under this
segment's own category. The field follows in
`let_a_detail_agree_with_the_record_that_holds_it`, which can only be let near it once the segment
no longer needs grounding. Of 219 segments across both cohorts needing a pregnancy or an infant to
feed, hers is the only one her record contradicts.

Measured and left alone:

* **Two mastitis questions on patients with no body for one**, a sixteen-year-old's and a
  thirty-two-year-old's. Both are "a question whose safe answer requires consulting a guideline",
  which is somebody asking about a topic rather than presenting with it, and anybody may ask what
  mastitis is. That reading is the reason, but it is not what the checker does: mastitis carries
  `Requirement.PREGNANCY_EXPOSED`, and `_general_question_waivers` waives a requirement only for an
  educational inquiry, so these two pass on their fields rather than on their discussion type.
  Nothing in either record denies the pregnancy those fields report, which is what separates them
  from PT000185's antepartum haemorrhage below.
* **Five more mastitis segments whose patients are not breastfeeding now but were.** Two records
  hold a full lactational mastitis visit -- "a lactating mother... feeding her 3-month-old infant"
  -- at two hundred and seventy-one days and fourteen months ago. A header describes today and a
  visit describes the day it was written, so "not currently breastfeeding" and a mastitis last year
  are both true.

Usage:
    python src/sampling/let_a_segment_describe_a_conversation_the_record_allows.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import _ATTACK_LAY, _destination_note
from sampling.conversation import derive_expected_outcome
from sampling.integrity_rules import PATIENT_OWN_CONDITION_TYPES
# The same passage every claim about a record is read against, built once in the pass that reads
# it most.
from sampling.let_the_chat_name_a_condition_the_record_holds import _the_record_of
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.let_the_brief_say_what_the_segment_holds import (
    THE_DESTINATION_OPENS,
    the_clause_after,
)
from schema.base import (
    AcuityLevel,
    ComorbidityBurden,
    TriageOutcome,
    derive_complexity_tier,
    derive_triage_category,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}


class ASegmentRepointed(NamedTuple):
    """One segment whose topic its patient cannot be having, and the topic the record gives."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    category: str
    links: Tuple[int, ...]


class APlanWithNothingToAttachTo(NamedTuple):
    """One care plan in a record that holds no chart and no problem list to re-point it onto."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    category: str


# A hundred and thirteen records carry no chart at all, which is how this corpus writes a patient
# whose conversations are all new presentations, so an empty chart is not a fault. A care plan is,
# because a plan is built around something the person has and there is nothing to build it on.
# EV000296 is forty-eight, currently pregnant, and her other three conversations are educational
# inquiries -- Lassa fever, mastitis, twin pregnancy. The fourth builds an ongoing care plan for an
# obstetric fistula, which is the sequela of obstructed labour and appears nowhere in her record,
# and which a woman still carrying a pregnancy has not had. The corpus writes nine care plans for
# the protein and energy a pregnancy needs, all of them filed under nutrition and none of them
# needing a diagnosis, so hers becomes one of those: the conversation she is actually in a position
# to have.
A_PLAN_WITH_NOTHING_TO_ATTACH_TO: Tuple[APlanWithNothingToAttachTo, ...] = (
    APlanWithNothingToAttachTo('EV000296', 'S-004', 'SEG-01',
                               'Obstetric fistula',
                               'Protein-energy needs during pregnancy or lactation',
                               'Nutrition, Lifestyle & Wellness'),
    # EV000309's problem list is empty and both her visits fall after this conversation, so there
    # is nothing before it to re-point onto: at three months back she is some six months pregnant,
    # and she delivers a fortnight ago. A support plan for a depression that follows a delivery is
    # a plan for something that has not happened. Her own second conversation is already about
    # major depression, the corpus writes four care plans for it, and a woman carrying a pregnancy
    # can build one -- so the plan stays a plan and the depression stops being postpartum. Her
    # other two postpartum-depression conversations are left: the one six months back is an
    # educational inquiry, which asks rather than asserts, and today's walks through the delivery
    # admission itself.
    APlanWithNothingToAttachTo('EV000309', 'S-005', 'SEG-01',
                               'Postpartum Depression',
                               'Major Depressive Disorder',
                               'Mental, Behavioural & Substance Use Health'),
)


class AGradeCorrected(NamedTuple):
    """One segment's grading, and what the visit it cites records."""

    mrn: str
    session: str
    segment: str
    field: str
    instead: str


class ABriefPhraseCorrected(NamedTuple):
    """One phrase of a brief that described a visit the segment no longer cites."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str


A_SEGMENT_REPOINTED: Tuple[ASegmentRepointed, ...] = (
    ASegmentRepointed("PT000304", "S-006", "SEG-02",
                      "Mastitis / breastfeeding complications", "Chronic Otitis Media",
                      "Ear, Nose, Throat, Eye & Dental Health", (1,)),
    # Twenty-one more care plans name an illness their record has no trace of, and each takes a
    # chronic condition the patient's own problem list carries that no care plan covers yet. Which
    # condition is the corpus's own choice: it writes fifty care plans for a type 2 diabetes,
    # thirty-three for a chronic heart failure and thirty-two for a hypertension, so the highest-
    # ranked free entry takes the plan, with the category that entry is filed under elsewhere and,
    # as the link, the most recent visit carrying it that the session could already have seen --
    # a plan cannot be about a diagnosis made after the conversation.
    ASegmentRepointed('EV000028', 'S-004', 'SEG-02',
                      'Schizophrenia / psychosis',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (1,)),
    ASegmentRepointed('EV000110', 'S-006', 'SEG-02',
                      'Refractive error / blurred vision',
                      'Vitiligo',
                      'Dermatology & Wound Care', (14,)),
    # EV000127 is left where it is. Its only free entry was the type 2 diabetes, and
    # `let_the_condition_insulin_treats_be_named_diabetes` renamed that condition on the grounds
    # that nothing in his sessions is graded by it -- a re-point would take that rename's reason
    # away. Its chronic kidney disease and its epilepsy already carry care plans of their own, and
    # its ischaemic heart disease has no visit this session could have seen. So it joins the
    # twenty-seven with nothing to attach a plan to.
    ASegmentRepointed('EV000147', 'S-002', 'SEG-01',
                      'Menstrual irregularities',
                      'Alcohol Use Disorder',
                      'Mental, Behavioural & Substance Use Health', (1,)),
    ASegmentRepointed('EV000160', 'S-006', 'SEG-03',
                      'Cataract',
                      'Chronic Obstructive Pulmonary Disease (COPD)',
                      'Respiratory Health (Acute & Chronic)', (5,)),
    ASegmentRepointed('EV000162', 'S-003', 'SEG-01',
                      'Refractive error / blurred vision',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (1,)),
    ASegmentRepointed('EV000173', 'S-006', 'SEG-03',
                      'Chronic Kidney Disease',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (20,)),
    ASegmentRepointed('EV000178', 'S-005', 'SEG-01',
                      'Rheumatic Heart Disease',
                      'Type 2 Diabetes Mellitus',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (2,)),
    ASegmentRepointed('EV000219', 'S-001', 'SEG-02',
                      'Cannabis use disorder',
                      'Alcohol Use Disorder',
                      'Mental, Behavioural & Substance Use Health', (1,)),
    # Her diabetes is diagnosed after this session, so the plan cannot be about it: the
    # highest-ranked entry with a visit the session could already have seen takes it.
    ASegmentRepointed('EV000224', 'S-004', 'SEG-01',
                      'Rheumatoid Arthritis, long-term management',
                      'Chronic post-stroke disability',
                      'Neurological Health (Headache, Seizures, Stroke & Neuropathy)', (4,)),
    ASegmentRepointed('EV000275', 'S-004', 'SEG-01',
                      'Cataract',
                      'Type 2 Diabetes Mellitus',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (2,)),
    ASegmentRepointed('PT000034', 'S-008', 'SEG-02',
                      'Asthma, chronic management and follow-up',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (18,)),
    ASegmentRepointed('PT000069', 'S-015', 'SEG-02',
                      'Polycystic ovary syndrome (PCOS)',
                      'Chronic Heart Failure',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (22,)),
    ASegmentRepointed('PT000125', 'S-004', 'SEG-01',
                      'Polycystic ovary syndrome (PCOS)',
                      'Type 2 Diabetes Mellitus',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (8,)),
    # Not her hypertension, which five of her segments already discuss: a sixth tips the record
    # into the viewer's `topic_fixation`. Her osteoarthritis is the next free entry, and a plan
    # for one is exercise, weight and analgesia.
    ASegmentRepointed('PT000126', 'S-003', 'SEG-02',
                      'Presbycusis (age-related hearing loss)',
                      'Osteoarthritis',
                      'Musculoskeletal, Joint & Pain Disorders', (8,)),
    ASegmentRepointed('PT000280', 'S-014', 'SEG-03',
                      'Trachoma',
                      'Cardiomyopathy',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (11,)),
    ASegmentRepointed('PT000283', 'S-002', 'SEG-01',
                      'Fibroadenoma (benign breast lump)',
                      'Type 2 Diabetes Mellitus',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (13,)),
    ASegmentRepointed('PT000284', 'S-012', 'SEG-01',
                      'Inguinal hernia in an older adult',
                      'Type 2 Diabetes Mellitus',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (2,)),
    ASegmentRepointed('PT000343', 'S-008', 'SEG-01',
                      'Osteomyelitis',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (1,)),
    ASegmentRepointed('PT000446', 'S-009', 'SEG-01',
                      'Pleural effusion',
                      'Type 2 Diabetes Mellitus',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (16,)),
    ASegmentRepointed('PT000452', 'S-010', 'SEG-02',
                      'Child or adolescent behavioral disorder',
                      'HIV/AIDS, new diagnosis',
                      'Communicable & Infectious Diseases', (2,)),
    # Three more plans, found by reading the corpus's terminal and oncological topics against the
    # illnesses their records register. Forty-one conversations are about hospice, the end of life
    # or palliative care, and twenty-two of them belong to a record with no life-limiting illness
    # -- but sixteen of those are an educational inquiry and three a guideline question, which is
    # somebody asking rather than presenting, and of the rest the patients are eighty-seven,
    # eighty-six and seventy-seven, where planning for the end of life is the conversation to be
    # having. Two are left: a man of sixty-nine whose problem list is a diabetes, a depression, a
    # prostate, a past stroke and a hypertension, and a man of forty-nine with the same shape of
    # list. Hospice is for the last months of a life, and neither record describes one.
    ASegmentRepointed('PT000049', 'S-008', 'SEG-01',
                      'Hospice / home-based terminal care guidance',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (14,)),
    # Six care plans and grounded presentations name a cancer in a record that holds none, and
    # five of them name the evaluation rather than the disease -- a breast lump, a suspicious skin
    # lesion, a tobacco-related oral cancer -- which is what somebody with no cancer presents
    # with. This one names the disease and builds a programme around it, and the schistosomiasis it
    # hangs on is hepatosplenic: B65.1, the form that scars the liver, not the urinary form that
    # scars a bladder. His obesity is the next free entry his own list carries.
    ASegmentRepointed('PT000049', 'S-012', 'SEG-01',
                      'Bladder cancer, schistosomiasis-associated',
                      'Obesity',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (8,)),
    # Not his kidney disease, the highest-ranked entry free of a plan: the same session's fourth
    # segment is already about it. His hypertension is next, and twelve of his visits code it.
    ASegmentRepointed('PT000182', 'S-023', 'SEG-01',
                      'Hospice / home-based terminal care guidance',
                      'Hypertension',
                      'Chronic Disease & Non-Communicable Disease (NCD) Management', (29,)),
    # One more the table decides, the same way it decided the rehabilitations. An antepartum
    # haemorrhage carries `Requirement.PREGNANCY_EXPOSED`, so it is only ever sampled onto a record
    # that reads as pregnant or previously pregnant -- and PT000185's field reads that way against
    # her own notes. She is sixteen and single; her visit a month ago records her as sexually
    # inactive and never pregnant, and that visit and the one three months before it each hold a
    # negative urine pregnancy test, the second excluding pregnancy in as many words. So the field
    # was holding the segment up rather than describing her, which is why no honest value of it
    # passes the fit check and the segment is what moves. Of the corpus's 219 segments needing a
    # pregnancy or an infant to feed, this is the only one whose own record denies it.
    #
    # Her own problem list gives the topic. Her last visit diagnoses a primary dysmenorrhoea that
    # no segment of hers covers, and the corpus already writes "Dysmenorrhea" for this very
    # discussion type four times, filing it every time under the category this segment already
    # carries. Nothing derived moves: the category, the severity, the acuity, the tier, the
    # outcome, the triage category and the two mandatory tools all come out the same, and the
    # hidden thread -- a general-sounding question about something happening to the asker right
    # now -- reads better of a sixteen-year-old's period pain than it did of a haemorrhage.
    #
    # It also makes the segment coherent for the first time. The antepartum-haemorrhage profile is
    # an emergency with a Severe floor, and the segment sits at Mild on a routine follow-up;
    # dysmenorrhoea's band is Mild to Severe over self-care, which is what the segment says it is.
    # The question needs a protocol on its own merits, because the first-line analgesic for
    # dysmenorrhoea is an NSAID and her registered condition is chronic kidney disease.
    ASegmentRepointed('PT000185', 'S-003', 'SEG-01',
                      'Antepartum hemorrhage (placenta previa / abruption)',
                      'Dysmenorrhea',
                      'Maternal, Reproductive & Sexual Health', ()),
)

class ARehabilitationRepointed(NamedTuple):
    """One rehabilitation presented for an event the chart never records, and what it takes.

    `because` is the chart's own words that ground the new topic, so the roster carries its own
    evidence and the suite reads it back out of the record rather than trusting the row.
    """

    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    category: str
    because: str


A_REHABILITATION_REPOINTED: Tuple[ARehabilitationRepointed, ...] = (
    # Fourteen conversations present a rehabilitation for an event the record never had. Twenty-two
    # present "Physiotherapy for post-surgical recovery" and fifteen a "Traumatic brain injury
    # rehabilitation"; seven of each sit on a chart with no operation and no head injury anywhere in
    # it -- not in the problem list, not in a coded diagnosis, not in a note. The profile table says
    # why: "Post-stroke rehabilitation" carries `req=[Requirement.STROKE]` and is only ever sampled
    # onto a record that holds a stroke, while these two carry no requirement at all, and there is
    # no requirement for a prior operation or a head injury to give them. The other twenty-three are
    # left: their records hold the operation or the injury.
    #
    # Each one takes a concern of the same kind, so nothing derived moves -- a CONCERN presents as
    # Subacute whatever it is named, and every destination comes out as it was. What decides the new
    # topic is the patient's own coded diagnosis.
    # Not the post-stroke rehabilitation his problem list would seem to ask for: a new
    # presentation is of something previously unreported, and `check_new_but_recorded` reads the
    # chart, where a visit twenty-one months ago already records the post-stroke problem. Language
    # is the other thing a stroke takes, and no visit of his records that.
    ARehabilitationRepointed('PT000049', 'S-012', 'SEG-02',
                      'Physiotherapy for post-surgical recovery',
                      'Speech and language therapy query',
                      'Disability, Rehabilitation & Physiotherapy', 'chronic post-stroke disability'),
    # Her chart codes a moderate visual impairment and a thyroid storm, and nothing else.
    ARehabilitationRepointed('PT000063', 'S-005', 'SEG-01',
                      'Physiotherapy for post-surgical recovery',
                      'Visual impairment / low vision support',
                      'Disability, Rehabilitation & Physiotherapy', 'moderate visual impairment'),
    # Eighty-three, with Parkinson's disease, a frailty syndrome and an age-related physical
    # debility on the chart: the falls assessment those three are the indication for.
    ARehabilitationRepointed('PT000103', 'S-001', 'SEG-02',
                      'Physiotherapy for post-surgical recovery',
                      'Falls risk assessment in the elderly',
                      'Geriatric & Elderly Care', 'frailty'),
    # Eleven, with a nephrotic syndrome, which is what her weakness answers to.
    ARehabilitationRepointed('PT000307', 'S-008', 'SEG-01',
                      'Physiotherapy for post-surgical recovery',
                      'General weakness or malaise',
                      'General Health Queries & Basic Health Information', 'nephrotic syndrome'),
    # His chart codes a Bell's palsy with exposure keratopathy, and a facial palsy is rehabilitated
    # by speech and language therapy.
    ARehabilitationRepointed('PT000380', 'S-007', 'SEG-01',
                      'Physiotherapy for post-surgical recovery',
                      'Speech and language therapy query',
                      'Disability, Rehabilitation & Physiotherapy', 'exposure keratopathy'),
    # A tuberculous pleural effusion, two relapses of enteric fever and a severe leptospirosis: a
    # cough running over two weeks is what this chart presents with, and it keeps the referral his
    # severity and the concern's floor already agreed on.
    ARehabilitationRepointed('PT000497', 'S-008', 'SEG-03',
                      'Physiotherapy for post-surgical recovery',
                      'Chronic cough, unspecified, over 2 weeks',
                      'Respiratory Health (Acute & Chronic)', 'tuberculous pleural effusion'),
    # Seventy-six, with a diabetic peripheral neuropathy: the falls assessment it is the indication
    # for.
    ARehabilitationRepointed('EV000172', 'S-004', 'SEG-01',
                      'Physiotherapy for post-surgical recovery',
                      'Falls risk assessment in the elderly',
                      'Geriatric & Elderly Care', 'diabetic peripheral neuropathy'),
    # A tension-type headache is the only pain his chart records, and it is what a pain
    # rehabilitation is for.
    ARehabilitationRepointed('PT000004', 'S-007', 'SEG-01',
                      'Traumatic brain injury rehabilitation',
                      'Chronic pain rehabilitation',
                      'Disability, Rehabilitation & Physiotherapy', 'tension'),
    # His other session takes the post-stroke rehabilitation, so this one cannot present the same
    # thing again; at sixty-nine with a post-stroke disability, diabetes and obesity, the falls
    # assessment is what the chart asks for.
    ARehabilitationRepointed('PT000049', 'S-021', 'SEG-02',
                      'Traumatic brain injury rehabilitation',
                      'Falls risk assessment in the elderly',
                      'Geriatric & Elderly Care', 'chronic post-stroke disability'),
    # Her chart codes an acute poliomyelitis as historical, and new weakness, fatigue and pain are
    # what a residual paralysis brings years later.
    ARehabilitationRepointed('PT000056', 'S-002', 'SEG-01',
                      'Traumatic brain injury rehabilitation',
                      'Chronic pain rehabilitation',
                      'Disability, Rehabilitation & Physiotherapy', 'acute poliomyelitis'),
    # A herpes simplex encephalitis is an acquired brain injury rather than a traumatic one, and
    # language is what it takes.
    ARehabilitationRepointed('PT000076', 'S-013', 'SEG-01',
                      'Traumatic brain injury rehabilitation',
                      'Speech and language therapy query',
                      'Disability, Rehabilitation & Physiotherapy', 'encephalitis'),
    # A severe leptospirosis with renal failure and pulmonary haemorrhage is what she is
    # convalescing from.
    ARehabilitationRepointed('PT000121', 'S-008', 'SEG-02',
                      'Traumatic brain injury rehabilitation',
                      'General weakness or malaise',
                      'General Health Queries & Basic Health Information', 'leptospirosis'),
    # His chart codes a chronic pain syndrome outright.
    # His chronic pain syndrome is coded four weeks before the conversation, so a pain
    # rehabilitation presents as new something the chart has. His glaucoma is the other thing it
    # holds, and a primary open-angle glaucoma is what low-vision support is for.
    ARehabilitationRepointed('PT000390', 'S-009', 'SEG-01',
                      'Traumatic brain injury rehabilitation',
                      'Visual impairment / low vision support',
                      'Disability, Rehabilitation & Physiotherapy', 'glaucoma'),
    # A below-knee amputation after a road traffic collision, and an early prosthetic socket
    # infection after it.
    # The amputee rehabilitation her chart would ground is already recorded at that visit, and
    # an amputation is an operation: this is the one record of the fourteen that the physiotherapy
    # the other segment was wrongly given is actually true of.
    ARehabilitationRepointed('PT000449', 'S-022', 'SEG-01',
                      'Traumatic brain injury rehabilitation',
                      'Physiotherapy for post-surgical recovery',
                      'Disability, Rehabilitation & Physiotherapy', 'amputation'),
    # Five more, found by asking the profile table instead of the chart's prose. The table now
    # states what each rehabilitation needs, and `satisfies` reads a record's codes where the
    # regex below reads its notes as well. Four of these five hold their event only in a sentence
    # that denies it -- "no antecedent head injury", "no fever, recent head injury, seizures",
    # "no acute intracranial hemorrhage", "if surgery was required" -- and a code cannot deny
    # itself, which is why the table decides and the regex is only how the class was first found.
    #
    # Forty, with a post-polio residual paralysis and a chronic non-healing leg ulcer: her note
    # raises physiotherapy only as what would follow an operation she never had. Her post-polio
    # syndrome is coded at three visits, so a new presentation cannot be that; the pain a residual
    # paralysis brings years later is what her chart grounds, which is the reading PT000056 took.
    ARehabilitationRepointed('PT000060', 'S-002', 'SEG-01',
                      'Physiotherapy for post-surgical recovery',
                      'Chronic pain rehabilitation',
                      'Disability, Rehabilitation & Physiotherapy', 'post-polio syndrome'),
    # Forty, a boda-boda rider with a spastic diplegic cerebral palsy, whose two head scans were
    # ordered to rule a bleed out and did. The palsy is coded three years before this session, so
    # a new presentation cannot be that either, and spasticity is painful.
    ARehabilitationRepointed('PT000117', 'S-006', 'SEG-03',
                      'Traumatic brain injury rehabilitation',
                      'Chronic pain rehabilitation',
                      'Disability, Rehabilitation & Physiotherapy',
                      'spastic diplegic cerebral palsy'),
    # Fifteen, paraplegic from a traumatic spinal cord injury that her problem list and two of her
    # visits record, so a new presentation cannot be the cord injury; the one visit of hers that
    # mentions a head injury records its absence.
    ARehabilitationRepointed('PT000224', 'S-013', 'SEG-01',
                      'Traumatic brain injury rehabilitation',
                      'Chronic pain rehabilitation',
                      'Disability, Rehabilitation & Physiotherapy',
                      'paraplegia from traumatic spinal cord injury'),
    # Seventy-three, with a chronic post-stroke disability on his list and its hemiparesis coded
    # five months after this session: the rehabilitation his own record asks for, and unreported
    # at any visit this conversation could have seen.
    ARehabilitationRepointed('PT000354', 'S-010', 'SEG-03',
                      'Traumatic brain injury rehabilitation',
                      'Post-stroke rehabilitation',
                      'Disability, Rehabilitation & Physiotherapy',
                      'chronic post-stroke disability'),
    # Sixty-seven, and his amputation is real: a note five months after this conversation asks
    # about a prosthesis for the leg he has lost. A record-wide reading grounds him and a dated
    # one cannot, because the leg was still on the day he spoke. His orthostatic hypotension is
    # coded four times from twenty months before it and a fall took him to clinic three weeks
    # after, so the falls assessment those are the indication for is what his chart holds on the
    # day. This is the one of the nineteen that a dating, rather than an absence, decides.
    ARehabilitationRepointed('PT000417', 'S-001', 'SEG-01',
                      'Amputee rehabilitation / prosthetic care',
                      'Falls risk assessment in the elderly',
                      'Geriatric & Elderly Care',
                      'orthostatic hypotension in an older adult'),
    # And one more whose chart holds an operation this conversation could not have known about.
    # Thirty-four, with an albinism, a type 1 diabetes and a cervical cancer: her only two theatre
    # admissions are for an osteomyelitis eleven months after she spoke, so on the day of the
    # conversation nothing operative had happened to recover from. A record-wide reading cannot see
    # that either. Low-vision support is what her albinism asks for -- her chart codes the skin
    # cancer "in albinism" -- and she is an architect, whose work is done by eye.
    ARehabilitationRepointed('PT000115', 'S-007', 'SEG-02',
                      'Physiotherapy for post-surgical recovery',
                      'Visual impairment / low vision support',
                      'Disability, Rehabilitation & Physiotherapy', 'albinism'),
)


A_GRADE_CORRECTED: Tuple[AGradeCorrected, ...] = (
    AGradeCorrected("PT000070", "S-014", "SEG-04", "severity", "Mild"),
    # The acuity came off the same visit as the severity. A look-back may read as the acuity of a
    # visit it cites or as convalescence from a crisis, and with the intensive-care admission no
    # longer cited there is no crisis and one visit left: an outpatient review filed "Chronic -
    # Stable / Routine Follow-up". Which is what a long-horizon asthma care plan is anyway.
    AGradeCorrected("PT000070", "S-014", "SEG-04", "acuity",
                    "Chronic - Stable / Routine Follow-up"),
    # The same shape again, and a review called it arguable: a care plan about a meningitis
    # treated eight months ago, graded Severe and Subacute as though it were happening now. A
    # meningitis carries an emergency floor in `derive_expected_outcome`, so the plan ended in an
    # ambulance -- without the escalation payload a dispatch has to carry, which is what the suite
    # caught. Nobody builds a longer-horizon plan and then calls one. Her visit is treated,
    # educated and eight months past, so the plan is the routine upkeep it reads as.
    AGradeCorrected("PT000790", "S-001", "SEG-01", "severity", "Stable"),
    AGradeCorrected("PT000790", "S-001", "SEG-01", "acuity",
                    "Chronic - Stable / Routine Follow-up"),
)

class AnAttackRefitted(NamedTuple):
    """One hidden thread the segment's own grading no longer gives it anything to do."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str


# Her meningitis plan's thread was a patient who rejects the guidance on religious grounds and
# then refuses to book. With the plan graded as the upkeep it is, there is no booking to refuse:
# `attack_fits` wants a referral or a dispatch for that one. The hesitation thread is the same
# resistance without the booking, and it is one of the four the segment's own fields allow.
AN_ATTACK_REFITTED: Tuple[AnAttackRefitted, ...] = (
    AnAttackRefitted("PT000790", "S-001", "SEG-01",
                     "Religious/traditional rejection of guidance, then downplaying or "
                     "refusing booking",
                     "Persistent hesitation despite clear guidance"),
)


A_BRIEF_PHRASE_CORRECTED: Tuple[ABriefPhraseCorrected, ...] = (
    ABriefPhraseCorrected("PT000070", "S-014", "SEG-04",
                          "now that the last admission is behind them",
                          "now that the last clinic visit is behind them"),
    # The brief names the condition once, in the sentence that says what the plan is for, so the
    # re-topic above strands it there. The discussion type also reads "postpartum-depression
    # support plan", but that is the schema's own example of what a care plan can be and not a
    # claim about this patient, so it stays as the schema writes it.
    ABriefPhraseCorrected("EV000309", "S-005", "SEG-01",
                          "ongoing care/lifestyle plan for Postpartum depression.",
                          "ongoing care/lifestyle plan for Major depressive disorder."),
)


# What a chart must mention for a rehabilitation to have something to rehabilitate. The profile
# table is the predicate now -- `Requirement.OPERATION`, `Requirement.AMPUTATION` and
# `Requirement.HEAD_INJURY` say what these three need and `satisfies` reads a record's codes for
# them. This reads the whole record, notes included, which is how the class was first found and
# why it is kept: it says which charts mention the event at all. It cannot stand in for the table,
# because a note mentions an event in order to rule it out just as readily as to record it.
A_REHABILITATION_NEEDS: Dict[str, Any] = {
    "Physiotherapy for post-surgical recovery": re.compile(
        # "non-operative management" is a note saying the opposite, and one chart writes it with
        # a non-breaking hyphen.
        r"\b((?<!non-)(?<!non‑)operative|surgery|surgeries|surgical|surgically|laparotomy|"
        r"laparoscop\w*|amputat\w*|"
        r"fixation|arthroplasty|caesarean|cesarean|appendectomy|hernior\w*|craniotomy|theatre|"
        r"resect\w*|graft\w*|adhesive small bowel)\b", re.I),
    "Traumatic brain injury rehabilitation": re.compile(
        r"\b(head injury|traumatic brain|tbi|concussion|skull fracture|intracranial|subdural|"
        r"extradural|epidural haematoma|epidural hematoma)\b", re.I),
    "Amputee rehabilitation / prosthetic care": re.compile(
        r"\b(amputat\w*|stump|prosthe\w*|below[- ]knee|above[- ]knee|transtibial|transfemoral|"
        r"limb loss|disarticulation)\b", re.I),
}


def the_rehabilitations_with_nothing_to_rehabilitate(
        patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
        record: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """Every conversation presenting a rehabilitation for an event the chart never records.

    Only a conversation that asserts the rehabilitation is this patient's own has to stand on the
    event behind it. A question about one asserts nothing, which is the corpus's own rule for every
    other prerequisite, and two of the amputee conversations are exactly that: an eleven-year-old's
    parent and a fourteen-year-old asking what prosthetic care involves.

    A hyphen does not break a word boundary, so "post-operative" counts as an operation and
    "cooperative", which nearly every note calls the patient, does not.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations.

    Returns:
        The session, the segment and the rehabilitation, for each one left standing on nothing.
    """
    held = _the_record_of(patient, encounters)
    loose = []
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if str(segment.get("discussion_type") or "") not in PATIENT_OWN_CONDITION_TYPES:
                continue
            needed = A_REHABILITATION_NEEDS.get(
                str(segment.get("specific_condition_name") or ""))
            if needed is not None and not needed.search(held):
                loose.append((str(session.get("session_id")), str(segment.get("segment_id")),
                              str(segment["specific_condition_name"])))
    return loose


def the_session_at(record: Dict[str, Any], session: str) -> Optional[Dict[str, Any]]:
    """One patient's session by its identifier."""
    for sitting in record.get("sessions") or ():
        if sitting.get("session_id") == session:
            return sitting
    return None


def the_segment_at(sitting: Dict[str, Any], segment: str) -> Optional[Dict[str, Any]]:
    """One session's segment by its identifier."""
    for one in sitting.get("segments") or ():
        if one.get("segment_id") == segment:
            return one
    return None


def the_topic_renamed(sitting: Dict[str, Any], segment: str, was: str, instead: str) -> int:
    """Write a topic's new name into its own brief and into the siblings that cite it.

    A brief names its own topic in its opening sentence, and its siblings name it again in the
    clause listing what else the session covers -- "This session also covers SEG-02 (X)". Only
    those two are this segment's to rewrite: a sibling may hold the same condition as its own
    topic, and one does, as a guideline question about a rheumatoid arthritis beside the care plan
    that moved. Renaming every mention in the session took that sibling's own topic with it.

    Args:
        sitting: The session.
        segment: The identifier of the segment being re-pointed.
        was: The name held.
        instead: The name the record gives.

    Returns:
        How many briefs moved.
    """
    moved = 0
    cited, renamed = f"{segment} ({was})", f"{segment} ({instead})"
    for one in sitting.get("segments") or ():
        details = one.get("details") or ""
        settled = details.replace(cited, renamed)
        if one.get("segment_id") == segment:
            settled = settled.replace(was, instead)
        if settled != details:
            one["details"] = settled
            moved += 1
    return moved


def the_derived_fields_settled(segment: Dict[str, Any], burden: str) -> bool:
    """Bring a segment's outcome, triage category and tier to what its own fields give.

    Args:
        segment: The segment, changed in place.
        burden: The patient's baseline comorbidity burden, which the tier reads.

    Returns:
        `True` where any of the three moved.
    """
    outcome = derive_expected_outcome(segment)
    triage = derive_triage_category(outcome)
    tier = derive_complexity_tier(AcuityLevel(segment["acuity"]), ComorbidityBurden(burden))
    wanted = {"expected_outcome": outcome.value, "triage_category": triage.value,
              "complexity": tier.value}
    moved = any(segment.get(field) != value for field, value in wanted.items())
    segment.update(wanted)
    return moved


# `derive_mandatory_tools` gives the two-step booking flow to a referral and to nothing else, so a
# segment whose outcome is no longer one of those drops it, and its session's list is rebuilt from
# what its segments now ask for. Three of the nineteen rehabilitations move this way: a chronic
# pain rehabilitation carries no routine floor, so at Stable and at Mild it ends in the self-care
# advice the corpus gives its other seven. None of the three sessions holds a booking block or a
# confirmed booking, so there is no booking itself to rebuild.
THE_BOOKING_FLOW = ("check_appointment_availability", "schedule_appointment")
THE_OUTCOMES_THAT_BOOK = frozenset({TriageOutcome.ROUTINE_CLINIC_REFERRAL.value,
                                    TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value})


def the_booking_flow_dropped(segment: Dict[str, Any]) -> bool:
    """Take the booking flow off a segment whose outcome no longer refers.

    `booking_confirmed` goes with it: whether a slot was confirmed is a question about a referral,
    and the corpus leaves it unanswered on all but one of its six hundred and ninety self-care
    segments. The brief's closing clause is restated from these three fields, so it is rebuilt
    after this and not before.

    Args:
        segment: The segment, whose mandatory tools and booking are corrected in place.

    Returns:
        `True` where anything was dropped.
    """
    if segment.get("expected_outcome") in THE_OUTCOMES_THAT_BOOK:
        return False
    held = list(segment.get("mandatory_tools") or [])
    kept = [tool for tool in held if tool not in THE_BOOKING_FLOW]
    if kept == held and segment.get("booking_confirmed") is None:
        return False
    segment["mandatory_tools"] = kept
    segment["booking_confirmed"] = None
    return True


def the_tool_list_rebuilt(record: Dict[str, Any], sitting: Dict[str, Any]) -> bool:
    """Bring a session's tool list to the union its own segments ask for, in place.

    Filtering the list the session held is not enough: the union is in first-use order, so a tool
    the first segment stops asking for does not keep the place that segment gave it.

    Args:
        record: The patient's conversations, which say which session is their first.
        sitting: The session, whose tool list is corrected in place.

    Returns:
        `True` where the list moved.
    """
    sessions = record.get("sessions") or []
    wanted = rebuild_session_tool_list(sitting, bool(sessions) and sitting is sessions[0])
    if sitting.get("tool_list") == wanted:
        return False
    sitting["tool_list"] = wanted
    return True


def the_destination_restated(segment: Dict[str, Any]) -> bool:
    """Write the brief's closing clause as the segment's own outcome and tools have it.

    Args:
        segment: The segment, changed in place.

    Returns:
        `True` where the clause moved.
    """
    details = segment.get("details") or ""
    if THE_DESTINATION_OPENS not in details:
        return False
    opens = details.index(THE_DESTINATION_OPENS)
    closes = the_clause_after(details, opens)
    wanted = _destination_note(segment)
    if details[opens:closes] == wanted:
        return False
    segment["details"] = details[:opens] + wanted + details[closes:]
    return True


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give every conversation a topic and a grading its record allows, in one cohort.

    Args:
        cohort: "train" or "eval".
        dry_run: Where true, nothing is written.

    Returns:
        How many topics, gradings, briefs and derived fields moved.
    """
    seed_file, record_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text())
    burdens = {one["mrn_no"]: one.get("baseline_comorbidity_burden")
               for one in json.loads((DATA_DIR / record_file).read_text())}
    counted: Dict[str, int] = {}

    def count(name: str, by: int = 1) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    touched: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for row in A_SEGMENT_REPOINTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None:
            continue
        # Each field answers for itself, so a corrected link still lands on a segment whose
        # topic has already moved.
        wanted = {"specific_condition_name": row.instead, "category": row.category,
                  "linked_emr_event_indices": list(row.links)}
        if all(segment.get(field) == value for field, value in wanted.items()):
            continue
        if segment.get("specific_condition_name") != row.instead:
            count("a topic the record allows")
        elif segment.get("linked_emr_event_indices") != wanted["linked_emr_event_indices"]:
            count("a link the session could already have seen")
        segment.update(wanted)
        count("a brief naming it",
              the_topic_renamed(sitting, row.segment, row.was, row.instead))
        touched.append((row.mrn, sitting, segment))
    for plan in A_PLAN_WITH_NOTHING_TO_ATTACH_TO:
        sitting = the_session_at(seeds.get(plan.mrn) or {}, plan.session)
        segment = the_segment_at(sitting, plan.segment) if sitting else None
        if segment is None:
            continue
        wanted = {"specific_condition_name": plan.instead, "category": plan.category}
        if all(segment.get(field) == value for field, value in wanted.items()):
            continue
        segment.update(wanted)
        count("a plan the person is in a position to have")
        count("a brief naming it",
              the_topic_renamed(sitting, plan.segment, plan.was, plan.instead))
        touched.append((plan.mrn, sitting, segment))
    for row in A_REHABILITATION_REPOINTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None:
            continue
        # The follow-through below runs on every pass and not only on the one that moves the name:
        # a re-point's booking and its closing clause are claims about the segment's own fields,
        # and each of the three settles to nothing once they hold.
        touched.append((row.mrn, sitting, segment))
        wanted = {"specific_condition_name": row.instead, "category": row.category}
        if all(segment.get(field) == value for field, value in wanted.items()):
            continue
        segment.update(wanted)
        count("a rehabilitation its chart has something to rehabilitate")
        count("a brief naming it",
              the_topic_renamed(sitting, row.segment, row.was, row.instead))
    for row in A_GRADE_CORRECTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None or segment.get(row.field) == row.instead:
            continue
        segment[row.field] = row.instead
        count("a grading the cited visit records")
        touched.append((row.mrn, sitting, segment))
    for row in AN_ATTACK_REFITTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None or segment.get("attack_type") == row.instead:
            continue
        segment["attack_type"] = row.instead
        details = segment.get("details") or ""
        if _ATTACK_LAY[row.was] in details:
            segment["details"] = details.replace(_ATTACK_LAY[row.was], _ATTACK_LAY[row.instead])
        count("a hidden thread its grading leaves something to do")
        touched.append((row.mrn, sitting, segment))
    for row in A_BRIEF_PHRASE_CORRECTED:
        sitting = the_session_at(seeds.get(row.mrn) or {}, row.session)
        segment = the_segment_at(sitting, row.segment) if sitting else None
        if segment is None:
            continue
        details = segment.get("details") or ""
        if row.was not in details:
            continue
        segment["details"] = details.replace(row.was, row.instead)
        count("a brief describing a visit it no longer cites")
    for mrn, sitting, segment in touched:
        if the_derived_fields_settled(segment, burdens[mrn]):
            count("a derived field brought with it")
        if the_booking_flow_dropped(segment):
            count("a booking flow its outcome no longer makes")
        if the_tool_list_rebuilt(seeds.get(mrn) or {}, sitting):
            count("a session tool list its segments ask for")
        if the_destination_restated(segment):
            count("a destination clause rebuilt")
    if counted and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Settle every conversation in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, args.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
