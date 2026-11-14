"""Let a detail agree with the record that holds it.

Twelve passages, two orders and four header fields, each a fact the record states twice and once
wrongly. They are the residue of a reviewer's reading, and each was confirmed against the rest of
its own record before being touched.

**Four mothers who were never pregnant.** PT000783, PT000784, PT000785 and PT000786 are described
as "Single mother (never married)" with a pregnancy status of "No current or prior pregnancy". Three
hundred and sixty-four other women carry that status without being called mothers, so the status is
what moves, to the one the corpus already uses for 279 of them.

**A hypoglycaemia blamed on a drug nobody ordered.** PT000282's visit 14 is a sulfonylurea coma:
"finding Tumelo unresponsive at home ... while still taking his regular dose of glibenclamide",
"glibenclamide accumulation in the setting of advanced chronic kidney disease", "Glibenclamide will
be discontinued permanently". The chart never orders it, and the visit that manages his diabetes
says only "Maintain current oral hypoglycaemic agents". That visit names the agent. The same plan
then arranges a referral "to initiate an insulin-based regimen", which he has been on since visit 2,
forty-four months earlier, so the referral adjusts the insulin instead of starting it.

**An antiretroviral regimen of one drug.** PT000298 is recorded as HIV positive on suppressive
therapy, and the only antiretroviral in her chart is tenofovir, which is also her hepatitis B drug.
Tenofovir alone is not a regimen. The lamivudine and dolutegravir that make it one are ordered
beside it, which is the combination her hepatitis B needs as well.

**Four genotypes that changed.** A hepatitis C genotype is fixed for life, and four records give
two. PT000298 reads 1a twice and 1b once, PT000218 reads 1a once and 1b three times, PT000285 reads
1a once and 1b six times, and PT000475 reads 4 once and 1 twice. In each the minority reading moves
to the majority. A bare "genotype 1" is not a disagreement with 1b: it is the same genotype with the
subtype left off, and PT000285's two are left as they are.

**A shingles rash in two dermatomes.** PT000132's visit 14 is coded herpes zoster ophthalmicus
twice over, with Hutchinson's sign, a red left eye, aciclovir eye ointment and discharge advice
about eye pain. Its narrative and summary both open the rash on his chest, which is a thoracic
dermatome and not the ophthalmic division of anything. The rash moves to the forehead the rest of
the record describes.

**An age a year early.** PT000169's visit 22 calls him 59 eleven months before his 59th birthday.

**Eclampsia in three differentials that cannot have it.** PT000324's and PT000411's hypertensive
emergencies are men of 26 and 25, and PT001062's patient is a woman of 71. PT000490's note shows
the phrasing that works -- "and, in women, eclampsia were considered, although the latter is not
applicable here" -- but these three state it flat, so it comes out of each.

**A visit recalling itself.** PT000487's infertility evaluation and his second family-planning
counselling are two days apart, and the counselling recalls "an infertility evaluation seven months
ago" -- which is its own age, not the evaluation's. It happened that week.

The twelve months since he stopped contraception were read as running backwards against the
counselling ten months ago, and are left alone: asking about contraception is not using it, and the
figure is `let_a_condition_be_as_old_as_the_record_makes_it`'s, derived there and written into his
summary as well.

Usage:
    python src/sampling/let_a_detail_agree_with_the_record_that_holds_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# The plan's own summary, which is not a field of the note.
WHERE_THE_PLAN_SUMS_IT_UP = "ENCOUNTER_SUMMARY"
# What a woman's record says where she has borne a child, in 279 of its own patients.
AS_A_PRIOR_PREGNANCY_IS_RECORDED = ("History of prior pregnancy (not currently pregnant or "
                                    "breastfeeding)")


class AsAHeaderIsSettled(NamedTuple):
    """One header field contradicting what the rest of the record says about the person."""

    mrn: str
    field: str
    was: str
    instead: str


AS_A_PREGNANCY_IS_CARRIED_NOW = "Currently pregnant"
AS_A_HEADER_IS_SETTLED: Dict[str, Tuple[AsAHeaderIsSettled, ...]] = {
    "train": tuple(AsAHeaderIsSettled(mrn, "pregnancy_status",
                                      "No current or prior pregnancy",
                                      AS_A_PRIOR_PREGNANCY_IS_RECORDED)
                   for mrn in ("PT000783", "PT000784", "PT000785", "PT000786"))
    + (
        # Two current conversations triage a live antepartum haemorrhage, which is by definition a
        # bleed before delivery and so says the patient is pregnant today. The field is what
        # describes today, and unlike an ectopic pregnancy or a miscarriage an antepartum
        # haemorrhage does not end the pregnancy, so it cannot be read as the thing that left her
        # with a history. Four more records triage such a condition in a session months back,
        # where a header describing today is right to say the pregnancy is over, and they stand.
        AsAHeaderIsSettled("PT000592", "pregnancy_status",
                           AS_A_PRIOR_PREGNANCY_IS_RECORDED, AS_A_PREGNANCY_IS_CARRIED_NOW),
        AsAHeaderIsSettled("PT000622", "pregnancy_status",
                           AS_A_PRIOR_PREGNANCY_IS_RECORDED, AS_A_PREGNANCY_IS_CARRIED_NOW),
        # PT000185's field reported a prior pregnancy that her own record denies twice: her visit a
        # month ago records her as sexually inactive and never pregnant, and that visit and the one
        # three months before each hold a negative urine pregnancy test, the second excluding
        # pregnancy in as many words. The field was there to ground an antepartum-haemorrhage
        # segment, whose profile carries `Requirement.PREGNANCY_EXPOSED` -- so until
        # `let_a_segment_describe_a_conversation_the_record_allows` re-pointed that segment onto
        # the primary dysmenorrhoea her own last visit diagnoses, no honest value of this field
        # passed `condition_fit_issues`. It does now, and the field can say what her notes say.
        AsAHeaderIsSettled("PT000185", "pregnancy_status",
                           AS_A_PRIOR_PREGNANCY_IS_RECORDED, "No current or prior pregnancy"),
        # A seven-year-old whose two admissions are cholera and bacillary dysentery, with no
        # psychiatric condition anywhere in his record and no psychiatric visit to engage with.
        AsAHeaderIsSettled("PT000740", "sociocultural.stigma_sensitivity",
                           "Community sometimes attributes his symptoms to spiritual causes, "
                           "complicating the family's engagement with formal psychiatric care",
                           "Community sometimes attributes his symptoms to spiritual causes, "
                           "complicating the family's engagement with formal care"),
        # He was admitted twice, but only the first admission was cholera; the second, a month
        # later, was acute bacillary dysentery. What the two share is the diarrhoeal illness and
        # the outbreak they happened in, so that is what the field says.
        AsAHeaderIsSettled("PT000740", "proxy_details",
                           "Mother presenting concerns for her 7-year-old son, who has been "
                           "admitted twice during the cholera outbreak in their settlement",
                           "Mother presenting concerns for her 7-year-old son, who has been "
                           "admitted twice with severe diarrhoeal illness during the cholera "
                           "outbreak in their settlement"),
    ),
    # A twenty-four-year-old widow whose one conversation presents primary infertility, which
    # means she has never conceived -- so her field saying she never has is right, and the
    # household saying she is raising children of her own is what contradicts it. Five other
    # never-pregnant women live in a single-parent household and all five are the children in it,
    # headed by a parent; this is the only record where the patient is the one raising them.
    # "Head of household, several dependents" is the corpus's own phrase for a household she heads
    # and says nothing about who bore its children.
    "eval": (
        AsAHeaderIsSettled("EV000027", "sociocultural.household_structure",
                           "Single-parent household, raising children alone",
                           "Head of household, several dependents"),
    ),
}


class AnOrderIsRecorded(NamedTuple):
    """One drug the record argues from and never orders."""

    mrn: str
    at: int
    because: str
    order: Dict[str, Any]


AN_ORDER_IS_RECORDED: Dict[str, Tuple[AnOrderIsRecorded, ...]] = {
    "train": (
        AnOrderIsRecorded(
            "PT000282", 6, "still taking his regular dose of glibenclamide",
            {"drug_name": "glibenclamide", "dosage": 5.0, "dosage_unit": "mg", "route": "oral",
             "frequency": "once daily", "duration": "indefinite",
             "adherence_status_verified": False}),
        AnOrderIsRecorded(
            "PT000298", 12, "HIV infection (on antiretroviral therapy, suppressed)",
            {"drug_name": "Lamivudine", "dosage": 300.0, "dosage_unit": "mg", "route": "oral",
             "frequency": "once daily", "duration": "indefinite",
             "adherence_status_verified": True}),
        AnOrderIsRecorded(
            "PT000298", 12, "HIV infection (on antiretroviral therapy, suppressed)",
            {"drug_name": "dolutegravir", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
             "frequency": "once daily", "duration": "indefinite",
             "adherence_status_verified": True}),
    ),
    "eval": (),
}


class AsAPassageIsSettled(NamedTuple):
    """One passage stating a detail the rest of the record denies."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_PASSAGE_IS_SETTLED: Dict[str, Tuple[AsAPassageIsSettled, ...]] = {
    "train": (
        # PT000182's eleven-month admission reviews a stroke the record never dates. Her first
        # visit, seven years back, already codes it as a previous stroke, and the three visits
        # between call her post-stroke state chronic, so the infarct is at least six years old and
        # "two years after" cannot be derived from anything. An interval the record cannot date
        # comes out rather than being invented.
        AsAPassageIsSettled("PT000182", 23, "hospital_course_narrative",
                            "post\u2011stroke review two years after a left\u2011hemispheric "
                            "infarct",
                            "post\u2011stroke review after her left\u2011hemispheric infarct"),
        # The same admission has her bedbound with dense hemiplegia and contractures, which is a
        # state months in the making and not one a patient leaves in five days -- yet by day five
        # of this very stay she is walking short distances with a walker, a month earlier she was
        # walking barefoot when she took the foot ulcer of visit 22, three months later she
        # attributes fatigue to her work, and three weeks ago her hemiparesis is recorded as her
        # unchanged baseline. What the stay is, on its own narrative, is a decline she recovers
        # from, so it is described as one.
        AsAPassageIsSettled("PT000182", 23, "hospital_course_narrative",
                            "She was bedbound with dense right\u2011sided hemiplegia, "
                            "contractures, a small sacral pressure area and poor oral intake.",
                            "She had become increasingly immobile at home, with her right\u2011"
                            "sided weakness and spasticity worse than her baseline, a small "
                            "sacral pressure area and poor oral intake."),
        # The one sentence in PT000067's record that denies a prior pregnancy, in a note about a
        # pneumothorax. Her own conversation asks about postpartum haemorrhage, and
        # `schema.patients` grounds such a segment in the header field: a pregnancy complication
        # "requires CURRENTLY_PREGNANT (or BREASTFEEDING for a postpartum complication), never
        # assigned to a NONE/NOT_APPLICABLE patient with no supporting EMR history of the
        # pregnancy". 71 of the corpus's 72 obstetric-complication segments sit on a field that
        # grounds them, so the sentence is what gives. A pregnancy before her record opens at
        # twenty-nine months is legitimate and unverifiable, and it leaves her two "not pregnant"
        # notes true, because she is not pregnant at either visit. The header itself belongs to
        # `let_a_pregnancy_history_answer_to_the_note_that_reports_it`, whose own rule moves it
        # once this denial is gone -- it is held back only by that pass's `never_had_one` guard,
        # which reads this sentence.
        AsAPassageIsSettled("PT000067", 15, "subjective",
                            "No prior pregnancies.", "One prior pregnancy."),
        # Claudine is a one-year-old, and her visit's own note is written for one: it records
        # developmental regression, hypotonia and a resting tremor, and says in as many words that
        # "Vibration and joint-position sense cannot be tested at her age". Her summary of that
        # visit is written for an adult instead -- pins and needles in both feet, reduced
        # vibration sense, an unsteady gait and a neuropathy to review -- and a brief quotes the
        # summary, so the summary is where it is repaired.
        AsAPassageIsSettled("PT000021", 9, WHERE_THE_PLAN_SUMS_IT_UP,
                            "Claudine was seen in clinic with tiredness, a sore smooth tongue "
                            "and numbness with pins and needles in both feet for 6 weeks. Pale "
                            "with a smooth beefy tongue, reduced vibration sense and absent "
                            "ankle reflexes, gait slightly unsteady. Diagnosed with Vitamin B12 "
                            "deficiency anaemia; hydroxocobalamin injections on alternate days "
                            "for 2 weeks then 3-monthly, dietary advice on animal-source foods, "
                            "recheck full blood count at 8 weeks, review the neuropathy at 3 "
                            "months.",
                            "Claudine was seen in clinic with 6 weeks of increasing tiredness "
                            "and a sore smooth tongue, having stopped feeding herself with a "
                            "spoon and lost words she already had. Pale with a smooth tongue, "
                            "hypotonic, a fine tremor of the hands and head at rest, absent "
                            "ankle reflexes, and regressed from walking unaided to cruising. "
                            "Diagnosed with Vitamin B12 deficiency anaemia; hydroxocobalamin "
                            "injections on alternate days for 2 weeks then 3-monthly, dietary "
                            "advice on animal-source foods, recheck full blood count at 8 "
                            "weeks, review her development at 3 months."),
        AsAPassageIsSettled("PT000282", 6, "plan",
                            "Maintain current oral hypoglycaemic agents",
                            "Maintain glibenclamide 5\u202fmg orally once daily"),
        AsAPassageIsSettled("PT000282", 14, "plan",
                            "arranged to initiate an insulin\u2011based regimen that can be "
                            "safely titrated",
                            "arranged to adjust the insulin glargine he already takes, which can "
                            "be safely titrated"),
        AsAPassageIsSettled("PT000298", 12, "plan",
                            "Continue tenofovir disoproxil fumarate 300\u202fmg orally once "
                            "daily indefinitely",
                            "Continue tenofovir disoproxil fumarate 300\u202fmg, lamivudine "
                            "300\u202fmg and dolutegravir 50\u202fmg orally once daily "
                            "indefinitely"),
        AsAPassageIsSettled("PT000298", 18, "assessment",
                            "Chronic hepatitis C genotype 1b",
                            "Chronic hepatitis C genotype 1a"),
        AsAPassageIsSettled("PT000218", 1, "assessment",
                            "and genotype 1a", "and genotype 1b"),
        AsAPassageIsSettled("PT000285", 4, "objective",
                            "genotype 1a, unchanged from prior results",
                            "genotype 1b, unchanged from prior results"),
        AsAPassageIsSettled("PT000475", 8, "assessment",
                            "genotype\u202f4", "genotype\u202f1"),
        AsAPassageIsSettled("PT000132", 14, "hospital_course_narrative",
                            "a dermatomal band on the left side of his chest",
                            "a dermatomal band over his left forehead and upper eyelid"),
        AsAPassageIsSettled("PT000132", 14, WHERE_THE_PLAN_SUMS_IT_UP,
                            "burning pain in a band on one side of the chest followed by",
                            "burning pain in a band over one side of the forehead followed by"),
        AsAPassageIsSettled("PT000169", 22, "assessment",
                            "59\u2011year\u2011old male", "58\u2011year\u2011old male"),
        AsAPassageIsSettled("PT000324", 11, "assessment",
                            "(stroke, acute coronary syndrome, eclampsia)",
                            "(stroke, acute coronary syndrome)"),
        AsAPassageIsSettled("PT000411", 11, "assessment",
                            "acute stroke, acute coronary syndrome and eclampsia considered",
                            "acute stroke and acute coronary syndrome considered"),
        AsAPassageIsSettled("PT001062", 1, "assessment",
                            "Stroke, eclampsia and acute coronary syndrome have been considered",
                            "Stroke and acute coronary syndrome have been considered"),
        AsAPassageIsSettled("PT000487", 9, "subjective",
                            "an infertility evaluation seven months ago",
                            "an infertility evaluation earlier this week"),
        # PT001439's notes are a child's wrapped around a woman of sixty-seven. She is a retired
        # farmer living with her family, called a child at her first visit and sent to preschool at
        # her second, and her own first note already calls her "a woman of sixty-six".
        AsAPassageIsSettled("PT001439", 1, "objective",
                            "Child is now alert and oriented",
                            "She is now alert and oriented"),
        AsAPassageIsSettled("PT001439", 2, "subjective",
                            "ago Rukayat has had no further seizures",
                            "ago she has had no further seizures"),
        AsAPassageIsSettled("PT001439", 2, "subjective",
                            "She states that Rukayat attends preschool daily, plays normally",
                            "She states that she keeps to her usual routine at home"),
        AsAPassageIsSettled("PT001439", 2, "plan",
                            "School guidance: inform preschool staff of the seizure history",
                            "Household guidance: inform the family she lives with of the seizure "
                            "history"),
        # PT000322 is a thirteen-year-old schoolgirl, so her ward recap's precipitant is not one her
        # life holds, and the fortnight it claims is contradicted by the note it sums up: that
        # records a marked increase in passive death wishes over three days.
        AsAPassageIsSettled("PT000322", 6, WHERE_THE_PLAN_SUMS_IT_UP,
                            "for 2 weeks, with low mood after job loss.",
                            "for three days, with low mood."),
        # PT000122's lumbar strain was dated inside his intensive care admission for Guillain-Barre
        # syndrome. It now falls three weeks after that discharge, which its assessment has to know:
        # a background of epilepsy alone denies the admission the record holds three weeks earlier.
        # Seventeen faults the reviewer described per record in round 30, each read against the
        # chart before it was touched. PT000031's ev12 calls an admission diabetic ketoacidosis
        # where ev10 and ev11 both code a hyperosmolar hyperglycaemic state; PT000298's ev7 reports
        # "impending completion of antiviral therapy" thirty days before the first dose at ev9;
        # EV000116 denies a diabetes his own list carries and whose insulin the same note gives;
        # PT000384's two assaults are "by his partner" on a widower who lives with his son's
        # family; PT000441's fast is named as Ramadan for a Lutheran, which ev23 words generically
        # and correctly; PT000687's narrative calls a sodium of 141 and a potassium of 4.3 low;
        # PT000051's leg ulcer is blamed on a stroke she has never had, where her sickle cell
        # disease explains it; PT000209 is counselled to sterilise feeding bottles for her own oral
        # thrush at twenty-seven; PT001040 is "brought by parents" at twenty-five and married; and
        # EV000126 dates a delivery three weeks before a visit eight months after the one its
        # ev13 dates.
        #
        # Three more are in the recaps, where each contradicts the visit it summarises. PT000456's
        # say a left hemisphere stroke with right-sided weakness, where ev1 records "chronic
        # left-side weakness following a right MCA stroke" and ev4's own objective finds a left
        # hemiparesis. PT000210's says a review six weeks after the stroke with a left
        # hemiparesis, where ev23's note says fifteen months and a right one.
        AsAPassageIsSettled('PT000209', 24, 'plan',
                            ' and to sterilise feeding bottles between uses',
                            ''),
        AsAPassageIsSettled('PT000298', 7, 'subjective',
                            'the impending completion of antiviral therapy but confirms full adherence',
                            'the antiviral therapy she is due to start and confirms she will adhere'),
        AsAPassageIsSettled('PT000031', 12, 'subjective',
                            'admission for diabetic ketoacidosis',
                            'admission for a hyperosmolar hyperglycaemic state'),
        AsAPassageIsSettled('PT000384', 12, 'subjective',
                            'had been struck and kicked by his partner',
                            'had been struck and kicked by a relative'),
        AsAPassageIsSettled('PT000384', 14, 'subjective',
                            'was assaulted by his partner',
                            'was assaulted by a relative'),
        AsAPassageIsSettled('PT001040', 1, 'daily_notes',
                            'Patient brought by parents',
                            'Patient brought by her husband'),
        AsAPassageIsSettled('PT000441', 14, 'subjective',
                            'a fast (Ramadan) is approaching',
                            'a religious fast is approaching'),
        AsAPassageIsSettled('PT000687', 1, 'hospital_course_narrative',
                            'Electrolytes were low (',
                            'Electrolytes were normal ('),
        AsAPassageIsSettled('PT000051', 15, 'subjective',
                            'The ulcer appeared in a patient who has been confined to bed since a recent stroke.',
                            'The ulcer appeared in a patient with sickle cell disease.'),
        # Anchored on the laterality alone: the interval in front of it answers to the notes,
        # which put the stroke nearly five years back, and moved once they were read.
        AsAPassageIsSettled('PT000456', 4, WHERE_THE_PLAN_SUMS_IT_UP,
                            'a left hemisphere stroke, with right-sided weakness',
                            'a right hemisphere stroke, with left-sided weakness'),
        AsAPassageIsSettled('PT000456', 4, WHERE_THE_PLAN_SUMS_IT_UP,
                            'Right hemiparesis power 4/5',
                            'Left hemiparesis power 4/5'),
        AsAPassageIsSettled('PT000456', 6, WHERE_THE_PLAN_SUMS_IT_UP,
                            'a left hemisphere stroke, with right-sided weakness',
                            'a right hemisphere stroke, with left-sided weakness'),
        AsAPassageIsSettled('PT000456', 6, WHERE_THE_PLAN_SUMS_IT_UP,
                            'Right hemiparesis power 4/5',
                            'Left hemiparesis power 4/5'),
        AsAPassageIsSettled('PT000210', 23, WHERE_THE_PLAN_SUMS_IT_UP,
                            'a rehabilitation review 6 weeks after stroke',
                            'a rehabilitation review fifteen months after stroke'),
        AsAPassageIsSettled('PT000210', 23, WHERE_THE_PLAN_SUMS_IT_UP,
                            'Left hemiparesis with power 4/5',
                            'Right hemiparesis with power 4/5'),
        # Nine notes name a chronic illness nothing in the record holds -- no problem-list entry,
        # no encounter diagnosis, no drug treating it, and only the one visit saying so. Where the
        # record does evidence the illness the entry was added to the problem list instead, which
        # is `let_the_problem_list_say_what_they_have`'s work; these are the ones left over.
        #
        # Three carry a whole background block rather than one name. PT000685's assessment lists a
        # depressive disorder, a diabetes and an atrial fibrillation with heart failure, against a
        # problem list holding only his albinism-related skin cancer and a chart holding no drugs
        # at all, so the slot is filled with the background he does have. EV000381's parenthesis
        # names five illnesses and holds two. EV000383's spinal cord injury stays, because his
        # objective records the paraplegia it caused -- an examination finding is evidence where a
        # background list is not -- and it is added to his list; the depression and the diabetes
        # beside it are not.
        #
        # PT000495 is the other way round: his notes name a hepatitis B twice while his chart runs
        # sofosbuvir/daclatasvir, which treats hepatitis C and nothing else, so the letter moves.
        # And two notes keep a template's own scaffolding -- an unfilled "CKD stage ?" where the
        # record never stages it, and a question with its answer still attached.
        AsAPassageIsSettled('PT000418', 2, 'subjective',
                            'known HIV infection, sickle cell disease and a prior spinal cord injury',
                            'known HIV infection and sickle cell disease'),
        AsAPassageIsSettled('PT000685', 1, 'assessment',
                            'Background chronic conditions: Recurrent depressive disorder (stable on current regimen), Type 2 diabetes mellitus (well\u2011controlled), atrial fibrillation with chronic heart failure (stable, under cardiology follow\u2011up). ',
                            'Background chronic conditions: albinism, with the skin cancer risk it carries, under dermatology follow\u2011up.'),
        AsAPassageIsSettled('PT000700', 1, 'subjective',
                            'a history of childhood poliomyelitis, atrial fibrillation and chronic post\u2011stroke sequelae',
                            'a history of childhood poliomyelitis with residual paralysis'),
        AsAPassageIsSettled('PT000700', 1, 'plan',
                            '\n - Ongoing monitoring of atrial fibrillation rhythm and rate at routine cardiology visits.',
                            ''),
        AsAPassageIsSettled('PT001342', 1, 'assessment',
                            'chronic obstructive pulmonary disease, chronic heart failure and atrial fibrillation',
                            'chronic obstructive pulmonary disease and chronic heart failure'),
        AsAPassageIsSettled('PT000495', 1, 'subjective',
                            'chronic hepatitis B\u2011related cirrhosis',
                            'chronic hepatitis C\u2011related cirrhosis'),
        AsAPassageIsSettled('PT000495', 1, 'assessment',
                            'secondary to chronic hepatitis B infection',
                            'secondary to chronic hepatitis C infection'),
        AsAPassageIsSettled('PT000082', 24, 'assessment',
                            '(CKD stage ?,',
                            '(chronic kidney disease,'),
        AsAPassageIsSettled('PT000507', 1, 'daily_notes',
                            'Patient remains intubated? No, airway patent, breathing spontaneously.',
                            'The patient is no longer intubated, with a patent airway and spontaneous breathing.'),
        # Four notes deny the whole of a history the problem list holds. A denial with an object
        # ("no prior history of seizures") is ordinary and left alone; these four deny everything.
        AsAPassageIsSettled("PT000067", 16, "subjective",
                            "She has no known past medical history and takes no regular medication",
                            "Her only background condition is hypertension, and she takes no "
                            "regular medication"),
        AsAPassageIsSettled("PT000205", 4, "plan",
                            "BMI <\u202f40\u202fkg/m2 and no comorbidities",
                            "BMI <\u202f40\u202fkg/m2"),
        # The sentence ends at the amputation. `let_a_standing_drug_claim_answer_to_the_orders`
        # took "No medications currently" off it, because this record's first visit ordered
        # metformin and atorvastatin long-term, so a diabetic on nothing is not what it says.
        AsAPassageIsSettled("PT000435", 15, "subjective",
                            "No past medical problems. No medications currently",
                            "Known type 2 diabetes mellitus and a previous lower\u2011limb "
                            "amputation"),
        AsAPassageIsSettled("PT000580", 1, "subjective",
                            "No prior medical problems.",
                            "Known chronic hepatitis B and chronic kidney disease."),
        # PT000687 is 91 with breast cancer alone on her problem list. Her hypertension is carried
        # by the amlodipine and hydrochlorothiazide she takes, but nothing in her chart holds a
        # renal diagnosis, and a stage 5 kidney disease would change the whole of her management.
        AsAPassageIsSettled("PT000687", 2, "assessment",
                            "3. Chronic kidney disease stage 5, stable. 4. Obesity",
                            "3. Obesity"),
        # Her admission arranged an ultrasound and a biopsy for afterwards and operated on nothing,
        # so there is no wound to describe; and a mammogram conditional on being over 35 is a
        # template's, not a plan for a woman of 91.
        AsAPassageIsSettled("PT000687", 1, "discharge_condition",
                            "breast wound clean, pain free",
                            "breast examination unchanged, pain free"),
        AsAPassageIsSettled("PT000687", 1, "post_discharge_plan",
                            "Breast ultrasound (with mammogram if over 35) and core needle biopsy",
                            "Breast ultrasound with mammogram and core needle biopsy"),
        # PT000911's note reports a pulse of 52.2, which is her weight in kilograms. The visit's
        # own structured vitals hold PR 85, so the record settles it without anything invented.
        AsAPassageIsSettled("PT000911", 1, "daily_notes",
                            "PR\u202f52.2\u202fbpm", "PR\u202f85\u202fbpm"),
        AsAPassageIsSettled("PT000911", 1, "observations",
                            "PR\u202f52.2\u202fbpm", "PR\u202f85\u202fbpm"),
        # PT001393 is a 64-year-old woman attended by her adult child, which is what her
        # consultation type records. The note makes her a father and the son's pronoun hers.
        AsAPassageIsSettled("PT001393", 1, "subjective",
                            "The son brought her 64-year-old father to the emergency department",
                            "The son brought his 64-year-old mother to the emergency department"),
        # PT000776 is 22 and attended by a friend or neighbour acting as proxy, which is what his
        # consultation type records. A man of 22 has no eldest son to carry him to the ward.
        AsAPassageIsSettled("PT000776", 2, "hospital_course_narrative",
                            "brought to the ward by his eldest son",
                            "brought to the ward by a neighbour"),
        AsAPassageIsSettled("PT000776", 2, "hospital_course_narrative",
                            "hesitant but his son insisted on seeking care",
                            "hesitant but the neighbour insisted on seeking care"),
        AsAPassageIsSettled("PT000776", 2, "post_discharge_plan",
                            "the son was encouraged to seek community support",
                            "the neighbour was encouraged to seek community support"),
        # PT000148 is 81 with a problem list of hypothyroidism, type 2 diabetes, asthma and
        # chronic post-stroke disability, and nothing in his chart mentions a cognitive diagnosis.
        # The other three names in this background are his; the Alzheimer's disease is not.
        AsAPassageIsSettled("PT000148", 3, "assessment",
                            "known hypothyroidism, Alzheimer\u2019s disease, asthma",
                            "known hypothyroidism, asthma"),
        AsAPassageIsSettled("PT000122", 5, "assessment",
                            "2. Background stable epilepsy (no impact on current presentation).",
                            "2. Background stable epilepsy and a recent Guillain-Barre syndrome, "
                            "now recovering (neither bearing on this presentation)."),
    ),
    "eval": (
        # EV000309's second visit carries its first visit's summary word for word, with the one
        # interval mutated from three weeks since delivery to two months. Its own note is a
        # four-day review: the mood has partly improved on sertraline, she sleeps four to five
        # hours, the repeat EPDS is 14 rather than 16, and the plan adds cognitive-behavioural
        # therapy and a support group. The brief that quotes this summary inherits all of it.
        AsAPassageIsSettled("EV000309", 2, WHERE_THE_PLAN_SUMS_IT_UP,
                            "Esperance was seen in clinic with tearfulness, low mood, feeling "
                            "unable to cope with the baby, poor sleep even when the baby sleeps "
                            "and anxiety for 2 months since delivery. Tearful, low mood, "
                            "anxious, coherent, no psychotic features, EPDS score 16, baby "
                            "well-cared-for. Diagnosed with Postpartum depression; "
                            "psychoeducation, family support with night feeds, peer support "
                            "group, sertraline (compatible with breastfeeding), review in 1 "
                            "week.",
                            "Esperance returned four days after the first visit with "
                            "tearfulness and low mood that persisted but had slightly improved "
                            "on sertraline, sleeping 4-5 hours a night. Tearful but "
                            "cooperative, no psychotic features, EPDS score 14, baby "
                            "well-nourished and feeding appropriately. Diagnosed with "
                            "Postpartum depression; sertraline continued, referral for "
                            "cognitive-behavioural therapy and a postpartum support group, "
                            "psychoeducation on sleep and night feeds, repeat full blood count "
                            "in 4 weeks, review in 2 weeks."),
        AsAPassageIsSettled('EV000116', 8, 'subjective',
                            'No known diabetes.',
                            'Known type\xa01 diabetes mellitus, on insulin.'),
        AsAPassageIsSettled('EV000126', 17, 'subjective',
                            'three weeks after delivery',
                            'about seven months after delivery'),
        AsAPassageIsSettled('EV000381', 2, 'subjective',
                            '(diabetic peripheral neuropathy, hypertension, BPH, chronic liver disease, hepatitis\u202fB)',
                            '(hypertension, chronic lower back pain)'),
        AsAPassageIsSettled('EV000383', 1, 'assessment',
                            'Chronic comorbidities (depression, type\xa02 diabetes, spinal cord injury) remain stable',
                            'His chronic spinal cord injury remains stable'),
        AsAPassageIsSettled('EV000415', 1, 'assessment',
                            ' in a patient with known diabetic peripheral neuropathy',
                            ''),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def the_header_block_holding(record: Dict[str, Any], field: str) -> Tuple[Dict[str, Any], str]:
    """The block one header field lives in, and the key it is read by inside that block.

    A header field named with dots reaches into a nested block, so that
    `sociocultural.household_structure` settles the same way a top-level field does. The
    sociocultural block is the one that needs it: its fields describe the person as much as the
    top-level ones do, and they cannot be reached without walking into it.

    Args:
        record: One patient record.
        field: A header field, or a dotted path into a block of one.

    Returns:
        The block holding the field, and the key to read it by.
    """
    holder = record
    *blocks, key = field.split(".")
    for block in blocks:
        holder = holder[block]
    return holder, key


def settled_in_the_header(record: Dict[str, Any], row: AsAHeaderIsSettled) -> bool:
    """Write one header field to what the rest of the record says, in place.

    Args:
        record: The patient record rewritten in place.
        row: The field and the two readings of it.

    Returns:
        Whether the field was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the field reads neither value.
    """
    holder, key = the_header_block_holding(record, row.field)
    written = holder.get(key)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} {row.field} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    holder[key] = row.instead
    return True


def recorded(event: Dict[str, Any], row: AnOrderIsRecorded) -> bool:
    """Record one order the visit's own words argue from, in place.

    Args:
        event: The visit whose orders are appended to in place.
        row: The order recorded.

    Returns:
        Whether it was recorded, which is `False` once the visit already orders that drug.
    """
    orders = event.get("medications") or []
    event["medications"] = orders
    if any(one.get("drug_name") == row.order["drug_name"] for one in orders):
        return False
    orders.append(dict(row.order))
    return True


def the_passage_holding(event: Dict[str, Any], item: Dict[str, Any],
                        field: str) -> Tuple[Dict[str, Any], str]:
    """Where one row's passage lives and what key it is under."""
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        return item, "encounter_summary"
    return (event.get("note") or {}).get("note") or {}, field


def settled(event: Dict[str, Any], item: Dict[str, Any], row: AsAPassageIsSettled) -> bool:
    """Write one passage to what the rest of its record says, in place.

    Args:
        event: The visit whose note is rewritten in place.
        item: The plan item whose summary is rewritten in place.
        row: The field and the two readings of the passage.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not hold the old words exactly once.
    """
    holder, key = the_passage_holding(event, item, row.field)
    written = holder.get(key) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    holder[key] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's details agree with the records that hold them.

    Raises:
        ValueError: If a measured record or visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = read(chart_path)
    records = read(record_path)
    by_record = {record["mrn_no"]: record for record in records}

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    counted = {
        "a header the rest of the record denies":
            sum(settled_in_the_header(by_record[row.mrn], row)
                for row in AS_A_HEADER_IS_SETTLED[cohort]),
        "a drug the record argues from and never ordered":
            sum(recorded(visit_of(row.mrn, row.at), row)
                for row in AN_ORDER_IS_RECORDED[cohort]),
        "a passage the rest of the record denies":
            sum(settled(visit_of(row.mrn, row.at),
                        the_plan_item_at(by_record.get(row.mrn) or {}, row.at) or {}, row)
                for row in AS_A_PASSAGE_IS_SETTLED[cohort]),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return written


def main() -> None:
    """Let every detail agree with the record that holds it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
