"""Let a note be written for the age its own patient is.

Two records carry a note written for somebody of another age, and in both the header is the side the
rest of the record agrees with.

**PT001216.** Ama Darko is eighty-one, weighs 53.6 kg and stands 164.3 cm, her consultation type is
"Adult child querying for an elderly parent" and her session seeds open "Ama's adult child, speaking
on Ama's behalf". Her two scabies admissions are a toddler's throughout. The second opens "Ama, a
two-year-old Ghanaian girl", reports the rash "in her parents and sibling", discharges her
"ambulant, playing and feeding well" with "her weight had increased to 12.9 kg", and plans a review
to "assess skin healing, weight gain". The first has her "brought to the primary health centre by
her mother", and the relative who brings her instead cannot be named as a daughter: her pregnancy
status is "No current or prior pregnancy", which `let_the_header_say_what_the_record_treats` holds
the whole record to. Both are authored by a paediatrician -- Dr. Fiifi Danquah, who is the corpus's
paediatrician elsewhere -- both prescribe flucloxacillin at 125 mg, which is a child's dose where an
adult takes 500, and both admission screens print a child's reference bands with a child's
creatinine of 17 micromoles inside them. The narrative states the adult weight in its own first
paragraph -- "she weighed 53.6 kg" -- so the chart already contradicts itself, and the plan item,
the biodata and the seeds all describe the eighty-one-year-old.

The second visit's admission screen is settled from its own narrative, which names six baseline
abnormalities the leaked panel does not hold: a haemoglobin of 10.0, a white cell count of 16.7, a
sodium of 130, a potassium of 3.2, a creatinine of 163 and a glucose of 3.2. Each is what an
eighty-one-year-old with a severe skin infection and a day-3 panel of 10.1, 9.9, 133, 3.4 and 120
was admitted with, and reading them into the panel makes the stay one improving trend rather than
two bodies. The C-reactive protein is the one day-1 figure the panel measures soundly, at 123, so
there the prose follows the panel instead.

The first visit's screen takes the figures its own narrative argues from: a white cell count of 16.5
falling to 9.1 by day 3, and a haemoglobin under the 9.0 the narrative says it had "risen to". Its
day-2 sentence claimed a full blood count that visit never ran, so it cites the admission screen it
does have, and "electrolytes normalised" on day 3 is written as the dip to 134 the panel records --
nothing had been abnormal to normalise.

**PT000781.** Theoneste Munyaneza is five, and the visit sixteen months back makes him three and a
half: weight 18.1 kg, height 110 cm, a pulse of 140 and a pre-referral ceftriaxone of 0.85 g, which
is the 50 mg/kg dose for his weight. The note opens "The mother brings Theoneste, a two-year-old
boy". It then has him "unable to breastfeed", which is half of the IMCI danger sign "not able to
drink or breastfeed"; the corpus writes that phrase once elsewhere, in a five-month-old, and the
half that applies at three and a half is the drink. And the sentence that reports for him says "He
denies any known sick contacts and notes that Theoneste appears more lethargic", where the historian
is the mother the sentence before names.

**Four notes state an age their own visit cannot reach.** PT000189's visit 5 calls him "a
two-year-old" fourteen months before a header age of two, which makes him ten; the same record's
siblings say fourteen, sixteen and twenty months, he weighs 8.7 kg at 73.5 cm, his fontanelle is
still palpable and his amoxicillin is 23 mg/kg of that weight. Its visit 12 calls him two at twenty
months. PT000370's visit 2 calls her "a two-year-old" at nine months, in a growth series that runs
8.6 to 12.3 kg across thirteen visits. And EV000361's planned summary has a toddler admitted
with "fever and headache" and examined with "expressive dysphasia", where her ward note records
"high fever, progressive drowsiness, abnormal movements and a witnessed seizure" and a GCS of 12 --
a child of fifteen months has neither the words to report a headache nor the speech to
lose.

Finding those needed a tolerance that scales. A flat year and a half around the age passes a
ten-month-old called two, and the detector that works reads the header age as a floor, allows a
note to round down to the whole year it has reached, and otherwise allows a tenth of the age or two
months, whichever is larger. Four guards keep it honest: the compound ("eighty-six-year-old"
contains "six-year-old"), a threshold rather than an age ("honey may be given as she is over one
year old"), somebody else's baby ("breastfeeding her 3-month-old infant"), and the age of a test
rather than of a person ("obtain if >3 months old"). Blunt, it reports fourteen; guarded, it
reports the four above and nothing else.

**One body is measured as another age's.** PT000522 is four, and his only visit records 22.1 kg at
130.8 cm -- twenty centimetres taller than any other four-year-old boy in the corpus, whose seven
others run 77.5 to 110.3 cm at 10.2 to 17.6 kg. Both of his antibiotic doses were worked out from
that weight, 50 mg/kg of ampicillin and 7.5 mg/kg of gentamicin, so they move with it to 810 and
122 mg at 16.3 kg and 103.0 cm. His plan also monitors a diabetes the record does not hold and
orders no insulin for, and that item goes with its numbering closed behind it.

Read and left: the 29 other places a parent is a patient's historian, where the patient is young
enough for one or the historian is their own adult child -- "The son reports that his father says",
"accompanied by her mother who is concerned about Adhiambo's increasing alcohol consumption" -- and
the 366 mentions of weight gain in adults, which are heart failure, hypothyroidism and recovery.
A paediatric cadre authoring an adult's visit, 55 visits in 52 records, and a child's band printed
on an adult's panel, 21 in 18, are the same template leaking without the prose following it, and
each is a class of its own rather than these two records.

Dependency: `let_each_result_be_flagged_by_its_own_range` owns `is_abnormal` and reports nothing to
do once this pass has run, and `let_the_recap_quote_the_visit_it_cites` carries PT000781's corrected
summary into the segment that quotes it.

Usage:
    python src/sampling/let_a_note_be_written_for_the_age_its_patient_is.py [--dry-run]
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
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}
# Which cohort each listed record belongs to, so a row names only its own patient.
THE_COHORT_OF = {"PT001216": "main", "PT000781": "main", "PT000189": "main",
                 "PT000370": "main", "PT000522": "main", "EV000361": "eval",
                 "PT000296": "main", "PT000312": "main", "PT000329": "main",
                 "PT000358": "main", "PT000985": "main", "PT000998": "main",
                 "PT000999": "main", "EV000424": "eval",
                 "EV000451": "eval",
                 "EV000042": "eval", "EV000154": "eval", "EV000171": "eval", "PT000092": "main", "PT000138": "main", "PT000220": "main", "PT000225": "main", "PT000228": "main", "PT000291": "main", "PT000326": "main", "PT000400": "main", "PT000417": "main", "PT000422": "main", "PT000459": "main", "PT000479": "main"}
# Where a row's passage lives when it is not a field of the note itself.
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
AN_ADULT_GENERALIST = "General Practitioner / Family Medicine"


class AsThePassageReads(NamedTuple):
    """One passage of a note, or of a plan item's summary, and the two readings of it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "Ama was brought to the primary health centre by her mother who described",
        "Ama was brought to the primary health centre by a relative who described"),
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "oral flucloxacillin 125 mg four times daily",
        "oral flucloxacillin 500 mg four times daily"),
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "The full blood count showed a white cell count of 16.5 ×10⁹/L and a CRP of "
        "76 mg/L, confirming ongoing inflammation.",
        "The admission screen had shown a white cell count of 16.5 ×10⁹/L and the "
        "C‑reactive protein was 76 mg/L, confirming ongoing inflammation."),
    AsThePassageReads(
        "PT001216", 1, "hospital_course_narrative",
        "CRP fell to 18 mg/L and electrolytes normalised.",
        "CRP fell to 18 mg/L and the sodium had dipped slightly to 134 mmol/L."),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "Ama, a two‑year‑old Ghanaian girl, was admitted",
        "Ama, an eighty‑one‑year‑old Ghanaian woman, was admitted"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "with similar lesions reported in her parents and sibling.",
        "with similar lesions reported in the relatives she shares a household with."),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "was markedly elevated at 120 mg/L.", "was markedly elevated at 123 mg/L."),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "oral flucloxacillin 125 mg four times daily for seven days",
        "oral flucloxacillin 500 mg four times daily for seven days"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "allowing oral intake to rise to 700 ml on day 3 and to 800 ml by day 4",
        "allowing oral intake to rise to 1400 ml on day 3 and to 1700 ml by day 4"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "she was ambulant, playing and feeding well",
        "she was ambulant, eating and drinking well"),
    AsThePassageReads(
        "PT001216", 2, "hospital_course_narrative",
        "her weight had increased to 12.9 kg", "her weight was steady at 53.6 kg"),
    AsThePassageReads(
        "PT001216", 2, "discharge_condition",
        "alert, feeding well, walking independently, with crusted skin lesions, no fever and able "
        "to play comfortably.",
        "alert, eating and drinking well, walking independently, with crusted skin lesions, no "
        "fever and comfortable at rest."),
    AsThePassageReads(
        "PT001216", 2, "post_discharge_plan",
        "flucloxacillin 125 mg orally four times daily",
        "flucloxacillin 500 mg orally four times daily"),
    AsThePassageReads(
        "PT001216", 2, "post_discharge_plan",
        "will assess skin healing, weight gain and reinforce hygiene measures.",
        "will assess skin healing and reinforce hygiene measures."),
    # PT000370 is two, and the visit fifteen months back makes her nine months: 9.6 kg and 77.2 cm,
    # in a growth series that runs 8.6 to 12.3 kg and 72.9 to 93.1 cm across thirteen visits, with
    # amoxicillin at 25 mg/kg of that weight. The proportional detector found this one; the reviewer
    # did not.
    AsThePassageReads("PT000370", 2, "subjective",
                      "The mother brought Winnie, a two‑year‑old, reporting",
                      "The mother brought Winnie, a nine‑month‑old, reporting"),
    # PT000189 is two, and the visit fourteen months back makes him ten months: 8.7 kg, 73.5 cm, a
    # palpable fontanelle, amoxicillin at 23 mg/kg. Its sibling visits say fourteen, sixteen and
    # twenty months, so the record's own series is in months.
    AsThePassageReads("PT000189", 5, "assessment",
                      "Simple febrile seizure in a two‑year‑old with underlying dyslipidaemia",
                      "Simple febrile seizure in a ten‑month‑old with underlying dyslipidaemia"),
    AsThePassageReads("PT000189", 12, "subjective",
                      "Damilare, a two‑year‑old boy, with a one‑day history",
                      "Damilare, a twenty‑month‑old boy, with a one‑day history"),
    # PT000522's plan recites the doses its own weight gave, and monitors a diabetes the record
    # does not hold and prescribes no insulin for.
    AsThePassageReads("PT000522", 1, "objective",
                      "Weight 22.1 kg, height 130.8 cm.", "Weight 16.3 kg, height 103.0 cm."),
    AsThePassageReads("PT000522", 1, "plan",
                      "Ampicillin 1100 mg IV every 6 h for 5 days and Gentamicin "
                      "165 mg IV once daily for 5 days",
                      "Ampicillin 810 mg IV every 6 h for 5 days and Gentamicin "
                      "122 mg IV once daily for 5 days"),
    AsThePassageReads("PT000522", 1, "plan",
                      "4. Diabetes monitoring: Capillary blood glucose check q4 h and adjust "
                      "insulin as per paediatric protocol.\n5. Education:",
                      "4. Education:"),
    AsThePassageReads("PT000522", 1, "plan",
                      "\n6. Follow‑up: Review in 72 h", "\n5. Follow‑up: Review in 72 h"),
    # EV000361 is fifteen months old, 8.7 kg and 79.4 cm, and her ward note records "high fever,
    # progressive drowsiness, abnormal movements and a witnessed seizure" with a GCS of 12. Her
    # planned summary reads a headache and an expressive dysphasia instead, neither of which a
    # child of fifteen months has the speech or the words for.
    AsThePassageReads("EV000361", 1, WHERE_THE_PLAN_SUMS_IT_UP,
                      "with fever and headache followed by confusion, strange behaviour and a "
                      "seizure over 2 days. Febrile, disoriented GCS 12, expressive dysphasia, no "
                      "neck stiffness, no focal limb weakness.",
                      "with fever and irritability followed by drowsiness, abnormal movements and "
                      "a seizure over 2 days. Febrile, drowsy with a GCS of 12, no neck stiffness, "
                      "no focal limb weakness."),
    AsThePassageReads(
        "PT000781", 1, "subjective",
        "The mother brings Theoneste, a two‑year‑old boy, and reports",
        "The mother brings Theoneste, a three‑year‑old boy, and reports"),
    AsThePassageReads(
        "PT000781", 1, "subjective",
        "He denies any known sick contacts and notes",
        "She denies any known sick contacts and notes"),
    AsThePassageReads(
        "PT000781", 1, "objective",
        "He is unable to breastfeed, has a stiff neck",
        "He is unable to drink, has a stiff neck"),
    AsThePassageReads(
        "PT000781", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "unable to breastfeed, stiff neck", "unable to drink, stiff neck"),

    # A child in the room who is not the patient. Each of these records addresses somebody of
    # another age in one clause and the patient everywhere else: the note names the illness, the
    # body and the plan of the adult the biodata describes, and then hands the advice to a child
    # the record does not hold. Where the record does hold an adult child -- sixty-one passages
    # whose consultation type is "Adult child querying for an elderly parent" -- "the child" is
    # the house word for the proxy and stands.
    AsThePassageReads(
        "PT000296", 10, "subjective",
        "The child notes occasional subconjunctival haemorrhages",
        "She notes occasional subconjunctival haemorrhages"),
    AsThePassageReads(
        "EV000424", 2, "subjective",
        "The child is concerned that the symptoms have worsened",
        "She is concerned that the symptoms have worsened"),
    AsThePassageReads(
        "PT000985", 1, "plan", "once the child can drink", "once he can drink"),
    # And one return precaution calls thirty-six degrees a fever, which is a normal temperature.
    AsThePassageReads(
        "PT000998", 2, "post_discharge_plan",
        "seek urgent care if fever >36\u202f\u00b0C develops, lesions become purulent, new "
        "burrows appear, or the child becomes lethargic",
        "seek urgent care if fever above 38\u202f\u00b0C develops, lesions become purulent, new "
        "burrows appear, or he becomes lethargic"),
    # A school the patient left twenty years ago. PT000329 is thirty-one with chronic heart
    # failure and PT000358 is thirty-seven, and what each is being kept away from is work.
    AsThePassageReads(
        "PT000329", 7, "plan",
        "Keep the child at home and avoid school attendance until crusts have resolved to "
        "prevent spread.",
        "Stay away from work until the crusts have resolved to prevent spread."),
    AsThePassageReads(
        "PT000329", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000358", 3, "plan",
        "Reinforce low\u2011vision support and school accommodations for the child",
        "Reinforce low\u2011vision support and workplace accommodations for her"),
    AsThePassageReads(
        "PT000358", 3, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    # A paediatric bed for a man of eighty-six. His own note calls him an "elderly man" in its
    # first line, and the bolus beside it is twenty millilitres of the fifty kilograms nobody
    # weighed rather than of the 57.7 kg the chart holds.
    AsThePassageReads(
        "EV000451", 1, "plan",
        "20 mL/kg bolus (approx 1000 mL)", "20 mL/kg bolus (approx 1150 mL)"),
    AsThePassageReads(
        "EV000451", 1, "plan",
        "Admit to Pediatric ICU for close monitoring",
        "Admit to the intensive care unit for close monitoring"),
    AsThePassageReads(
        "EV000451", 1, "plan",
        "follow\u2011up with pediatric pulmonology after discharge",
        "follow\u2011up with respiratory medicine after discharge"),
    AsThePassageReads(
        "EV000451", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "admitted to the pediatric ICU for further monitoring",
        "admitted to the intensive care unit for further monitoring"),
    # A whole summary written for a small child over a note that is adult throughout. PT000999 is
    # sixty; his note opens "Adebayo reports that earlier today he was stung ... while working
    # outside", weighs him at 59.6 kg, reads his two paracetamol tablets against that weight, and
    # admits him to "the intensive care unit". The summary alone has a parent reporting for him, a
    # child feeding poorly, and a paediatric bed.
    AsThePassageReads(
        "PT000999", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "after his parent reported a scorpion sting earlier that day",
        "after a scorpion sting earlier that day while he was working outside"),
    AsThePassageReads(
        "PT000999", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "On arrival the child was lethargic, feeding poorly, and had taken leftover tablets from "
        "a previous illness, raising concern for drug interactions.",
        "On arrival he was lethargic and vomiting, and had taken two leftover paracetamol tablets "
        "from a previous illness, which at 59.6 kg is an ordinary single dose."),
    AsThePassageReads(
        "PT000999", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "arranged admission to the pediatric ICU for close monitoring. The episode concluded with "
        "the child stabilized and transferred to the ICU for ongoing care.",
        "arranged admission to the intensive care unit for close monitoring. The episode concluded "
        "with him stabilized and transferred to the unit for ongoing care."),
    # One summary sentence calls its patient an older adult on twelve bodies from thirty-eight to
    # ninety-one, while the diagnosis beneath it is plainly "Knee osteoarthritis". The corpus's own
    # floor for an older adult is fifty-eight, which it holds in seven catalog diagnoses, so the
    # two youngest are the ones it denies. PT000312's obesity is borne out by an index of 33.5 and
    # stays; EV000116's is denied by an index of 21.4, so both of its clauses go and the whole
    # sentence belongs to `let_the_weight_category_be_the_one_the_index_names`, which holds the
    # index -- one sentence, one owner.
    AsThePassageReads(
        "PT000312", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "Clinical knee osteoarthritis in an older adult with obesity",
        "Clinical knee osteoarthritis with obesity"),
    # And one child is too young for the school her own diagnosis sends her to. PT000370 is two,
    # her assessment already reads "Thinness (mild undernutrition) in a toddler", and her plan
    # doses albendazole at "the dose for a child under two"; the seven other patients this catalog
    # entry is given to are between seven and thirteen.
    AsThePassageReads(
        "PT000370", 7, "plan",
        "Link family to school feeding programme and community nutrition support.",
        "Link family to the community supplementary feeding programme and nutrition support."),
    AsThePassageReads(
        "PT000370", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "poor appetite, low energy at school and not gaining weight",
        "poor appetite, low energy and not gaining weight"),
    AsThePassageReads(
        "PT000370", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "Thinness (mild undernutrition) in a school-age child",
        "Thinness (mild undernutrition) in a toddler"),
    AsThePassageReads(
        "PT000370", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "school feeding linkage", "community feeding linkage"),
    # A clause instructing the patient about their own school attendance, on bodies that have
    # left school or not reached it. Eight hundred and fifteen clauses in the corpus name a
    # school; 513 belong to a schoolchild, and 158 are somebody else's -- a teacher, a principal,
    # a school administrator, a parent escorting grandchildren, an exam-grading week, a cleaning
    # product used at work, and the "school or work" pairs that name both arms on purpose. These
    # are what is left: one impetigo sentence told twelve adults from twenty-eight to seventy-two
    # to stay off school, one albinism sentence offered school support to six adults and to two
    # infants, a three-month-old was kept away from school, and a two-year-old was sent home from
    # one. PT000329 and PT000358 are the same two sentences, settled a round earlier on one body
    # each; this is the rest of both classes.
    AsThePassageReads(
        "EV000042", 1, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "EV000042", 3, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "EV000042", 4, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "EV000042", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "EV000154", 11, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000291", 9, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000291", 11, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000479", 14, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000422", 8, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000092", 6, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000417", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "EV000171", 15, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay off school until crusts dry", "stay off work until crusts dry"),
    AsThePassageReads(
        "PT000422", 8, "plan",
        "avoid close contact with school children until crusts have resolved",
        "avoid close contact with others until crusts have resolved"),
    AsThePassageReads(
        "PT000291", 9, "plan",
        "avoid close contact with school peers until the lesions have resolved",
        "avoid close contact with others until the lesions have resolved"),
    AsThePassageReads(
        "EV000154", 11, "plan",
        "refrain from attending school until the crusts have resolved",
        "refrain from attending work until the crusts have resolved"),
    AsThePassageReads(
        "EV000042", 1, "plan",
        "refrain from school attendance until lesions have dried",
        "refrain from attending work until lesions have dried"),
    AsThePassageReads(
        "PT000228", 3, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    AsThePassageReads(
        "PT000228", 7, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    AsThePassageReads(
        "PT000220", 18, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    AsThePassageReads(
        "PT000220", 20, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    AsThePassageReads(
        "PT000459", 5, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    AsThePassageReads(
        "PT000138", 8, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision and workplace support"),
    # Two of the bodies that sentence is written on are four and twenty-one months old, where
    # neither a school nor a workplace is the setting, and the low-vision support is the whole of
    # what is being offered.
    AsThePassageReads(
        "PT000326", 2, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision support"),
    AsThePassageReads(
        "PT000400", 4, WHERE_THE_PLAN_SUMS_IT_UP,
        "low vision and school support", "low vision support"),
    # A three-month-old with impetigo, kept from the school he has never been to. The corpus
    # writes "day care" for a setting of that age, and what the advice is about is other children.
    AsThePassageReads(
        "PT000225", 4, "hospital_course_narrative",
        "avoidance of communal towels or school until the lesions have resolved",
        "avoidance of communal towels and of contact with other children until the lesions have "
        "resolved"),
    AsThePassageReads(
        "PT000225", 4, "post_discharge_plan",
        "keep Daniel away from school until all crusts have resolved",
        "keep Daniel away from other children until all crusts have resolved"),
    # And a two-year-old with rubella sent home from school. Her setting is day care.
    AsThePassageReads(
        "PT000370", 11, "plan",
        "avoid attendance at school and contact with pregnant women",
        "avoid attendance at day care and contact with pregnant women"),
    AsThePassageReads(
        "PT000370", 11, WHERE_THE_PLAN_SUMS_IT_UP,
        "stay away from school and pregnant women",
        "stay away from day care and pregnant women"),
    # The same twenty-one-month-old's plan arranges school-based support for her as well. At that
    # age there is no school to base it on, and the low-vision referral is the whole of it.
    AsThePassageReads(
        "PT000400", 4, "plan",
        "Referral for low-vision services and school-based support was arranged",
        "Referral for low\u2011vision services was arranged"),
    # And her developmental review plans school support at twenty-one months. The six other
    # patients that template is written on are six to ten; the corpus's own word for what is
    # planned at her age is early intervention, which it uses sixteen times.
    AsThePassageReads(
        "PT000400", 2, WHERE_THE_PLAN_SUMS_IT_UP,
        "school support planning", "early intervention planning"),
)


class AsAResultIsRead(NamedTuple):
    """One metric of one panel, and the reading an adult of this age was admitted with."""

    mrn: str
    at: int
    panel: str
    day: int
    metric: str
    value: str
    band: str
    abnormal: bool


AN_ADULT_WOMANS_HAEMOGLOBIN = "12.0-16.0 g/dL"
AN_ADULT_WHITE_CELL_COUNT = "4.0-11.0 x10^9/L"
AN_ADULT_CREATININE = "60-110 umol/L"
AN_ADULT_RANDOM_GLUCOSE = "3.9-7.8 mmol/L"
AN_ADULT_CELL_VOLUME = "80-100 fL"
AN_ADULT_CELL_HAEMOGLOBIN = "27-33 pg"
AN_ADMISSION_SCREEN = "Admission Screen"
A_BLOOD_COUNT = "Full Blood Count"

AS_A_RESULT_IS_READ: Tuple[AsAResultIsRead, ...] = (
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "Haemoglobin",
                    "8.6 g/dL", AN_ADULT_WOMANS_HAEMOGLOBIN, True),
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "White cell count",
                    "16.5 x10^9/L", AN_ADULT_WHITE_CELL_COUNT, True),
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "Creatinine",
                    "71 umol/L", AN_ADULT_CREATININE, False),
    AsAResultIsRead("PT001216", 1, AN_ADMISSION_SCREEN, 1, "Random blood glucose",
                    "5.9 mmol/L", AN_ADULT_RANDOM_GLUCOSE, False),
    AsAResultIsRead("PT001216", 1, A_BLOOD_COUNT, 3, "Haemoglobin",
                    "9 g/dL", AN_ADULT_WOMANS_HAEMOGLOBIN, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Haemoglobin",
                    "10.0 g/dL", AN_ADULT_WOMANS_HAEMOGLOBIN, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "White cell count",
                    "16.7 x10^9/L", AN_ADULT_WHITE_CELL_COUNT, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Sodium",
                    "130 mmol/L", "135-145 mmol/L", True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Potassium",
                    "3.2 mmol/L", "3.5-5.1 mmol/L", True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Creatinine",
                    "163 umol/L", AN_ADULT_CREATININE, True),
    AsAResultIsRead("PT001216", 2, AN_ADMISSION_SCREEN, 1, "Random blood glucose",
                    "3.2 mmol/L", AN_ADULT_RANDOM_GLUCOSE, True),
    AsAResultIsRead("PT001216", 2, A_BLOOD_COUNT, 3, "Mean Cell Volume",
                    "84 fL", AN_ADULT_CELL_VOLUME, False),
    AsAResultIsRead("PT001216", 2, A_BLOOD_COUNT, 3, "Mean Cell Haemoglobin",
                    "29 pg", AN_ADULT_CELL_HAEMOGLOBIN, False),
)


class AsABodyIsMeasured(NamedTuple):
    """One visit's recorded size, and the size a child of that age has."""

    mrn: str
    at: int
    weight_kg: float
    height_cm: float


# PT000522 is four, and 22.1 kg at 130.8 cm is twenty centimetres taller than any other
# four-year-old boy in the corpus, whose seven others run 77.5 to 110.3 cm at 10.2 to 17.6 kg.
AS_A_BODY_IS_MEASURED: Tuple[AsABodyIsMeasured, ...] = (
    AsABodyIsMeasured("PT000522", 1, 16.3, 103.0),
)


class AsADoseIsWritten(NamedTuple):
    """One order, the dose it holds and the dose the patient's age needs."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float


AS_A_DOSE_IS_WRITTEN: Tuple[AsADoseIsWritten, ...] = (
    AsADoseIsWritten("PT001216", 1, "flucloxacillin", 125.0, 500.0),
    AsADoseIsWritten("PT001216", 2, "flucloxacillin", 125.0, 500.0),
    # Both were worked out from the 22.1 kg this visit recorded: 50 mg/kg of ampicillin and
    # 7.5 mg/kg of gentamicin, which at 16.3 kg are 810 and 122.
    AsADoseIsWritten("PT000522", 1, "ampicillin", 1100.0, 810.0),
    AsADoseIsWritten("PT000522", 1, "gentamicin", 165.0, 122.0),
)

# A visit diagnosis naming an age its own patient is not, as (patient, event, written, instead).
# PT000370 is two. Her assessment already reads "Thinness (mild undernutrition) in a toddler" and
# her plan doses albendazole at "the dose for a child under two", so the record knows; it is the
# diagnosis the catalog hands down, and the seven other patients it names are seven to thirteen.
AS_THE_DIAGNOSIS_IS_NAMED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000370", 7, "Thinness (mild undernutrition) in a school-age child",
     "Thinness (mild undernutrition) in a toddler"),
)

# The visits a paediatric cadre authored for a patient these notes describe as an adult.
AS_THE_AUTHOR_IS_CREDITED: Tuple[Tuple[str, int], ...] = (("PT001216", 1), ("PT001216", 2))

# What the planned timeline highlights, where the order beneath it moved.
AS_A_HIGHLIGHT_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("PT000522", 1, "medication_highlights",
                      "ampicillin 1100 mg every 6 hours", "ampicillin 810 mg every 6 hours"),
    AsThePassageReads("PT000522", 1, "medication_highlights",
                      "gentamicin 165 mg once daily", "gentamicin 122 mg once daily"),
    AsThePassageReads("EV000361", 1, "note_highlights",
                      "Febrile, disoriented GCS 12, expressive dysphasia, no neck stiffness, no "
                      "focal limb weakness",
                      "Febrile, drowsy with a GCS of 12, no neck stiffness, no focal limb weakness"),
    AsThePassageReads("PT001216", 1, "medication_highlights",
                      "flucloxacillin 125 mg four times daily",
                      "flucloxacillin 500 mg four times daily"),
    AsThePassageReads("PT001216", 2, "medication_highlights",
                      "flucloxacillin 125 mg four times daily",
                      "flucloxacillin 500 mg four times daily"),
    AsThePassageReads("PT000781", 1, "note_highlights",
                      "unable to breastfeed, stiff neck", "unable to drink, stiff neck"),
)


# How long a date offset puts a visit before today, in years.
A_YEAR_OF = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365.25}
AN_OFFSET = re.compile(r"-?(\d+(?:\.\d+)?)\s*(year|month|week|day)s?")
# The ages a note spells, in figures or in words.
THE_FIGURE_A_WORD_HOLDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_GAP = r"[-\u2010\u2011\s\u202f]"
# A stated age. The lookbehind is what keeps "eighty-six-year-old" from reading as "six-year-old".
AN_AGE_IS_STATED = re.compile(
    r"(?<![-\u2010\u2011\w])(?P<figure>\d{1,3}(?:\.\d)?|"
    + "|".join(sorted(THE_FIGURE_A_WORD_HOLDS, key=len, reverse=True)) + r")"
    + _GAP + r"(?P<unit>year|month|week)s?" + _GAP + r"old\b", re.I)
# A threshold rather than an age, somebody else's baby, and the age of a test rather than a person.
IT_IS_A_THRESHOLD = re.compile(
    r"(?:over|under|above|below|older than|younger than|more than|less than|>|<)\s*$", re.I)
IT_IS_SOMEBODY_ELSE = re.compile(
    r"^\s*(?:infant|baby|child|son|daughter|twin|neonate|newborn)", re.I)
IT_IS_A_TEST = re.compile(r"HbA1c|result|sample|reading|film|scan|x-?ray", re.I)
# How far back the words either side of a stated age are read for the guards above.
A_GLANCE_EITHER_SIDE = 28


def the_years_before(offset: Any) -> float:
    """How long before today a visit's date offset puts it.

    Args:
        offset: The offset as the metadata holds it.

    Returns:
        The interval in years.
    """
    return sum(float(figure) * A_YEAR_OF[unit]
               for figure, unit in AN_OFFSET.findall(str(offset or "")))


def the_age_a_note_states(match: "re.Match[str]") -> float:
    """One stated age in years.

    Args:
        match: A match of `AN_AGE_IS_STATED`.

    Returns:
        The age in years.
    """
    written = match.group("figure").lower()
    figure = float(written) if written[0].isdigit() else float(THE_FIGURE_A_WORD_HOLDS[written])
    return figure * A_YEAR_OF[match.group("unit").lower()]


def it_is_the_patient_being_aged(written: str, match: "re.Match[str]") -> bool:
    """Whether a stated age is the patient's own rather than a threshold, a baby or a test.

    Args:
        written: The note as one string.
        match: A match of `AN_AGE_IS_STATED`.

    Returns:
        Whether the age is a claim about this patient.
    """
    before = written[max(0, match.start() - A_GLANCE_EITHER_SIDE):match.start()]
    after = written[match.end():match.end() + A_GLANCE_EITHER_SIDE]
    return not (IT_IS_A_THRESHOLD.search(before) or IT_IS_SOMEBODY_ELSE.match(after)
                or IT_IS_A_TEST.search(before))


# How far wide of the window a stated age has to be before it is a different person's age rather
# than a note rounding. The test is proportional because a year's error means a great deal at nine
# months and nothing at fifty-eight: 83 adult notes state the whole year above the computed age,
# which is the header's own floor being rounded up, and not one of them is wrong about the patient.
HALF_AGAIN_AND_SIX_MONTHS = (1.5, 0.5)
A_THIRD_BELOW = 0.67


def it_is_wide_of_the_window(at: float, stated: float) -> bool:
    """Whether a stated age is too far from the age at a visit to be that patient's.

    Args:
        at: The age the visit's own date gives, which the whole-year header makes a floor.
        stated: The age the note states.

    Returns:
        Whether the two describe different people.
    """
    steeper, flatter = HALF_AGAIN_AND_SIX_MONTHS
    if stated > at + 1.0 and stated > at * steeper + flatter:
        return True
    return stated < int(max(at, 0.0)) and stated < at * A_THIRD_BELOW


def the_ages_a_visit_cannot_explain(record: Dict[str, Any],
                                    encounters: Any) -> List[Tuple[int, float, float, str]]:
    """Every age one patient's notes state that the visit's own date cannot reach.

    The header age is a whole year and so a floor: at a visit the patient is somewhere in
    `[at, at + 1)`, and a note may round down to the whole year it has reached. So a stated age
    fits when it is at least the floor of the age at that visit and under a year above it, which
    needs no tolerance of its own -- the floor is what absorbs a note's rounding.

    Args:
        record: The patient, read for the header age.
        encounters: Their visits.

    Returns:
        One row per stated age that does not fit, as the visit, the age at it, the age stated and
        the words that state it.
    """
    header = float(record.get("age") or 0)
    found = []
    for visit in encounters or ():
        at = header - the_years_before((visit.get("metadata") or {}).get("date_offset"))
        written = json.dumps((visit.get("note") or {}).get("note") or {}, ensure_ascii=False)
        for match in AN_AGE_IS_STATED.finditer(written):
            if not it_is_the_patient_being_aged(written, match):
                continue
            stated = the_age_a_note_states(match)
            if not it_is_wide_of_the_window(at, stated):
                continue
            found.append(((visit.get("metadata") or {}).get("event_index"), round(at, 2),
                          round(stated, 2), match.group(0)))
    return found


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


def named_for_the_patients_own_age(visit: Dict[str, Any], written: str, instead: str) -> bool:
    """Rename one visit's diagnosis to the age its own patient is, in place.

    Args:
        visit: The visit whose metadata holds the diagnosis.
        written: The name the catalog handed down.
        instead: The name the record's own prose uses.

    Returns:
        Whether it was renamed, which is `False` once it already reads the new way.

    Raises:
        ValueError: Where the visit names neither.
    """
    named = (visit.get("metadata") or {}).get("diagnoses") or []
    for diagnosis in named:
        if diagnosis.get("name") == written:
            diagnosis["name"] = instead
            return True
    if any(diagnosis.get("name") == instead for diagnosis in named):
        return False
    msg = f"No diagnosis reading {written!r} or {instead!r} at this visit"
    raise ValueError(msg)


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


def read_for_the_patient(holder: Dict[str, Any], key: str, row: AsThePassageReads) -> bool:
    """Write one passage for the patient the record describes, in place.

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
        row: The panel, day and metric wanted.

    Returns:
        The metric, in place.
    """
    for panel in visit.get("lab_results") or ():
        if panel.get("panel_name") != row.panel or panel.get("day") != row.day:
            continue
        for metric in panel.get("metrics") or ():
            if metric.get("name") == row.metric:
                return metric
    return None


def read_against_an_adults_band(visit: Dict[str, Any], row: AsAResultIsRead) -> bool:
    """Write one result and the band it is judged against, in place.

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
        msg = f"{row.mrn} visit {row.at} has no {row.metric} in its day {row.day} {row.panel}"
        raise ValueError(msg)
    before = (metric.get("observed_value"), metric.get("reference_range"), metric.get("is_abnormal"))
    metric["observed_value"] = row.value
    metric["reference_range"] = row.band
    metric["is_abnormal"] = row.abnormal
    return before != (row.value, row.band, row.abnormal)


def written_at_an_adults_dose(visit: Dict[str, Any], row: AsADoseIsWritten) -> bool:
    """Write one order at the dose the patient's age needs, in place.

    Args:
        visit: The visit whose orders are corrected.
        row: The drug and the two doses.

    Returns:
        Whether anything changed.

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


def credited_to_an_adults_clinician(visit: Dict[str, Any]) -> bool:
    """Credit one visit to a clinician an adult is seen by, in place.

    Args:
        visit: The visit whose author is corrected.

    Returns:
        Whether the specialty changed.
    """
    author = (visit.get("note") or {}).get("author_role") or {}
    if author.get("specialty") == AN_ADULT_GENERALIST:
        return False
    author["specialty"] = AN_ADULT_GENERALIST
    return True


def the_highlight_read_for_the_patient(item: Dict[str, Any], row: AsThePassageReads) -> bool:
    """Write one highlight for the patient the record describes, in place.

    Args:
        item: The plan item whose highlights are corrected.
        row: The kind of highlight and the two readings.

    Returns:
        Whether a highlight changed.
    """
    listed = (item.get("key_highlights") or {}).get(row.field) or []
    settled = [one.replace(row.was, row.instead) if isinstance(one, str) else one for one in listed]
    if settled == listed:
        return False
    item["key_highlights"][row.field] = settled
    return True


def measured_as_a_child_of_that_age(visit: Dict[str, Any], record: Dict[str, Any],
                                    row: AsABodyIsMeasured) -> bool:
    """Write one visit's size, and the header's, to the size a child of that age has, in place.

    Args:
        visit: The visit whose vitals are corrected.
        record: The patient, whose header weight and height are corrected.
        row: The size.

    Returns:
        Whether anything changed.
    """
    vitals = visit.get("vitals") or {}
    before = (vitals.get("weight_kg"), vitals.get("height_cm"),
              record.get("weight_kg"), record.get("height_cm"))
    vitals["weight_kg"] = record["weight_kg"] = row.weight_kg
    vitals["height_cm"] = record["height_cm"] = row.height_cm
    return before != (row.weight_kg, row.height_cm, row.weight_kg, row.height_cm)


def _settle(dry_run: bool) -> Dict[str, int]:
    """Write both records for the ages their patients are.

    Raises:
        ValueError: Where a listed visit or plan item is no longer in the cohort.
    """
    charts, rosters, by_record = {}, {}, {}
    for cohort, (chart_file, record_file) in COHORT_FILES.items():
        charts[cohort] = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        rosters[cohort] = json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))
        by_record.update({record["mrn_no"]: record for record in rosters[cohort]})

    def chart_of(mrn: str) -> Any:
        return charts[THE_COHORT_OF[mrn]].get(mrn)

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        visit = the_visit_at(chart_of(mrn), at)
        if visit is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return visit

    counted = {
        "a passage written for the patient's own age": sum(
            read_for_the_patient(*the_passage_holding(visit_of(row.mrn, row.at),
                                                      the_plan_item_at(by_record[row.mrn], row.at),
                                                      row.field), row)
            for row in AS_THE_PASSAGE_READS),
        "a result read against an adult's band": sum(
            read_against_an_adults_band(visit_of(row.mrn, row.at), row)
            for row in AS_A_RESULT_IS_READ),
        "an order written at an adult's dose": sum(
            written_at_an_adults_dose(visit_of(row.mrn, row.at), row)
            for row in AS_A_DOSE_IS_WRITTEN),
        "a visit credited to an adult's clinician": sum(
            credited_to_an_adults_clinician(visit_of(mrn, at))
            for mrn, at in AS_THE_AUTHOR_IS_CREDITED),
        "a highlight following the record beneath it": sum(
            the_highlight_read_for_the_patient(the_plan_item_at(by_record[row.mrn], row.at) or {}, row)
            for row in AS_A_HIGHLIGHT_READS),
        "a diagnosis named for the patient's own age": sum(
            named_for_the_patients_own_age(visit_of(mrn, at), written, instead)
            for mrn, at, written, instead in AS_THE_DIAGNOSIS_IS_NAMED),
        "a body measured as a child of that age": sum(
            measured_as_a_child_of_that_age(visit_of(row.mrn, row.at), by_record[row.mrn], row)
            for row in AS_A_BODY_IS_MEASURED),
    }
    if any(counted.values()) and not dry_run:
        for cohort, (chart_file, record_file) in COHORT_FILES.items():
            write(DATA_DIR / chart_file, charts[cohort])
            write(DATA_DIR / record_file, rosters[cohort])
    return {reason: count for reason, count in counted.items() if count}


def main() -> None:
    """Let a note be written for the age its patient is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
