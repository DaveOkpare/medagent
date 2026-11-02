"""Correct the places where a record describes somebody other than its own patient.

A header states a condition nobody of that age or sex can have. A note applies a child's standard
to an adult. A toddler's occupation says newborn. A man's occupation is a woman's. A dose is five
times what was meant. Each of these is one record describing a person it is not about, and each is
corrected here against what the rest of that record says.

The headers:

    PT000865    twenty-three, and her background reads "Post-menopausal osteoporosis". Nothing in
                her record mentions a bone at all, and the condition beside it is Graves' disease,
                which causes osteoporosis at any age. It becomes the osteoporosis she can have.
    EV000435    a woman of thirty-eight whose background reads "Benign Prostatic Hyperplasia".
                There is no prostate in her record and no urinary complaint anywhere in it, so the
                line goes rather than being renamed into something the record never mentions.
    PT000820    a man of forty-five whose occupation reads "Homemaker, sells injera part-time",
    EV000366    and a man of thirty-two whose reads "Homemaker, small-scale groundnut farming".
                The trade in each is real and stays; the homemaker in front of it is a template's.
    PT001028    five, three, two and one year old, and all four occupations read "None (newborn)".
    PT001047    The corpus's own words for these ages are "None (pre-school age)",
    PT001215    "None (toddler)" and "None (infant)".
    EV000361
    PT000542    twelve years old, and their headers give each of them a history of prior
    PT000543    pregnancy. Nothing in either record mentions a pregnancy, an obstetric history, a
                child, menarche or contraception; both are schoolgirls living with their parents
                and two siblings, one presenting with a pyelonephritis and one with burns. Seven
                other girls between ten and fourteen read "No current or prior pregnancy", which
                is what these two take.

    PT000824    a marketing executive at a telecom company with no formal education,
    PT000985    a financial analyst with primary education, and
    PT001212    a digital marketing consultant with primary education, and
    PT001040    a graduate trainee at an oil services company with primary education, a low
                income and a low health literacy. Of the forty-six records
    EV000356    whose occupation needs a university or professional qualification, these five are
                the only ones whose education cannot supply it. The occupation is the side that
                moves: it is named nowhere else in any of the four -- not in a note, not in a
                brief -- while the education sits beside a low health literacy the briefs quote,
                a rural address, a shared household phone and a lower-middle income, which
                describe one person consistently. Each takes a trade the corpus already gives to a
                working-age adult with that schooling on that income.

                The reverse is not a fault. A graduate who farms is ordinary underemployment, and
                nine retired bank managers on secondary schooling are an era when that was the
                way up. No tertiary-educated patient in this corpus has a low health literacy, so
                that pairing never needed correcting.

    EV000356    also lives "with roommates, university students", at thirty-two, widowed, with
                primary education, rurally, 13.9 km from the nearest facility and a family elder
                deciding her care. She is the only one of the thirty-two patients in a student
                household who is not a student. The household follows the occupation.

    PT000553    two, two and four years old, whose occupations read "Not applicable (infant)",
    PT000609    "None (infant)" and "Not applicable (infant)". None of the three is an infant,
    PT001301    and each one's own proxy line already states the age.

The notes:

    PT000570    twenty, and her sepsis is assessed against "paediatric sepsis criteria". The
                findings it lists -- fever, tachycardia, lethargy, prolonged capillary refill --
                are sepsis at any age; only the standard was a child's.
    PT000340    a note that calls him an eighteen-month-old. The visit is dated eighteen months
                back, when he was three months, and its own chart weighs him at 6.5 kg with a head
                of 48.5 cm. Two readings against one word.
    PT000064    an infant of five months whose two-month check reads "well since the last check-up
                a year ago". She had not been born a year before it.
    PT000298    twenty-two, on antiretroviral therapy and suppressed by her own background, and
                seven passages across four visits call it "End-stage HIV/AIDS" on a palliative
                regimen. Her record shows no opportunistic illness and no decompensation.
    PT000418    thirty-three, and his admission narrative calls him a man "with sickle cell
                disease (HbSS) and chronic paraplegia". His record's own background is a
                below-knee amputation after a landmine blast, and the visit that treated the stump
                records palpable distal pulses and normal sensation proximal to it. A paraplegia
                is not what he has.

    PT000310    a silicosis whose exposure this corpus already dates to the years before he took
                up riding, and a plan that still counsels him on removal from further silica
                exposure and issues an occupational health report for an employer he does not have.

    EV000321    forty-three, and her assessment says the acute decompensation "in an adult over
                44 years old" mandates excluding delirium, dementia and a cerebrovascular event.
                Forty-four is her own age rounded and not a threshold at all; the age that defines
                a late-onset psychosis, which is her diagnosis, is forty.

    PT001441    twenty-three, 59.1 kg and 171.6 cm by her own chart, and her note is written for
                a child: her mother reports the history, she "remains active and playful", her
                paracetamol is 250 mg at fifteen milligrams a kilogram, and her ceftriaxone
                carries a per-kilogram figure. Her objective findings are the adult's.

The orders:

    PT000820    nebulised ipratropium at 2.5 mg, which is the salbutamol dose beside it. The same
                admission's first order reads 0.5 mg, which is the dose.
    PT000797    tenecteplase at 40 mg, a band above what 63.6 kg is given.
    PT000114    pentamidine for stage-2 trypanosomiasis, which it does not treat.

The antibiotic:

    Nineteen visits treat a urinary infection with nitrofurantoin while their own vitals record a
    fever of 38.5 degrees or more, eleven of them as admissions. Nitrofurantoin concentrates in
    the bladder and does not reach the kidney, so none of these is an infection it can treat; an
    admission gets the intravenous ceftriaxone this corpus gives most often for the same
    infection, and a clinic the daily intramuscular injection.

    The swap alone is not enough twice over. The assessments call these infections "uncomplicated
    cystitis" with "no upper tract involvement", which would leave ceftriaxone treating a bladder
    infection, so the label moves to the fever the chart records. And the same prescription is
    quoted outside the note -- in the nursing observations and in the indication a baseline renal
    test was taken for -- so the correction follows it there.

    Every other mention of the drug in this corpus is left exactly as it stands: a culture's
    sensitivity list, a note explaining why it was not chosen, and the oral step-downs that follow
    a parenteral course, which no ceftriaxone could be substituted into because it has no oral
    form. A first attempt rewrote all of them.

The conversations:

    PT000161    twenty, single and living in a university hostel, and her first conversation
                presents mastitis and breastfeeding complications. Her record holds no birth: its
                one pregnancy is a tubal ectopic that ruptured ten months after this conversation
                and cost her the tube, so there was never a lactation to inflame. It becomes the
                pelvic inflammatory disease her record does account for -- what scars a tube, and
                what that ectopic came of -- which is severe and urgently referred, exactly as
                the segment was already graded.
    PT000298    twenty-two, with hepatitis B, hepatitis C, cirrhosis and HIV, and a neighbour
                asking on her behalf about mastitis and breastfeeding complications. Her record
                holds no birth either, and the question is one whose answer is an urgent referral
                rather than a piece of education, so the fit checks apply to it. It becomes the
                same pelvic inflammatory disease, which an untreated HIV makes likelier and which
                her record can hold. Two of that session's other briefs list the topic they share
                with it by name, so the new name follows them there.

The displacements:

    PT000016    eight Rwandan records saying the family was displaced during the Lord's
    PT000512    Resistance Army conflict. The LRA fought in northern Uganda and across into South
    PT000519    Sudan, the DRC and the Central African Republic, and never in Rwanda. The one
    PT000520    Ugandan record in this corpus carrying the same line is the only one it can
    PT000770    describe, and it keeps it. In these eight the conflict that was not theirs comes
    PT000771    out and the displacement itself stays.
    PT000772
    PT000773

Usage:
    python src/sampling/let_the_record_fit_the_person_it_is_about.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A background diagnosis the patient's own age or sex rules out, and what it should read. An empty
# correction removes the line, for a condition the record mentions nowhere else.
AS_THE_BACKGROUND_READS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "PT000865": (("Post‑menopausal osteoporosis",
                  "Osteoporosis secondary to hyperthyroidism"),),
    "EV000435": (("Benign Prostatic Hyperplasia", ""),),
}

# An occupation that belongs to another age or another person.
AS_THE_OCCUPATION_READS: Dict[str, Tuple[str, str]] = {
    "PT000820": ("Homemaker, sells injera part-time", "Sells injera part-time"),
    "EV000366": ("Homemaker, small-scale groundnut farming", "Small-scale groundnut farmer"),
    "PT001028": ("None (newborn)", "None (pre-school age)"),
    "PT001047": ("None (newborn)", "None (pre-school age)"),
    "PT001215": ("None (newborn)", "None (toddler)"),
    "EV000361": ("None (newborn)", "None (infant)"),
    "PT000553": ("Not applicable (infant)", "None (toddler)"),
    "PT000609": ("None (infant)", "None (toddler)"),
    "PT001301": ("Not applicable (infant)", "None (pre-school age)"),
    "PT000824": ("Marketing executive at a telecom company", "Small shop owner"),
    "PT000985": ("Financial analyst", "Long-distance truck driver"),
    "PT001212": ("Digital marketing consultant", "Petty trader (market stall)"),
    "EV000356": ("Marketing executive at a telecom company", "Small shop owner"),
    "PT001040": ("Graduate trainee at an oil services company", "Domestic worker"),
}

# A pregnancy history the patient's years refuse. The corpus writes a girl of that age's status as
# "No current or prior pregnancy", which is what seven of her peers between ten and fourteen hold.
AS_THE_PREGNANCY_STATUS_READS: Dict[str, Tuple[str, str]] = {
    "PT000542": ("History of prior pregnancy (not currently pregnant or breastfeeding)",
                 "No current or prior pregnancy"),
    "PT000543": ("History of prior pregnancy (not currently pregnant or breastfeeding)",
                 "No current or prior pregnancy"),
}
WHERE_THE_PREGNANCY_STATUS_IS = "pregnancy_status"

# A household naming people the patient does not live among.
AS_THE_HOUSEHOLD_READS: Dict[str, Tuple[str, str]] = {
    "EV000356": ("Lives with roommates, university students",
                 "Lives with family in a shared household"),
}
WHERE_THE_HOUSEHOLD_IS = "household_structure"

# A displacement naming a conflict that never reached the patient's country, and what it reads
# once that conflict comes out of it.
A_CONFLICT_THAT_WAS_NOT_THEIRS = ("Family was previously displaced during the Lord's Resistance "
                                  "Army conflict; resettled")
AS_THE_DISPLACEMENT_READS = "Family was previously displaced during the regional conflict; resettled"
WHOSE_DISPLACEMENT_NAMES_ANOTHER_COUNTRYS_WAR = ("PT000016", "PT000512", "PT000519", "PT000520",
                                                 "PT000770", "PT000771", "PT000772", "PT000773")

# A conversation presenting an illness its patient has no body for. The session, the segment, the
# illness it names and the one their own record accounts for.
#
# Six of these present a severe acute malnutrition the patient's own weight and height refute: a
# sixteen-year-old of 60.3 kg triaged as a life-threatening wasting, three more adolescents and
# children above the median for their age, and a toddler who is stunted at 72.7 cm but carries
# 10.6 kg on it, which is wasting's opposite. Each takes a name from the registry that its own body
# and age admit, checked against `condition_fit_issues` before it is written -- and, for the five
# that are care plans, against the schema's `plan_eligible`, which is what makes a condition one a
# patient lives with week to week. A growth-monitoring check is not, so the stunted toddler's plan
# became the complementary feeding her length and weight actually describe.
#
# Twelve more segments name a wasting the body refutes and are left, because they are Educational
# Inquiries: `integrity_rules._general_question_waivers` waives the fit checks for an adult's
# curiosity question, and an adult may ask about anybody. Three others are about misreading a
# child's malnutrition as a curse, which is not a claim that the patient has it, and kwashiorkor is
# excluded from the weight test altogether -- it is oedematous, so a normal or high weight is how
# it presents.
AS_THE_CONVERSATION_READS: Dict[str, Tuple[Tuple[str, str, str, str], ...]] = {
    "PT000129": (("S-002", "SEG-01", "Severe Acute Malnutrition (SAM)",
                  "Rapid, unintentional weight loss triage"),),
    "PT000016": (("S-016", "SEG-01", "Severe Acute Malnutrition (SAM)",
                  "Growth and nutritional needs in adolescence"),),
    "PT000436": (("S-006", "SEG-01", "Severe Acute Malnutrition (SAM)",
                  "Growth and nutritional needs in adolescence"),),
    "PT000219": (("S-008", "SEG-02", "Severe Acute Malnutrition (SAM)",
                  "Malnutrition risk assessment in a child"),),
    "PT000400": (("S-004", "SEG-01", "Severe Acute Malnutrition (SAM)",
                  "Complementary feeding / weaning guidance"),),
    "PT000403": (("S-005", "SEG-01", "Severe Acute Malnutrition (SAM)",
                  "Malnutrition risk assessment in a child"),),
    "PT000161": (("S-001", "SEG-01", "Mastitis / breastfeeding complications",
                  "Pelvic inflammatory disease"),),
    "PT000298": (("S-005", "SEG-03", "Mastitis / breastfeeding complications",
                  "Pelvic inflammatory disease"),),
}
# How a brief lists the other segments of its own session, which carry the topic's name with them.
AS_A_SHARED_TOPIC_IS_LISTED = "{segment_id} ({condition})"

# A passage describing somebody the visit is not about. The patient, the visit, the field, the
# passage and what it should read.
AS_THE_NOTE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT000064": ((4, "subjective", "has been well since the last check‑up a year ago",
                  "has been well since the newborn check"),),
    "EV000321": ((1, "assessment", "in an adult over 44 years old",
                  "in an adult over 40 years old"),),
    "PT000418": ((6, "hospital_course_narrative",
                  "sickle cell disease (HbSS) and chronic paraplegia",
                  "sickle cell disease (HbSS) and a below‑knee amputation"),),
    "PT000298": ((5, "assessment", "end‑stage HIV/AIDS",
                  "HIV infection on antiretroviral therapy"),
                 (11, "hospital_course_narrative", "End‑stage HIV/AIDS",
                  "HIV infection on antiretroviral therapy"),
                 (11, "hospital_course_narrative", "remains on palliative regimen",
                  "remains virologically suppressed on her regimen"),
                 (17, "assessment", "End‑stage HIV/AIDS – receiving palliative care, stable",
                  "HIV infection on antiretroviral therapy – suppressed, stable"),
                 (17, "plan", "End‑stage HIV/AIDS:",
                  "HIV infection on antiretroviral therapy:"),
                 (17, "plan", "Continue palliative antiretroviral therapy",
                  "Continue antiretroviral therapy"),
                 (18, "assessment", "End‑stage HIV/AIDS – palliative care, currently stable",
                  "HIV infection on antiretroviral therapy – suppressed, currently stable"),
                 (18, "plan", "HIV/AIDS palliative care: continue current regimen",
                  "HIV infection on antiretroviral therapy: continue current regimen")),
    "PT000310": ((14, "plan",
                  "Counsel on immediate removal from further silica exposure; provide "
                  "fit\u2011tested respirator and training.",
                  "Confirm he has had no further silica exposure since his previous "
                  "stone\u2011crushing work, and advise a fit\u2011tested respirator for any "
                  "return to it."),
                 (14, "plan", "Issue occupational health report for employer.",
                  "Issue an occupational health report for his compensation claim.")),
    "PT000340": ((1, "subjective", "her 18‑month‑old son", "her 3‑month‑old son"),),
    "PT000570": ((1, "assessment", "meets paediatric sepsis criteria", "meets sepsis criteria"),),
    "PT001441": ((1, "assessment", "Acute uncomplicated urinary tract infection",
                  "Acute febrile urinary tract infection"),
                 (1, "plan", " (\u22485\u202fmg/kg per dose)", ""),
                 (1, "subjective", "Mother reports that Akosua has had burning discomfort",
                  "Akosua reports burning discomfort"),
                 (1, "subjective", "Child remains active and playful otherwise.",
                  "She remains well in herself otherwise."),
                 (1, "plan", "Paracetamol 250\u202fmg PO PRN for fever or pain (\u224815\u202fmg/kg)",
                  "Paracetamol 1\u202fg PO PRN for fever or pain"),
                 (1, "plan", "Educate mother on the importance",
                  "Educate her on the importance")),
    "EV000043": ((1, "assessment", "consistent with an uncomplicated cystitis",
                  "consistent with a febrile urinary tract infection"),
                 (1, "assessment",
                  "No flank tenderness, making upper\u2011tract involvement unlikely",
                  "No flank tenderness, though the fever keeps upper\u2011tract involvement in "
                  "view")),
    "EV000074": ((3, "assessment",
                  "an uncomplicated lower urinary tract infection (cystitis) of moderate severity",
                  "a febrile urinary tract infection of moderate severity"),
                 (3, "assessment",
                  "makes upper tract involvement unlikely, and the current guideline recommends "
                  "nitrofurantoin as first\u2011line therapy for this presentation",
                  "is reassuring, but the fever places this beyond an agent confined to the "
                  "bladder, and the guideline recommends a parenteral cephalosporin for this "
                  "presentation")),
    "EV000109": ((3, "assessment",
                  "Severe urinary tract infection (cystitis) with initial systemic features",
                  "Severe urinary tract infection with systemic features"),),
    "EV000129": ((1, "assessment", "Uncomplicated cystitis (Urinary Tract Infection, N39",
                  "Febrile urinary tract infection (N39"),
                 (1, "assessment",
                  "Upper tract involvement is unlikely given the absence of flank pain or "
                  "systemic signs",
                  "Flank pain is absent, but the fever keeps upper tract involvement in view")),
    "EV000153": ((7, "assessment", "Moderate uncomplicated cystitis presenting with fever",
                  "Moderate febrile urinary tract infection"),
                 (7, "assessment",
                  "absence of flank tenderness makes upper\u2011tract involvement unlikely",
                  "absence of flank tenderness is reassuring, but the fever keeps upper\u2011tract "
                  "involvement in view")),
    "EV000164": ((21, "assessment", "Moderate, uncomplicated cystitis",
                  "Moderate febrile urinary tract infection"),
                 (21, "assessment",
                  "temperature mildly elevated but no flank pain, consistent with lower urinary "
                  "tract infection",
                  "temperature elevated with no flank pain; at eighty this is treated as a "
                  "febrile urinary tract infection")),
    "EV000190": ((7, "assessment",
                  "an uncomplicated lower urinary tract infection (cystitis) in a "
                  "middle\u2011aged man",
                  "a febrile urinary tract infection in a middle\u2011aged man"),),
    "EV000195": ((1, "assessment",
                  "an uncomplicated lower urinary tract infection (cystitis) of moderate severity",
                  "a febrile urinary tract infection of moderate severity"),
                 (1, "assessment",
                  "the absence of flank pain or systemic features makes upper tract involvement "
                  "unlikely",
                  "the absence of flank pain is reassuring, but the fever keeps upper tract "
                  "involvement in view")),
    "EV000217": ((1, "assessment",
                  "likely cystitis with early upper\u2011tract involvement given initial fever",
                  "with early upper\u2011tract involvement given the initial fever"),),
    "EV000421": ((1, "assessment",
                  "Severe urinary tract infection (cystitis) with initial febrile response",
                  "Severe urinary tract infection with initial febrile response"),),
    "EV000466": ((1, "assessment", "Severe uncomplicated cystitis responding well",
                  "Severe febrile urinary tract infection responding well"),),
}

# An order whose dose or schedule belongs to another drug or another illness. The patient, the
# visit, the drug, and the fields to set.
AS_THE_ORDER_READS: Dict[str, Tuple[Tuple[int, str, Dict[str, Any]], ...]] = {
    # The salbutamol dose beside it; the same admission's first order reads 0.5 mg.
    "PT000820": ((2, "Ipratropium (nebulized)", {"dosage": 0.5}),),
    # Tenecteplase for a myocardial infarction is banded by weight: under sixty kilograms thirty
    # milligrams, sixty to sixty-nine thirty-five, seventy to seventy-nine forty. She is 63.6 kg.
    "PT000797": ((1, "tenecteplase", {"dosage": 35.0}),),
    # Pentamidine for first-stage gambiense trypanosomiasis is four milligrams per kilogram once
    # daily by intramuscular injection for seven days, which at 51 kg is the two hundred milligrams
    # ordered -- but once a day and into muscle, not twice a day into a vein.
    "PT000114": ((1, "pentamidine isethionate",
                  {"frequency": "once daily", "route": "intramuscular"}),),
}

# A urinary infection treated with nitrofurantoin while the patient is febrile or admitted.
# Nitrofurantoin concentrates in urine and reaches no useful level in blood or tissue, so it
# treats cystitis and nothing above it. This corpus's own answer for a febrile urinary infection
# is ceftriaxone, in seventy-eight of the eighty-four it prescribes.
AN_ADMITTED_NOTE = ("Inpatient", "ICU", "Hospital", "Surgical")
A_FEVER_NITROFURANTOIN_CANNOT_REACH = 38.5
A_URINARY_INFECTION = re.compile(r"urinary tract infection|pyelonephritis|cystitis|urosepsis", re.I)
NITROFURANTOIN = re.compile(r"nitrofurantoin", re.I)
# What replaces it, by where the visit was treated. An admission gets the intravenous dose this
# corpus gives most often for the same infection; a clinic gets the single daily intramuscular
# injection, because an outpatient cannot be given a five-day infusion. The orders carry the dose
# in grams, as every other ceftriaxone order in this corpus does.
THE_CEFTRIAXONE_AN_ADMISSION_GIVES = {"drug_name": "ceftriaxone", "dosage": 2.0,
                                      "dosage_unit": "g", "frequency": "once daily",
                                      "route": "intravenous"}
THE_CEFTRIAXONE_A_CLINIC_GIVES = {"drug_name": "ceftriaxone", "dosage": 1.0,
                                  "dosage_unit": "g", "frequency": "once daily",
                                  "route": "intramuscular"}
# The drug as the prose names it, with whatever dose and route follow it.
NITROFURANTOIN_AS_PROSE_NAMES_IT = re.compile(
    r"(?P<swallowed>(?:PO|[Oo]ral)\s+)?"
    r"[Nn]itrofurantoin(?P<dose>\s+\d+(?:\.\d+)?\s*mg)?"
    r"(?:\s+(?:PO|orally|taken orally|by mouth))?"
    r"(?:\s+(?:BID|bid|bd|BD|twice daily|q12h|every 12 hours))?")
# How a nursing note abbreviates the route the replacement is given by.
AS_THE_ROUTE_IS_ABBREVIATED = {"intravenous": "IV", "intramuscular": "IM"}
# The visits where nitrofurantoin was the antibiotic chosen to treat a febrile or admitted urinary
# infection, which is past what an agent confined to the bladder reaches. Every other mention of it
# in this corpus is an oral step-down after a parenteral course, a culture's sensitivity list, or a
# note explaining why it was not chosen -- all of them correct, and none of them touched.
AS_THE_ANTIBIOTIC_IS_CHOSEN: Dict[str, Tuple[int, ...]] = {
    "PT001441": (1,), "EV000043": (1,), "EV000074": (3,), "EV000101": (1,), "EV000109": (3,),
    "EV000114": (9,), "EV000128": (12,), "EV000129": (1,), "EV000135": (7,), "EV000153": (7,),
    "EV000164": (21,), "EV000190": (7,), "EV000195": (1,), "EV000217": (1,), "EV000421": (1,),
    "EV000423": (1,), "EV000425": (1,), "EV000453": (1,), "EV000466": (1,),
}

# The blocks outside the note that name the same prescription. A nursing observation and the
# indication a baseline test was taken for both quote the drug the visit was treated with.
THE_BLOCKS_THAT_QUOTE_THE_ORDER = (("observation_chart", "nursing_note"),
                                   ("lab_results", "indication"))
AS_THE_CEFTRIAXONE_READS = {"intravenous": "ceftriaxone 2 g intravenously once daily",
                            "intramuscular": "ceftriaxone 1 g intramuscularly once daily"}
# A mention of the drug that is not a prescription of it. A culture reports what an organism is
# sensitive to, a plan explains why the drug was not chosen, and a discharge steps down to an oral
# agent after the intravenous course -- and ceftriaxone has no oral form to step down to. Rewriting
# any of those turns "sensitive to nitrofurantoin and ceftriaxone" into one drug named twice.
IT_IS_NOT_A_PRESCRIPTION = re.compile(
    r"sensitiv|susceptib|resistan|allergic|does not reach|cannot reach|step[\s\u2010-\u2015-]?down|"
    r"narrow therapy to|narrowed to|switched to|stepped down to|de[\s\u2010-\u2015-]?escalat|"
    r"discharged (?:home )?on|discharged home with|on discharge|prophylaxis|prescription for", re.I)
# How far a mention's own clause reaches on either side of it. A refusal can precede the drug --
# "switched to nitrofurantoin" -- or follow it -- "nitrofurantoin does not reach the kidney".
A_MENTION_CARRIES_ITS_CLAUSE = 90


def it_treats_more_than_cystitis(encounter: Dict[str, Any]) -> bool:
    """Whether a visit's urinary infection is beyond what nitrofurantoin reaches.

    Args:
        encounter: One EMR encounter.

    Returns:
        `True` where the patient was admitted for it or febrile with it.
    """
    diagnoses = " ".join(str(found.get("name"))
                         for found in encounter["metadata"].get("diagnoses") or ())
    if not A_URINARY_INFECTION.search(diagnoses):
        return False
    temperature = (encounter.get("vitals") or {}).get("Temp_celsius")
    note_type = str((encounter.get("note") or {}).get("note_type") or "")
    return (note_type.startswith(AN_ADMITTED_NOTE)
            or (isinstance(temperature, (int, float))
                and temperature >= A_FEVER_NITROFURANTOIN_CANNOT_REACH))


def the_ceftriaxone_for(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The ceftriaxone order one visit's setting can give.

    Args:
        encounter: One EMR encounter.

    Returns:
        The order to write over the nitrofurantoin.
    """
    note_type = str((encounter.get("note") or {}).get("note_type") or "")
    return (THE_CEFTRIAXONE_AN_ADMISSION_GIVES if note_type.startswith(AN_ADMITTED_NOTE)
            else THE_CEFTRIAXONE_A_CLINIC_GIVES)


def _as_the_order_reads(found: "re.Match[str]", giving: Dict[str, Any]) -> str:
    """One mention of nitrofurantoin as the order that replaces it.

    A mention carrying a dose is replaced by the whole order, a bare one by the drug's name alone,
    and a mention the prose has already called oral keeps a route marker -- the new one.

    Args:
        found: The match over the prose.
        giving: The order replacing it.

    Returns:
        What to write in its place.
    """
    if found.group("dose"):
        return AS_THE_CEFTRIAXONE_READS[giving["route"]]
    if found.group("swallowed"):
        return f"{AS_THE_ROUTE_IS_ABBREVIATED[giving['route']]} {giving['drug_name']}"
    return giving["drug_name"]


def _the_quotations_corrected(encounter: Dict[str, Any], giving: Dict[str, Any]) -> int:
    """One visit's nursing notes and lab indications renamed to the order it was given.

    Args:
        encounter: The encounter, corrected in place.
        giving: The order replacing the nitrofurantoin.

    Returns:
        How many entries changed.
    """
    changed = 0
    for block, field in THE_BLOCKS_THAT_QUOTE_THE_ORDER:
        for entry in encounter.get(block) or ():
            quoted = entry.get(field)
            if not isinstance(quoted, str) or not NITROFURANTOIN.search(quoted):
                continue
            written = _the_prescriptions_renamed(quoted, giving)
            if written != quoted:
                entry[field] = written
                changed += 1
    return changed


def the_antibiotic_corrected(record: Tuple[str, Dict[str, Any]], tally: Counter) -> int:
    """One visit's nitrofurantoin replaced by an antibiotic that reaches the infection.

    Args:
        record: The patient's number and the encounter, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    mrn, encounter = record
    if encounter["metadata"]["event_index"] not in AS_THE_ANTIBIOTIC_IS_CHOSEN.get(mrn, ()):
        return 0
    if not it_treats_more_than_cystitis(encounter):
        msg = f"{mrn} no longer records a urinary infection past cystitis"
        raise ValueError(msg)
    giving = the_ceftriaxone_for(encounter)
    changed = 0
    for order in encounter.get("medications") or ():
        if not NITROFURANTOIN.search(str(order.get("drug_name"))):
            continue
        order.update(giving)
        tally["nitrofurantoin ordered for an infection it cannot reach"] += 1
        changed += 1
    body = (encounter.get("note") or {}).get("note") or {}
    for field, text in body.items():
        if not isinstance(text, str) or not NITROFURANTOIN.search(text):
            continue
        written = _the_prescriptions_renamed(text, giving)
        if written == text:
            continue
        body[field] = written
        tally["a passage prescribing the antibiotic that was changed"] += 1
        changed += 1
    quoted = _the_quotations_corrected(encounter, giving)
    if quoted:
        tally["an observation or indication quoting the antibiotic"] += quoted
    return changed + quoted


def _the_prescriptions_renamed(text: str, giving: Dict[str, Any]) -> str:
    """One field with every prescription of nitrofurantoin renamed and nothing else touched.

    A mention carrying a dose is replaced by the whole order; a bare mention by the drug's name
    alone, so "Nitrofurantoin course" does not become a dose with a course after it.

    Args:
        text: The field as the note holds it.
        giving: The order replacing it.

    Returns:
        The field.
    """
    written: List[str] = []
    standing = 0
    for found in NITROFURANTOIN_AS_PROSE_NAMES_IT.finditer(text):
        clause = text[max(0, found.start() - A_MENTION_CARRIES_ITS_CLAUSE):
                      found.end() + A_MENTION_CARRIES_ITS_CLAUSE]
        if IT_IS_NOT_A_PRESCRIPTION.search(clause):
            continue
        written.append(text[standing:found.start()] + _as_the_order_reads(found, giving))
        standing = found.end()
    return "".join(written) + text[standing:]


def the_background_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """One patient's background list with the diagnoses their own age or sex rules out settled.

    Args:
        patient: The patient record, corrected in place.
        tally: What was corrected.

    Returns:
        How many lines changed.
    """
    changed = 0
    for was, instead in AS_THE_BACKGROUND_READS.get(patient["mrn_no"], ()):
        conditions = patient["medical_conditions"]
        if was not in conditions:
            continue
        if instead:
            conditions[conditions.index(was)] = instead
            tally["a background diagnosis its patient's age or sex rules out"] += 1
        else:
            conditions.remove(was)
            tally["a background diagnosis the record mentions nowhere else"] += 1
        changed += 1
    return changed


def the_occupation_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """One patient's occupation, where it belongs to another age or another person.

    Args:
        patient: The patient record, corrected in place.
        tally: What was corrected.

    Returns:
        1 where the occupation changed.
    """
    written = AS_THE_OCCUPATION_READS.get(patient["mrn_no"])
    if not written or patient.get("occupation") != written[0]:
        return 0
    patient["occupation"] = written[1]
    tally["an occupation belonging to another age or another person"] += 1
    return 1


def the_pregnancy_status_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """One patient's pregnancy history, where their own years refuse it.

    Args:
        patient: The patient record, corrected in place.
        tally: What was corrected.

    Returns:
        1 where the status changed.
    """
    written = AS_THE_PREGNANCY_STATUS_READS.get(patient["mrn_no"])
    if not written or patient.get(WHERE_THE_PREGNANCY_STATUS_IS) != written[0]:
        return 0
    patient[WHERE_THE_PREGNANCY_STATUS_IS] = written[1]
    tally["a pregnancy history the patient's years refuse"] += 1
    return 1


def the_household_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """One patient's household, where it names people they do not live among.

    Args:
        patient: The patient record, corrected in place.
        tally: What was corrected.

    Returns:
        1 where the household changed.
    """
    written = AS_THE_HOUSEHOLD_READS.get(patient["mrn_no"])
    block = patient.get("sociocultural") or {}
    if not written or block.get(WHERE_THE_HOUSEHOLD_IS) != written[0]:
        return 0
    block[WHERE_THE_HOUSEHOLD_IS] = written[1]
    tally["a household naming people the patient does not live among"] += 1
    return 1


def the_passages_corrected(record: Tuple[str, List[Dict[str, Any]]], tally: Counter) -> int:
    """One patient's notes with every passage about somebody else settled, in place.

    Args:
        record: The patient's number and their visits, corrected in place.
        tally: What was corrected.

    Returns:
        How many passages changed.
    """
    mrn, encounters = record
    changed = 0
    for encounter in encounters:
        event = encounter["metadata"]["event_index"]
        body = (encounter.get("note") or {}).get("note") or {}
        for at_event, field, was, instead in AS_THE_NOTE_READS.get(mrn, ()):
            if at_event != event or not isinstance(body.get(field), str):
                continue
            if was in body[field]:
                body[field] = body[field].replace(was, instead)
                tally["a passage describing somebody the visit is not about"] += 1
                changed += 1
        for at_event, drug, fields in AS_THE_ORDER_READS.get(mrn, ()):
            if at_event != event:
                continue
            for order in encounter.get("medications") or ():
                if order.get("drug_name") != drug:
                    continue
                if all(order.get(field) == value for field, value in fields.items()):
                    continue
                order.update(fields)
                tally["an order whose dose or schedule was another's"] += 1
                changed += 1
        changed += the_antibiotic_corrected((mrn, encounter), tally)
    return changed


def the_displacement_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """Take another country's war out of one patient's displacement, in place.

    Args:
        patient: The patient's header.
        tally: What was corrected, updated in place.

    Returns:
        How many headers were corrected.
    """
    if patient["mrn_no"] not in WHOSE_DISPLACEMENT_NAMES_ANOTHER_COUNTRYS_WAR:
        return 0
    sociocultural = patient.get("sociocultural") or {}
    if sociocultural.get("displacement_status") != A_CONFLICT_THAT_WAS_NOT_THEIRS:
        return 0
    sociocultural["displacement_status"] = AS_THE_DISPLACEMENT_READS
    tally["a displacement naming a war that never reached the country"] += 1
    return 1


def _the_segment(conversations: Dict[str, Any], session_id: str, segment_id: str) -> Any:
    """One segment of one patient's conversations, or `None` where it is no longer on file."""
    for session in conversations.get("sessions") or []:
        if str(session.get("session_id")) != session_id:
            continue
        for segment in session.get("segments") or []:
            if str(segment.get("segment_id")) == segment_id:
                return segment
    return None


def the_conversation_corrected(record: Tuple[str, Dict[str, Any]], tally: Counter) -> int:
    """Re-point the conversations presenting an illness their patient has no body for.

    Args:
        record: One patient's medical record number and their conversations.
        tally: What was corrected, updated in place.

    Returns:
        How many segments were corrected.

    Raises:
        ValueError: Where a listed segment no longer presents the illness it is listed under.
    """
    mrn, conversations = record
    corrected = 0
    for session_id, segment_id, held, wanted in AS_THE_CONVERSATION_READS.get(mrn, ()):
        segment = _the_segment(conversations, session_id, segment_id)
        if segment is None or segment["specific_condition_name"] == wanted:
            continue
        if segment["specific_condition_name"] != held:
            msg = f"{mrn} {session_id}/{segment_id} no longer presents {held!r}"
            raise ValueError(msg)
        segment["specific_condition_name"] = wanted
        segment["details"] = str(segment["details"]).replace(held, wanted)
        corrected += 1 + _the_shared_topic_renamed(conversations, (session_id, segment_id),
                                                   (held, wanted))
        tally["a conversation presenting an illness the patient has no body for"] += 1
    return corrected


def _the_shared_topic_renamed(conversations: Dict[str, Any], named: Tuple[str, str],
                              correction: Tuple[str, str]) -> int:
    """Rename a re-pointed conversation where its session's other briefs list it, in place.

    Args:
        conversations: The patient's conversations.
        named: The session and segment that were re-pointed.
        correction: The name the briefs list it under, and the one to use.

    Returns:
        How many briefs were corrected.
    """
    session_id, segment_id = named
    held, wanted = correction
    was = AS_A_SHARED_TOPIC_IS_LISTED.format(segment_id=segment_id, condition=held)
    instead = AS_A_SHARED_TOPIC_IS_LISTED.format(segment_id=segment_id, condition=wanted)
    corrected = 0
    for session in conversations.get("sessions") or []:
        if str(session.get("session_id")) != session_id:
            continue
        for brief in session.get("segments") or []:
            if was in str(brief.get("details") or ""):
                brief["details"] = str(brief["details"]).replace(was, instead)
                corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file, seed_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    headers = sum(the_background_corrected(patient, tally)
                  + the_occupation_corrected(patient, tally)
                  + the_household_corrected(patient, tally)
                  + the_pregnancy_status_corrected(patient, tally)
                  + the_displacement_corrected(patient, tally) for patient in roster)
    passages = sum(the_passages_corrected(record, tally) for record in emr.items())
    conversations = sum(the_conversation_corrected(record, tally) for record in seeds.items())
    if not dry_run:
        if headers:
            write(DATA_DIR / patient_file, roster)
        if passages:
            write(DATA_DIR / emr_file, emr)
        if conversations:
            write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
