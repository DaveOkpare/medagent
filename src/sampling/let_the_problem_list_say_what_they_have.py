"""
Puts each problem list right, and then derives the two fields that summarise it.

Three things.

Five patients carry both asthma and chronic obstructive pulmonary disease as separate entries, at
thirty-seven, thirty-nine, forty-two, fifty and eighty-two. Two obstructive airway diseases listed
side by side is not two diseases; it is the one the clinic actually sees in these countries, where
a lifetime of cooking on a wood fire gives a woman in her thirties fixed airflow obstruction on top
of the asthma she grew up with. That has a name -- asthma-COPD overlap -- and one entry carrying it
says what two entries were failing to say. It also still answers to both families the verifier
knows, so the exacerbation visits coded under either name stay supported.

Fourteen entries on chronic lists are not conditions at all but questions somebody asked: "Breast
cancer / breast lump evaluation", "Colorectal cancer symptom/screening query", "Circumcision-related
query (medical or cultural)". A question belongs to the visit that asked it, not to the list of what
the patient carries for life. So each is read against what the encounters actually found. Seven
found nothing -- a triple assessment of a lump, an evaluation of lower gastrointestinal symptoms --
and come off the list. Two found a mass still under investigation and are named as that. One found
an invasive ductal carcinoma and is named as breast cancer.

Then the two summary fields. The schema says outright that the comorbidity burden is "how much
background chronic disease the patient carries" and that the complexity tier is derived from it and
not sampled -- and both had drifted: two hundred and fifty-three main patients and forty-four eval
had a burden the list contradicts, eighty-six of them saying no known chronic conditions beside a
list that holds one. So both are computed, from the list and from the schema's own function.

What "complex multi-system" counts is systems, which is the point of the words. Hypertension, type
2 diabetes, dyslipidaemia and obesity are four entries and one syndrome; a patient carrying them is
multimorbid, not multi-system, and calling them complex on a count of four would be the same error
as splitting the syndrome up. So the burden is none, single, multimorbid or complex-multi-system
according to whether the list reaches into none, one, two, or three or more independent systems.

Four lists carry a Down syndrome their records show nothing of. Five other records carry it and
every one of them carries its adult correlates -- the trisomy named, a hypothyroidism, a dementia,
and in two cases a sheltered workshop and a supported-employment job. In these four the words
appear nowhere outside the list itself, no conversation is about it, and the lives are a
mechanic's, a boda-boda rider's and two sales representatives'. The entry comes off, and the
burden and the tier follow it.

Thirteen lists leave off an illness the chart follows for life. Four infants and toddlers and two
older children have a visit for a ventricular septal defect -- reported, measured, and treated with
furosemide -- beside a problem list that is empty and a burden saying no known chronic conditions.
Five children have a diagnosed global developmental delay, graded for severity and followed across
two visits in two of them, and the same empty list. Two patients admitted in ketoacidosis, at
twenty-four and at thirty-two, are recorded as carrying "Diabetes mellitus", which is the one thing
their own notes are precise about: both code the admission E10.1, the type 1 code.

Seven more lists are silent about something the rest of the record is not. Three say nothing about
an HIV infection whose antiretrovirals the notes discuss at eleven visits between them, two of the
three on a serology that came back reactive twice. Two say nothing about an asthma that one note
states is on the problem list and another dates a severe exacerbation of. One says nothing about the
hypertension the visit answers with amlodipine or the dyslipidaemia it answers with a statin, both
measured that morning. One says nothing about the obesity its own narrative weighs twice.

Fifteen more lists are silent about an illness their own notes assert as the patient's own, and
in most of them nothing noticed because the family it belongs to -- inflammatory bowel disease,
atrial fibrillation, chronic pancreatitis, a depression -- is not one the chronic-list check
follows, and in the rest because the record names the illness only in prose and that check reads
diagnoses. Eleven carry it too deeply to cut: an ulcerative colitis diagnosed at two admissions, a
nasopharyngeal carcinoma a background paragraph calls prior, an epilepsy thirty-nine sentences call
stable on treatment, two infections on antiretroviral therapy. Each goes on its list. The other
four assert an illness once and nowhere else -- a diabetes and an atrial fibrillation called
"currently managed" by a depression review that orders neither, an atrial fibrillation in the same
breath as a regular rhythm, two chronic pancreatitides in records that have no pancreas in them --
and there the sentence is what is wrong, so the clause comes out.

One list says the opposite thing. Its single entry is "Obesity (BMI = 34 kg/m2)" and the only
admission it has weighed her at 63.1 kilograms and 173.5 centimetres, which is a body mass index of
21. The measurement stands and the entry goes.

A congenital defect and a developmental delay are carried from birth, a diabetes has a type, and a
disease the record treats is one the patient has, so each goes on the list it was missing from, and
the burden and the tier follow from the list as they already do.

Left alone: a seventy-four-year-old whose note calls his ketoacidosis new-onset type 1 diabetes
beside a problem list carrying type 2. Both cannot be true, and which one the record means is not
settled by the list -- the visit is filed under type 1 and his other visits under type 2 -- so it
is reported rather than guessed at.

A list also names each condition once. The patient dispersal builds a new problem list out of
what the moved visits recorded beside the illness, and a visit coding "Epilepsy with seizure
cluster" beside a standing epilepsy put both on the list, which is one disease written twice.

Usage:
    python src/sampling/let_the_problem_list_say_what_they_have.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier
from sampling.let_one_life_carry_one_illness_at_a_time import one_entry_each, the_systems_in

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# --- two obstructive airway diseases listed as two diseases
ASTHMA = re.compile(r"\basthma", re.I)
COPD = re.compile(r"chronic obstructive|\bCOPD\b", re.I)
THE_OVERLAP = "Asthma-COPD overlap"

# --- a question somebody asked, listed as something they carry
A_QUESTION_NOT_A_CONDITION = re.compile(r"\bquery\b|\bevaluation\b|screening", re.I)
# What the encounters found, read one patient at a time. An empty string takes the entry off the
# list; anything else renames it to what was found.
WHAT_THE_ENCOUNTERS_FOUND: Dict[str, str] = {
    # An invasive ductal carcinoma, confirmed and graded.
    "PT000112": "Breast cancer",
    # A mass still suspicious, which is what the visits say and no more.
    "PT000136": "Breast mass suspicious for carcinoma",
    "PT000462": "Breast mass suspicious for carcinoma",
    # A triple assessment of a lump that found nothing, and evaluations of bowel symptoms that
    # found nothing. A completed investigation with a negative result is not a chronic condition.
    "PT000035": "", "PT000167": "", "PT000348": "", "EV000237": "",
    "PT000028": "", "PT000143": "", "PT000373": "", "PT000378": "", "PT000449": "",
    # Two conversation topics filed as diseases, with no encounter behind either.
    "PT000671": "",
}

# A visit says which problem-list entry it belongs to, in its own metadata and again in the plan,
# and both carry the same question wording. Where the entry has come off the list the visit belongs
# to no chronic condition at all, which is what those two fields then say; where the evaluation
# found the cancer, both name the cancer.
A_QUESTION_AS_A_LINK = frozenset({
    "Breast cancer / breast lump evaluation",
    "Colorectal cancer symptom/screening query",
    "Circumcision-related query (medical or cultural)",
    "Severe headache triage (red-flag screening)",
})
THE_CANCER_WAS_FOUND = ("PT000112",)

# --- a chronic illness the record carries, left off the list that should carry it
# What each of these records holds and does not list. A congenital defect and a childhood
# developmental delay are background by definition: they are what the patient carries between
# visits, which is what this field holds. The rest are conditions the record evidences some other
# way -- a reactive serology, a lipid panel, a drug the visit itself orders, or a note that says
# outright that the problem list holds the illness -- while the list stays silent.
A_CHRONIC_ILLNESS_THE_RECORD_CARRIES: Dict[str, Tuple[str, ...]] = {
    # A chronic hepatitis C diagnosed at one visit and treated at the next, on a problem list
    # that carries only his inflammatory bowel disease.
    "PT000273": ("Chronic Hepatitis C",),
    # An attention-deficit/hyperactivity disorder assessed, graded for severity and coded at
    # the first visit, on a list that carries only the anxiety diagnosed three years later.
    "EV000095": ("Attention-Deficit/Hyperactivity Disorder",),
    # A mixed dementia diagnosed at the only visit in her record, on a problem list that
    # carries nothing at all and a tier that calls her a simple acute case at seventy-eight.
    "PT001308": ("Mixed dementia (Alzheimer's and vascular)",),
    # A manic episode admitted and treated, on a chart that never lists the illness.
    "PT000406": ("Bipolar Disorder",),
    # A schizophrenia diagnosed at the first visit and treated with risperidone at both, on a
    # problem list that carries nothing at all.
    "PT001435": ("Schizophrenia",),
    # A ventricular septal defect, reported and measured and treated with furosemide.
    "PT000064": ("Congenital heart disease",),
    "PT000160": ("Congenital heart disease",),
    "PT000225": ("Congenital heart disease",),
    "PT000241": ("Congenital heart disease",),
    "PT000337": ("Congenital heart disease",),
    "PT000369": ("Congenital heart disease",),
    # A global developmental delay, graded for severity and followed across the chart.
    "PT000207": ("Developmental delay",),
    "PT000221": ("Developmental delay",),
    "PT000361": ("Developmental delay",),
    "PT000408": ("Developmental delay",),
    "PT000455": ("Developmental delay",),
    # Three records whose notes say the patient takes antiretrovirals: one that names the infection
    # in a history, an assessment and a plan across two visits, and two whose own serology came
    # back reactive twice.
    "PT000037": ("HIV/AIDS (on Antiretroviral Therapy)",),
    "EV000001": ("HIV/AIDS (on Antiretroviral Therapy)",),
    "EV000131": ("HIV/AIDS (on Antiretroviral Therapy)",),
    # A note that says in as many words that asthma is on the problem list, beside an empty one;
    # and a background paragraph naming chronic asthma beside a severe exacerbation eleven months
    # earlier that the same note dates.
    "PT000585": ("Asthma",),
    "EV000023": ("Asthma",),
    # A blood pressure of 142/92 answered with the amlodipine this visit orders, and a lipid panel
    # reporting an LDL of 5.6 answered with the statin it prescribes on discharge.
    "PT000714": ("Hypertension", "Dyslipidemia"),
    # Ninety-two kilograms at 164 cm, which the narrative calls obesity and weighs twice.
    "PT000716": ("Obesity",),
    # A rheumatoid arthritis diagnosed three months before the current sitting and then managed
    # long-term in a conversation of his own, on an empty list that calls him free of background
    # illness at twenty-seven.
    "PT000094": ("Rheumatoid Arthritis",),
    # A rheumatoid arthritis at one visit and a lupus flare with multi-organ involvement at the
    # last, both of them hers to discuss, on the same empty list. Two connective-tissue diseases
    # reach into one system, so the burden stays single.
    "PT000106": ("Rheumatoid Arthritis", "Systemic Lupus Erythematosus"),
    # A late-onset psychotic disorder diagnosed two months before the current sitting and the
    # subject of two conversations of his own, on a list that holds only the hypertension and the
    # diabetes -- which is why his burden counted one system and should count two.
    "EV000322": ("Late-onset psychotic disorder",),
    # A Guillain-Barre syndrome her only note calls "superimposed on her pre-existing
    # post-poliomyelitis residual paralysis", on an empty list beside a flag saying she is
    # disabled. The paralysis is what the flag is about.
    "PT000831": ("Post-polio syndrome / residual paralysis",),
    # A crescendo transient ischaemic attack whose assessment names "hypertensive urgency" and
    # whose orders are aspirin, clopidogrel, atorvastatin and amlodipine, on a list that holds
    # nothing. The hypertension the assessment names goes on it. The dyslipidaemia the same
    # sentence calls a "markedly abnormal lipid profile" does not: no encounter codes it, and the
    # viewer reads a listed condition no encounter shows as a finding of its own.
    "EV000191": ("Hypertension",),
    # A second unprovoked seizure four days after the first, which is the pair that establishes
    # epilepsy, on a list that holds only the paraplegia. Her own department evaluated the first.
    "PT000137": ("Epilepsy",),
    # The same pair a month apart, on a list of six conditions that does not hold it.
    "EV000065": ("Epilepsy",),
    # One visit, whose own numbered assessment carries an epilepsy "well-controlled on current
    # anti-seizure medication", an HIV infection "on antiretroviral therapy, virologically
    # suppressed" and a chronic kidney disease at "stage 2, stable renal parameters", beside a
    # list that holds only the knee osteoarthritis the visit is for.
    "PT000684": ("Osteoarthritis", "Epilepsy", "HIV/AIDS (on Antiretroviral Therapy)",
                 "Chronic Kidney Disease"),
    # Fifteen more lists are silent about an illness their notes assert as the patient's own.
    # These eleven carry it too deeply to cut: the illness is examined, reasoned from, or dated,
    # and in most of them the chronic-list check never saw it because the family it belongs to --
    # inflammatory bowel disease, atrial fibrillation, chronic pancreatitis, a depression -- is
    # not one the viewer follows, and in the rest because the record names it only in prose.
    #
    # An acute severe ulcerative colitis diagnosed at two admissions, carried as the linked
    # condition of both, and the subject of ten timeline sentences and twenty in her sessions.
    "PT000008": ("Inflammatory Bowel Disease",),
    # A wheeze at four visits that one note calls "consistent with known asthma".
    "PT000035": ("Asthma",),
    # A background paragraph repeated at seven visits names both, and the carcinoma is "prior" at
    # the last of them, which is the record following a cancer rather than mentioning one.
    "PT000203": ("Asthma", "Nasopharyngeal carcinoma"),
    # Twenty records whose notes name a chronic illness their list omits, found by reading every
    # "known X" and "background of X" clause against the corpus's own vocabulary of problem-list
    # entries. Each is kept here rather than struck from the note because the record means it: the
    # illness is asserted across two or more visits, or a drug on the chart treats it and nothing
    # else explains that drug. An aetiology is not an entry -- PT000074, PT000140 and PT000203 name
    # a hepatitis as the cause of a cirrhosis their lists already carry, and those stay as prose.
    # Nor is a name the list already holds in another form: EV000062 and EV000155 carry "Peptic
    # Ulcer Disease" where the note says chronic, PT000720 carries "Asthma-COPD overlap" which is
    # the obstruction, PT000124 and PT000448 carry an amputation the note calls lower-limb, and
    # PT000325's is above-knee. Five more that a substring test alone called omissions.
    "EV000099": ("Chronic Lower Back Pain",),
    "EV000185": ("Hypertension",),
    "EV000381": ("Hypertension",),
    "PT000032": ("Generalized Anxiety Disorder",),
    "PT000084": ("Chronic Peptic Ulcer Disease",),
    "PT000117": ("Colorectal cancer",),
    "PT000163": ("Oral cancer, tobacco-related",),
    "PT000169": ("Prostate cancer",),
    "PT000282": ("Recurrent Depressive Disorder",),
    "PT000342": ("Liver cirrhosis / chronic liver disease",),
    "PT000354": ("Nasopharyngeal carcinoma",),
    "PT000371": ("Hypothyroidism",),
    "PT000381": ("Hypertension",),
    "PT000389": ("Breast cancer",),
    "PT000434": ("Cardiomyopathy",),
    # A tenofovir on the chart and a list carrying only his back pain. The cirrhosis and the
    # diabetes are named beside the hepatitis in the same sentence.
    "PT000734": ("Chronic Hepatitis B", "Type 2 Diabetes Mellitus",
                 "Liver cirrhosis / chronic liver disease"),
    "PT001259": ("Peptic Ulcer Disease",),
    # One visit, and its objective records "paraplegia from chronic spinal cord injury noted but
    # no new deficits". An examination finding is evidence where a background list is not.
    "EV000383": ("Spinal cord injury",),
    # Eleven mentions across seven visits, opening with "known COPD and chronic hepatitis
    # B-related cirrhosis" -- the cirrhosis is listed and the obstruction beside it is not.
    "PT000495": ("Chronic Obstructive Pulmonary Disease (COPD)",),
    # One visit each, both opening on an infection "on antiretroviral therapy", on empty lists.
    "PT000634": ("HIV/AIDS (on Antiretroviral Therapy)",),
    "EV000372": ("HIV/AIDS (on Antiretroviral Therapy)",),
    # An irregularly irregular pulse at two visits, which is the examination finding the rhythm.
    "PT000706": ("Atrial Fibrillation",),
    # "Known hypertension, currently untreated" at the first of three visits that each say so.
    "PT000729": ("Hypertension",),
    # Thirty-nine mentions across twelve visits: "on treatment", "stable on current antiepileptic
    # regimen", and a carbamazepine named in a plan, beside a list of four that leaves it off.
    "EV000148": ("Epilepsy, on treatment",),
    # Twenty-four mentions of the obstruction and eighteen of the depression across nine visits.
    "EV000160": ("Chronic Obstructive Pulmonary Disease (COPD)", "Major Depressive Disorder"),
    # His only visit examines the obstruction, rules a beta-blocker out on it, and examines the
    # vitiligo patches. The major depressive disorder in the same sentence does not go on: it is
    # named once, in a list of chronic conditions borrowed whole from another record, and his
    # own notes say nothing else of it, so the word comes out of that list instead.
    "EV000385": ("Chronic Obstructive Pulmonary Disease (COPD)", "Vitiligo"),
}

# An entry the record's own measurements deny, as (record number, the entry to take off). The one
# here reads "Obesity (BMI = 34 kg/m2)" beside an admission that weighed her at 63.1 kilograms and
# 173.5 centimetres, which is a body mass index of 21.
AN_ENTRY_THE_MEASUREMENTS_DENY: Dict[str, str] = {
    "PT001197": "Obesity (BMI\u202f\u2248\u202f34\u202fkg/m\u00b2)",
    # Down syndrome on four records that show nothing of it. Five other records carry it and all
    # five carry its adult correlates -- the trisomy named, a hypothyroidism, a dementia, and for
    # two of them a sheltered workshop and a supported-employment job. These four carry none: the
    # words appear nowhere in their charts or their conversations, no segment is about it, and
    # their work is a mechanic's, a boda-boda rider's and two sales representatives'. One is
    # twenty-three, lists nothing else, and her only visit is an obstructed labour.
    "PT000791": "Down syndrome",
    "PT001255": "Down syndrome",
    "PT001256": "Down syndrome",
    "PT001257": "Down syndrome",
}

# An entry the record itself is more precise about, as (what the list says, what the record says).
A_NAME_THE_RECORD_MAKES_PRECISE: Dict[str, Tuple[str, str]] = {
    # Admitted in ketoacidosis at twenty-four and at thirty-two; both notes code it E10.1, which
    # is the type 1 code, and the first names the type in as many words.
    "PT000546": ("Diabetes mellitus", "Type 1 Diabetes Mellitus"),
    # A list that says only "Advanced cancer, palliative phase" beside a note naming the tumour.
    "PT001179": ("Advanced cancer, palliative phase", "Nasopharyngeal carcinoma"),
    "EV000366": ("Diabetes mellitus", "Type 1 Diabetes Mellitus"),
    # A dyslipidaemia on a two-year-old's list reads as an adult condition misfiled, and twice a
    # reviewer has read it that way. It is not misfiled: twelve of his visits name it, his mother
    # is counselled on a low-cholesterol diet and a fasting lipid profile is planned, and visit 17
    # names the form -- "familial hypercholesterolaemia", the one dyslipidaemia that does present
    # in infancy and is screened for then. The list takes the name his own note gives it.
    "PT000189": ("Dyslipidemia", "Familial hypercholesterolaemia"),
}

# --- the two fields that summarise the list
THE_BURDEN_FOR_SYSTEMS = ((0, ComorbidityBurden.NONE), (1, ComorbidityBurden.SINGLE),
                          (2, ComorbidityBurden.MULTIPLE))
A_COMPLEX_BURDEN_REACHES = 3
# A patient's tier summarises what they carry, not what one visit was about, so it is derived
# against the standing condition rather than against an acute presentation.
AS_A_STANDING_CONDITION = AcuityLevel.CHRONIC_STABLE


def the_overlap_named(conditions: Sequence[str]) -> List[str]:
    """One problem list with two obstructive airway diseases named as the one they are.

    Args:
        conditions: The patient's problem list.

    Returns:
        The list, with asthma and COPD replaced by the overlap where both are on it.
    """
    listed = [str(condition) for condition in conditions or []]
    if not any(ASTHMA.search(item) for item in listed):
        return listed
    if not any(COPD.search(item) for item in listed):
        return listed
    kept = [item for item in listed if not ASTHMA.search(item) and not COPD.search(item)]
    return kept + [THE_OVERLAP]


def the_questions_settled(mrn: str, conditions: Sequence[str]) -> List[str]:
    """One problem list with each question on it read against what the encounters found.

    Args:
        mrn: The patient's record number.
        conditions: The patient's problem list.

    Returns:
        The list, each question renamed to what was found or taken off.
    """
    found = WHAT_THE_ENCOUNTERS_FOUND.get(mrn)
    if found is None:
        return [str(condition) for condition in conditions or []]
    settled: List[str] = []
    for condition in conditions or []:
        named = str(condition)
        if not A_QUESTION_NOT_A_CONDITION.search(named):
            settled.append(named)
            continue
        if found and found not in settled:
            settled.append(found)
    return settled


def the_chart_held(mrn: str, conditions: Sequence[str]) -> List[str]:
    """One problem list carrying the chronic illness its own record evidences.

    Args:
        mrn: The patient's record number.
        conditions: The patient's problem list.

    Returns:
        The list, with every omitted illness held on it and any vague entry named precisely.
    """
    listed = [str(condition) for condition in conditions or []]
    written, instead = A_NAME_THE_RECORD_MAKES_PRECISE.get(mrn, ("", ""))
    if written and written in listed:
        listed = [instead if item == written else item for item in listed]
    denied = AN_ENTRY_THE_MEASUREMENTS_DENY.get(mrn)
    if denied:
        listed = [item for item in listed if item != denied]
    for carried in A_CHRONIC_ILLNESS_THE_RECORD_CARRIES.get(mrn, ()):
        if carried not in listed:
            listed.append(carried)
    return listed


def the_burden_of(conditions: Sequence[str]) -> str:
    """How much background chronic disease a problem list carries.

    Args:
        conditions: The patient's problem list.

    Returns:
        The burden, by how many independent systems the list reaches into.
    """
    reaches = len(the_systems_in(conditions))
    for how_many, burden in THE_BURDEN_FOR_SYSTEMS:
        if reaches == how_many:
            return burden.value
    return (ComorbidityBurden.COMPLEX_MULTI_SYSTEM.value
            if reaches >= A_COMPLEX_BURDEN_REACHES else ComorbidityBurden.MULTIPLE.value)


def the_tier_for(burden: str) -> str:
    """The complexity tier a burden derives, by the schema's own function.

    Args:
        burden: The comorbidity burden.

    Returns:
        The tier.
    """
    return derive_complexity_tier(AS_A_STANDING_CONDITION, ComorbidityBurden(burden)).value


def _unlinked_from(holder: Dict[str, Any], found: str) -> bool:
    """Points one visit at the condition it belongs to, or at none.

    Args:
        holder: The visit's metadata, or the plan's entry for it.
        found: What the encounters found, or an empty string where they found nothing.

    Returns:
        Whether anything changed.
    """
    if str(holder.get("linked_condition") or "") not in A_QUESTION_AS_A_LINK:
        return False
    if found:
        holder["linked_condition"] = found
    else:
        holder["linked_condition"] = None
        holder["is_condition_related"] = False
    return True


def the_links_settled(patient: Dict[str, Any], encounters: Any) -> int:
    """Points each visit at the condition it belongs to, in the plan and in the record alike.

    Args:
        patient: The patient, whose timeline is changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        How many places changed.
    """
    mrn = str(patient.get("mrn_no") or "")
    # Only the records read one at a time, because a patient who really has the cancer keeps a
    # visit linked to it: unlinking theirs would lose the diagnosis.
    if mrn not in WHAT_THE_ENCOUNTERS_FOUND:
        return 0
    found = WHAT_THE_ENCOUNTERS_FOUND[mrn] if mrn in THE_CANCER_WAS_FOUND else ""
    changed = 0
    for planned in patient.get("expected_event_timeline") or []:
        changed += _unlinked_from(planned, found)
    for encounter in encounters or []:
        changed += _unlinked_from(encounter.get("metadata") or {}, found)
    return changed


def settled_for(patient: Dict[str, Any], encounters: Any = None) -> Counter:
    """Puts one patient's problem list right, then derives what summarises it.

    Args:
        patient: The patient, changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    was = [str(condition) for condition in patient.get("medical_conditions") or []]
    mrn = str(patient.get("mrn_no") or "")
    # Each stage is counted against the one before it, so a tally names the repair it made
    # rather than every repair that happened to change the same list.
    overlapping = the_overlap_named(was)
    held = the_chart_held(mrn, overlapping)
    asked = the_questions_settled(mrn, held)
    listed = one_entry_each(asked)
    if listed != was:
        patient["medical_conditions"] = listed
        if overlapping != was:
            changed["two airway diseases named as the overlap they are"] += 1
        if set(held) > set(overlapping):
            changed["a chronic illness the record carries, held on the list"] += 1
        if len(held) == len(overlapping) and set(held) != set(overlapping):
            changed["an entry named as precisely as the record names it"] += 1
        if set(held) < set(overlapping):
            changed["an entry the record's own measurements deny"] += 1
        if asked != held:
            changed["a question read against what the encounters found"] += 1
        if listed != asked:
            changed["a condition the list named twice"] += 1
    unlinked = the_links_settled(patient, encounters)
    if unlinked:
        changed["a visit pointed at the condition it belongs to"] += unlinked
    burden = the_burden_of(listed)
    if str(patient.get("baseline_comorbidity_burden") or "") != burden:
        patient["baseline_comorbidity_burden"] = burden
        changed["a burden brought to the list it summarises"] += 1
    tier = the_tier_for(burden)
    if str(patient.get("tier") or "") != tier:
        patient["tier"] = tier
        changed["a tier derived from the burden"] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Puts one cohort's problem lists right and derives their summaries.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(settled_for(patient, emr.get(patient["mrn_no"])))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / emr_file, emr)
    return dict(changed)


def main() -> None:
    """Let every problem list say what the patient has, and its summaries follow it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
