"""
Stops an order giving a drug the patient's own kidneys or liver forbid.

A hundred and ninety-six orders give a drug, a dose or a schedule that the record, at the moment
of the order, says must not be given. The test is always the number already in the chart.

Sixty-six give a non-steroidal anti-inflammatory to a patient whose filtration rate by then was
under 30 mL/min/1.73 m2 -- ibuprofen 400 mg three times daily at a rate of 6, aspirin 500 mg at a
rate of 3. An NSAID at that filtration takes what is left of it, and takes it quickly. Fifty-one
give one to a patient with cirrhosis, where it precipitates hepatorenal syndrome and bleeds
varices. Both become paracetamol, which is the analgesic both conditions allow: a gram where the
kidneys are the problem, and five hundred milligrams where the liver is, because a cirrhotic liver
takes two grams a day and no more.

Twenty-one give nitrofurantoin under a filtration rate of 30, where it neither reaches the urine in
a concentration that treats anything nor leaves before it damages nerves. Those become
amoxicillin-clavulanate 625 mg, twelve-hourly being the schedule that filtration allows.

Four more give a non-steroidal anti-inflammatory with no end on it to a patient between 30 and 60 --
diclofenac 75 mg "as needed" at a rate of 37, ibuprofen "at onset of episodes" at 37 and at 53,
ibuprofen three times daily "as needed" at 52. In this band the drug is not the problem and the
schedule is: a short defined course is what the guidance allows, and what takes the rest of a
stage-3 kidney is going on taking it. These four become paracetamol at the same schedule.

Paracetamol is scaled to the body it is written for, which these four forced. A fixed adult gram
handed to a nine-year-old of twenty-one kilograms is forty-eight milligrams per kilogram, twice the
paediatric ceiling, and the viewer says so: this pass introduced exactly that error and the graph
caught it. The dose is fifteen milligrams per kilogram to the nearest ten -- which is what the
corpus already writes, 270 mg at eighteen kilograms and 450 at thirty -- under the ceiling each
organ allows, so a large adult still gets the gram and a cirrhotic liver still gets five hundred
milligrams. The same scaling now applies to all sixty-six kidney substitutions and all fifty-one
liver ones, where every patient happened to be an adult already.

A route belongs to the drug ordered rather than the drug replacing it. One of these four was
diclofenac into a muscle, and paracetamol has no intramuscular formulation -- it is a tablet, a
suspension, a suppository or an infusion -- so a substitution onto an intramuscular or
subcutaneous order is given by mouth.

That band is also where a reviewer asked for the nitrofurantoin and NSAID threshold to sit, at 45
rather than 30, which would move twenty-one records. It stays at 30, and the eight orders actually
standing between 30 and 45 are the reason. Four are nitrofurantoin -- at 36 and at 37, every one a
five-day course for an uncomplicated cystitis, which is precisely the use a rate in this band
permits and the use this corpus already restricts the drug to. Two are ibuprofen written "5 days",
a defined course at 36. Moving the threshold would condemn all six. The remaining two are two of
the four open-ended orders above, and they are answered by the schedule rule rather than by a
threshold, which is the distinction the band obscures.

Nine give metformin under 30, which is how lactic acidosis happens, and four of those nine are
changed. Metformin is the one drug here where a single low reading is not enough, because metformin
is withheld during an acute injury and stopped for good only once the level has fallen -- and
several of these records swing between 104 and 29 and back inside a few months, which no kidney
does. So the switch to linagliptin, the one oral agent needing no adjustment at any filtration
rate, is made only where the next reading is low as well: PT000117, falling 120 to 34 to 29 to 9,
and PT000376, at 10 and staying there. The other five readings are isolated dips among rates of 55
to 104, and the swinging itself is a fault in those records that this pass does not pretend to
mend.

Five call five hundred milligrams of aspirin a low dose. A low dose of aspirin is seventy-five
milligrams; at five hundred it is an analgesic, and in these five patients -- every one of them
under a filtration rate of 40 -- it was meant as the antiplatelet the name says. They get
seventy-five.

And twelve give naloxone for a seizure caused by tramadol, across seven patients. Naloxone lowers
the seizure threshold, and in tramadol poisoning it is the one drug that makes the seizure worse;
the treatment is the benzodiazepine that is already written beside it on every one of the twelve.
Those orders go.

Forty-five give morphine on a standing six-hourly schedule under a filtration rate of 30. The
kidney clears morphine's active metabolites, not the liver that makes them, so at that filtration
the next dose lands while the last one is still working -- the sedation, the myoclonus and the
respiratory depression of metabolite toxicity. The drug stays: in most of these settings it is the
only strong opioid there is, oral morphine is what the WHO ladder is built on, and the word
fentanyl appears nowhere in this corpus. Thirty-one standing orders are held to the dose and the
interval a failing kidney allows instead -- half the dose, eight-hourly -- and the notes,
discharge plans and planned highlights that state the prescription follow it.

The other fourteen are a standing schedule in the order and "given PRN" in the note beside it,
and the note is right twice over: it is what happened, and as-needed dosing is what the guidance
prefers once the metabolites are accumulating. Those orders come to their own notes. Which of the
two a visit gets is decided by the sentence that states the ordered dose six-hourly, with any
breakthrough dose written beside it cut off first -- "5 mg every six hours with breakthrough
dosing as needed" is a standing order and "5 mg q6h PRN" is not -- and by requiring the as-needed
words to sit beside the morphine rather than anywhere in the sentence, because one note orders a
hypertonic saline "as needed for ICP" and a morphine six-hourly in the same breath.

What was checked and left. Low-dose aspirin at 75 mg stays in kidney disease, because it protects
the heart and is meant to. Topical diclofenac gel stays, because almost none of a gel reaches
either organ. And an NSAID given before the filtration rate fell stays: the worst number a record
ever holds is not the number the prescriber had, and judging by it turned nine metformin orders
into a hundred and sixty-three. A note that names a drug in order to refuse it keeps the name, too,
because rewriting "stop metformin" into "stop linagliptin" says the opposite of what the sentence
was written to say.

Usage:
    python src/sampling/let_the_drug_be_one_the_patient_can_take.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.the_plan_beside_each_visit import the_planned_event

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The corpus writes a narrow no-break space between a figure and its unit.
THIN = " "
_GAP = rf"[\s{THIN}]"
# A non-steroidal anti-inflammatory, by name.
AN_NSAID = re.compile(r"\b(?:ibuprofen|diclofenac|naproxen|indomethacin|ketorolac|piroxicam|"
                      r"meloxicam|celecoxib|mefenamic)", re.I)
ASPIRIN = re.compile(r"aspirin|acetylsalicylic", re.I)
# Aspirin is two drugs. At this dose or below it is an antiplatelet, which kidney disease wants;
# above it, it is an analgesic NSAID, which kidney disease does not.
AN_ANTIPLATELET_DOSE_AT_MOST_MG = 150.0
AN_ANTIPLATELET_DOSE_MG = 75.0
A_LOW_DOSE_BY_NAME = re.compile(r"low[\s‐-―-]?dose", re.I)
# A route by which enough of the drug reaches the kidney or the liver to matter.
SYSTEMIC = re.compile(r"oral|intravenous|intramuscular|rectal|subcutaneous", re.I)
# What a problem list calls a liver that cannot take an NSAID.
CIRRHOSIS = re.compile(r"cirrhosis|chronic liver disease|hepatocellular carcinoma", re.I)
# Below this filtration rate an NSAID takes the rest of it, nitrofurantoin stops working and
# starts damaging nerves, and metformin accumulates into a lactic acidosis.
A_FAILING_FILTRATION = 30.0


class InsteadGive(NamedTuple):
    """What to give instead, where the record forbids what was ordered.

    Attributes:
        drug: The drug to write.
        dosage: How much.
        unit: In what.
        frequency: How often, or `None` to keep the frequency the order already has.
        because: What in the record forbade the original, for the report.
    """

    drug: str
    dosage: float
    unit: str
    frequency: Optional[str]
    because: str


# What paracetamol dose each organ allows. A cirrhotic liver takes two grams a day and no more, so
# at a three- or four-times-daily schedule the dose is five hundred milligrams.
PARACETAMOL = "paracetamol"
# Routes paracetamol has no formulation for, and the one it is given by instead.
NO_PARACETAMOL_IS_MADE_FOR = re.compile(r"intramuscular|subcutaneous", re.I)
BY_MOUTH = "oral"
INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS = InsteadGive(PARACETAMOL, 500.0, "mg", None, "cirrhosis")
INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE = InsteadGive(
    PARACETAMOL, 1000.0, "mg", None, "a filtration rate under 30")
# Between 30 and 60 an NSAID is allowed as a short, defined course and not as a standing one: what
# takes the rest of a stage-3 kidney is the cumulative exposure, so a schedule with no end is the
# thing to avoid rather than the drug. A reviewer read this as the threshold itself belonging at 45
# -- it does not, and the four five-day courses sitting at 36 and 37 are the reason: all four are
# nitrofurantoin for an uncomplicated cystitis, which is exactly the one use a rate in this band
# permits. The two ibuprofens written "5 days" at 36 are fine for the same reason. What is left
# once the threshold question is answered is four orders with no end on them.
A_STAGE_THREE_FLOOR = 60.0
A_COURSE_WITH_AN_END = re.compile(r"\b\d+\s*(?:day|dose|week)|single dose|once only|\bstat\b", re.I)
A_SCHEDULE_WITH_NO_END = re.compile(
    r"as needed|as required|\bprn\b|at onset|when needed|ongoing|long.term|indefinit", re.I)
INSTEAD_OF_A_STANDING_NSAID = InsteadGive(
    PARACETAMOL, 1000.0, "mg", None, "a standing NSAID at a filtration rate under 60")
INSTEAD_OF_NITROFURANTOIN = InsteadGive(
    "amoxicillin-clavulanate", 625.0, "mg", "every 12 hours", "a filtration rate under 30")
INSTEAD_OF_METFORMIN = InsteadGive(
    "linagliptin", 5.0, "mg", "once daily", "a filtration rate under 30")
# Tenofovir disoproxil is itself nephrotoxic, and it is the one hepatitis B antiviral a failing
# kidney must not have. Entecavir is the drug of choice instead, at the daily dose its oral
# solution allows for a filtration rate in this range.
TENOFOVIR_DISOPROXIL = re.compile(r"tenofovir(?!\s*alafenamide)|\bTDF\b", re.I)
INSTEAD_OF_TENOFOVIR = InsteadGive(
    "entecavir", 0.15, "mg", "once daily", "a filtration rate under 30")
# A treatment dose of enoxaparin is cleared by the kidney, so under a filtration rate of 30 the
# same dose is given once a day rather than twice. The note writes the schedule three ways.
ENOXAPARIN = re.compile(r"enoxaparin", re.I)
# A diagnosis of the kidney's own infection, as against a bladder one.
THE_KIDNEY_ITSELF_IS_INFECTED = re.compile(r"pyelonephritis", re.I)
NITROFURANTOIN = re.compile(r"nitrofurantoin", re.I)
REACHES_THE_KIDNEY = "cefixime"
A_CEFIXIME_DOSE = 400.0
# Nitrofurantoin written as a prescription: a dose beside the drug, and the schedule that follows
# it in any of the spellings the notes use. A sensitivity report has no dose and is not matched.
NITROFURANTOIN_IS_PRESCRIBED = re.compile(
    r"(?P<drug>nitrofurantoin)(?P<gap>[\s\u202f\u00a0]+)100(?P<unit>[\s\u202f\u00a0]*mg)"
    r"(?P<route>[\s\u202f\u00a0]+(?:PO|orally|oral))?"
    r"(?P<freq>[\s\u202f\u00a0]+(?:twice daily|three times daily|q12h|q8h|BID|TID|TDS|BD|"
    r"bid|tid|tds|bd|t\.i\.d\.?|b\.i\.d\.?|t\.d\.s\.?|b\.d\.?))?", re.I)
# The same prescription carried on without repeating the dose.
NITROFURANTOIN_IS_CONTINUED = re.compile(
    r"nitrofurantoin(?=[\s\u202f\u00a0]+(?:to complete|to finish|for the remaining|"
    r"was added|was continued))", re.I)
TWICE_A_DAY_IS_ORDERED = re.compile(r"every\s*12\s*hour|q12h|twice daily|\bbd\b", re.I)
TWICE_A_DAY_IS_WRITTEN = re.compile(
    r"(enoxaparin[^.;\n]{0,40}?)(?:q12h|every\s*12\s*h(?:ours?|rs?)?|twice daily)", re.I)
ONCE_A_DAY = "once daily"
# Naloxone makes a tramadol seizure worse, and the benzodiazepine that treats it is already there.
NALOXONE = re.compile(r"naloxone", re.I)
A_TRAMADOL_SEIZURE = re.compile(r"tramadol[^|]*seizure|seizure[^|]*tramadol", re.I)
# Morphine is conjugated in the liver into morphine-6- and morphine-3-glucuronide, and those are
# cleared by the kidney, not by the liver that made them. At a filtration rate under 30 they
# accumulate, so a standing dose given six-hourly arrives while the one before it is still working:
# this is the sedation, the myoclonus and the respiratory depression of metabolite toxicity, and it
# is why the renal dose is half, given eight-hourly, with the breakthrough left as needed.
#
# The drug stays. In most of these settings it is the only strong opioid there is, oral morphine is
# what the WHO ladder is built on, and a fentanyl patch is not something a district clinic in this
# corpus stocks -- the word appears nowhere in it. Twenty-four standing orders are held to the dose
# and the interval the filtration allows instead.
#
# Twenty-one others are a standing schedule in the order and "given PRN" in the note beside it. The
# note is right twice over: it is what happened, and as-needed dosing is what the guidance prefers
# once the metabolites are accumulating. Those orders come to their own notes rather than being
# halved.
MORPHINE = re.compile(r"morphine", re.I)
IT_WAS_GIVEN_AS_NEEDED = re.compile(r"\bPRN\b|as needed|as required|if required|when required|"
                                    r"only once|no morphine (?:needed|required)", re.I)
# A standing dose can have an as-needed dose beside it for breakthrough pain, and the words that
# describe the second one say nothing about the first. The clause is cut off before the sentence is
# read, so "5 mg every six hours with breakthrough dosing as needed" is read as the standing order
# it is, and "5 mg q6h PRN" as the as-needed one it is.
A_BREAKTHROUGH_DOSE_BESIDE_IT = re.compile(r"\b(?:with[\s\u202f]+)?(?:breakthrough|rescue)\b.*",
                                           re.I | re.S)
A_SIX_HOURLY_SCHEDULE = re.compile(r"q6h|every[\s\u202f\u00a0]*6[\s\u202f\u00a0]*h(?:ours?|rs?)?\b|"
                                   r"every[\s\u202f\u00a0]*six[\s\u202f\u00a0]*hours\b", re.I)
# How far past a morphine prescription an as-needed marker can be and still be describing it. One
# sentence orders a hypertonic saline "as needed for ICP" and a morphine six-hourly in the same
# breath; another ends "reassess pain score and adjust as needed", about a dose not being adjusted
# yet. Neither says the morphine was given as needed, and a marker before the drug never does.
WITHIN_A_CLAUSE = 30
A_STANDING_SCHEDULE = re.compile(
    r"(?:\w+[\s\u202f]+)?times daily|every[\s\u202f\u00a0]*\d+[\s\u202f\u00a0]*hours?|q\d+h", re.I)
# A schedule a failing kidney cannot keep up with: six-hourly or more often. Eight-hourly is what
# the reduction aims at, so an order already given that way is left alone -- which is also what
# makes this pass settle rather than halving the same order again on every run.
A_SCHEDULE_TOO_OFTEN_FOR_A_FAILING_KIDNEY = re.compile(
    r"every[\s\u202f\u00a0]*[1-7][\s\u202f\u00a0]*hours?\b|q[1-7]h\b|"
    r"every[\s\u202f\u00a0]*(?:hour|\d+[\s\u202f]*minutes?)\b|"
    r"(?:three|four|five|six)[\s\u202f]+times daily", re.I)
AS_NEEDED = "as needed"
THE_INTERVAL_A_FAILING_KIDNEY_ALLOWS = "every 8 hours"
A_HELD_BACK_SHARE = 0.5
A_DOSE_STEP_MG = 0.5
# Below this a dose is not worth writing, so a two-milligram order is halved to one and no further.
THE_SMALLEST_USEFUL_DOSE_MG = 1.0
_A_ROUTE = r"(?:IV|PO|orally|intravenously|intravenous|oral)"
_THE_DRUG = r"(?P<drug>morphine(?:[\s\u2011-]+(?:sulfate|oral[\s\u202f]+solution))?)"
_THE_DOSE = (rf"(?P<before>[\s\u202f\u00a0]*(?:{_A_ROUTE})?[\s\u202f\u00a0]*)"
             r"(?P<dose>\d+(?:\.\d+)?)(?P<unit>[\s\u202f\u00a0]*mg)")
# A six-hourly morphine prescription, with the route written on either side of the dose and the
# schedule in any of the spellings the notes use.
MORPHINE_IS_PRESCRIBED = re.compile(
    _THE_DRUG + _THE_DOSE + r"(?P<after>[^.;\n]{0,24}?)"
    r"(?P<schedule>q6h|every[\s\u202f\u00a0]*6[\s\u202f\u00a0]*h(?:ours?|rs?)?\b|"
    r"every[\s\u202f\u00a0]*six[\s\u202f\u00a0]*hours\b)", re.I)
# The same prescription where the note states the dose without repeating the schedule.
MORPHINE_DOSE_IS_WRITTEN = re.compile(_THE_DRUG + _THE_DOSE, re.I)
SIX_HOURLY_SPELLINGS = (("6", "8"), ("six", "eight"), ("Six", "Eight"), ("SIX", "EIGHT"))


# Sentences no substitution rule can carry, written out one at a time. Six of them say the kidney
# is fine for a drug the same visit's laboratory says it is not -- "renal function is within normal
# limits, supporting continuation of metformin", beside a filtration rate of 29. The rest discuss
# titrating metformin, which linagliptin is not titrated by, so the sentence has to be rewritten
# rather than have a name swapped inside it. An empty replacement drops the sentence.
AS_THESE_NOTES_SHOULD_READ: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    ("PT000005", 25): (
        ("Renal function is mildly reduced but remains within the acceptable range for "
         "nitrofurantoin therapy.",
         f"The filtration rate of 19{THIN}mL/min/1.73{THIN}m\u00b2 rules out nitrofurantoin, which "
         f"below 30 neither concentrates in the urine nor clears quickly enough to be safe."),
        (f"She will receive nitrofurantoin macrocrystals 100{THIN}mg by mouth twice daily for five "
         f"days, which is appropriate given her current renal function and offers a "
         f"cost\u2011effective option.",
         f"She will receive amoxicillin-clavulanate 625{THIN}mg by mouth every 12{THIN}hours for "
         f"five days, the twelve-hourly schedule being what her filtration rate allows."),
    ),
    ("PT000034", 23): (
        (f"I prescribed nitrofurantoin 100{THIN}mg orally twice daily for five days, a "
         f"renal\u2011appropriate choice for his infection.",
         f"I prescribed amoxicillin-clavulanate 625{THIN}mg orally every 12{THIN}hours for five "
         f"days; his filtration rate of 7 rules out nitrofurantoin."),
    ),
    ("PT000199", 19): (
        (f"Chronic kidney disease \u2013 serum creatinine 2.8{THIN}mg/dL, renal function stable for "
         f"nitrofurantoin use.",
         f"Chronic kidney disease \u2013 serum creatinine 2.8{THIN}mg/dL and a filtration rate of 21, "
         f"which rules out nitrofurantoin."),
        (f"Nitrofurantoin 100{THIN}mg PO BID for 5{THIN}days \u2013 appropriate for uncomplicated "
         f"cystitis with preserved renal function.",
         f"Amoxicillin-clavulanate 625{THIN}mg PO every 12{THIN}hours for 5{THIN}days \u2013 her "
         f"filtration rate of 21 rules out nitrofurantoin."),
    ),
    ("PT000276", 25): (
        ("Re\u2011check renal function (serum creatinine, eGFR) and electrolytes after completion "
         "of antibiotics to ensure nitrofurantoin remains safe.",
         "Re\u2011check renal function (serum creatinine, eGFR) and electrolytes after completion "
         "of antibiotics."),
    ),
    ("PT000117", 17): (
        (f"Continue Metformin 500{THIN}mg PO BID.",
         f"Stop metformin: at a filtration rate of 29 it accumulates into a lactic acidosis. Start "
         f"linagliptin 5{THIN}mg PO once daily, which needs no adjustment at any filtration rate."),
        (f"If fasting glucose remains >150{THIN}mg/dL on repeat testing, titrate Metformin to "
         f"850{THIN}mg PO BID.", ""),
        ("obtain renal function (creatinine, eGFR) before any Metformin dose increase.",
         "obtain renal function (creatinine, eGFR) at each review."),
    ),
    ("PT000376", 6): (
        (f"Continue metformin 500{THIN}mg PO BID;",
         f"Stop metformin at a filtration rate of 10 and start linagliptin 5{THIN}mg PO once "
         f"daily;"),
    ),
    ("PT000376", 13): (
        (f"Metformin will be continued at 850{THIN}mg orally twice daily together with lisinopril "
         f"10{THIN}mg daily and atorvastatin 20{THIN}mg daily.",
         f"Metformin has been stopped at a filtration rate of 10 and replaced with linagliptin "
         f"5{THIN}mg once daily, alongside lisinopril 10{THIN}mg daily and atorvastatin 20{THIN}mg "
         f"daily."),
    ),
    ("PT000376", 16): (
        ("She adheres to metformin, lisinopril and atorvastatin",
         "She adheres to linagliptin, lisinopril and atorvastatin"),
        (f"Diabetes: continue metformin 500{THIN}mg BID;",
         f"Diabetes: continue linagliptin 5{THIN}mg once daily;"),
    ),
    ("PT000376", 19): (
        (f"lisinopril 10{THIN}mg daily, metformin 500{THIN}mg twice daily, atorvastatin 20{THIN}mg "
         f"nightly.",
         f"lisinopril 10{THIN}mg daily, linagliptin 5{THIN}mg once daily, atorvastatin 20{THIN}mg "
         f"nightly."),
    ),
}
# Dropping a sentence leaves the gap it sat in.
A_GAP_LEFT_BEHIND = re.compile(r"[ \t]{2,}")
# Where a note names a drug in order to say it is not being given, the name stays: rewriting
# "stop metformin" into "stop linagliptin" says the opposite of what the sentence was written to
# say. The refusal can sit either side of the name -- "stop metformin", "metformin having been
# stopped" -- so both are read, as far as either phrase reaches.
THE_WORDS_EITHER_SIDE = 26
REFUSES_WHAT_FOLLOWS = re.compile(
    r"(?:rules?|ruled) out|stop(?:ped|ping)?|instead of|in place of|avoid(?:ing|ed)?|"
    r"contraindicat|no longer|not (?:be )?(?:given|used|prescribed)|withheld|discontinu",
    re.I)
REFUSES_WHAT_PRECEDES = re.compile(
    r"^\s*(?:\w+\s+){0,2}?(?:having been |was |is |were |now )?"
    r"(?:stopped|withheld|discontinued|ruled out|contraindicated)", re.I)


def is_refused_at(written: str, at: int, until: int) -> bool:
    """Whether a note names a drug at this point in order to say it is not being given.

    Args:
        written: The passage.
        at: Where the drug's name starts.
        until: Where the matched name and dose end.

    Returns:
        `True` if the words either side of it refuse the drug.
    """
    before = written[max(0, at - THE_WORDS_EITHER_SIDE):at]
    after = written[until:until + THE_WORDS_EITHER_SIDE]
    return bool(REFUSES_WHAT_FOLLOWS.search(before)) or bool(REFUSES_WHAT_PRECEDES.match(after))


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((encounter.get("metadata") or {}).get("date_offset") or ""))


def the_filtration_rates_in(encounters: Sequence[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """Every filtration rate a record holds, with when it was measured.

    Args:
        encounters: The patient's visits.

    Returns:
        `(days before today, mL/min/1.73 m2)` pairs, oldest first.
    """
    measured: List[Tuple[float, float]] = []
    for encounter in encounters or []:
        days = _days_ago(encounter)
        if days is None:
            continue
        for panel in encounter.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                if "glomerular" not in str(metric.get("name") or "").lower():
                    continue
                figure = re.match(r"\s*([\d.]+)", str(metric.get("observed_value") or ""))
                if figure:
                    measured.append((days, float(figure.group(1))))
    return sorted(measured, key=lambda item: -item[0])


def the_filtration_rate_by(days_ago: Optional[float],
                           measured: Sequence[Tuple[float, float]]) -> Optional[float]:
    """The filtration rate a prescriber would have had in front of them.

    The worst rate a record ever holds is not the rate the prescriber had: a patient whose
    filtration was 120 four years ago and 22 last month took metformin lawfully for three of them.

    Args:
        days_ago: When the order was written, in days before today.
        measured: Every rate the record holds.

    Returns:
        The most recent rate measured at or before that day, or `None` if none was.
    """
    if days_ago is None:
        return None
    by_then = [rate for when, rate in measured if when >= days_ago]
    return by_then[-1] if by_then else None


def is_sustained_below(days_ago: Optional[float],
                       measured: Sequence[Tuple[float, float]]) -> bool:
    """Whether a low filtration rate is the patient's new level rather than one bad day.

    It matters for metformin and for nothing else here. An NSAID is at its most dangerous during
    an acute injury and nitrofurantoin will not work whatever the reason, so one low reading
    settles both; but metformin is withheld in an injury and stopped for good only once the level
    has fallen, and several of these records swing between 104 and 29 and back within months. A
    reading is taken as the new level when the reading that follows it is low as well.

    Args:
        days_ago: When the order was written, in days before today.
        measured: Every rate the record holds, oldest first.

    Returns:
        `True` if the rate at the time was low and the next rate was low too.
    """
    rate = the_filtration_rate_by(days_ago, measured)
    if rate is None or rate >= A_FAILING_FILTRATION:
        return False
    if days_ago is None:
        return False
    after = [value for when, value in measured if when < days_ago]
    if after:
        return after[0] < A_FAILING_FILTRATION
    # Nothing follows the last visit in a record, and that is the visit a patient is living in. So
    # the reading before the one the prescriber had is what corroborates it -- the one before, not
    # the one in hand, which would otherwise corroborate itself.
    at_or_before = [value for when, value in measured if when >= days_ago]
    return len(at_or_before) >= 2 and at_or_before[-2] < A_FAILING_FILTRATION


def is_an_nsaid(drug: str, dosage: float, unit: str) -> bool:
    """Whether an order is for a non-steroidal anti-inflammatory at an analgesic dose.

    Args:
        drug: The drug as the order names it.
        dosage: How much.
        unit: In what.

    Returns:
        `True` if the order is an NSAID the kidneys and liver have to deal with.
    """
    if AN_NSAID.search(drug):
        return True
    return bool(ASPIRIN.search(drug)) and unit == "mg" and dosage > AN_ANTIPLATELET_DOSE_AT_MOST_MG


# What the corpus gives a body this size: fifteen milligrams of paracetamol per kilogram, to the
# nearest ten, which is what 270 mg at eighteen kilograms and 450 at thirty are. The ceiling each
# organ allows still applies on top, so a large adult gets the gram and no more.
A_PARACETAMOL_DOSE_PER_KG = 15.0
TO_THE_NEAREST = 10.0


def the_paracetamol_for(weight: Optional[float], ceiling: float) -> float:
    """The paracetamol dose a body of this weight takes, under the ceiling its organs allow.

    A fixed adult dose given to a child is an overdose by the weight it is not scaled to: a gram
    is 48 mg/kg for a nine-year-old of twenty-one kilograms, and the paediatric band stops at 22.5.

    Args:
        weight: The weight the visit recorded, or `None` where it recorded none.
        ceiling: The most this patient's liver or kidney allows in one dose.

    Returns:
        The dose in milligrams.
    """
    if weight is None or weight <= 0:
        return ceiling
    scaled = round(A_PARACETAMOL_DOSE_PER_KG * weight / TO_THE_NEAREST) * TO_THE_NEAREST
    return min(ceiling, scaled)


def is_standing(order: Dict[str, Any]) -> bool:
    """Whether an order is a standing one rather than a course with an end.

    A duration naming a number of days or doses is a course. "As needed" and "at onset of
    episodes" are not, and neither puts a limit on how long the patient goes on taking it.

    Args:
        order: The drug order.

    Returns:
        `True` where nothing in the order says when it stops.
    """
    written = f"{order.get('duration') or ''} {order.get('frequency') or ''}"
    if A_COURSE_WITH_AN_END.search(written):
        return False
    return bool(A_SCHEDULE_WITH_NO_END.search(written))


def what_to_give_instead(order: Dict[str, Any], cirrhosis: bool, filtration: Optional[float],
                         sustained: bool = False,
                         weight: Optional[float] = None) -> Optional[InsteadGive]:
    """What to give instead of an order the patient's kidneys or liver forbid.

    Args:
        order: The drug order.
        cirrhosis: Whether the problem list carries cirrhosis.
        filtration: The filtration rate recorded by the time of the order.
        sustained: Whether that rate is the patient's new level rather than one bad day.
        weight: The weight the visit recorded, which the paracetamol dose is scaled to.

    Returns:
        What to give instead, or `None` if the order is one the patient can take.
    """
    drug = str(order.get("drug_name") or "")
    if not SYSTEMIC.search(str(order.get("route") or "")):
        return None
    dosage, unit = float(order.get("dosage") or 0.0), str(order.get("dosage_unit") or "")
    failing = filtration is not None and filtration < A_FAILING_FILTRATION
    if ASPIRIN.search(drug) and A_LOW_DOSE_BY_NAME.search(drug) and unit == "mg" \
            and dosage > AN_ANTIPLATELET_DOSE_AT_MOST_MG:
        return InsteadGive(drug, AN_ANTIPLATELET_DOSE_MG, "mg", None,
                           "an order calling 500 mg a low dose")
    if is_an_nsaid(drug, dosage, unit):
        for allowed, instead in ((cirrhosis, INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS),
                                 (failing, INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE),
                                 (filtration is not None and filtration < A_STAGE_THREE_FLOOR
                                  and is_standing(order), INSTEAD_OF_A_STANDING_NSAID)):
            if allowed:
                return instead._replace(
                    dosage=the_paracetamol_for(weight, instead.dosage))
        return None
    if not failing:
        return None
    if re.search(r"nitrofurantoin", drug, re.I):
        return INSTEAD_OF_NITROFURANTOIN
    if TENOFOVIR_DISOPROXIL.search(drug) and sustained:
        return INSTEAD_OF_TENOFOVIR
    if re.search(r"metformin", drug, re.I) and sustained:
        return INSTEAD_OF_METFORMIN
    return None


def _as_written(order: Dict[str, Any], instead: InsteadGive) -> bool:
    """Writes the replacement into an order.

    Args:
        order: The order, changed in place.
        instead: What to give instead.

    Returns:
        Whether anything changed.
    """
    held = ("drug_name", "dosage", "dosage_unit", "frequency", "route")
    before = tuple(order.get(field) for field in held)
    order["drug_name"] = instead.drug
    order["dosage"] = instead.dosage
    order["dosage_unit"] = instead.unit
    if instead.frequency is not None:
        order["frequency"] = instead.frequency
    # A route belongs to the drug that was ordered, not to the one replacing it: paracetamol is
    # made as a tablet, a suspension, a suppository and an infusion, and an intramuscular
    # injection of it does not exist. A diclofenac given into a muscle becomes one by mouth.
    if instead.drug == PARACETAMOL and NO_PARACETAMOL_IS_MADE_FOR.search(str(order.get("route") or "")):
        order["route"] = BY_MOUTH
    return before != tuple(order.get(field) for field in held)


def _as_a_figure(dosage: float) -> str:
    """One dose, written as a chart writes it."""
    return f"{dosage:g}"


def the_prose_for(was: str, dosage: float, unit: str,
                  instead: InsteadGive) -> List[Tuple[re.Pattern, str]]:
    """How a note naming the old drug is rewritten to name the new one.

    Only a mention carrying the dose this order carried is rewritten, because one note can hold two
    doses of the same drug meaning two different things: 75 mg of aspirin protects a heart and 500
    protects nothing, and rewriting the first because of the second would take away the protection.
    A bare mention with no dose beside it is rewritten too, except for aspirin, where without a
    dose there is no telling which of the two drugs it is. A gel or a cream is left alone, because
    almost none of a topical preparation reaches either organ.

    Args:
        was: The drug the order used to name.
        dosage: The dose the order carried.
        unit: The unit the order carried.
        instead: What to give instead.

    Returns:
        One `(pattern, replacement)` pair per way the note may name it.
    """
    if not was:
        return []
    name = re.escape(was.split()[0])
    writes_it = f"{instead.drug} {_as_a_figure(instead.dosage)}{THIN}{instead.unit}"
    not_topical = rf"(?!{_GAP}*(?:gel|cream|ointment|patch|topical))"
    # Where the new drug is taken on a different schedule, the schedule written beside the old dose
    # comes with it, or the note is left saying linagliptin is taken twice a day, or amitriptyline
    # is taken once daily every eight hours as needed. A chart writes a schedule as a run of tokens
    # in any order -- "PO at night PRN", "taken orally twice daily" -- so a run of them is absorbed
    # rather than one, and the run stops at the first word that is neither a route nor a frequency.
    schedule = ""
    if instead.frequency is not None:
        how_often = (r"(?:once|twice|three times|four times)\s+(?:a\s+)?(?:daily|day)|"
                     r"BID|TID|QID|BD|TDS|QDS|\bOD\b|b\.d\.|t\.d\.s\.|q\.?[dh]\.?s\.?|"
                     r"every\s+\d+\s*(?:h\b|hours?\b)|q\d+\s*h\b|"
                     r"at\s+(?:night|bedtime)|nightly|nocte|PRN\b|as\s+(?:needed|required)")
        by_what_route = r"taken|given|PO\b|orally|by mouth|oral\b|IM\b|IV\b|intramuscular\w*|intravenous\w*"
        schedule = rf"(?:[\s,]*(?:{by_what_route}|{how_often}))*"
        writes_it = f"{writes_it} {instead.frequency}"
    # "nitrofurantoin macrocrystals 100 mg" names the formulation between the drug and its dose,
    # and the formulation belongs to the drug being replaced rather than to the one replacing it.
    formulation = rf"(?:{_GAP}*(?:macrocrystals|monohydrate|sodium|succinate|axetil|"
    formulation += r"tablets?|capsules?|suspension))?"
    this_dose = (rf"{formulation}{_GAP}*{re.escape(_as_a_figure(dosage))}{_GAP}*"
                 rf"{re.escape(unit)}\b")
    rewrites = [(re.compile(rf"\b{name}\b{this_dose}{schedule}{not_topical}", re.I), writes_it)]
    if not ASPIRIN.search(was):
        rewrites.append((re.compile(rf"\b{name}\b(?!{_GAP}*\d){not_topical}", re.I),
                         instead.drug))
    return rewrites


def read_one_at_a_time(mrn: str, encounter: Dict[str, Any]) -> int:
    """Rewrites the sentences no substitution rule can carry.

    These run before the general rule, so a sentence replaced whole no longer holds the drug name
    the general rule would have gone looking for.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.

    Returns:
        How many fields changed.
    """
    event = int((encounter.get("metadata") or {}).get("event_index") or 0)
    written_out = AS_THESE_NOTES_SHOULD_READ.get((mrn, event))
    if written_out is None:
        return 0
    note = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, text in list(note.items()):
        if not isinstance(text, str):
            continue
        corrected = text
        for was, instead in written_out:
            corrected = corrected.replace(was, instead)
        if corrected != text:
            note[field] = A_GAP_LEFT_BEHIND.sub(" ", corrected).strip()
            changed += 1
    return changed


# What a plan says about the drug beside the dose, where the substitution leaves the precaution of
# the drug it replaced. Paracetamol needs no food, irritates no stomach, and has a daily ceiling of
# its own rather than the non-steroidal's -- and one sentence told the patient to space a rescue
# paracetamol from the paracetamol it had just become. Each is one sentence of one plan, and each
# is written out rather than matched, because a sentence this specific is safer read than guessed.
A_PRECAUTION_THAT_BELONGED_TO_THE_NSAID: Tuple[Tuple[str, int, str, str], ...] = (
    ("EV000058", 3, " PRN for pain, monitor for gastrointestinal side effects.",
     " PRN for pain."),
    ("EV000209", 13, " orally three times daily after food, PRN for pain",
     " orally three times daily, PRN for pain"),
    ("EV000182", 5,
     "not exceeding 1200 mg per 24 h.\n- If relief is inadequate, add paracetamol 1 g PO "
     "as rescue, spaced at least 6 h from paracetamol.",
     "not exceeding 3000 mg per 24 h.\n- If relief is inadequate, bring the next review "
     "forward rather than adding a non-steroidal anti-inflammatory, which her filtration rate of "
     "53 rules out."),
)


def the_precaution_follows(encounter: Dict[str, Any], mrn: str) -> int:
    """Write the precaution of the drug the order now holds, not of the one it replaced.

    Args:
        encounter: The visit, changed in place.
        mrn: The record number.

    Returns:
        How many sentences moved.
    """
    note = (encounter.get("note") or {}).get("note")
    at = (encounter.get("metadata") or {}).get("event_index")
    if not isinstance(note, dict):
        return 0
    moved = 0
    for record, event, was, instead in A_PRECAUTION_THAT_BELONGED_TO_THE_NSAID:
        if record != mrn or event != at:
            continue
        for field, written in list(note.items()):
            if isinstance(written, str) and was in written:
                note[field] = written.replace(was, instead)
                moved += 1
    return moved


def _prose_follows(encounter: Dict[str, Any], planned: Optional[Dict[str, Any]],
                   rewrites: Sequence[Tuple[re.Pattern, str]]) -> int:
    """Renames the drug wherever the visit and its plan entry write it out.

    Args:
        encounter: The visit, changed in place.
        planned: The plan's entry for the visit, changed in place.
        rewrites: What to find and what to write instead.

    Returns:
        How many fields changed.
    """
    changed = 0
    for holder in ((encounter.get("note") or {}).get("note") or {}, planned or {}):
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            corrected = written
            for finds_it, instead in rewrites:
                corrected = finds_it.sub(
                    lambda found, instead=instead: (found.group(0)
                                                    if is_refused_at(found.string,
                                                                     found.start(), found.end())
                                                    else instead),
                    corrected)
            if corrected != written:
                holder[field] = corrected
                changed += 1
    return changed


def _highlights_follow(planned: Optional[Dict[str, Any]],
                       rewrites: Sequence[Tuple[re.Pattern, str]]) -> int:
    """Renames the drug in the lists of highlights a plan entry carries.

    Args:
        planned: The plan's entry for the visit, changed in place.
        rewrites: What to find and what to write instead.

    Returns:
        How many entries changed.
    """
    changed = 0
    highlights = (planned or {}).get("key_highlights") or {}
    for field, listed in highlights.items():
        if not isinstance(listed, list):
            continue
        renamed = []
        for item in listed:
            text = item
            if isinstance(text, str):
                for finds_it, instead in rewrites:
                    text = finds_it.sub(
                        lambda found, instead=instead: (found.group(0)
                                                        if is_refused_at(found.string,
                                                                         found.start(),
                                                                         found.end())
                                                        else instead),
                        text)
            renamed.append(text)
        if renamed != listed:
            highlights[field] = renamed
            changed += 1
    return changed


def _the_cefixime_written(found: "re.Match[str]") -> str:
    """One nitrofurantoin prescription written as the cefixime that replaces it."""
    drug = REACHES_THE_KIDNEY.capitalize() if found.group("drug")[0].isupper() else REACHES_THE_KIDNEY
    written = drug + found.group("gap") + "400" + found.group("unit")
    if found.group("route"):
        written += found.group("route")
    if found.group("freq"):
        written += found.group("freq")[:len(found.group("freq")) - len(found.group("freq").lstrip())] + ONCE_A_DAY
    return written


def _naloxone_withdrawn(encounter: Dict[str, Any]) -> int:
    """Takes naloxone off a visit whose problem is a seizure tramadol caused.

    Args:
        encounter: The visit, changed in place.

    Returns:
        How many orders were withdrawn.
    """
    metadata = encounter.get("metadata") or {}
    named = " | ".join(str(item.get("name") or "")
                       for item in metadata.get("diagnoses") or [])
    if not A_TRAMADOL_SEIZURE.search(named):
        return 0
    orders = encounter.get("medications") or []
    kept = [order for order in orders if not NALOXONE.search(str(order.get("drug_name") or ""))]
    if len(kept) == len(orders):
        return 0
    encounter["medications"] = kept
    return len(orders) - len(kept)


def the_enoxaparin_held_to_the_filtration(encounter: Dict[str, Any],
                                          filtration: Optional[float]) -> int:
    """Give a treatment dose of enoxaparin the once-daily schedule a failing kidney allows.

    A treatment dose is a milligram per kilogram twice a day, and the kidney is what clears it: at
    a filtration rate under 30 the same dose is given once a day, because a second arrives before
    the first has gone. Eight orders give it twice daily at rates of six to thirteen, and five of
    those visits write the schedule into the note as well.

    Args:
        encounter: The visit, corrected in place.
        filtration: The filtration rate by that visit, or `None` where none was measured.

    Returns:
        How many orders and passages changed.
    """
    if filtration is None or filtration >= A_FAILING_FILTRATION:
        return 0
    changed = 0
    for order in encounter.get("medications") or []:
        if (ENOXAPARIN.search(str(order.get("drug_name") or ""))
                and TWICE_A_DAY_IS_ORDERED.search(str(order.get("frequency") or ""))):
            order["frequency"] = ONCE_A_DAY
            changed += 1
    if not changed:
        return 0
    note = (encounter.get("note") or {}).get("note") or {}
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        settled = TWICE_A_DAY_IS_WRITTEN.sub(lambda found: found.group(1) + ONCE_A_DAY, written)
        if settled != written:
            note[field] = settled
            changed += 1
    return changed


def the_dose_a_failing_kidney_allows(dosage: float) -> float:
    """Half a morphine dose, to the nearest half-milligram and never below one.

    Args:
        dosage: The dose as ordered, in milligrams.

    Returns:
        The dose a filtration rate under 30 allows.
    """
    held = round(dosage * A_HELD_BACK_SHARE / A_DOSE_STEP_MG) * A_DOSE_STEP_MG
    return max(held, THE_SMALLEST_USEFUL_DOSE_MG)


def the_eight_hourly_spelling_of(schedule: str) -> str:
    """One six-hourly schedule written eight-hourly in the same spelling.

    Args:
        schedule: The schedule as the note writes it.

    Returns:
        The same words, eight-hourly.
    """
    for six, eight in SIX_HOURLY_SPELLINGS:
        schedule = schedule.replace(six, eight)
    return schedule


def _the_morphine_sentences_of(encounter: Dict[str, Any]) -> List[str]:
    """Every sentence of a visit's note that names morphine, with any breakthrough clause cut off.

    Args:
        encounter: The visit.

    Returns:
        The sentences, in the order the note holds them.
    """
    said = []
    for written in ((encounter.get("note") or {}).get("note") or {}).values():
        if isinstance(written, str):
            said += [A_BREAKTHROUGH_DOSE_BESIDE_IT.sub("", sentence)
                     for sentence in re.findall(r"[^.;\n]*[Mm]orphine[^.;\n]*", written)]
    return said


def _it_is_said_to_be_as_needed(sentence: str) -> bool:
    """Whether a sentence says the morphine it names was given as needed.

    The marker has to sit beside the prescription rather than anywhere in the sentence, so it is
    looked for in the clause following each way the morphine is written -- the whole prescription,
    the drug and its dose, and the drug alone.

    Args:
        sentence: One sentence of the note that names morphine.

    Returns:
        `True` where the morphine itself is said to be given as needed.
    """
    for names_it in (MORPHINE_IS_PRESCRIBED, MORPHINE_DOSE_IS_WRITTEN, MORPHINE):
        for found in names_it.finditer(sentence):
            if IT_WAS_GIVEN_AS_NEEDED.search(sentence[found.end():found.end() + WITHIN_A_CLAUSE]):
                return True
    return False


def the_note_says_it_was_given_as_needed(encounter: Dict[str, Any],
                                         ordered: Sequence[float]) -> bool:
    """Whether a visit's own note describes the morphine it ordered as given when it was needed.

    The sentence that states the ordered dose six-hourly decides it, because that is the sentence
    the order itself is written from: as-needed only where every such sentence says so beside the
    schedule. A note that never states the dose on a six-hourly schedule -- because it was given
    four-hourly, or dose by dose, or tapered -- is read by any sentence saying it was given as
    needed. A breakthrough dose written beside a standing one is cut off first, since its words
    describe the other dose.

    Args:
        encounter: The visit.
        ordered: The doses the visit's morphine orders hold, in milligrams.

    Returns:
        `True` where the note describes the morphine as given as needed.
    """
    said = _the_morphine_sentences_of(encounter)
    as_ordered = [sentence for sentence in said
                  if A_SIX_HOURLY_SCHEDULE.search(sentence)
                  and any(_as_a_figure(dose) in sentence for dose in ordered)]
    if as_ordered:
        return all(_it_is_said_to_be_as_needed(sentence) for sentence in as_ordered)
    return any(_it_is_said_to_be_as_needed(sentence) for sentence in said)


def _the_morphine_reduced(found: "re.Match[str]", ordered: Sequence[float],
                          with_schedule: bool) -> str:
    """One written morphine prescription at the dose and interval a failing kidney allows."""
    if is_refused_at(found.string, found.start(), found.end()):
        return found.group(0)
    if float(found.group("dose")) not in ordered:
        return found.group(0)
    written = (found.group("drug") + found.group("before")
               + _as_a_figure(the_dose_a_failing_kidney_allows(float(found.group("dose"))))
               + found.group("unit"))
    if with_schedule:
        written += found.group("after") + the_eight_hourly_spelling_of(found.group("schedule"))
    return written


def _the_morphine_prose_follows(encounter: Dict[str, Any], planned: Optional[Dict[str, Any]],
                                ordered: Sequence[float]) -> int:
    """Write every place that states the morphine prescription at the dose now ordered.

    The schedule is corrected where it is written beside the dose, and the dose alone where the
    note states it once without repeating the schedule. Only a dose the order itself held is
    touched, which is what keeps a breakthrough dose or another drug's figure out of it.

    Args:
        encounter: The visit, changed in place.
        planned: The plan's entry for the visit, changed in place.
        ordered: The doses the visit's morphine orders held before they were reduced.

    Returns:
        How many fields and highlights changed.
    """
    changed = 0
    holders: List[Dict[str, Any]] = [(encounter.get("note") or {}).get("note") or {}, planned or {}]
    highlights = (planned or {}).get("key_highlights") or {}
    for holder in holders:
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            settled = MORPHINE_IS_PRESCRIBED.sub(
                lambda found: _the_morphine_reduced(found, ordered, True), written)
            settled = MORPHINE_DOSE_IS_WRITTEN.sub(
                lambda found: _the_morphine_reduced(found, ordered, False), settled)
            if settled != written:
                holder[field] = settled
                changed += 1
    for field, listed in highlights.items():
        if not isinstance(listed, list):
            continue
        settled = []
        for one in listed:
            text = one
            if isinstance(text, str):
                text = MORPHINE_IS_PRESCRIBED.sub(
                    lambda found: _the_morphine_reduced(found, ordered, True), text)
                text = MORPHINE_DOSE_IS_WRITTEN.sub(
                    lambda found: _the_morphine_reduced(found, ordered, False), text)
            settled.append(text)
        if settled != listed:
            highlights[field] = settled
            changed += 1
    return changed


def _the_schedule_in_a_highlight_as_needed(planned: Optional[Dict[str, Any]]) -> int:
    """Say in a plan's highlights that the morphine is given as needed, where the order now does.

    Args:
        planned: The plan's entry for the visit, changed in place.

    Returns:
        How many highlights changed.
    """
    changed = 0
    for field, listed in ((planned or {}).get("key_highlights") or {}).items():
        if not isinstance(listed, list):
            continue
        settled = [A_STANDING_SCHEDULE.sub(AS_NEEDED, one)
                   if isinstance(one, str) and MORPHINE.search(one) else one for one in listed]
        if settled != listed:
            (planned or {})["key_highlights"][field] = settled
            changed += 1
    return changed


def the_morphine_held_to_the_filtration(encounter: Dict[str, Any], filtration: Optional[float],
                                        planned: Optional[Dict[str, Any]]) -> Counter:
    """Hold a standing morphine order to what a failing kidney can clear, in place.

    Args:
        encounter: The visit, changed in place.
        filtration: The filtration rate by that visit, or `None` where none was measured.
        planned: The plan's entry for the visit, changed in place.

    Returns:
        What changed, by reason.
    """
    changed: Counter = Counter()
    if filtration is None or filtration >= A_FAILING_FILTRATION:
        return changed
    standing = [order for order in encounter.get("medications") or []
                if MORPHINE.search(str(order.get("drug_name") or ""))
                and A_SCHEDULE_TOO_OFTEN_FOR_A_FAILING_KIDNEY.search(
                    str(order.get("frequency") or ""))]
    if not standing:
        return changed
    ordered = [float(order.get("dosage") or 0.0) for order in standing]
    if the_note_says_it_was_given_as_needed(encounter, ordered):
        for order in standing:
            order["frequency"] = AS_NEEDED
            changed["morphine ordered as its own note says it was given"] += 1
        changed["the note followed the order"] += _the_schedule_in_a_highlight_as_needed(planned)
        return changed
    for order in standing:
        order["dosage"] = the_dose_a_failing_kidney_allows(float(order.get("dosage") or 0.0))
        order["frequency"] = THE_INTERVAL_A_FAILING_KIDNEY_ALLOWS
        changed["morphine held to the dose and interval a failing kidney allows"] += 1
    changed["the note followed the order"] += _the_morphine_prose_follows(
        encounter, planned, ordered)
    return changed


def the_pyelonephritis_given_a_drug_that_reaches_it(encounter: Dict[str, Any]) -> int:
    """Treat a kidney infection with a drug that gets into the kidney.

    Nitrofurantoin is concentrated in the urine and reaches almost no tissue, which is what makes
    it a good drug for a bladder infection and the wrong one for a pyelonephritis: the infection is
    in the kidney itself. Thirty records discharge a pyelonephritis on it, most of them after the
    intravenous ceftriaxone that was treating it properly, and one note in the corpus already says
    in as many words that it does not reach the kidney. Cefixime is the oral cephalosporin this
    corpus steps down to, and it is given once a day. It is the substitute here rather than the
    amoxicillin-clavulanate this module gives when a failing kidney cannot clear nitrofurantoin,
    because these cultures report the organism sensitive to ceftriaxone: a cephalosporin is the
    step-down the record's own sensitivities support.

    A culture reporting the organism sensitive to nitrofurantoin is not a prescription and is left
    alone: only a dose written beside the drug is read as one.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders and passages changed.
    """
    coded = " ; ".join(str(diagnosis.get("name") or "")
                       for diagnosis in encounter["metadata"].get("diagnoses") or ())
    if not THE_KIDNEY_ITSELF_IS_INFECTED.search(coded):
        return 0
    changed = 0
    for order in encounter.get("medications") or []:
        if NITROFURANTOIN.search(str(order.get("drug_name") or "")):
            order.update({"drug_name": REACHES_THE_KIDNEY, "dosage": A_CEFIXIME_DOSE,
                          "dosage_unit": "mg", "frequency": ONCE_A_DAY})
            changed += 1
    note = (encounter.get("note") or {}).get("note") or {}
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        settled = NITROFURANTOIN_IS_PRESCRIBED.sub(_the_cefixime_written, written)
        settled = NITROFURANTOIN_IS_CONTINUED.sub(
            lambda found: (REACHES_THE_KIDNEY.capitalize() if found.group(0)[0].isupper()
                           else REACHES_THE_KIDNEY), settled)
        if settled != written:
            note[field] = settled
            changed += 1
    return changed


def corrected_for(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Lets every one of one patient's orders be a drug that patient can take.

    Args:
        patient: The patient, whose plan is changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    cirrhosis = bool(CIRRHOSIS.search(" | ".join(
        str(condition) for condition in patient.get("medical_conditions") or [])))
    measured = the_filtration_rates_in(encounters)
    mrn = str(patient.get("mrn_no") or "")
    for encounter in encounters or []:
        filtration = the_filtration_rate_by(_days_ago(encounter), measured)
        one_at_a_time = read_one_at_a_time(mrn, encounter)
        if one_at_a_time:
            changed["a sentence read and rewritten one at a time"] += one_at_a_time
        rewrites: List[Tuple[re.Pattern, str]] = []
        sustained = is_sustained_below(_days_ago(encounter), measured)
        planned = the_planned_event(
            patient.get("expected_event_timeline"),
            int((encounter.get("metadata") or {}).get("event_index") or 0))
        held = the_enoxaparin_held_to_the_filtration(encounter, filtration)
        if held:
            changed["enoxaparin given once a day, as the filtration allows"] += held
        changed.update(the_morphine_held_to_the_filtration(encounter, filtration, planned))
        weight = (encounter.get("vitals") or {}).get("weight_kg")
        for order in encounter.get("medications") or []:
            instead = what_to_give_instead(order, cirrhosis, filtration, sustained,
                                           weight if isinstance(weight, (int, float)) else None)
            if instead is None:
                continue
            was = str(order.get("drug_name") or "")
            dosage, unit = float(order.get("dosage") or 0.0), str(order.get("dosage_unit") or "")
            if not _as_written(order, instead):
                continue
            if was == instead.drug:
                changed[f"{instead.because}, corrected to "
                        f"{_as_a_figure(instead.dosage)} {instead.unit}"] += 1
                continue
            changed[f"{was.split()[0].lower()} -> {instead.drug}, for {instead.because}"] += 1
            rewrites.extend(the_prose_for(was, dosage, unit, instead))
        reaching = the_pyelonephritis_given_a_drug_that_reaches_it(encounter)
        if reaching:
            changed["a pyelonephritis given a drug that reaches the kidney"] += reaching
        withdrawn = _naloxone_withdrawn(encounter)
        if withdrawn:
            changed["naloxone withdrawn from a tramadol seizure"] += withdrawn
        if rewrites:
            changed["the note followed the order"] += _prose_follows(encounter, planned, rewrites)
            changed["the note followed the order"] += _highlights_follow(planned, rewrites)
        moved = the_precaution_follows(encounter, mrn)
        if moved:
            changed["a precaution that belonged to the drug replaced"] += moved
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Lets one cohort's orders be drugs its patients can take.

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
        changed.update(corrected_for(patient, emr.get(patient["mrn_no"])))
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return dict(changed.most_common())


def main() -> None:
    """Let every order be a drug the patient it is written for can take."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
