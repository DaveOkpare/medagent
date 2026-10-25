"""
Stops an order giving a drug the patient's own kidneys or liver forbid.

A hundred and forty-seven orders give a drug that the record, at the moment of the order, says must
not be given. The test is always the number already in the chart.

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
INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS = InsteadGive(PARACETAMOL, 500.0, "mg", None, "cirrhosis")
INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE = InsteadGive(
    PARACETAMOL, 1000.0, "mg", None, "a filtration rate under 30")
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


def what_to_give_instead(order: Dict[str, Any], cirrhosis: bool, filtration: Optional[float],
                         sustained: bool = False) -> Optional[InsteadGive]:
    """What to give instead of an order the patient's kidneys or liver forbid.

    Args:
        order: The drug order.
        cirrhosis: Whether the problem list carries cirrhosis.
        filtration: The filtration rate recorded by the time of the order.
        sustained: Whether that rate is the patient's new level rather than one bad day.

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
        if cirrhosis:
            return INSTEAD_OF_AN_NSAID_IN_CIRRHOSIS
        if failing:
            return INSTEAD_OF_AN_NSAID_IN_KIDNEY_FAILURE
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
    before = (order.get("drug_name"), order.get("dosage"), order.get("dosage_unit"),
              order.get("frequency"))
    order["drug_name"] = instead.drug
    order["dosage"] = instead.dosage
    order["dosage_unit"] = instead.unit
    if instead.frequency is not None:
        order["frequency"] = instead.frequency
    return before != (order.get("drug_name"), order.get("dosage"), order.get("dosage_unit"),
                      order.get("frequency"))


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
    formulation += rf"tablets?|capsules?|suspension))?"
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
        held = the_enoxaparin_held_to_the_filtration(encounter, filtration)
        if held:
            changed["enoxaparin given once a day, as the filtration allows"] += held
        for order in encounter.get("medications") or []:
            instead = what_to_give_instead(order, cirrhosis, filtration, sustained)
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
            planned = the_planned_event(
                patient.get("expected_event_timeline"),
                int((encounter.get("metadata") or {}).get("event_index") or 0))
            changed["the note followed the order"] += _prose_follows(encounter, planned, rewrites)
            changed["the note followed the order"] += _highlights_follow(planned, rewrites)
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
