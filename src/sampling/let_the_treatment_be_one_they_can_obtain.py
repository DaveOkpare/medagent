"""
Prescribes what each patient can actually get, where the record prescribed what they cannot.

A review said the corpus orders resource-heavy care for uninsured rural patients. Measured drug by
drug, most of that charge does not hold, and the part that does holds hard.

What the corpus was right about. Donepezil is a generic costing a few dollars a month and
registered across the region, so twenty-nine orders of it for Alzheimer's disease stay. Succimer
for lead poisoning is the oral chelator the World Health Organization recommends and the one
Medecins Sans Frontieres ran its Zamfara programmes on, in these very countries, so its seven
orders stay. The product given for tetanus is human tetanus immunoglobulin, which is the correct
product and not the intravenous immunoglobulin a first pass mistook it for. And twenty-five of the
thirty-four immunoglobulin courses go to patients whose insurance or means support them.

What it was wrong about, and what this pass does.

Ninety-three orders of a direct oral anticoagulant. Apixaban costs thirty to eighty dollars a
month and no public scheme in these countries lists it. Fifty-three of those orders go to insured
urban patients who can carry it and are left alone. Forty-one go to people who cannot: an
uninsured subsistence farmer in rural Ethiopia, an uninsured labourer in Kinshasa, a man on
Ethiopian community-based insurance whose formulary is the national essential medicines list. They
get warfarin, which is on that list, costs about two dollars a month, and is what atrial
fibrillation is actually anticoagulated with across most of the continent. Its price is an
international normalised ratio every month, which the notes now arrange and which a patient three
hours from a district laboratory does not get perfectly -- and saying so is the realism the review
was asking for.

PT000428 was already on warfarin at five visits and apixaban at nine, with nothing in between to
explain the change. He is uninsured in Kinshasa and he has cirrhosis, where apixaban is cautioned
and the baseline clotting is deranged, so warfarin throughout settles the contradiction and the
affordability together. His note also ordered insulin isophane at five hundred milligrams by mouth,
which is neither a route nor a unit insulin has; it is ten units subcutaneously.

Four immunoglobulin courses. A five-day course runs to several thousand dollars, and these four
patients are uninsured and on subsistence incomes. One of them, PT000294, asks in his own note
whether he can afford it, and the plan answers that the national health programme supplies it free
-- which no Nigerian scheme does. So those four are managed the way such patients are managed:
respiratory surveillance, thromboprophylaxis they already had, physiotherapy, and a note that says
immunoglobulin was indicated and could not be got. The eight uninsured lower-middle-income families
keep theirs, because an urban family raising that money is a real thing that happens, and a corpus
where everybody gets it and a corpus where nobody does are both less true than one with each.

Four orders of linagliptin, which this project introduced itself when it took metformin away from
failing kidneys. Linagliptin is brand-only at around forty dollars a month, so the substitution
made affordability worse than the problem it fixed, and both patients are uninsured. PT000117 has
a filtration rate of twenty-nine and gets gliclazide. PT000376 has a filtration rate of ten and is
thirty-four weeks pregnant, where no oral agent belongs at all, and gets insulin.

One order of remdesivir, for an uninsured nineteen-year-old with unconfirmed COVID-19. It was not
purchasable for him and it is not indicated on suspicion, so he gets the dexamethasone and oxygen
that Nigerian wards actually gave.

Two things this pass had wrong until a later audit. It rewrote the note and nothing else, so an
order's stated reason, a nursing line, a planned visit's summary and a conversation's recap were
left naming apixaban, linagliptin and remdesivir for patients taken off all three. And six records
beyond the one it noticed carry two or three anticoagulants across a single timeline, PT000124
alternating warfarin and apixaban eight times -- a change a record is entitled to make once, in one
direction, and describe, and none of these describes it.

Usage:
    python src/sampling/let_the_treatment_be_one_they_can_obtain.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_name_and_the_faith_belong_to_the_people import every_string_in

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# The corpus writes a narrow no-break space between a figure and its unit and a no-break hyphen
# inside a word like "follow-up". A quoted sentence typed with ordinary spacing matches neither,
# and a pattern that matches nothing is a correction that never happens.
ANY_WHITESPACE = re.compile(r"\s+")
_GAP = r"[\s ]"
A_HYPHEN = r"[‐-―-]"


def as_written_anywhere(sentence: str) -> re.Pattern:
    """One quoted sentence, matching however its spacing and hyphens are typed.

    Args:
        sentence: The sentence as it is quoted in this module.

    Returns:
        A pattern matching it with any kind of space between its words.
    """
    words = (re.escape(word).replace("\\-", A_HYPHEN)
             for word in ANY_WHITESPACE.split(sentence.strip()))
    return re.compile(r"[\s ]+".join(words))


class AsItShouldRead(NamedTuple):
    """What one order should say instead of what it says.

    Attributes:
        drug: The drug that can be obtained.
        dosage: Its dose.
        unit: The unit that dose is counted in.
        route: How it is given, or `None` to keep the route the order has.
        frequency: How often, or `None` to keep it.
        duration: For how long, or `None` to keep it.
    """

    drug: str
    dosage: float
    unit: str
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None


WARFARIN = AsItShouldRead("warfarin", 5.0, "mg", "oral", "once daily", "long-term")
# Warfarin is dosed to a target ratio rather than to a number of milligrams, so every sentence that
# named a fixed twice-daily dose has to say what the dose is now chosen against.
TO_A_TARGET = "titrated to an INR of 2-3"
A_DIRECT_ORAL_ANTICOAGULANT = re.compile(r"apixaban|rivaroxaban|dabigatran|edoxaban", re.I)
# "apixaban 5 mg PO twice daily", "apixaban 5 mg BID", "rivaroxaban 20 mg orally once daily".
_A_ROUTE = rf"(?:{_GAP}*(?:PO|P\.O\.|oral(?:ly)?|by{_GAP}mouth))?"
_A_SCHEDULE = rf"(?:{_GAP}*(?:twice{_GAP}daily|once{_GAP}daily|BID|BD|bd|b\.d\.|daily))?"
THE_DOSE_OF_A_DOAC = re.compile(
    rf"\b(apixaban|rivaroxaban)\b{_GAP}*\d+(?:\.\d+)?{_GAP}*mg{_A_ROUTE}{_A_SCHEDULE}", re.I)
# What the two schemes that cover these patients will pay for. Ethiopian community-based insurance
# and the Ghanaian and Nigerian national schemes reimburse against a national essential medicines
# list, which carries warfarin and does not carry any direct oral anticoagulant.
A_SCHEME_THAT_PAYS_FOR_THE_ESSENTIAL_LIST_ONLY = ("PT000301",)
# Five more name one only in a discharge plan, as anticoagulation to begin once the bleeding risk
# has been assessed. Four of the five are uninsured, so the plan is as far out of their reach as an
# order would have been; the fifth is on South African medical aid, which pays for it.
CANNOT_OBTAIN_A_DOAC = ("PT000056", "PT000058", "PT000098", "PT000118", "PT000119", "PT000175",
                        "PT000192", "PT000197", "PT000301", "PT000428", "PT000434", "EV000144")
# Sentences that reasoned about a direct oral anticoagulant's own monitoring, which warfarin does
# not share: it is watched by a clotting ratio and not by a filtration rate.
AS_THESE_NOTES_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    ("significant renal impairment (eGFR <30) would necessitate dose adjustment of warfarin.",
     "warfarin needs no adjustment for a filtration rate, but a falling one raises his bleeding "
     "risk and tightens how often the ratio is checked."),
    ("Initiate warfarin 5 mg PO once daily, titrated to an INR of 2-3 for stroke prophylaxis "
     "(renal function acceptable).",
     "Initiate warfarin 5 mg PO once daily for stroke prophylaxis, overlapping with enoxaparin "
     "until the ratio reaches 2, then titrated to an INR of 2-3 and checked monthly."),
    ("- Warfarin 5 mg PO once daily, titrated to an INR of 2-3 (renal function satisfactory)",
     "- Warfarin 5 mg PO once daily, titrated to an INR of 2-3 (ratio in range)"),
    ("persist with warfarin 5 mg PO once daily, titrated to an INR of 2-3 and arrange annual "
     "renal function review to ensure ongoing suitability;",
     "persist with warfarin, titrated to an INR of 2-3, and arrange the monthly ratio at the "
     "district hospital, which is three hours away and which he reaches less often than monthly;"),
    ("check renal function (creatinine/eGFR) before next warfarin refill.",
     "check the clotting ratio before each warfarin refill, read against the baseline his "
     "cirrhosis already sets."),
    ("Start oral anticoagulation with warfarin 5 mg PO once daily, titrated to an INR of 2-3, "
     "given normal renal function and no high bleeding risk identified.",
     "Start oral anticoagulation with warfarin 5 mg PO once daily, titrated to an INR of 2-3, "
     "with no high bleeding risk identified; she is uninsured, and warfarin is the anticoagulant "
     "the health centre both stocks and can monitor."),
    ("Unspecified atrial fibrillation - rate controlled, anticoagulated with warfarin.",
     "Unspecified atrial fibrillation - rate controlled, anticoagulated with warfarin. His "
     "cirrhosis both raises his bleeding risk and lifts his baseline clotting ratio, so the target "
     "is read against that baseline rather than against a normal one."),
    ("insulin isophane 500 mg oral twice daily",
     "insulin isophane 10 units subcutaneously twice daily"),
)
# Insulin is not counted in milligrams and is not swallowed.
# One of this patient's fourteen anticoagulant orders names the salt and the other thirteen do
# not, which reads as two drugs in one record.
A_DRUG_UNDER_TWO_NAMES = {"warfarin sodium": "warfarin"}
AN_INSULIN_MISTYPED = {("PT000428", 23): AsItShouldRead(
    "insulin isophane", 10.0, "units", "subcutaneous", "twice daily")}

# Six more records carry two or three anticoagulants across one timeline with nothing between them
# to explain the change -- PT000124 alternates warfarin and apixaban eight times, and two records
# carry all three drugs. A patient really can be moved from warfarin to a direct oral
# anticoagulant, and many were over these years, but that is one change in one direction and none
# of these records describes it. Each therefore carries the one drug its own record uses at most of
# its visits, which for all six is a drug their insurance covers.
THE_ONE_ANTICOAGULANT = {"PT000124": "apixaban", "PT000220": "apixaban", "PT000278": "apixaban",
                         "PT000288": "apixaban", "PT000357": "warfarin", "PT000453": "apixaban"}
AS_EACH_ANTICOAGULANT_IS_PRESCRIBED = {
    "apixaban": AsItShouldRead("apixaban", 5.0, "mg", "oral", "twice daily", "long-term"),
    "warfarin": WARFARIN,
}
HOW_EACH_ONE_READS = {"apixaban": "apixaban 5 mg PO twice daily",
                      "warfarin": f"warfarin 5 mg PO once daily, {TO_A_TARGET}"}
AN_ANTICOAGULANT = re.compile(r"\b(apixaban|rivaroxaban|warfarin(?:\s+sodium)?)\b", re.I)
# The whole order as a sentence states it, so a switch takes the dose and the schedule with it.
THE_DOSE_OF_AN_ANTICOAGULANT = re.compile(
    rf"\b(apixaban|rivaroxaban|warfarin(?:{_GAP}+sodium)?)\b{_GAP}*\d+(?:\.\d+)?{_GAP}*mg"
    rf"{_A_ROUTE}{_A_SCHEDULE}(?:,?{_GAP}*titrated{_GAP}to{_GAP}an{_GAP}INR{_GAP}of{_GAP}2-3)?",
    re.I)

IMMUNOGLOBULIN = re.compile(r"\bIVIG\b|intravenous immunoglobulin|immune globulin|"
                            r"immunoglobulin \(IVIG\)", re.I)
# Human tetanus immunoglobulin is a different product, correctly ordered, and not this.
FOR_TETANUS = re.compile(r"tetanus", re.I)
CANNOT_OBTAIN_IMMUNOGLOBULIN = {
    ("PT000237", 11): (
        ("She has been commenced on intravenous immunoglobulin at a dose of 25 g daily for five "
         "days and subcutaneous enoxaparin 40 mg daily until she regains mobility, both of which "
         "have been verified as being taken as prescribed.",
         "Immunoglobulin is what would shorten this illness and she cannot obtain it: a five-day "
         "course costs more than her household earns in a year and she carries no cover. She is "
         "therefore managed supportively, with four-hourly forced vital capacity and a "
         "single-breath count at the bedside, and subcutaneous enoxaparin 40 mg daily until she "
         "regains mobility, which has been verified as being taken as prescribed."),),
    ("PT000239", 1): (
        ("• Serum electrolytes and renal function - baseline before IVIG.",
         "• Serum electrolytes and renal function - baseline."),
        ("• Immunoglobulin (IVIG) 25 g IV once daily for 5 days (started now).",
         "• Immunoglobulin is indicated and is not obtainable for him: he is uninsured and the "
         "course costs several years of his income. Supportive care instead - hourly single-breath "
         "count, four-hourly forced vital capacity with intubation if it falls below 15 mL/kg, "
         "enoxaparin 40 mg subcutaneously daily, two-hourly turning and passive limb "
         "physiotherapy."),),
    ("PT000294", 11): (
        ("Continue intravenous immunoglobulin 25 g IV once daily for a total of 5 days - the "
         "national health programme supplies IVIG at no cost to the patient.",
         "His scepticism about the cost is well founded: no Nigerian scheme supplies "
         "immunoglobulin, he is uninsured, and a five-day course is beyond him. It is what the "
         "illness calls for and he will not be getting it, so he is managed supportively - "
         "four-hourly forced vital capacity, enoxaparin 40 mg subcutaneously daily, two-hourly "
         "turning and passive physiotherapy - and told plainly that this is why."),
        ("Follow-up appointment in one week to reassess strength, respiratory function and need "
         "for continued IVIG or additional interventions.",
         "Follow-up appointment in one week to reassess strength and respiratory function, and to "
         "reconsider immunoglobulin should the family raise the cost of a course."),),
    ("PT000634", 1): (
        ("Management plan is directed at halting immune-mediated nerve damage with intravenous "
         "immunoglobulin (IVIG) and preventing thrombo-embolic complications with enoxaparin.",
         "Immunoglobulin would halt the immune-mediated nerve damage and he cannot obtain it, so "
         "management is supportive: respiratory surveillance, enoxaparin to prevent "
         "thrombo-embolic complications, and passive physiotherapy to the weak limbs."),
        ("• Serum electrolytes and renal function - baseline before IVIG.",
         "• Serum electrolytes and renal function - baseline."),
        ("• Immunoglobulin (IVIG) 25 g IV once daily for 5 days (already ordered).",
         "• Immunoglobulin withheld for cost, which he has been told: a course is several years of "
         "his income and he is uninsured. Four-hourly forced vital capacity instead, with "
         "intubation if it falls below 15 mL/kg."),),
}

# Linagliptin is brand-only at around forty dollars a month, which is dearer than the metformin it
# was brought in to replace, and neither patient is insured. At a filtration rate of twenty-nine a
# cheap sulfonylurea is usable with care; at ten, and in pregnancy, only insulin is.
INSTEAD_OF_LINAGLIPTIN = {
    "PT000117": AsItShouldRead("gliclazide", 40.0, "mg", "oral", "once daily"),
    "PT000376": AsItShouldRead("insulin isophane", 10.0, "units", "subcutaneous", "once daily"),
}
A_LINAGLIPTIN = re.compile(rf"\blinagliptin\b(?:{_GAP}*5{_GAP}*mg)?"
                           rf"(?:{_GAP}*(?:PO|oral(?:ly)?))?(?:{_GAP}*once{_GAP}daily)?", re.I)
AS_THE_DIABETES_NOTES_SHOULD_READ = {
    "PT000117": (
        ("Start gliclazide 40 mg once daily, which needs no adjustment at any filtration rate.",
         "Start gliclazide 40 mg PO once daily, which the clinic stocks and he can afford, warning "
         "him that it can drop the sugar too far at this filtration rate and teaching him what "
         "that feels like."),),
    "PT000376": (
        ("Stop metformin at a filtration rate of 10 and start insulin isophane 10 units once "
         "daily;",
         "Stop metformin at a filtration rate of 10 and start insulin isophane 10 units "
         "subcutaneously at night;"),
        # The first draft of this sentence said no tablet is safe in pregnancy, which is wrong --
        # metformin is used in pregnancy routinely. It is the filtration rate of 10 that rules the
        # tablets out, and the pregnancy that makes insulin the comfortable choice rather than the
        # forced one. It also left behind advice to take the dose with meals against stomach upset,
        # which belonged to the metformin and not to an insulin given at night.
        ("subcutaneously at night; at this filtration rate, and at thirty-four weeks pregnant, no "
         "tablet is safe and insulin is what both allow; advise taking with meals to reduce GI "
         "upset.",
         "subcutaneously at night. At a filtration rate of 10 neither metformin nor a sulfonylurea "
         "is safe, and insulin is in any case what the pregnancy allows; teach her and her husband "
         "to recognise a low sugar and to treat it."),
        ("Metformin has been stopped at a filtration rate of 10 and replaced with insulin isophane "
         "10 units once daily, alongside lisinopril 10 mg daily and atorvastatin 20 mg daily.",
         "Metformin has been stopped at a filtration rate of 10 and replaced with insulin isophane "
         "10 units at night, alongside lisinopril 10 mg daily and atorvastatin 20 mg daily."),),
}

# Remdesivir was not purchasable for an uninsured nineteen-year-old and is not indicated for a
# COVID-19 infection nobody confirmed.
A_REMDESIVIR = re.compile(r"\bremdesivir\b", re.I)
INSTEAD_OF_REMDESIVIR = {"PT000348": AsItShouldRead(
    "dexamethasone", 6.0, "mg", "intravenous", "once daily", "10 days")}
AS_THE_COVID_NOTE_SHOULD_READ = (
    ("• Antiviral therapy per protocol: remdesivir 200 mg IV day 1 then 100 mg IV daily for 5 "
     "days.",
     "• Dexamethasone 6 mg IV once daily for up to ten days while he needs oxygen, which is the "
     "treatment with a mortality benefit and the one the ward has. Remdesivir is neither "
     "purchasable for him nor indicated on an unconfirmed infection."),)


def the_one_anticoagulant_throughout(mrn: str, holders: Tuple[Any, ...]) -> Counter:
    """Writes one anticoagulant through a record that named two or three of them.

    Every string in the record is read, not only the note: an order's reason, a nursing line, a
    planned visit's summary and a conversation's recap each name the drug, and a pass that rewrote
    the note alone left the rest of the record naming what the patient is no longer on.

    Args:
        mrn: The patient's record number.
        holders: The patient, their visits and their conversations, changed in place.

    Returns:
        What changed.
    """
    wanted = THE_ONE_ANTICOAGULANT.get(mrn)
    if wanted is None:
        return Counter()
    changed: Counter = Counter()
    reads = HOW_EACH_ONE_READS[wanted]
    for holder in holders:
        for order in every_order_anywhere(holder):
            if (AN_ANTICOAGULANT.search(str(order.get("drug_name") or ""))
                    and str(order.get("drug_name") or "").lower() != wanted):
                as_the_order_should_read(order, AS_EACH_ANTICOAGULANT_IS_PRESCRIBED[wanted])
                changed[f"an order brought onto the one anticoagulant: {wanted}"] += 1
        for container, key, written in list(every_string_in(holder)):
            if not AN_ANTICOAGULANT.search(written):
                continue
            corrected = THE_DOSE_OF_AN_ANTICOAGULANT.sub(
                lambda found: (reads[0].upper() + reads[1:] if found.group(1)[0].isupper()
                               else reads), written)
            corrected = AN_ANTICOAGULANT.sub(
                lambda found: (wanted.capitalize() if found.group(1)[0].isupper() else wanted),
                corrected)
            if corrected != written:
                container[key] = corrected
                changed["a passage brought onto the one anticoagulant"] += 1
    return changed


def every_order_anywhere(held: Any) -> Any:
    """Every medication order anywhere inside a record."""
    if isinstance(held, dict):
        for key, value in held.items():
            if key == "medications" and isinstance(value, list):
                for order in value:
                    if isinstance(order, dict):
                        yield order
            else:
                yield from every_order_anywhere(value)
    elif isinstance(held, list):
        for value in held:
            yield from every_order_anywhere(value)


def the_rest_of_the_record_follows(mrn: str, holders: Tuple[Any, ...]) -> Counter:
    """Carries every substitution this pass made into the rest of the record.

    The note is one of several places a record names a drug. The others -- the reason written on a
    laboratory order, a nursing line, a planned visit's summary, a conversation's recap -- were
    left naming apixaban, linagliptin and remdesivir for patients taken off all three.

    Args:
        mrn: The patient's record number.
        holders: The patient, their visits and their conversations, changed in place.

    Returns:
        What changed.
    """
    pairs: List[Tuple[re.Pattern, str]] = []
    if mrn in CANNOT_OBTAIN_A_DOAC:
        pairs.append((THE_DOSE_OF_AN_ANTICOAGULANT, HOW_EACH_ONE_READS["warfarin"]))
        pairs.append((A_DIRECT_ORAL_ANTICOAGULANT, "warfarin"))
    instead = INSTEAD_OF_LINAGLIPTIN.get(mrn)
    if instead is not None:
        pairs.append((A_LINAGLIPTIN,
                      f"{instead.drug} {instead.dosage:g} {instead.unit} {instead.frequency}"))
    if mrn in INSTEAD_OF_REMDESIVIR:
        pairs.append((A_REMDESIVIR, "dexamethasone"))
    if not pairs:
        return Counter()
    changed: Counter = Counter()
    for holder in holders:
        for container, key, written in list(every_string_in(holder)):
            corrected = written
            for pattern, instead_text in pairs:
                corrected = pattern.sub(
                    lambda found, instead_text=instead_text: (
                        instead_text[0].upper() + instead_text[1:]
                        if found.group(0)[0].isupper() else instead_text),
                    corrected)
            if corrected != written:
                container[key] = corrected
                changed["a passage outside the note followed the substitution"] += 1
    return changed


def every_order(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The medication orders written at one visit."""
    return encounter.get("medications") or []


def every_passage(encounter: Dict[str, Any], timeline: Any = None) -> Iterable[Dict[str, Any]]:
    """Every holder of prose belonging to one visit."""
    yield ((encounter.get("note") or {}).get("note")) or {}


A_SENTENCE_ENDS = re.compile(r"(?<=[.;:])\s+")


def said_once(written: str, passage: str) -> str:
    """Each sentence of a replacement collapsed to a single copy wherever it has been repeated.

    A rewrite that appends to the words it matches can append its own tail again, so the repeat
    to look for is a single sentence of the replacement rather than the whole of it.

    Args:
        written: The passage to repair.
        passage: The replacement whose sentences may appear more than once in a row.

    Returns:
        The passage with each run of repeats reduced to one.
    """
    for sentence in A_SENTENCE_ENDS.split(passage):
        if len(sentence) < 2:
            continue
        for separator in (" ", ""):
            doubled = f"{sentence}{separator}{sentence}"
            while doubled in written:
                written = written.replace(doubled, sentence)
    return written


def rewritten(holder: Dict[str, Any], sentences: Iterable[Tuple[str, str]]) -> int:
    """Replaces each quoted sentence wherever it appears in one holder of prose.

    A replacement that opens with the words it replaces still matches itself, so a rewrite that
    only appends would append again on the next run. Every sentence is therefore collapsed to a
    single copy first and skipped if it is already there, which keeps this pass settling in one
    run and repairs a passage an earlier run had already doubled.

    Args:
        holder: A mapping of field to prose, changed in place.
        sentences: What each passage should say instead.

    Returns:
        How many fields changed.
    """
    changed = 0
    for field, written in list(holder.items()):
        if not isinstance(written, str):
            continue
        corrected = written
        for was, instead in sentences:
            corrected = said_once(corrected, instead)
            if instead in corrected:
                continue
            corrected = as_written_anywhere(was).sub(
                lambda _found, instead=instead: instead, corrected)
        if corrected != written:
            holder[field] = corrected
            changed += 1
    return changed


def as_the_order_should_read(order: Dict[str, Any], should: AsItShouldRead) -> None:
    """Rewrites one order to the drug and dose the patient can obtain.

    Args:
        order: The order, changed in place.
        should: What it should say.
    """
    order["drug_name"] = should.drug
    order["dosage"] = should.dosage
    order["dosage_unit"] = should.unit
    for field, value in (("route", should.route), ("frequency", should.frequency),
                         ("duration", should.duration)):
        if value is not None:
            order[field] = value


def _the_dose_of_a_doac_rewritten(written: str) -> str:
    """One passage with every fixed dose of a direct oral anticoagulant read as warfarin."""
    def _as_warfarin(found: re.Match) -> str:
        named = "Warfarin" if found.group(1)[0].isupper() else "warfarin"
        return f"{named} {WARFARIN.dosage:g} mg PO once daily, {TO_A_TARGET}"
    return THE_DOSE_OF_A_DOAC.sub(_as_warfarin, written)


def the_anticoagulant_they_can_obtain(encounter: Dict[str, Any]) -> Counter:
    """Puts one visit's anticoagulation onto the drug the patient can get and the lab can watch.

    Args:
        encounter: The visit, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for order in every_order(encounter):
        if A_DIRECT_ORAL_ANTICOAGULANT.search(str(order.get("drug_name") or "")):
            as_the_order_should_read(order, WARFARIN)
            changed["a direct oral anticoagulant became warfarin"] += 1
    for holder in every_passage(encounter):
        for field, written in list(holder.items()):
            if not isinstance(written, str) or not A_DIRECT_ORAL_ANTICOAGULANT.search(written):
                continue
            corrected = _the_dose_of_a_doac_rewritten(written)
            corrected = A_DIRECT_ORAL_ANTICOAGULANT.sub(
                lambda found: "Warfarin" if found.group(0)[0].isupper() else "warfarin", corrected)
            if corrected != written:
                holder[field] = corrected
                changed["the note followed the anticoagulant"] += 1
    return changed


def the_immunoglobulin_withdrawn(mrn: str, encounter: Dict[str, Any]) -> Counter:
    """Withdraws an immunoglobulin course the patient cannot obtain, and says so in the note.

    The thromboprophylaxis each of these visits already ordered carries on, so withdrawing the
    course leaves the supportive half of the treatment standing rather than leaving nothing.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.

    Returns:
        What changed.
    """
    event = int(((encounter.get("metadata") or {}).get("event_index")) or 0)
    sentences = CANNOT_OBTAIN_IMMUNOGLOBULIN.get((mrn, event))
    if sentences is None:
        return Counter()
    changed: Counter = Counter()
    orders = every_order(encounter)
    kept = [order for order in orders
            if not (IMMUNOGLOBULIN.search(str(order.get("drug_name") or ""))
                    and not FOR_TETANUS.search(str(order.get("drug_name") or "")))]
    if len(kept) != len(orders):
        encounter["medications"] = kept
        changed["an immunoglobulin course withdrawn for cost"] += len(orders) - len(kept)
    for holder in every_passage(encounter):
        if rewritten(holder, sentences):
            changed["the note said why it was withheld"] += 1
    return changed


def the_diabetes_drug_they_can_obtain(mrn: str, encounter: Dict[str, Any]) -> Counter:
    """Puts one visit's diabetes treatment onto what an uninsured patient can obtain.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.

    Returns:
        What changed.
    """
    should = INSTEAD_OF_LINAGLIPTIN.get(mrn)
    if should is None:
        return Counter()
    changed: Counter = Counter()
    for order in every_order(encounter):
        if "linagliptin" in str(order.get("drug_name") or "").lower():
            as_the_order_should_read(order, should)
            changed[f"linagliptin became {should.drug}"] += 1
    instead = f"{should.drug} {should.dosage:g} {should.unit} {should.frequency}"
    for holder in every_passage(encounter):
        for field, written in list(holder.items()):
            if not isinstance(written, str) or "linagliptin" not in written.lower():
                continue
            corrected = A_LINAGLIPTIN.sub(
                lambda found, instead=instead: (instead[0].upper() + instead[1:]
                                                if found.group(0)[0].isupper() else instead),
                written)
            if corrected != written:
                holder[field] = corrected
                changed["the note followed the diabetes drug"] += 1
        rewritten(holder, AS_THE_DIABETES_NOTES_SHOULD_READ.get(mrn, ()))
    return changed


def the_antiviral_they_can_obtain(mrn: str, encounter: Dict[str, Any]) -> Counter:
    """Replaces an unpurchasable antiviral with the treatment that has a mortality benefit.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.

    Returns:
        What changed.
    """
    should = INSTEAD_OF_REMDESIVIR.get(mrn)
    if should is None:
        return Counter()
    changed: Counter = Counter()
    for order in every_order(encounter):
        if A_REMDESIVIR.search(str(order.get("drug_name") or "")):
            as_the_order_should_read(order, should)
            changed["remdesivir became dexamethasone"] += 1
    for holder in every_passage(encounter):
        if rewritten(holder, AS_THE_COVID_NOTE_SHOULD_READ):
            changed["the note followed the antiviral"] += 1
    return changed


def named_the_one_way(encounter: Dict[str, Any]) -> Counter:
    """Names a drug the one way its record names it everywhere else.

    Args:
        encounter: The visit, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for order in every_order(encounter):
        named = str(order.get("drug_name") or "")
        instead = A_DRUG_UNDER_TWO_NAMES.get(named.lower())
        if instead:
            order["drug_name"] = instead
            changed["a drug named the one way its record names it"] += 1
    return changed


def the_insulin_retyped(mrn: str, encounter: Dict[str, Any]) -> Counter:
    """Gives a misordered insulin back its unit and its route.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.

    Returns:
        What changed.
    """
    event = int(((encounter.get("metadata") or {}).get("event_index")) or 0)
    should = AN_INSULIN_MISTYPED.get((mrn, event))
    if should is None:
        return Counter()
    changed: Counter = Counter()
    for order in every_order(encounter):
        if "isophane" not in str(order.get("drug_name") or "").lower():
            continue
        was = (order.get("dosage"), order.get("dosage_unit"), order.get("route"))
        as_the_order_should_read(order, should)
        if was != (order.get("dosage"), order.get("dosage_unit"), order.get("route")):
            changed["an insulin given back its unit and route"] += 1
    return changed


def obtainable_for(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Puts one patient's treatment onto what they can actually obtain.

    Args:
        patient: The patient.
        encounters: Their visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    mrn = str(patient.get("mrn_no") or "")
    for encounter in encounters or []:
        if mrn in CANNOT_OBTAIN_A_DOAC:
            changed.update(the_anticoagulant_they_can_obtain(encounter))
        changed.update(the_immunoglobulin_withdrawn(mrn, encounter))
        changed.update(the_diabetes_drug_they_can_obtain(mrn, encounter))
        changed.update(the_antiviral_they_can_obtain(mrn, encounter))
        changed.update(the_insulin_retyped(mrn, encounter))
        changed.update(named_the_one_way(encounter))
    return changed


def _the_remaining_sentences(emr: Dict[str, Any]) -> Counter:
    """Applies the hand-read sentences, after every drug name has already been rewritten."""
    changed: Counter = Counter()
    for encounters in emr.values():
        for encounter in encounters:
            for holder in every_passage(encounter):
                if rewritten(holder, AS_THESE_NOTES_SHOULD_READ):
                    changed["a hand-read sentence followed the change"] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Puts one cohort's treatment onto what its patients can obtain.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        mrn = str(patient.get("mrn_no") or "")
        changed.update(obtainable_for(patient, emr.get(mrn)))
        holders = (patient, emr.get(mrn) or [], seeds.get(mrn) or {})
        changed.update(the_one_anticoagulant_throughout(mrn, holders))
        changed.update(the_rest_of_the_record_follows(mrn, holders))
    changed.update(_the_remaining_sentences(emr))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seed_file, seeds)
    return dict(changed)


def main() -> None:
    """Let every treatment be one the patient can actually obtain."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
