"""
Resuscitates the hundred and four diarrhoeal admissions the corpus under-resuscitates.

Forty-five visits code cholera with severe dehydration. One is dosed per kilogram. The other
forty-four carry a flat crystalloid order -- "Ringer's lactate 1000 mL every 8 hours until
rehydrated" in thirty-four of them -- which at the weights recorded beside it comes to between ten
and twenty-two millilitres per kilogram, and two carry no intravenous fluid at all. The standard
for severe dehydration is a hundred millilitres per kilogram inside three hours: thirty over the
first thirty minutes, then seventy over the next two and a half. A litre every eight hours is not
a slower version of that; it is a fifth of it.

The corpus settles the target itself. Twenty-one of the forty-five already state the schedule in
their own plan -- "Ringer's lactate 100 mL/kg (approximately 4,500 mL) given as 30 mL/kg over the
first 30 minutes", "30 mL/kg over the first 30 minutes followed by..." -- while ordering a litre
every eight hours beside it, so for those the order is the only thing out of step. PT000136's
twelfth visit is the one dosed per kilogram, and even its second order reads a hundred millilitres
per kilogram where the guideline's remainder is seventy.

Seven doxycycline orders fall below the adult single dose of three hundred milligrams, in patients
of twelve to eighty-eight. Four are a child's milligrams per kilogram handed to an adult: two
milligrams per kilogram of PT000985's 62.7 kg is the hundred and twenty-five milligrams his record
carries, and EV000485's and PT001135's are the same arithmetic. The other three, at twelve, thirteen
and sixteen, are old enough and heavy enough for the adult dose.

Seven single-dose azithromycins fall below the adult gram in the same way, in patients of thirteen
to eighty-seven: PT000788's four hundred and fifty milligrams is six and a half per kilogram of a
67.6 kg man, and three others are twenty milligrams per kilogram of a thirteen- or fourteen-year-old
who is old enough for the flat dose. PT000030's note states the per-kilogram rule outright. Each
dose is quoted again in the visit's own prose and in its timeline highlight, so both follow the
order.

What this leaves: the twenty-nine visits coding some or moderate dehydration, which are oral
rehydration cases and take no intravenous bolus, every doxycycline at three hundred milligrams and
every azithromycin at a gram, which are right, and the twenty-two azithromycins at five hundred
milligrams once daily for enteric fever, which are a different regimen in a different illness.

Usage:
    python src/sampling/let_a_severe_dehydration_be_resuscitated.py [--dry-run]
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

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# Both halves have to be present. A diarrhoeal cause on its own may be mild; a fluid deficit on
# its own may be a ketoacidosis, a burn or a haemorrhage, and those take a different fluid
# altogether -- six such visits carry a "severe dehydration" phrase beside their real cause, and
# a hundred millilitres per kilogram of crystalloid would be the wrong treatment for every one.
A_DIARRHOEAL_CAUSE = ("cholera", "diarrhoea", "diarrhea", "gastroenteritis")
A_FLUID_DEFICIT = ("severe dehydration", "hypovolaemic shock", "hypovolemic shock",
                   "dehydration with hypovol", "severe acute watery")
ANOTHER_CAUSE_SETS_THE_FLUID = ("ketoacidosis", "hyperosmolar", "burn", "perforation",
                                "polytrauma", "haemorrhag", "hemorrhag", "trauma")
# The grade is read from the severity rather than from the diagnosis's wording. Forty-five visits
# say "severe dehydration" and all forty-five are graded here too, but ten more are graded Severe
# or Life Threatening while their diagnosis reads only "Cholera" -- and nine of those carry a
# hundred-millilitre bolus "as needed", which is a millilitre and a half per kilogram.
GRAVELY_ILL = ("Severe", "Life Threatening")
A_CRYSTALLOID = ("ringer", "hartmann", "lactate", "normal saline", "sodium chloride")
BY_VEIN = "intravenous"
# The two orders a hundred millilitres per kilogram inside three hours comes to.
THE_FIRST_HALF_HOUR = {"drug_name": "Ringer's lactate", "dosage": 30.0, "dosage_unit": "mL/kg",
                       "route": BY_VEIN, "frequency": "once only",
                       "duration": "over the first 30 minutes",
                       "adherence_status_verified": True}
THE_NEXT_TWO_AND_A_HALF = {"drug_name": "Ringer's lactate", "dosage": 70.0,
                           "dosage_unit": "mL/kg", "route": BY_VEIN,
                           "frequency": "continuous infusion",
                           "duration": "over the next 2.5 hours",
                           "adherence_status_verified": True}
THE_HIGHLIGHTS = ("Ringer's lactate 30 mL/kg once only",
                  "Ringer's lactate 70 mL/kg continuous infusion")
# The adult single dose, and the age from which a patient takes it.
A_SINGLE_ADULT_DOSE = 300.0
AN_ADULT_DOSE_FROM = 12
# The single-dose antibiotics a severe dehydration takes, and the flat dose each is given at from
# twelve years old. GTFCC's 2024 flowchart puts doxycycline at 300 mg and azithromycin at 1 g from
# twelve up, and both per kilogram below it, which is what the corpus's own orders already say:
# eleven adult azithromycins carry a gram and three children's sit within a milligram of 20 mg/kg.
THE_ADULT_SINGLE_DOSE = {"doxycyc": A_SINGLE_ADULT_DOSE, "azithro": 1000.0}
# Cholera is treated as well as rehydrated: a single dose shortens the illness and the shedding.
# Two visits coded cholera with a severe deficit order no antibiotic at all -- PT000740, seven
# years old, and PT000817 at seventy-three. The other thirty-two antibiotic-free severe diarrhoeas
# are acute gastroenteritis, which is rehydrated and not treated, so this is keyed on cholera being
# named rather than on the deficit. GTFCC puts the dose at 20 mg/kg of azithromycin below twelve.
A_CHOLERA_NAMED = "cholera"
# A cholera the diagnosis only wonders about is not one. EV000456 is coded "Acute gastroenteritis,
# unspecified" with "(possible cholera)" beside it and no outbreak in the note, and a gastroenteritis
# is rehydrated rather than treated, so a speculative naming does not earn an antibiotic.
A_CHOLERA_ONLY_WONDERED_AT = ("possible cholera", "suspected cholera", "query cholera",
                              "cholera suspected", "?cholera")
A_CHILDS_AZITHROMYCIN_PER_KG = 20.0
AN_ANTIBIOTIC = ("doxycyc", "azithro", "ciprofl", "erythromy", "tetracyc", "cotrimox", "ceftriax",
                 "chloramph", "norflox", "ofloxac", "furazolid", "amoxic", "metronid")
# A dose stated per kilogram is not a dose in milligrams, and raising one would leave its unit
# saying something else. Every one of the corpus's 238 such orders is written in milligrams.
AS_A_DOSE_IS_WRITTEN = "mg"

# How each note words the flat order, and the schedule in its place. Generated from the corpus's
# own spans so that no narrow no-break space is retyped, then read back one by one.
THE_FLUID_PHRASE_RESTATED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000085", 22, '1000\u202fmL every eight hours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000125", 18, '1000\u202fmL every 8\u202fh',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000125", 20, '1000\u202fmL every 8 hours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000149", 9, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000381", 10, '1000\u202fmL every 8\u202fh',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000156", 2, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000267", 6, '1000\u202fmL IV every 8\u202fhours',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000498", 3, '1000\u202fmL bolus was given, followed by 1000\u202fmL every 8\u202fh',
     '30\u202fmL/kg over the first 30\u202fminutes was given, followed by 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000509", 1, '1000\u202fmL every 8\u202fhours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000551", 1, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000583", 1, '1\u202f000\u202fmL every 8\u202fhours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000761", 1, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000812", 1, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000865", 1, '1000 mL every 8 h',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000891", 1, '1000\u202fmL every 8\u202fh (30\u202fmL/kg in first 30\u202fmin, then 100\u202fmL/kg over 3\u202fh)',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000909", 1, '1000\u202fmL every 8\u202fh',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000985", 1, '820\u202fmL every 8\u202fhours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT001120", 1, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT001352", 1, '1000\u202fmL q8h',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000393", 2, '1000\u202fmL every 8\u202fhours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000394", 1, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    # And the narratives, which word the volume without naming an interval, so the
    # schedule reads as the three hours it runs over rather than as two orders.
    ("PT000359", 7, '490\u202fmL',
     '100\u202fmL/kg over three hours'),
    ("PT000299", 5, '1000\u202fmL and oral',
     '100\u202fmL/kg over three hours and oral'),
    ("PT000817", 1, '1000 mL, oral',
     '100 mL/kg over three hours, oral'),
    ("PT000985", 1, '820\u202fmL IV (≈54\u202fmL/kg) administered over 3\u202fhours (54\u202fmL/kg in the first 54\u202fminutes)',
     '100\u202fmL/kg IV administered over 3\u202fhours (30\u202fmL/kg in the first 30\u202fminutes)'),
    ("PT001088", 1, '1000\u202fmL was commenced',
     '100\u202fmL/kg over three hours was commenced'),
    ("PT001190", 1, '1000\u202fmL\u202f×\u202f3 (8‑hourly)',
     '100\u202fmL/kg over three hours'),
    ("PT001244", 1, '1000\u202fmL IV was started',
     '100\u202fmL/kg IV over three hours was started'),
    ("PT001414", 1, '1000\u202fmL IV was commenced',
     '100\u202fmL/kg IV over three hours was commenced'),
    ("EV000212", 21, '1000\u202fmL eight‑hourly was started with three litres given that day',
     '100\u202fmL/kg over three hours was started'),
    ("EV000485", 1, '880\u202fmL was started',
     '100\u202fmL/kg over three hours was started'),
    ("PT000136", 12, '(1000\u202fmL bolus then 200\u202fmL\u202fh⁻¹)',
     '(30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours)'),
    # The gravely ill ones whose diagnosis never said 'severe dehydration', nine of
    # which were on hundred-millilitre boluses as needed.
    ("PT001011", 1, "Ringer's lactate 1000 mL bolus over 30 minutes",
     "Ringer's lactate 30 mL/kg bolus over the first 30 minutes, then 70 mL/kg over the next 2.5 hours"),
    ("EV000117", 1, 'normal saline 1000 mL over 1 hour',
     'normal saline 30 mL/kg over the first 30 minutes then 70 mL/kg over the next 2.5 hours'),
    ("EV000487", 2, "Ringer's lactate 100\u202fmL iv bolus given, continued as needed",
     "Ringer's lactate 30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours iv given"),
    ("EV000487", 2, "Ringer's lactate 100\u202fmL iv administered as needed",
     "Ringer's lactate 30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours iv administered"),
    ("EV000493", 1, "Ringer's lactate 100\u202fmL\u202fIV boluses as needed",
     "Ringer's lactate 30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours IV"),
    ("EV000401", 1, "100\u202fmL Ringer's lactate boluses given every 30\u202fmin",
     "Ringer's lactate 30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours was given"),
    # And the fifty whose diarrhoea the corpus never called cholera, each worded
    # against its own sentence so that the interval it carried comes out with the
    # volume.
    ("PT000021", 16, '360\u202fmL was commenced immediately and continued every eight hours',
     '30\u202fmL/kg was commenced immediately over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000021", 16, '360\u202fmL IV every 8\u202fhours, until rehydrated',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000025", 5, '1000\u202fmL q8\u202fh',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000113", 6, '1000\u202fmL to be given every eight hours',
     '30\u202fmL/kg to be given over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000246", 13, '1000\u202fmL was started q8h',
     '30\u202fmL/kg was started over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000320", 7, '(≈200 mL) given intravenously',
     '(30\u202fmL/kg then 70\u202fmL/kg) given intravenously over three hours'),
    ("PT000337", 7, '340\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000340", 6, '370\u202fmL administered over the first 8\u202fh',
     '30\u202fmL/kg administered over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000341", 14, '380\u202fmL IV',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000388", 2, '40\u202fmL IV bolus was started',
     '30\u202fmL/kg IV bolus was started over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000396", 9, '1000\u202fmL was started',
     '30\u202fmL/kg was started over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000440", 14, '1000\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000466", 20, '1000\u202fmL IV bolus, repeat every 8\u202fh as needed',
     '30\u202fmL/kg IV bolus over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000038", 6, '1000\u202fmL was given intravenously every 8\u202fhours',
     '30\u202fmL/kg was given intravenously over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000038", 6, '1000\u202fmL IV q8h until rehydrated',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000491", 4, '580\u202fmL over the next 6\u202fhours',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000493", 2, '1000\u202fmL commenced',
     '100\u202fmL/kg over three hours commenced'),
    ("PT000610", 1, '370\u202fmL IV every 8\u202fh',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT000780", 1, '1000\u202fmL intravenously over two hours',
     '100\u202fmL/kg intravenously over three hours'),
    ("PT001286", 1, '1000\u202fmL was started and continued every 8\u202fh',
     '30\u202fmL/kg was started over the first 30\u202fminutes and continued at 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("PT001208", 1, '700\u202fmL IV now, then 500\u202fmL boluses q8h',
     '30\u202fmL/kg IV now over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000058", 1, '1000\u202fmL every 8\u202fh',
     '30\u202fmL/kg over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000096", 1, '140\u202fmL was started',
     '30\u202fmL/kg was started over the first 30\u202fminutes, then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000187", 1, '42\u202fmL IV',
     '30\u202fmL/kg then 70\u202fmL/kg IV over three hours'),
    ("EV000202", 13, '1000\u202fmL IV q8h',
     '30\u202fmL/kg IV over the first 30\u202fminutes then 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000325", 1, 'given as rapid bolus then a further 1000\u202fmL over the next 2\u202fh',
     'given as 30\u202fmL/kg over the first 30\u202fminutes then a further 70\u202fmL/kg over the next 2.5\u202fhours'),
    ("EV000325", 1, '1500\u202fmL IV, oral rehydration introduced',
     '100\u202fmL/kg over three hours IV, oral rehydration introduced'),
    ("EV000325", 2, '1000\u202fmL started',
     '30\u202fmL/kg then 70\u202fmL/kg started over three hours'),
)


class ADoseMoved(NamedTuple):
    """One antibiotic dose brought up to the adult single dose.

    Attributes:
        drug: The name the order carries, which is how the dose is found in the prose.
        was: The dose the order held.
        now: The dose it holds.
    """

    drug: str
    was: float
    now: float


def severely_dehydrated_cholera(encounter: Dict[str, Any]) -> bool:
    """Whether a visit is a diarrhoeal fluid loss its own severity grades as grave.

    Args:
        encounter: The visit.

    Returns:
        Whether it takes the resuscitation severe dehydration takes.
    """
    metadata = encounter.get("metadata") or {}
    named = " ".join(one["name"].lower() for one in metadata.get("diagnoses") or ())
    if metadata.get("severity") not in GRAVELY_ILL:
        return False
    if any(word in named for word in ANOTHER_CAUSE_SETS_THE_FLUID):
        return False
    if not any(word in named for word in A_DIARRHOEAL_CAUSE):
        return False
    return "cholera" in named or any(word in named for word in A_FLUID_DEFICIT)


def the_resuscitation_set(encounter: Dict[str, Any]) -> bool:
    """Give one visit the hundred millilitres per kilogram its dehydration takes, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        Whether the orders had to move.
    """
    orders = encounter.setdefault("medications", [])
    kept = [one for one in orders
            if not (any(word in str(one.get("drug_name", "")).lower() for word in A_CRYSTALLOID)
                    and one.get("route") == BY_VEIN)]
    wanted = kept + [dict(THE_FIRST_HALF_HOUR), dict(THE_NEXT_TWO_AND_A_HALF)]
    if orders == wanted:
        return False
    orders[:] = wanted
    return True


def the_phrase_restated(encounter: Dict[str, Any], mrn: str) -> int:
    """Word the plan as the schedule it now orders, in place.

    Args:
        encounter: The visit, corrected in place.
        mrn: Whose record.

    Returns:
        How many fields were reworded.
    """
    note = (encounter.get("note") or {}).get("note")
    index = (encounter.get("metadata") or {}).get("event_index")
    if not isinstance(note, dict):
        return 0
    moved = 0
    for owner, event_index, was, instead in THE_FLUID_PHRASE_RESTATED:
        if (owner, event_index) != (mrn, index):
            continue
        for field, written in note.items():
            if isinstance(written, str) and was in written:
                note[field] = written.replace(was, instead)
                moved += 1
    return moved


def the_adult_dose_for(order: Dict[str, Any]) -> Optional[float]:
    """The flat adult dose an order's drug is given at, where it is one of the single-dose two.

    Args:
        order: The medication order.

    Returns:
        That dose, or `None` where the drug is another one or the order is not in milligrams.
    """
    if str(order.get("dosage_unit")) != AS_A_DOSE_IS_WRITTEN:
        return None
    named = str(order.get("drug_name", "")).lower()
    return next((dose for stem, dose in THE_ADULT_SINGLE_DOSE.items() if stem in named), None)


def the_antibiotic_set(encounter: Dict[str, Any], age: Any) -> Tuple[ADoseMoved, ...]:
    """Bring each single-dose antibiotic up to the adult dose where the patient takes one.

    Args:
        encounter: The visit, corrected in place.
        age: The patient's age.

    Returns:
        The doses that moved, so that the prose quoting them can follow.
    """
    if not isinstance(age, (int, float)) or age < AN_ADULT_DOSE_FROM:
        return ()
    moved = []
    for order in encounter.get("medications") or ():
        wanted = the_adult_dose_for(order)
        if wanted is None or (order.get("dosage") or 0) >= wanted:
            continue
        moved.append(ADoseMoved(str(order.get("drug_name")), float(order["dosage"]), wanted))
        order["dosage"] = wanted
    return tuple(moved)


def the_single_dose_a_cholera_takes(age: Any, weight_kg: Any) -> Optional[Dict[str, Any]]:
    """The antibiotic order a cholera takes, by the age that decides which one.

    Args:
        age: The patient's age.
        weight_kg: Their weight, which sets a child's dose.

    Returns:
        The order, or `None` where the record gives no age or no weight to set it from.
    """
    if not isinstance(age, (int, float)):
        return None
    if age >= AN_ADULT_DOSE_FROM:
        return {"drug_name": "doxycycline", "dosage": A_SINGLE_ADULT_DOSE,
                "dosage_unit": AS_A_DOSE_IS_WRITTEN, "route": "oral", "frequency": "once only",
                "duration": "single dose", "adherence_status_verified": True}
    if not isinstance(weight_kg, (int, float)) or not weight_kg:
        return None
    return {"drug_name": "azithromycin",
            "dosage": float(round(A_CHILDS_AZITHROMYCIN_PER_KG * weight_kg)),
            "dosage_unit": AS_A_DOSE_IS_WRITTEN, "route": "oral", "frequency": "once only",
            "duration": "single dose", "adherence_status_verified": True}


def the_antibiotic_added(encounter: Dict[str, Any], age: Any, weight_kg: Any) -> bool:
    """Write the single dose a cholera takes where the visit orders none at all, in place.

    Args:
        encounter: The visit, corrected in place.
        age: The patient's age.
        weight_kg: Their weight at this visit.

    Returns:
        Whether an order was written.
    """
    named = " | ".join(str(one.get("name"))
                       for one in encounter["metadata"].get("diagnoses") or ()).lower()
    if A_CHOLERA_NAMED not in named:
        return False
    if any(word in named for word in A_CHOLERA_ONLY_WONDERED_AT):
        return False
    standing = " ".join(str(one.get("drug_name", "")).lower()
                        for one in encounter.get("medications") or ())
    if any(word in standing for word in AN_ANTIBIOTIC):
        return False
    wanted = the_single_dose_a_cholera_takes(age, weight_kg)
    if wanted is None:
        return False
    encounter.setdefault("medications", []).append(wanted)
    return True


def the_dose_restated(encounter: Dict[str, Any], moved: Sequence[ADoseMoved]) -> int:
    """Rewrite each dose a visit's own prose quotes for an order that has moved, in place.

    The span is built from the order rather than written by hand, because the prose names the drug
    capitalised or not and states the dose it is replacing either in milligrams or per kilogram.

    Args:
        encounter: The visit, whose note is corrected in place.
        moved: The doses that moved.

    Returns:
        How many passages were rewritten.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for row in moved:
        quoted = re.compile(rf"({re.escape(row.drug)}\s+)"
                            rf"(?:{row.was:g}\s*mg|\d+(?:\.\d+)?\s*mg\s*/\s*kg)", re.I)
        for field, value in note.items():
            if not isinstance(value, str):
                continue
            written, took = quoted.subn(rf"\g<1>{row.now:g} mg", value)
            if took:
                note[field] = written
                changed += took
    return changed


def the_highlights_rebuilt(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Read the visit's own orders back into the timeline's medication highlights, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounter: The visit, read but not changed.

    Returns:
        Whether the highlights had to move.
    """
    index = (encounter.get("metadata") or {}).get("event_index")
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != index:
            continue
        said = entry.setdefault("key_highlights", {}).setdefault("medication_highlights", [])
        kept = [one for one in said
                if not any(word in one.lower() for word in A_CRYSTALLOID)
                and not any(stem in one.lower() for stem in THE_ADULT_SINGLE_DOSE)]
        # Read the antibiotic's highlight off the order rather than assuming it: two of the
        # fifty-five run once daily rather than once only, and the name is capitalised either way.
        # It lands after the two crystalloids, which is where the doxycycline visits already carry
        # theirs, so every resuscitated visit ends up reading in the one order.
        antibiotics = [f"{one['drug_name']} {int(one['dosage'])} {one['dosage_unit']}"
                       f" {one['frequency']}"
                       for one in encounter.get("medications") or ()
                       if the_adult_dose_for(one) is not None]
        wanted = kept + list(THE_HIGHLIGHTS) + antibiotics
        if said == wanted:
            return False
        said[:] = wanted
        return True
    return False


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Resuscitate every cholera admission of one record that its dehydration asks for.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    for encounter in encounters:
        if not severely_dehydrated_cholera(encounter):
            continue
        # Before the resuscitation, which puts the two crystalloid phases last and would otherwise
        # reorder the list on every run to get an appended antibiotic behind them.
        count("a cholera given the single dose it takes",
              int(the_antibiotic_added(encounter, patient.get("age"),
                                       (encounter.get("vitals") or {}).get("weight_kg"))))
        count("a resuscitation the dehydration asks for", the_resuscitation_set(encounter))
        count("a plan worded as the schedule it orders",
              the_phrase_restated(encounter, patient["mrn_no"]))
        dosed = the_antibiotic_set(encounter, patient.get("age"))
        count("an antibiotic at the adult single dose", len(dosed))
        count("a passage restating a dose that moved", the_dose_restated(encounter, dosed))
        count("a timeline highlight reading the orders back",
              the_highlights_rebuilt(patient, encounter))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Resuscitate one cohort's cholera admissions."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted and not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Resuscitate every cholera admission the corpus under-resuscitates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
