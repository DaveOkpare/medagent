"""
Puts ninety-three adult orders at the dose an adult is given, and the prose and timeline with them.

**A per-kilogram dose in a body it was not worked out for.** Every dose pass in this corpus is
gated to children -- `hold_the_childs_dose_to_their_weight` stops at sixteen, and the three others
stop sooner -- so an adult carrying a child's milligram-a-kilogram dose is seen by none of them.
Measured against the lowest dispensable adult strength of each drug, forty adult orders sit below
it, and the records they sit in carry more: a visit worked out for the wrong body carries all of
its arithmetic, not one line of it.

Twenty-three of the forty are paracetamol, at 1.3 to 8.6 milligrams a kilogram in adults of
twenty-three to eighty-seven weighing 54 to 69 kilograms -- 90 mg, 120, 180, 200, 210, 230, 320,
360, 370, 380, 430, 450, 460, 480. The corpus orders adults 1000 mg eleven hundred and thirteen
times and writes it "paracetamol 1 g" in prose, which is what these become. Seven more are
metronidazole below the 400 mg tablet, four flucloxacillin below the 500 mg capsule, three
ibuprofen below 200 mg, two ferrous sulfate below 100 mg, and one co-trimoxazole at a ninth of the
960 mg tablet. Each goes to the dose this corpus gives adults most often.

One note states the mechanism outright. A fifty-eight-year-old's daily notes read "ceftriaxone 2 g
(approximately 65 mg per kilogram) once daily, metronidazole 230 mg (approximately 7.5 mg per
kilogram) every eight hours and paracetamol 460 mg (approximately 15 mg per kilogram) every six
hours": three paediatric rates printed against an adult's weight, and the first of them wrong
about its own figure, since two grams in 62.7 kilograms is thirty-two milligrams a kilogram and
not sixty-five. The three parentheticals go with the figures.

**Four visits built for a child throughout.** A thirty-five-year-old in life-threatening asthma --
unable to speak full sentences, saturating 88% -- is nebulised salbutamol 2.5 mg and ipratropium
250 micrograms and given hydrocortisone 50 mg and magnesium sulfate 0.5 g, which is the paediatric
bundle entire; the adult one is 5 mg, 500 micrograms, 100 mg and 2 g. A sixty-five-year-old's
dental abscess is treated twice with amoxicillin 610 then 620 mg, metronidazole 180 then 190 and
ibuprofen 180 then 190, all of them twenty-five, seven-and-a-half and seven-and-a-half milligrams
a kilogram of a twenty-four kilogram child. An eighty-seven-year-old's co-amoxiclav reads 620 mg
where the tablet is 625, which this corpus dispenses seventy-two times. And a thirty-one-year-old
in the eval cohort is ordered ceftriaxone 780 mg, dexamethasone 1.2 mg, paracetamol 120 mg and a
156 mL fluid bolus while the plan beside them reads "ceftriaxone 2 g every 12 hours", "dexamethasone
10 mg every 6 hours", "paracetamol 1 g every 6 hours" and "20 mL/kg normal saline bolus
(1 290 mL)" -- the prose is right throughout and the four orders answer to it.

**A figure the drug is not dispensed in.** Below the lowest adult strength is one way a
per-kilogram dose shows; the other is a figure no pharmacy can fill. Thirty-five adult orders
state one: paracetamol at 550, 580, 590, 660, 670, 720, 780, 820 and 840 milligrams where the
tablet is 500, co-amoxiclav and amoxicillin and ferrous sulfate and ibuprofen likewise, ceftriaxone
at 1.15 and 1.25 grams, hydrocortisone at 120 milligrams. Each goes to the nearest dose its drug
is dispensed in for the body in front of it, which is 500 milligrams of paracetamol for the four
records weighing under forty kilograms and a gram for the rest.

**And a third figure, the timeline's own.** Twenty-eight highlights state a dose no order of their
visit ever held, worked out for the same wrong body a third time over. One dental visit is the
shape of it: the order reads amoxicillin 610 milligrams, the plan beside it reads 610, and the
timeline reads 375. An eighty-seven-year-old's co-amoxiclav is 620 in the order, 620 in the
narrative and 0.75 grams in the timeline. Each highlight is rendered from the order it names, so
each is rebuilt from the order rather than edited, and the two of them the eval pilot keeps its own
copy of move there as well.

**Three figures that are a rate or a weight, not a dose.** An ivermectin order reads 150
micrograms where its own plan says "150 micrograms per kilogram": the rate written into the dose
field. The corpus never orders ivermectin by rate -- it writes 3, 6 or 12 milligrams, in tablets
of three -- so 46.8 kilograms becomes 9 mg and the plan says so. A narrative reads "plus IV
crystalloid 65.6 ml/kg/day", which is the patient's own weight in kilograms printed as a rate; the
house writes "IV crystalloid (2 L normal saline)". And a septic adult's discharge plan advises
"oral fluids (300 mL/day)" where this corpus advises adults at least two litres, seventy times
over.

**What was refuted.** Aciclovir 700 milligrams eight-hourly in thirty-one records is the drug's
own intravenous regimen -- ten milligrams a kilogram, every eight hours, which is what all
thirty-one orders say -- and not an unfillable tablet. Co-amoxiclav 875 milligrams is a tablet
this corpus dispenses seventeen times, and paracetamol 650 milligrams nine times. Hydrocortisone
50 milligrams six-hourly is the stress-dose regimen, not a fraction of a bigger one. Paracetamol
between 500 and 1000 milligrams in a body under fifty kilograms is weight-based adult dosing at
fifteen milligrams a kilogram, so those records round to the 500 milligram tablet rather than up.
Cloxacillin 0.6 and 0.7 g six-hourly are ordinary adult doses, not a
fraction of the 2 g this corpus prefers. Methylprednisolone 60 mg and metoprolol 5 mg IV are
stated by their own notes. A pantoprazole 8 mg is an infusion rate mischarted, and the same visit
holds the 80 mg bolus. Folic acid 0.4 mg is "400 micrograms in preparation for future pregnancy".
Hypertonic saline 250 mL in twelve records and Ringer's 100 mL as needed in eight are house
patterns, not a child's volumes, and one maintenance line of 130 mL matches three others. Odd
bolus volumes of 610 and 740 mL are per-kilogram arithmetic that lands where an adult's bolus
belongs. And every other odd co-amoxiclav figure in the corpus -- 218.75, 550, 660, 750 mg --
belongs to a child of two to seven, dosed correctly.

Usage:
    python src/sampling/let_an_adults_order_be_written_at_an_adults_dose.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_highlight_name_the_drug_the_visit_ordered import the_order_as_a_highlight

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# The forty-session extract the eval pilot is drawn from, which holds its own copy of each of its
# patients, so a highlight that moves in the cohort must move here too.
PILOT_EXTRACT = "eval_pilot_40_sessions.json"

# What the census measured, so a test can say the pass still answers the class it was built for.
ADULT_ORDERS_BELOW_THEIR_DRUGS_LOWEST_ADULT_STRENGTH = 40
OF_THOSE_PARACETAMOL = 23
ADULT_ORDERS_AT_A_FIGURE_THEIR_DRUG_IS_NOT_DISPENSED_IN = 35
OF_THOSE_PARACETAMOL_TOO = 25
A_BODY_DOSED_BY_WEIGHT_IS_UNDER = 50.0
ORDERS_THIS_PASS_MOVES = 93
RECORDS_THEY_SIT_IN = 56
PASSAGES_THIS_PASS_MOVES = 101
HIGHLIGHTS_THIS_PASS_MOVES = 28
THE_SAME_HIGHLIGHTS_IN_THE_PILOT_EXTRACT = 2
THE_DOSE_PASSES_STOP_AT = 16.0

# The order, by patient: the visit, the drug as the order names it, and the fields that change.
AS_THE_ORDER_READS: Dict[str, Tuple[Tuple[int, str, Dict[str, Any]], ...]] = {
    "EV000009": (
        (10, "Ivermectin", {"dosage": 9, "dosage_unit": "mg"}),   # 150 mcg -> 9 mg, once only
    ),
    "EV000060": (
        (11, "paracetamol", {"dosage": 500}),   # 590 mg -> 500 mg, as needed
    ),
    "EV000194": (
        (3, "paracetamol", {"dosage": 500}),   # 550 mg -> 500 mg, as needed
        (5, "paracetamol", {"dosage": 500}),   # 550 mg -> 500 mg, four times daily
        (6, "amoxicillin", {"dosage": 500}),   # 920 mg -> 500 mg, three times daily
        (8, "paracetamol", {"dosage": 500}),   # 550 mg -> 500 mg, as needed
        (12, "paracetamol", {"dosage": 500}),   # 550 mg -> 500 mg, four times daily
    ),
    "EV000199": (
        (15, "Metronidazole", {"dosage": 500}),   # 290 mg -> 500 mg, every 8 hours
        (3, "paracetamol", {"dosage": 500}),   # 580 mg -> 500 mg, as needed
        (4, "paracetamol", {"dosage": 500}),   # 580 mg -> 500 mg, four times daily
        (5, "ibuprofen", {"dosage": 400}),   # 290 mg -> 400 mg, three times daily
        (12, "ibuprofen", {"dosage": 400}),   # 290 mg -> 400 mg, as needed
        (13, "paracetamol", {"dosage": 500}),   # 580 mg -> 500 mg, four times daily
        (14, "paracetamol", {"dosage": 500}),   # 580 mg -> 500 mg, four times daily
    ),
    "EV000488": (
        (1, "ceftriaxone", {"dosage": 2, "dosage_unit": "g"}),   # 780 mg -> 2 g, every 12 hours
        (1, "dexamethasone", {"dosage": 10}),   # 1.2 mg -> 10 mg, every 6 hours
        (1, "normal saline 0.9% (IV fluid bolus)", {"dosage": 1290}),   # 156 mL -> 1290 mL, once only
        (1, "paracetamol", {"dosage": 1000}),   # 120 mg -> 1000 mg, every 6 hours
    ),
    "PT000118": (
        (7, "metoprolol tartrate", {"dosage": 50}),   # 2 mg -> 50 mg, twice daily
    ),
    "PT000369": (
        (2, "furosemide", {"dosage": 40}),   # 5 mg -> 40 mg, twice daily
    ),
    "PT000570": (
        (1, "paracetamol", {"dosage": 1000}),   # 840 mg -> 1000 mg, four times daily
    ),
    "PT000615": (
        (1, "paracetamol", {"dosage": 1000}),   # 780 mg -> 1000 mg, four times daily
    ),
    "PT000770": (
        (1, "paracetamol", {"dosage": 1000}),   # 670 mg -> 1000 mg, every 6 hours
    ),
    "PT000772": (
        (1, "metronidazole", {"dosage": 500}),   # 325 mg -> 500 mg, every 8 hours
    ),
    "PT000779": (
        (1, "flucloxacillin", {"dosage": 500}),   # 125 mg -> 500 mg, four times daily
    ),
    "PT000790": (
        (1, "paracetamol", {"dosage": 1000}),   # 660 mg -> 1000 mg, four times daily
    ),
    "PT000885": (
        (1, "paracetamol", {"dosage": 1000}),   # 840 mg -> 1000 mg, four times daily
    ),
    "PT000887": (
        (1, "amoxicillin/clavulanate", {"dosage": 625}),   # 620 mg -> 625 mg, every 8 hours
        (1, "paracetamol", {"dosage": 1000}),   # 370 mg -> 1000 mg, four times daily
    ),
    "PT000888": (
        (1, "paracetamol", {"dosage": 1000}),   # 380 mg -> 1000 mg, every 6 hours
    ),
    "PT000919": (
        (1, "metronidazole", {"dosage": 500}),   # 375 mg -> 500 mg, every 8 hours
    ),
    "PT000920": (
        (1, "paracetamol", {"dosage": 1000}),   # 720 mg -> 1000 mg, four times daily
    ),
    "PT000931": (
        (1, "paracetamol", {"dosage": 1000}),   # 320 mg -> 1000 mg, four times daily
    ),
    "PT000969": (
        (1, "ceftriaxone", {"dosage": 1}),   # 1.05 g -> 1 g, once daily
        (1, "paracetamol", {"dosage": 1000}),   # 200 mg -> 1000 mg, four times daily
    ),
    "PT000983": (
        (1, "paracetamol", {"dosage": 1000}),   # 450 mg -> 1000 mg, four times daily
    ),
    "PT000984": (
        (1, "paracetamol", {"dosage": 1000}),   # 450 mg -> 1000 mg, four times daily
    ),
    "PT000986": (
        (1, "hydrocortisone", {"dosage": 200}),   # 120 mg -> 200 mg, every 6 hours
        (2, "hydrocortisone", {"dosage": 200}),   # 120 mg -> 200 mg, every 6 hours
    ),
    "PT000987": (
        (1, "metronidazole", {"dosage": 500}),   # 230 mg -> 500 mg, every 8 hours
        (1, "paracetamol", {"dosage": 1000}),   # 460 mg -> 1000 mg, every 6 hours
    ),
    "PT000988": (
        (1, "paracetamol", {"dosage": 1000}),   # 460 mg -> 1000 mg, four times daily
    ),
    "PT000996": (
        (1, "paracetamol", {"dosage": 1000}),   # 840 mg -> 1000 mg, four times daily
        (2, "paracetamol", {"dosage": 1000}),   # 840 mg -> 1000 mg, four times daily
    ),
    "PT000998": (
        (1, "flucloxacillin", {"dosage": 500}),   # 125 mg -> 500 mg, four times daily
        (2, "flucloxacillin", {"dosage": 500}),   # 125 mg -> 500 mg, four times daily
    ),
    "PT001016": (
        (1, "ceftriaxone", {"dosage": 1000, "dosage_unit": "mg"}),   # 1150 g -> 1000 mg, once daily
    ),
    "PT001017": (
        (1, "ceftriaxone", {"dosage": 1000, "dosage_unit": "mg"}),   # 1150 g -> 1000 mg, once daily
    ),
    "PT001029": (
        (1, "ferrous sulfate", {"dosage": 200}),   # 125 mg -> 200 mg, once daily
    ),
    "PT001039": (
        (1, "paracetamol", {"dosage": 1000}),   # 450 mg -> 1000 mg, every 6 hours
        (2, "paracetamol", {"dosage": 1000}),   # 450 mg -> 1000 mg, every 6 hours
    ),
    "PT001041": (
        (1, "ceftriaxone", {"dosage": 2}),   # 0.5 g -> 2 g, once daily
        (1, "paracetamol", {"dosage": 1000}),   # 90 mg -> 1000 mg, four times daily
    ),
    "PT001045": (
        (1, "metronidazole", {"dosage": 500}),   # 350 mg -> 500 mg, every 8 hours
    ),
    "PT001051": (
        (1, "ibuprofen", {"dosage": 400}),   # 180 mg -> 400 mg, three times daily
    ),
    "PT001107": (
        (1, "co-trimoxazole", {"dosage": 960}),   # 100 mg -> 960 mg, twice daily
        (1, "streptomycin", {"dosage": 1}),   # 0.3 g -> 1 g, once daily
    ),
    "PT001133": (
        (1, "hydrocortisone", {"dosage": 200}),   # 120 mg -> 200 mg, every 6 hours
    ),
    "PT001134": (
        (1, "paracetamol", {"dosage": 1000}),   # 430 mg -> 1000 mg, four times daily
    ),
    "PT001165": (
        (1, "paracetamol", {"dosage": 1000}),   # 230 mg -> 1000 mg, four times daily
    ),
    "PT001166": (
        (1, "ceftriaxone", {"dosage": 1000, "dosage_unit": "mg"}),   # 1250 g -> 1000 mg, once daily
    ),
    "PT001169": (
        (1, "paracetamol", {"dosage": 1000}),   # 590 mg -> 1000 mg, four times daily
        (2, "paracetamol", {"dosage": 1000}),   # 580 mg -> 1000 mg, four times daily
    ),
    "PT001171": (
        (1, "ferrous sulfate", {"dosage": 200}),   # 75 mg -> 200 mg, once daily
    ),
    "PT001172": (
        (1, "flucloxacillin", {"dosage": 500}),   # 375 mg -> 500 mg, four times daily
    ),
    "PT001212": (
        (1, "paracetamol", {"dosage": 1000}),   # 480 mg -> 1000 mg, four times daily
        (2, "paracetamol", {"dosage": 1000}),   # 480 mg -> 1000 mg, four times daily
    ),
    "PT001213": (
        (1, "paracetamol", {"dosage": 1000}),   # 480 mg -> 1000 mg, four times daily
    ),
    "PT001299": (
        (1, "ceftriaxone", {"dosage": 2}),   # 0.7 g -> 2 g, every 12 hours
        (1, "paracetamol", {"dosage": 1000}),   # 200 mg -> 1000 mg, four times daily
    ),
    "PT001300": (
        (1, "ceftriaxone", {"dosage": 1}),   # 1.1 g -> 1 g, once daily
        (1, "paracetamol", {"dosage": 1000}),   # 210 mg -> 1000 mg, four times daily
    ),
    "PT001340": (
        (1, "paracetamol", {"dosage": 1000}),   # 660 mg -> 1000 mg, every 6 hours
        (2, "paracetamol", {"dosage": 1000}),   # 660 mg -> 1000 mg, every 6 hours
    ),
    "PT001344": (
        (1, "paracetamol", {"dosage": 1000}),   # 360 mg -> 1000 mg, four times daily
    ),
    "PT001346": (
        (1, "paracetamol", {"dosage": 1000}),   # 360 mg -> 1000 mg, four times daily
    ),
    "PT001374": (
        (1, "paracetamol", {"dosage": 1000}),   # 660 mg -> 1000 mg, four times daily
        (2, "paracetamol", {"dosage": 1000}),   # 660 mg -> 1000 mg, four times daily
    ),
    "PT001406": (
        (1, "paracetamol", {"dosage": 1000}),   # 820 mg -> 1000 mg, every 6 hours
        (2, "paracetamol", {"dosage": 1000}),   # 820 mg -> 1000 mg, every 6 hours
    ),
    "PT001427": (
        (1, "amoxicillin", {"dosage": 500}),   # 610 mg -> 500 mg, three times daily
        (1, "ibuprofen", {"dosage": 400}),   # 180 mg -> 400 mg, three times daily
        (1, "metronidazole", {"dosage": 500}),   # 180 mg -> 500 mg, three times daily
        (2, "amoxicillin", {"dosage": 500}),   # 620 mg -> 500 mg, three times daily
        (2, "ibuprofen", {"dosage": 400}),   # 190 mg -> 400 mg, three times daily
        (2, "metronidazole", {"dosage": 500}),   # 190 mg -> 500 mg, three times daily
    ),
    "PT001431": (
        (1, "paracetamol", {"dosage": 1000}),   # 450 mg -> 1000 mg, every 6 hours
    ),
    "PT001445": (
        (1, "paracetamol", {"dosage": 1000}),   # 180 mg -> 1000 mg, four times daily
    ),
    "PT001446": (
        (1, "ferrous sulfate", {"dosage": 200}),   # 25 mg -> 200 mg, once daily
    ),
    "PT001447": (
        (1, "hydrocortisone", {"dosage": 100}),   # 50 mg -> 100 mg, every 6 hours
        (1, "ipratropium nebulised", {"dosage": 500}),   # 250 mcg -> 500 mcg, every 6 hours
        (1, "magnesium sulfate", {"dosage": 2}),   # 0.5 g -> 2 g, once only
        (1, "salbutamol nebulised", {"dosage": 5}),   # 2.5 mg -> 5 mg, as needed
    ),}

# The passage, by patient: the visit, the note field, what it said and what it says instead.
AS_THE_PASSAGE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "EV000009": (
        (10, "plan",
         'ivermectin 150\u202fµg/kg oral, single dose',
         'ivermectin 9\u202fmg oral, single dose'),
    ),
    "EV000060": (
        (11, "plan",
         'Paracetamol 590\u202fmg',
         'Paracetamol 500\u202fmg'),
    ),
    "EV000194": (
        (3, "plan",
         'paracetamol 550\u202fmg',
         'paracetamol 500\u202fmg'),
        (5, "plan",
         'paracetamol 550\u202fmg',
         'paracetamol 500\u202fmg'),
        (8, "plan",
         'Paracetamol 550\u202fmg',
         'Paracetamol 500\u202fmg'),
        (12, "plan",
         'Paracetamol 550 mg',
         'Paracetamol 500 mg'),
        (6, "daily_notes",
         'amoxicillin 920\u202fmg',
         'amoxicillin 500\u202fmg'),
    ),
    "EV000199": (
        (15, "plan",
         'Metronidazole 290\u202fmg',
         'Metronidazole 500\u202fmg'),
        (3, "plan",
         'paracetamol 580\u202fmg',
         'paracetamol 500\u202fmg'),
        (4, "plan",
         'Paracetamol 580\u202fmg',
         'Paracetamol 500\u202fmg'),
        (14, "plan",
         'paracetamol 580\u202fmg',
         'paracetamol 500\u202fmg'),
        (5, "plan",
         'ibuprofen 290\u202fmg',
         'ibuprofen 400\u202fmg'),
        (12, "plan",
         'ibuprofen 290\u202fmg',
         'ibuprofen 400\u202fmg'),
    ),
    "PT000118": (
        (7, "plan",
         'metoprolol tartrate 2 mg',
         'metoprolol tartrate 50 mg'),
    ),
    "PT000369": (
        (2, "plan",
         'furosemide 5\u202fmg',
         'furosemide 40\u202fmg'),
    ),
    "PT000570": (
        (1, "plan",
         'Paracetamol 840\u202fmg',
         'Paracetamol 1\u202fg'),
    ),
    "PT000615": (
        (1, "plan",
         'paracetamol 780 mg',
         'paracetamol 1 g'),
    ),
    "PT000770": (
        (1, "plan",
         'paracetamol 670 mg',
         'paracetamol 1 g'),
    ),
    "PT000779": (
        (1, "hospital_course_narrative",
         'flucloxacillin 125\u202fmg',
         'flucloxacillin 500\u202fmg'),
    ),
    "PT000790": (
        (1, "plan",
         'paracetamol 660 mg',
         'paracetamol 1 g'),
    ),
    "PT000885": (
        (1, "hospital_course_narrative",
         'paracetamol 840\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000887": (
        (1, "hospital_course_narrative",
         'clavulanate 620\u202fmg',
         'clavulanate 625\u202fmg'),
        (1, "hospital_course_narrative",
         'paracetamol 370\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000888": (
        (1, "plan",
         'paracetamol 380\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000919": (
        (1, "plan",
         'Metronidazole 375\u202fmg',
         'Metronidazole 500\u202fmg'),
    ),
    "PT000920": (
        (1, "plan",
         'paracetamol 720\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000931": (
        (1, "plan",
         'Paracetamol 320\u202fmg',
         'Paracetamol 1\u202fg'),
    ),
    "PT000969": (
        (1, "hospital_course_narrative",
         'paracetamol 200\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "hospital_course_narrative",
         'ceftriaxone 1.05 g',
         'ceftriaxone 1 g'),
    ),
    "PT000983": (
        (1, "hospital_course_narrative",
         'paracetamol 450\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000984": (
        (1, "hospital_course_narrative",
         'paracetamol 450\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000986": (
        (1, "plan",
         'hydrocortisone 120\u202fmg',
         'hydrocortisone 200\u202fmg'),
    ),
    "PT000987": (
        (1, "daily_notes",
         'metronidazole 230\u202fmg',
         'metronidazole 500\u202fmg'),
        (1, "daily_notes",
         'paracetamol 460\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "daily_notes",
         ' (≈65\u202fmg·kg⁻¹)',
         ''),
        (1, "daily_notes",
         ' (≈7.5\u202fmg·kg⁻¹)',
         ''),
        (1, "daily_notes",
         ' (≈15\u202fmg·kg⁻¹)',
         ''),
    ),
    "PT000988": (
        (1, "plan",
         'paracetamol 460\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT000996": (
        (1, "hospital_course_narrative",
         ' was administered four\u2011hourly for analgesia',
         ' was administered four times daily for analgesia'),
        (1, "hospital_course_narrative",
         'Paracetamol 840\u202fmg',
         'Paracetamol 1\u202fg'),
        (2, "hospital_course_narrative",
         'Paracetamol 840\u202fmg',
         'Paracetamol 1\u202fg'),
        (2, "post_discharge_plan",
         'paracetamol 840\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "post_discharge_plan",
         'Paracetamol 840\u202fmg',
         'Paracetamol 1\u202fg'),
    ),
    "PT000998": (
        (2, "hospital_course_narrative",
         'flucloxacillin 125\u202fmg',
         'flucloxacillin 500\u202fmg'),
        (2, "post_discharge_plan",
         'flucloxacillin 125\u202fmg',
         'flucloxacillin 500\u202fmg'),
    ),
    "PT001016": (
        (1, "hospital_course_narrative",
         'ceftriaxone 1.15 g',
         'ceftriaxone 1 g'),
    ),
    "PT001017": (
        (1, "hospital_course_narrative",
         'ceftriaxone 1.15 g',
         'ceftriaxone 1 g'),
    ),
    "PT001039": (
        (1, "hospital_course_narrative",
         'paracetamol 450\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "hospital_course_narrative",
         'paracetamol 450\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001041": (
        (1, "hospital_course_narrative",
         'Paracetamol 90\u202fmg',
         'Paracetamol 1\u202fg'),
        (1, "post_discharge_plan",
         'paracetamol 90\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "post_discharge_plan",
         'oral fluids (≈\u202f300\u202fmL/day).',
         'oral fluids (≥\u202f2\u202fL/day).'),
        (1, "hospital_course_narrative",
         'A 130\u202fmL normal‑saline bolus',
         'A 1\u202fL normal‑saline bolus'),
    ),
    "PT001045": (
        (1, "daily_notes",
         'metronidazole 350\u202fmg',
         'metronidazole 500\u202fmg'),
    ),
    "PT001051": (
        (1, "plan",
         'Ibuprofen 180 mg',
         'Ibuprofen 400 mg'),
    ),
    "PT001107": (
        (1, "hospital_course_narrative",
         'streptomycin 0.3\u202fg',
         'streptomycin 1\u202fg'),
        (1, "hospital_course_narrative",
         'co‑trimoxazole 100\u202fmg',
         'co‑trimoxazole 960\u202fmg'),
        (1, "post_discharge_plan",
         'oxazole 100\u202fmg',
         'oxazole 960\u202fmg'),
        (1, "hospital_course_narrative",
         'plus IV crystalloid 65.6\u202fml/kg/day.',
         'plus IV crystalloid (2\u202fL normal saline).'),
    ),
    "PT001133": (
        (1, "plan",
         'hydrocortisone 120\u202fmg',
         'hydrocortisone 200\u202fmg'),
    ),
    "PT001165": (
        (1, "hospital_course_narrative",
         'Paracetamol 230\u202fmg',
         'Paracetamol 1\u202fg'),
    ),
    "PT001166": (
        (1, "hospital_course_narrative",
         'ceftriaxone 1.25 g',
         'ceftriaxone 1 g'),
    ),
    "PT001169": (
        (1, "plan",
         'paracetamol 590\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "plan",
         'paracetamol 580\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "objective",
         'paracetamol 580\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001171": (
        (1, "hospital_course_narrative",
         'ferrous sulfate 75\u202fmg',
         'ferrous sulfate 200\u202fmg'),
    ),
    "PT001172": (
        (1, "hospital_course_narrative",
         'flucloxacillin 375 mg',
         'flucloxacillin 500 mg'),
    ),
    "PT001212": (
        (1, "hospital_course_narrative",
         'paracetamol 480\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "hospital_course_narrative",
         'paracetamol 480\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "post_discharge_plan",
         'paracetamol 480\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "hospital_course_narrative",
         ' four‑hourly. Vital signs fell steadily',
         ' four times daily. Vital signs fell steadily'),
    ),
    "PT001213": (
        (1, "hospital_course_narrative",
         'paracetamol 480\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001299": (
        (1, "plan",
         'paracetamol 200\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "plan",
         'ceftriaxone 0.7 g',
         'ceftriaxone 2 g'),
    ),
    "PT001300": (
        (1, "hospital_course_narrative",
         'paracetamol 210\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "hospital_course_narrative",
         'ceftriaxone 1.1 g',
         'ceftriaxone 1 g'),
    ),
    "PT001340": (
        (1, "plan",
         'paracetamol 660 mg',
         'paracetamol 1 g'),
        (2, "plan",
         'Paracetamol 660 mg',
         'Paracetamol 1 g'),
    ),
    "PT001344": (
        (1, "hospital_course_narrative",
         'paracetamol 360\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "post_discharge_plan",
         'paracetamol 360\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001374": (
        (1, "hospital_course_narrative",
         'paracetamol 660\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "post_discharge_plan",
         'paracetamol 660\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "hospital_course_narrative",
         'paracetamol 660\u202fmg',
         'paracetamol 1\u202fg'),
        (2, "post_discharge_plan",
         'paracetamol 660\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001406": (
        (1, "plan",
         'Paracetamol 820\u202fmg',
         'Paracetamol 1\u202fg'),
        (2, "plan",
         'paracetamol 820\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001427": (
        (1, "plan",
         'Amoxicillin 610\u202fmg',
         'Amoxicillin 500\u202fmg'),
        (1, "plan",
         'Metronidazole 180\u202fmg',
         'Metronidazole 500\u202fmg'),
        (1, "plan",
         'Ibuprofen 180\u202fmg',
         'Ibuprofen 400\u202fmg'),
        (2, "plan",
         'Amoxicillin 620\u202fmg',
         'Amoxicillin 500\u202fmg'),
        (2, "plan",
         'Metronidazole 190\u202fmg',
         'Metronidazole 500\u202fmg'),
        (2, "plan",
         'Ibuprofen 190\u202fmg',
         'Ibuprofen 400\u202fmg'),
    ),
    "PT001431": (
        (1, "plan",
         'paracetamol 450\u202fmg',
         'paracetamol 1\u202fg'),
    ),
    "PT001445": (
        (1, "plan",
         'paracetamol 180\u202fmg',
         'paracetamol 1\u202fg'),
        (1, "plan",
         ' which corresponds to approximately 16\u202fmg\u202fkg⁻¹ per dose for Fatuma, and',
         ' and'),
        (1, "plan",
         ', about 15\u202fmg\u202fkg⁻¹ per dose,',
         ','),
    ),
    "PT001446": (
        (1, "plan",
         'Ferrous sulphate 25 mg',
         'Ferrous sulphate 200 mg'),
    ),
    "PT001447": (
        (1, "plan",
         'Salbutamol nebulised 2.5\u202fmg',
         'Salbutamol nebulised 5\u202fmg'),
        (1, "plan",
         'Ipratropium nebulised 250\u202fµg',
         'Ipratropium nebulised 500\u202fµg'),
        (1, "plan",
         'Hydrocortisone 50\u202fmg',
         'Hydrocortisone 100\u202fmg'),
        (1, "plan",
         'Magnesium sulfate 0.5\u202fg',
         'Magnesium sulfate 2\u202fg'),
    ),}

# A highlight may hold a third figure, its own: twenty-eight state a dose no order of their visit
# ever held, from a timeline that worked the dose out for the same wrong body. Each answers to the
# order: the visit, what the timeline said, and what it says instead.
AS_THE_HIGHLIGHT_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "EV000060": (
        (11, 'paracetamol 1000 mg as needed',
         'paracetamol 500 mg as needed'),
    ),
    "EV000194": (
        (5, 'paracetamol 1000 mg four times daily',
         'paracetamol 500 mg four times daily'),
        (8, 'paracetamol 1000 mg as needed',
         'paracetamol 500 mg as needed'),
        (12, 'paracetamol 1000 mg four times daily',
         'paracetamol 500 mg four times daily'),
    ),
    "EV000199": (
        (4, 'paracetamol 1000 mg four times daily',
         'paracetamol 500 mg four times daily'),
        (13, 'paracetamol 1000 mg four times daily',
         'paracetamol 500 mg four times daily'),
        (14, 'paracetamol 1000 mg four times daily',
         'paracetamol 500 mg four times daily'),
    ),
    "PT000887": (
        (1, "amoxicillin/clavulanate 0.75 g every 8 hours",
         "amoxicillin/clavulanate 625 mg every 8 hours"),
        (1, 'paracetamol 360 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT000888": (
        (1, 'paracetamol 370 mg every 6 hours',
         'paracetamol 1000 mg every 6 hours'),
    ),
    "PT000931": (
        (1, 'paracetamol 300 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT000969": (
        (1, 'paracetamol 180 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT000983": (
        (1, 'paracetamol 480 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT000984": (
        (1, 'paracetamol 480 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT000987": (
        (1, 'metronidazole 225 mg every 8 hours',
         'metronidazole 500 mg every 8 hours'),
    ),
    "PT001041": (
        (1, 'paracetamol 120 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT001051": (
        (1, 'ibuprofen 250 mg three times daily',
         'ibuprofen 400 mg three times daily'),
    ),
    "PT001107": (
        (1, 'co-trimoxazole 40 mg twice daily',
         'co-trimoxazole 960 mg twice daily'),
    ),
    "PT001134": (
        (1, 'paracetamol 480 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT001165": (
        (1, 'paracetamol 240 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT001299": (
        (1, 'paracetamol 240 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT001300": (
        (1, 'paracetamol 240 mg four times daily',
         'paracetamol 1000 mg four times daily'),
    ),
    "PT001427": (
        (1, 'amoxicillin 375 mg three times daily',
         'amoxicillin 500 mg three times daily'),
        (1, 'ibuprofen 250 mg three times daily',
         'ibuprofen 400 mg three times daily'),
        (1, 'metronidazole 150 mg three times daily',
         'metronidazole 500 mg three times daily'),
        (2, 'amoxicillin 375 mg three times daily',
         'amoxicillin 500 mg three times daily'),
        (2, 'ibuprofen 250 mg three times daily',
         'ibuprofen 400 mg three times daily'),
        (2, 'metronidazole 150 mg three times daily',
         'metronidazole 500 mg three times daily'),
    ),
}


@dataclass(frozen=True)
class AnOrderMoved:
    """One corrected order, as the timeline renders it before and after."""

    mrn: str
    event_index: int
    was: str
    instead: str


def _the_visit(encounters: Any, event_index: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by its event index, or `None` where they do not hold it."""
    for visit in encounters or []:
        if visit["metadata"]["event_index"] == event_index:
            return visit
    return None


def _the_order(visit: Dict[str, Any], drug: str) -> Optional[Dict[str, Any]]:
    """One visit's order for a drug, or `None` where it no longer holds it."""
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "") == drug:
            return order
    return None


def the_orders_corrected(record: Tuple[str, Any]) -> List[AnOrderMoved]:
    """Put one patient's orders at the dose an adult is given, in place.

    Args:
        record: The patient's medical record number and their visits.

    Returns:
        One entry per order corrected, holding the highlight it rendered before and after.

    Raises:
        ValueError: Where a listed visit no longer holds the drug it is listed for.
    """
    mrn, encounters = record
    moved = []
    for event_index, drug, instead in AS_THE_ORDER_READS.get(mrn, ()):
        visit = _the_visit(encounters, event_index)
        if visit is None:
            continue
        order = _the_order(visit, drug)
        if order is None:
            msg = f"{mrn} visit {event_index} no longer orders {drug}"
            raise ValueError(msg)
        if all(order.get(field) == value for field, value in instead.items()):
            continue
        was = the_order_as_a_highlight(order)
        order.update(instead)
        moved.append(AnOrderMoved(mrn, event_index, was, the_order_as_a_highlight(order)))
    return moved


def the_passages_corrected(record: Tuple[str, Any]) -> int:
    """Make one patient's prose state the dose their order now holds, in place.

    Args:
        record: The patient's medical record number and their visits.

    Returns:
        How many passages were corrected.
    """
    mrn, encounters = record
    corrected = 0
    for event_index, field, was, instead in AS_THE_PASSAGE_READS.get(mrn, ()):
        visit = _the_visit(encounters, event_index)
        written = ((visit or {}).get("note") or {}).get("note") or {}
        if was not in str(written.get(field) or ""):
            continue
        written[field] = str(written[field]).replace(was, instead)
        corrected += 1
    return corrected


def _the_rostered_highlights(mrn: str) -> Tuple[AnOrderMoved, ...]:
    """The highlights listed for a patient, as the orders they answer to."""
    return tuple(AnOrderMoved(mrn, event_index, was, instead)
                 for event_index, was, instead in AS_THE_HIGHLIGHT_READS.get(mrn, ()))


def the_highlights_corrected(patient: Dict[str, Any], moved: Sequence[AnOrderMoved]) -> int:
    """Make one patient's timeline render the orders their visits now hold, in place.

    Args:
        patient: The patient, corrected in place.
        moved: The orders corrected for this patient.

    Returns:
        How many highlights were corrected.
    """
    corrected = 0
    answering = tuple(moved) + _the_rostered_highlights(patient["mrn_no"])
    for entry in patient.get("expected_event_timeline") or []:
        stated = (entry.get("key_highlights") or {}).get("medication_highlights") or []
        for order in answering:
            if order.event_index != entry.get("event_index"):
                continue
            for position, said in enumerate(stated):
                if said == order.was:
                    stated[position] = order.instead
                    corrected += 1
    return corrected


def _grouped_by_patient(moved: Sequence[AnOrderMoved]) -> Dict[str, List[AnOrderMoved]]:
    """The corrected orders, keyed by the record they belong to."""
    grouped: Dict[str, List[AnOrderMoved]] = {}
    for one in moved:
        grouped.setdefault(one.mrn, []).append(one)
    return grouped


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's adult doses, the prose that states them and the timeline.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    moved: List[AnOrderMoved] = []
    passages = 0
    for record in emr.items():
        moved.extend(the_orders_corrected(record))
        passages += the_passages_corrected(record)
    by_patient = _grouped_by_patient(moved)
    highlights = sum(the_highlights_corrected(patient, by_patient.get(patient["mrn_no"], ()))
                     for patient in roster)
    tally = Counter({"an order at the dose an adult is given": len(moved),
                     "a passage stating the dose the order holds": passages,
                     "a timeline highlight rendering the order": highlights})
    if not dry_run:
        if moved or passages:
            write(DATA_DIR / emr_file, emr)
        if highlights:
            write(DATA_DIR / patient_file, roster)
    return +tally


def the_pilot_corrected(dry_run: bool) -> int:
    """Bring the pilot extract's own copy of each timeline to the orders the cohort now holds.

    Args:
        dry_run: Report without writing.

    Returns:
        How many highlights were corrected.
    """
    path = DATA_DIR / PILOT_EXTRACT
    if not path.exists():
        return 0
    held = json.loads(path.read_text(encoding="utf-8"))
    corrected = sum(the_highlights_corrected(session["patient"], ())
                    for session in held if (session.get("patient") or {}).get("mrn_no"))
    if corrected and not dry_run:
        write(path, held)
    return corrected


def main() -> None:
    """Let every adult's order be written at an adult's dose."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")
    print(f"pilot: {the_pilot_corrected(arguments.dry_run)} corrected")


if __name__ == "__main__":
    main()
