"""Make each note state the weight its own chart recorded.

Fifty vitals lines quote a weight the encounter's own `vitals` block contradicts, by anything
from eleven to forty-eight kilograms. The stored figure is the trustworthy one: every stored
weight sits at a possible body mass index for the stored height, while the prose carries
template defaults -- "weight 78.0 kg" appears in twenty-three different records, and "85.0",
"95.0" and "68.0" in most of the rest. So the prose is brought to the chart, not the other way
round.

Three of those lines are a transposition rather than a default. PT000880 reads "PR 66.2 bpm ...
weight 85.0 kg" where the chart holds a pulse of 85 and a weight of 66.2, and PT000898 reads
"SpO2 64.8% ... weight 78.0 kg" against a saturation of 78 and a weight of 64.8: the two numbers
were written into each other's slots, so both are put back. EV000442 writes the weight into the
saturation's slot without taking anything back -- "oxygen saturation 70.1% on room air. He weighed
95.5 kg" on a chart that saturates at 97 % and weighs 70.1 kg -- so the saturation is returned by
hand and the weight comes to the chart with the rest.

A body mass index quoted beside a corrected weight is recomputed from the stored weight and
height rather than left to describe the weight that has gone, and a dose justified by the old
weight follows the new one. So does a rate: a vaccine's volume is fixed whatever the child weighs,
so "0.5 mL IM, ~0.067 mL/kg" is arithmetic on a body of 7.46 kg, and the chart weighs 7.9.

The height is the same fault from the other side. A hundred and twenty-one vitals lines quote a
stature the encounter's own chart contradicts, by up to twenty-seven centimetres, and the figures
they quote are the template's and not anybody's: 165 cm thirty times, 175 cm twenty-one, 162 cm
sixteen, 170 cm thirteen, 155 cm ten. A centimetre of tolerance is allowed, which is what rounding
a stadiometer reading to the nearest whole number looks like. What a figure in centimetres measures
is said before it, so a fundal height, a mid-upper arm or head circumference, a wound or an
incision is not read as a stature.

Twenty-eight body-mass indices disagree with the weight and the height of the visit that states
them, by up to ten units. An index is not a measurement: the weight and the height are each
recorded in the chart as well, and the index is recorded nowhere but the sentence it is written in,
so the index is what is wrong and it is recomputed. Most of these had followed a quoted height
rather than the chart's -- "Weight 92 kg, Height 165 cm (BMI 33.8)" on a man of 182.9 cm -- and
come right as the height does. Three hedge the class beside the figure and are corrected with it;
one reads "thin habitus (BMI ~33)" and agrees with itself again at the measured 22.8. What is not
read as a statement of the patient's index: a target or a criterion ("maintain weight within BMI
18.5-24.9", "aim for BMI 22-24", "keep the BMI below 30"), which is an instruction and not a
measurement, and a BMI-for-age z-score, which is read against a growth chart and is not this
number at all.

Under ten kilograms the question is which day the note is quoting, and the answer is that a note
quotes the weighing it was written beside: the one its own encounter recorded, or the one the
record took most recently before it. A figure that is neither is quoting nobody, and a hundred and
twenty-five of them were. Written to fewer decimals than the chart holds, the chart's figure is
rounded to the precision the prose used, so "53 kg" states a chart of 53.0 and one of 52.7 alike.

Which weights the chart answers for depends on the field. A visit written on one day -- its
subjective, objective, assessment and plan -- is weighed once, and every weight in its prose
answers to that reading: a hundred and two of them did not. A stay's narrative spans days the
chart holds no weighing for, so there only the figure taken on arrival answers to it, and the
twelve that were adrift are arrival paragraphs restating the admission vitals. Every later day of
a stay keeps its own figure, because the five days PT000220's nineteenth visit walks down from
66.1 to 64.5 kg are the diuresis it describes and not a drift; and three narratives are the other
way, gaining what no day of them could -- PT000862 six and a half kilograms overnight beside "no
new abdominal swelling", PT000056 five across five days of net negative fluid balance, PT000388
forty per cent of an infant admitted in severe dehydration and more than the same record weighs
her at two weeks and at three. Those three are brought back by hand to the arithmetic their own
narratives state.

Three refutations are worth naming, because each is a figure that reads like this fault and is
not. A dialysis record writes two weights on purpose -- "weight 65.5 kg (pre-dialysis weight
68.0 kg)", "target dry weight 74 kg" -- and the chart holds one of the pair, so the other is the
session's companion figure and not a drift. A note comparing today with before writes the same
shape: "weighs 55.2 kg ... a slight reduction from her baseline weight of 55.6 kg" quotes the
chart first and its baseline second. And "born at 33 weeks gestation weighing 1.8 kg" is the
weight the baby arrived at, which no later chart row contradicts. The words that mark a reference
are read backwards from the figure alone, because a window reaching forward would exempt the
reading itself: "Weight 70.0 kg (baseline 68 kg)" states today's weight first.

Past tense carried forty-seven of these figures and was not spelled in the pattern at all. Ten of
the forty-seven sat more than ten kilograms from the chart -- "He weighed 30.0 kg and measured
175.7 cm", which is an index of 9.7 -- so the rule above had been reading two voices of three.

Three vitals lines were found before the alignment rule was, and are rostered rather than swept.
PT000686's visit 1, EV000071's visit 4 and EV000130's visit 14 each restate their own chart row --
blood pressure, pulse, temperature, respiratory rate and saturation, and for two of them the
stored height, every figure exact -- with the weight 0.3 to 0.8 kg adrift and nothing else out.
A line that is the chart written out holds the chart's weight too, which is the reading PT000199's
visit 25 above already rests on: there the index in the same breath was what gave it away.

Two statures and one weight go the other way. A note that records a four-centimetre loss beside
the figure is the measurement, and a chart still holding the height before it is the stale side,
so for those two the chart comes to the prose. PT001435's second visit is the same reading: its
subjective and its assessment both describe a gain of about two kilograms, its examination was
brought to 68.3 kg to match, and the chart still repeats the 66.3 kg of six weeks before. The
alignment rule above would otherwise read that gain as a drift and undo it.

And one chart weighs the template rather than the body. PT000250 is weighed 92 and 95 kg at her
first two recorded visits and exactly 65.0 kg at the eight that follow, while her biodata holds
92.0, her problem list holds obesity, and the last of those visits still assesses "persistent
obesity" with a target weight loss of five to ten per cent. A thirty-kilogram loss that nobody
records and nobody mentions is the template's figure; the eight visits come to 92.0 and their prose
and indices follow.

Records whose whole note is a child's case wearing adult biodata are not treated here. Their
weight is the least of what is wrong with them; they are rewritten by hand.

Usage:
    python src/sampling/let_the_note_weigh_the_body_the_chart_weighed.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

_GAP = r"[\s‑‐  ]*"
# How this corpus joins the two halves of a compound: with a space, with a plain hyphen, or with
# the non-breaking one it prefers in prose. "Post-dialysis" and "Post‑dialysis" are the same word.
_WORDS_JOINED = r"[\s‑‐  -]*"
# A weight the clinician measured, as opposed to one they watched change. Past tense is the
# commonest voice these notes use -- "she weighed 78 kg" -- and it carried forty-seven template
# figures, ten of them more than ten kilograms from the chart, until it was spelled here.
A_MEASURED_WEIGHT = re.compile(
    r"(?<![a-z])(?P<opening>weigh(?:s|t|ing|ed)?" + _GAP + r"(?:was|of|:|\s)?" + _GAP + r")"
    r"(?P<figure>\d+(?:\.\d+)?)(?P<unit>" + _GAP + r"kg)", re.IGNORECASE)
# A weight that rose or fell is a finding about the illness, not a measurement of the body.
IT_IS_A_WEIGHT_THAT_CHANGED = re.compile(
    r"(loss|gain|lost|gained|rise|rises|increase|increases|drop|fell|down|up|↓|↑"
    r"|beyond|over|/day|per day|monitor)", re.IGNORECASE)
# A birth weight belongs to the baby, not to the mother whose record holds it.
IT_IS_THE_BABYS = re.compile(r"(infant|neonate|newborn|baby|delivered|Apgar|birth)", re.IGNORECASE)
# What a figure beside a weight may be instead of the reading just taken: a dialysis target, a
# dry or baseline weight the reading is compared with, the weight before a dialysis session or
# after it, or the weight a baby was born at. The clause the words sit in owns the figure that
# follows them, so this is read backwards from the figure alone: "Weight 70.0 kg (baseline 68 kg)"
# states today's reading first and its reference second, and a window reaching forward would
# exempt the reading itself.
IT_IS_A_REFERENCE_WEIGHT = re.compile(
    r"target|ideal|baseline|compar\w+|\bborn\b|gestation|previous|prior|usual"
    r"|(?:dry|discharge|admission|birth)" + _WORDS_JOINED + r"weight"
    r"|(?:pre|post)" + _WORDS_JOINED + r"dialysis", re.IGNORECASE)
# Where a figure's own clause begins: at the nearest full stop, semicolon, bracket or line break.
A_CLAUSE_OPENS_AT = re.compile(r"[.;(\n][^.;(\n]*$")
# How far back a clause is read for the words that would make its figure somebody's reference.
A_CLAUSE_REACHES_BACK = 60

# How far prose may sit from the chart before it is quoting a different body at all. Past this a
# figure is a template default whatever it is written beside, which is the reading the fifty lines
# this pass began with rest on.
THE_SAME_BODY_WITHIN_KG = 10.0
# How closely a figure must sit to a weighing to be a quotation of it. A note writes fewer
# decimals than the chart holds, so the chart's figure is rounded to the precision the prose used:
# "53 kg" states a chart of 53.0 and a chart of 52.7 both, and "52.8" states neither.
A_ROUNDED_FIGURE_IS_THE_SAME = 1e-9

A_BODY_MASS_INDEX = re.compile(r"(BMI" + _GAP + r"(?:of" + _GAP + r")?≈?" + _GAP + r")(\d+(?:\.\d+)?)",
                               re.IGNORECASE)
CENTIMETRES_PER_METRE = 100.0

# The patient's own standing height, as a note writes it. Everything else a note measures in
# centimetres -- a fundal height, a mid-upper arm or head circumference, a wound, an incision, a
# node, a spleen -- is a different measurement and is named here so it is not read as a stature.
A_MEASURED_STATURE = re.compile(
    r"(?<![\w\u2011-])(?:height|tall|stands|stature)(?![\w\u2011-])(?P<between>[^.;\n]{0,28}?)"
    r"(?P<figure>\d{2,3}(?:\.\d)?)(?P<unit>" + _GAP + r"cm)", re.IGNORECASE)
A_MEASURED_STATURE_FIRST = re.compile(
    r"(?P<between>)(?P<figure>\d{2,3}(?:\.\d)?)(?P<unit>" + _GAP + r"cm" + _GAP +
    r"(?:tall\b|in height\b))", re.IGNORECASE)
IT_IS_ANOTHER_MEASUREMENT = re.compile(
    r"fundal|fundus|symphysis|circumference|\bMUAC\b|mid[\s\u2011-]*upper|head\b|occipito|"
    r"wound|ulcer|incision|laceration|lesion|swelling|mass\b|node|spleen|liver|margin|"
    r"diameter|girth|waist|abdominal|burn|graft|scar", re.IGNORECASE)
# A height the note reports as having fallen is a finding about the illness, and the figure beside
# it is the new measurement rather than a quotation of the chart's. Two osteoporosis notes record a
# four-centimetre loss; those come to the note, by hand, below.
IT_IS_A_HEIGHT_THAT_CHANGED = re.compile(
    r"loss|lost|shrink\w*|shorter|gain\w*|\u2193|\u2191", re.IGNORECASE)
# How far prose may sit from the chart before it is quoting a different body. A centimetre allows
# the honest rounding of a stadiometer reading; the figures this finds are 165, 175, 162, 170 and
# 155, which are the template's and not anybody's.
THE_SAME_BODY_WITHIN_CM = 1.0

# A note stating the patient's own body-mass index: the words, then a figure, with nothing between
# them but a way of saying "is". A comparator makes the figure a target or a criterion -- "keep the
# BMI below 30" is an instruction, not a measurement -- and "for age" makes it a z-score read
# against a growth chart, which is not this number at all.
STATES_A_BODY_MASS_INDEX = re.compile(
    r"\b(?P<opening>(?:BMI|body" + _GAP + r"mass" + _GAP + r"index)"
    r"(?!(?:\s|\u202f|\u00a0|[\u2011\u2013-])*for(?:\s|\u202f|\u00a0|[\u2011\u2013-])*age)"
    r"(?P<between>(?:\s|\u202f|\u00a0)*(?:of|is|was|at|=|:|\u2248|~|about|approximately|now|"
    r"calculated(?:\s+at)?|measured(?:\s+at)?)?(?:\s|\u202f|\u00a0)*))"
    r"(?P<figure>\d{1,2}(?:\.\d)?)(?![\d.])"
    r"(?!(?:\s|\u202f|\u00a0)*(?:kg(?!(?:\s|\u202f|\u00a0)*/)|%|st\b))", re.IGNORECASE)
IT_IS_A_TARGET_OR_A_CRITERION = re.compile(
    r"[<>\u2264\u2265]|\b(?:below|above|under|over|exceed\w*|less|greater|least|most|target\w*|"
    r"goal|toward\w*|reduce\w*|keep\w*|remain\w*|maintain\w*|aim\w*|drop\w*|fall\w*|per\b|"
    r"than)\b", re.IGNORECASE)
IT_IS_READ_AGAINST_A_GROWTH_CHART = re.compile(
    r"z[\s\u2011\u2013-]*score|percentile|centile|for(?:\s|[\u2011\u2013-])*age", re.IGNORECASE)
# How far a stated index may sit from the one the chart's weight and height give. A unit allows a
# figure rounded to the nearest whole number and the "approximately" the notes write beside it.
THE_SAME_BODY_WITHIN_INDEX = 1.0


# The note fields a visit writes on the day it was weighed, where the chart's row is that day's
# reading and every weight in the prose answers to it.
A_BLOCK_WRITTEN_ON_THE_DAY_WEIGHED = ("subjective", "objective", "assessment", "plan")
# A stay's narrative spans days the chart holds no weighing for. The chart's weight is the one
# taken on arrival, so the first figure in the narrative answers to it while every later one is
# that day's own weighing -- the diuresis PT000220's five days walk down from 66.1 to 64.5 is the
# record, not a drift. A discharge line is the last day by definition and is never the chart's.
A_STAYS_NARRATIVE = ("hospital_course_narrative", "daily_notes")
# Where a narrative stops describing the day the patient arrived. This corpus writes a literal
# backslash and `n` between days rather than a line break, which leaves no word boundary before
# "Day", so none is required here.
A_LATER_DAY_OF_THE_STAY = re.compile(r"Day" + _GAP + r"[2-9]", re.IGNORECASE)

# How long each unit of a `date_offset` lasts, for ordering a record's weighings. The offsets are
# written in mixed units -- "-8 years", "-75 months", "-91 days" -- and three hundred and
# seventy-eight records list their visits out of chronological order, so the dates are read
# rather than the positions.
DAYS_PER_UNIT = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}
A_DATE_OFFSET = re.compile(r"-?\s*(\d+(?:\.\d+)?)\s*([a-z]+)", re.IGNORECASE)


# Records whose entire note is a paediatric case: excluded, and rewritten by hand.
A_CHILDS_CASE_IN_AN_ADULT_RECORD = (
    "PT000782", "PT000982", "PT001096", "PT001209", "PT001421", "PT001428", "PT001429",
    "PT001440", "PT001442", "PT001455",
)

# Numbers written into the wrong slot of a vitals line, as (patient, event, written, instead).
AS_THE_VITAL_WAS_TRANSPOSED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000880", 1, "PR 66.2 bpm", "PR 85 bpm"),
    ("PT000898", 1, "SpO2 64.8% on room air", "SpO2 78% on room air"),
    # And one line writes the weight into the saturation's slot without taking anything back: the
    # chart saturates at 97 % and weighs 70.1 kg, and the weight's own slot kept the template's
    # 95.5, which the rule above brings to the chart once the saturation is its own figure again.
    ("EV000442", 1, "oxygen saturation 70.1% on room air",
     "oxygen saturation 97% on room air"),
)

# A dose whose own prose justifies it by a weight the chart contradicts. Aciclovir for suspected
# herpes encephalitis is 10 mg/kg eight-hourly, so the figure follows the body that was weighed.
AS_THE_DOSE_FOLLOWS_THE_BODY: Tuple[Tuple[str, int, str, str, float], ...] = (
    ("PT000826", 1, "IV acyclovir 850 mg every 8 hours (dose based on weight 85 kg)",
     "IV acyclovir 630 mg every 8 hours (dose based on weight 63 kg)", 630.0),
)

# A fixed dose restated per kilogram of a body the chart weighs differently, as (patient, event,
# written, instead). A vaccine's volume is the same whatever the child weighs, so the rate beside
# it is arithmetic on the weight and follows it: PT000189's 0.5 mL over 7.9 kg is 0.063 mL/kg, and
# PT000196's over 14.2 kg is 0.035. The 1.0 mL rabies dose in the same plan already reads 0.07,
# which is what 14.2 kg gives, and the immunoglobulin's "300 IU = 20 IU/kg" is the rule the dose
# was chosen by, so neither of those moves.
AS_THE_RATE_FOLLOWS_THE_BODY: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000189", 2, "Pentavalent (0.5 mL IM, ≈0.067 mL/kg)",
     "Pentavalent (0.5 mL IM, ≈0.063 mL/kg)"),
    ("PT000189", 2, "PCV10 (0.5 mL IM, ≈0.067 mL/kg)",
     "PCV10 (0.5 mL IM, ≈0.063 mL/kg)"),
    ("PT000189", 2, "weight‑adjusted volumes (0.5 mL ≈0.067 mL/kg)",
     "weight‑adjusted volumes (0.5 mL ≈0.063 mL/kg)"),
    ("PT000196", 15, "0.5 mL intramuscular single dose (≈0.03 mL/kg)",
     "0.5 mL intramuscular single dose (≈0.035 mL/kg)"),
)

# Two stays where the admission weight is not the figure the later day wants. A nine-year-old
# diuresed out of anasarca leaves lighter than she arrived, not sixteen kilograms heavier; and
# four days of tuberculosis treatment move a weight by very little, in neither direction by ten
# kilograms, so the day the note calls a rise is brought back to the body that was admitted.
# A weight the note measured and the chart did not follow, as (patient, event, the weight the
# chart should hold). PT001435's second visit describes a gain of about two kilograms in its
# subjective and again in its assessment, and `let_a_record_answer_to_what_it_already_holds` wrote
# 68.3 kg into the examination to match it; the chart still repeats the 66.3 kg of the visit six
# weeks before. The note is the measurement here and the chart is the stale side, so the chart
# records the gain the rest of the visit is about.
AS_THE_BODY_GAINED_WEIGHT: Tuple[Tuple[str, int, float], ...] = (
    ("PT001435", 2, 68.3),
)

# A height the note measured and the chart did not follow, as (patient, event, the height the
# chart should hold). Both of these notes record a four-centimetre loss beside the figure, and the
# chart still holds the height before it: the note is the measurement and the chart is the stale
# side, which is the other place in this pass where the chart comes to the prose.
AS_THE_BODY_LOST_HEIGHT: Tuple[Tuple[str, int, float], ...] = (
    ("EV000194", 11, 149.7),
    ("PT000036", 7, 174.0),
)

# A weight the chart repeats from the template rather than from a scale, as (patient, the figure
# every one of those visits holds, the weight they should hold). PT000250 is weighed 92 and 95 kg
# at her first two recorded visits and exactly 65.0 kg at the eight that follow, while her biodata
# holds 92.0, her problem list holds obesity, and the assessment of the last of those visits still
# reads "persistent obesity" with a target weight loss of five to ten per cent. A thirty-kilogram
# loss that nobody records and nobody mentions is the template's figure, so the chart comes to the
# body the rest of the record describes -- and the prose and the index then follow the chart, which
# is what the rest of this pass does.
AS_THE_CHART_SHOULD_WEIGH_THE_BODY: Tuple[Tuple[str, float, float], ...] = (
    ("PT000250", 65.0, 92.0),
)

# What a class word should read once the index beside it has been corrected, as (patient, event,
# written, instead). A figure and the class it is called are two statements of the same fact, so
# the word follows the figure. These are written against the corrected text, so they are applied
# after it.
AS_THE_CLASS_FOLLOWS_THE_INDEX: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000321", 13, "BMI\u224829.3 kg/m\u00b2 (obese)", "BMI\u224829.3 kg/m\u00b2 (overweight)"),
    ("PT000469", 7, "BMI 28.6 kg/m\u00b2 (obese)", "BMI 28.6 kg/m\u00b2 (overweight)"),
    ("PT001195", 1, "woman with obesity (BMI \u224825.7 kg/m\u00b2)",
     "overweight woman (BMI \u224825.7 kg/m\u00b2)"),
)

AS_THE_STAY_CHANGED_THE_BODY: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000741", 2, "Day 5 \u2013 Clinically stable, weight 45.3\u202fkg",
     "Day 5 \u2013 Clinically stable, weight 24.6\u202fkg after diuresis"),
    ("PT001168", 1, "Weight measured 45.2\u202fkg (up from 55.9\u202fkg on admission)",
     "Weight measured 55.4\u202fkg, little changed from the 55.9\u202fkg on admission"),
    ("PT001168", 1, "Discharge weight 45.4\u202fkg", "Discharge weight 55.4\u202fkg"),
    # Six kilograms from the chart, which the ten-kilogram rule above leaves alone -- but the
    # index written in the same breath is computed from it, so the line gives itself away.
    ("PT000199", 25, "Weight: 85 kg", "Weight: 90.9 kg"),
    # A cirrhotic stay that gains six and a half kilograms overnight and reports no new swelling
    # for it. The chart weighs the admission at 61.6 kg and the course reads "continued clinical
    # stability", so the two later days hold the small gain the Day 2 abdominal fullness accounts
    # for rather than the template's sixty-eight.
    ("PT000862", 2, "Abdominal girth measured 90 cm, weight 68.2 kg",
     "Abdominal girth measured 90 cm, weight 62.2 kg"),
    ("PT000862", 2, "No new abdominal swelling; weight 68.3 kg",
     "No new abdominal swelling; weight 62.3 kg"),
    # An infant admitted at 4.0 kg in severe dehydration and discharged five days later at 5.6 kg:
    # a gain of forty per cent, and heavier than the 4.6 kg the same record weighs her at two and
    # at three weeks afterwards. Replacing a ten-per-cent deficit is the whole gain available, so
    # the three days walk back up to 4.4 kg and stay under the weight she is next measured at.
    ("PT000388", 2, "weight 5.0 kg", "weight 4.2 kg"),
    ("PT000388", 2, "weight 5.3 kg", "weight 4.3 kg"),
    ("PT000388", 2, "weight 5.6 kg", "weight 4.4 kg"),
    # Five days of net negative fluid balance that end five kilograms heavier than they began.
    # The chart weighs this admission at 61.0 kg and the narrative's own arithmetic is a fall of
    # four, so both copies of the pair come to the body that was admitted.
    ("PT000056", 24, "weight 66 kg", "weight 57 kg"),
    ("PT000056", 24, "Weight dropped from 70 kg on admission to 66 kg",
     "Weight dropped from 61 kg on admission to 57 kg"),
    # A discharge line still holding the weight the narrative beside it has already given up.
    ("PT001168", 1, "afebrile, weight 45.4 kg", "afebrile, weight 55.4 kg"),
)


# A vitals line that restates this visit's own chart row, as (patient, event, written,
# instead). The ten-kilogram rule above leaves these alone, but each of these lines quotes the
# blood pressure, pulse, temperature, respiratory rate and saturation the chart holds exactly,
# and two of them the stored height as well, so the line is the chart's row written out and the
# weight is the one figure in it that drifted. PT000199's visit 25 above is the same reading from
# the other side: the index written beside the weight gave that line away.
AS_THE_LINE_RESTATES_THE_CHART_ROW: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000686", 1, "He weighs 52.3 kg.", "He weighs 52.7 kg."),
    ("EV000071", 4, "He weighed 59.2 kg and measured 163.2 cm",
     "He weighed 58.9 kg and measured 163.2 cm"),
    ("EV000130", 14, "He weighed 64.2 kg and his height is 156.1 cm",
     "He weighed 64.5 kg and his height is 156.1 cm"),
)


def the_figure_written(value: float, as_written: str) -> str:
    """The stored figure, written to the precision the prose it replaces used.

    Args:
        value: The stored measurement.
        as_written: The figure being replaced, whose shape is kept.

    Returns:
        The number as text.
    """
    if "." in as_written or value != int(value):
        return f"{value:.1f}"
    return str(int(value))


@dataclass(frozen=True)
class TheBodyTheChartWeighed:
    """The weighings a note's figure may be quoting, and the height to read an index against.

    A note states the weighing it was written beside, which is either the one its own encounter
    recorded or the one the record took most recently before it. A figure that is neither is
    quoting nobody.
    """

    today_kg: float
    at_the_last_weighing_kg: Optional[float]
    height_cm: Optional[float]

    def is_a_weighing(self, figure: str) -> bool:
        """Whether a figure as the prose writes it states one of these two weighings.

        Args:
            figure: The number as the note wrote it, whose precision is kept.

        Returns:
            `True` if it states either weighing.
        """
        places = len(figure.partition(".")[2])
        quoted = float(figure)
        return any(abs(quoted - round(weighed, places)) < A_ROUNDED_FIGURE_IS_THE_SAME
                   for weighed in (self.today_kg, self.at_the_last_weighing_kg)
                   if weighed is not None)


def in_days(date_offset: Any) -> Optional[float]:
    """One `date_offset` as a number of days before today, or `None` if it does not read as one.

    Args:
        date_offset: The offset as the metadata writes it, such as `-75 months`.

    Returns:
        The offset in days, negative for the past, as the field itself is written.
    """
    if not isinstance(date_offset, str):
        return None
    found = A_DATE_OFFSET.search(date_offset)
    if not found:
        return None
    per_unit = DAYS_PER_UNIT.get(found.group(2).rstrip("s").lower())
    if not per_unit:
        return None
    days = float(found.group(1)) * per_unit
    return -days if found.group(0).lstrip().startswith("-") else days


def when_each_weighing_was(events: Tuple[Dict[str, Any], ...]) -> List[Tuple[float, float]]:
    """Every weighing of one record as (when it was taken, what it read).

    A record with no readable date on a visit leaves that visit out, because an unordered
    weighing cannot be the one before another.

    Args:
        events: Every event of the record, in whatever order it lists them.

    Returns:
        The weighings, unordered.
    """
    taken = []
    for one in events:
        weighed = (one.get("vitals") or {}).get("weight_kg")
        when = in_days((one.get("metadata") or {}).get("date_offset"))
        if weighed and when is not None:
            taken.append((when, weighed))
    return taken


def the_body_weighed_at(events: Tuple[Dict[str, Any], ...],
                        event: Dict[str, Any]) -> TheBodyTheChartWeighed:
    """The weighings one visit's prose may quote, taken from the record around it.

    Args:
        events: Every event of the record, in whatever order it lists them.
        event: The visit whose prose is being read.

    Returns:
        This visit's weighing, the one most recently before it, and the stored height.
    """
    vitals = event.get("vitals") or {}
    this_visit = in_days((event.get("metadata") or {}).get("date_offset"))
    # A weighing taken on this visit's own date is this visit's, which `today_kg` already holds.
    before = [taken for taken in when_each_weighing_was(events)
              if this_visit is None or taken[0] < this_visit]
    last = max(before)[1] if before else None
    return TheBodyTheChartWeighed(vitals["weight_kg"], last, vitals.get("height_cm"))


def it_quotes_nobodys_weighing(written: str, found: "re.Match[str]",
                               weighed: TheBodyTheChartWeighed) -> bool:
    """Whether one matched figure is a weight the record never took.

    Args:
        written: The field the figure sits in.
        found: The match over the figure and the words introducing it.
        weighed: The weighings the prose may be quoting.

    Returns:
        `True` if the figure should come to this visit's own weighing.
    """
    around = written[max(0, found.start() - 60):found.end() + 20]
    if IT_IS_A_WEIGHT_THAT_CHANGED.search(around) or IT_IS_THE_BABYS.search(around):
        return False
    opening = written[max(0, found.start() - A_CLAUSE_REACHES_BACK):found.start("figure")]
    broken = A_CLAUSE_OPENS_AT.search(opening)
    if IT_IS_A_REFERENCE_WEIGHT.search(broken.group(0) if broken else opening):
        return False
    return not weighed.is_a_weighing(found.group("figure"))


def one_weight_rewritten(found: "re.Match[str]", weighed: TheBodyTheChartWeighed) -> str:
    """One matched figure written again as this visit's own weighing.

    Args:
        found: The match over the figure and the words introducing it.
        weighed: The weighings the prose may be quoting.

    Returns:
        The matched text, with its figure replaced.
    """
    return (found.group("opening") + the_figure_written(weighed.today_kg, found.group("figure"))
            + found.group("unit"))


def the_weights_corrected(written: str, weighed: TheBodyTheChartWeighed) -> str:
    """One note field with every weight it measures brought to the weighing it was written beside.

    Args:
        written: The field as stored.
        weighed: The weighings the prose may be quoting.

    Returns:
        The field, corrected.
    """
    corrected = False

    def one_weight(found: "re.Match[str]") -> str:
        nonlocal corrected
        if not it_quotes_nobodys_weighing(written, found, weighed):
            return found.group(0)
        corrected = True
        return one_weight_rewritten(found, weighed)

    settled = A_MEASURED_WEIGHT.sub(one_weight, written)
    return the_index_beside_it_recomputed(settled, weighed) if corrected else settled


def the_template_weights_corrected(written: str, weighed: TheBodyTheChartWeighed) -> str:
    """One field with only the weights no day of this record could have taken brought to the chart.

    A stay's later days and a discharge line are weighed on days the chart holds no reading for,
    so a figure of theirs is left to the narrative it belongs to -- but a figure ten kilograms
    from the body that was admitted is nobody's weighing on any of those days either, and those
    are the template's defaults the fifty lines this pass began with are made of.

    Args:
        written: The field as stored.
        weighed: The weighings the prose may be quoting.

    Returns:
        The field, corrected.
    """
    corrected = False

    def one_weight(found: "re.Match[str]") -> str:
        nonlocal corrected
        if not it_quotes_nobodys_weighing(written, found, weighed):
            return found.group(0)
        if abs(float(found.group("figure")) - weighed.today_kg) <= THE_SAME_BODY_WITHIN_KG:
            return found.group(0)
        corrected = True
        return one_weight_rewritten(found, weighed)

    settled = A_MEASURED_WEIGHT.sub(one_weight, written)
    return the_index_beside_it_recomputed(settled, weighed) if corrected else settled


def the_arrival_weight_corrected(written: str, weighed: TheBodyTheChartWeighed) -> str:
    """One stay narrative with the weight taken on arrival brought to the chart's.

    The chart holds one weight for a stay and it is the admission weighing, so only the first
    figure answers to it, and only while no later day has been written before it.

    Args:
        written: The narrative as stored.
        weighed: The weighings the prose may be quoting.

    Returns:
        The narrative, corrected.
    """
    arrival = A_MEASURED_WEIGHT.search(written)
    if not arrival:
        return written
    later = A_LATER_DAY_OF_THE_STAY.search(written)
    if later and later.start() < arrival.start():
        return written
    if not it_quotes_nobodys_weighing(written, arrival, weighed):
        return written
    settled = (written[:arrival.start()] + one_weight_rewritten(arrival, weighed)
               + written[arrival.end():])
    return the_index_beside_it_recomputed(settled, weighed)


def the_index_beside_it_recomputed(written: str, weighed: TheBodyTheChartWeighed) -> str:
    """One field with any index quoted beside a corrected weight computed from the chart again.

    Args:
        written: The field, with its weights already corrected.
        weighed: The weighings the prose may be quoting, and the stored height.

    Returns:
        The field, with its indices recomputed.
    """
    if not weighed.height_cm:
        return written
    index = the_body_mass_index_of(weighed.today_kg, weighed.height_cm)
    return A_BODY_MASS_INDEX.sub(
        lambda found: f"{found.group(1)}{the_figure_written(index, found.group(2))}", written)


def the_body_mass_index_of(stored_kg: float, stored_cm: float) -> float:
    """The index the chart's own weight and height give.

    Args:
        stored_kg: The weight the encounter's chart holds.
        stored_cm: The height it holds.

    Returns:
        The body mass index, in kg/m2.
    """
    return stored_kg / (stored_cm / CENTIMETRES_PER_METRE) ** 2


def the_statures_corrected(written: str, stored_cm: float) -> str:
    """One note field with every measured stature brought to the stored one.

    Args:
        written: The field as stored.
        stored_cm: The height the encounter's chart holds.

    Returns:
        The field, corrected.
    """

    def one_stature(found: "re.Match[str]") -> str:
        # What a figure measures is said before it -- "fundal height 24 cm", "MUAC 27 cm" -- so a
        # second measurement following this one does not disqualify it. Whether the height fell is
        # said after it, in the parenthesis the loss is written in.
        before = written[max(0, found.start() - 40):found.start("figure")]
        after = written[found.end():found.end() + 30]
        if IT_IS_ANOTHER_MEASUREMENT.search(before):
            return found.group(0)
        if IT_IS_A_HEIGHT_THAT_CHANGED.search(before + after):
            return found.group(0)
        if abs(float(found.group("figure")) - stored_cm) <= THE_SAME_BODY_WITHIN_CM:
            return found.group(0)
        return (found.group(0)[:found.start("figure") - found.start()]
                + the_figure_written(stored_cm, found.group("figure")) + found.group("unit"))

    settled = A_MEASURED_STATURE.sub(one_stature, written)
    return A_MEASURED_STATURE_FIRST.sub(one_stature, settled)


def the_index_corrected(written: str, stored_kg: float, stored_cm: float) -> str:
    """One note field with every stated body-mass index brought to the body the chart measured.

    A body-mass index is arithmetic on two measurements, so when it disagrees with them it is the
    index that is wrong: the weight and the height are each recorded in the chart as well, and the
    index is recorded nowhere but this sentence.

    Args:
        written: The field as stored.
        stored_kg: The weight the encounter's chart holds.
        stored_cm: The height it holds.

    Returns:
        The field, corrected.
    """
    index = the_body_mass_index_of(stored_kg, stored_cm)

    def one_index(found: "re.Match[str]") -> str:
        if IT_IS_READ_AGAINST_A_GROWTH_CHART.search(
                written[max(0, found.start() - 60):found.end() + 20]):
            return found.group(0)
        if (IT_IS_A_TARGET_OR_A_CRITERION.search(found.group("between"))
                or IT_IS_A_TARGET_OR_A_CRITERION.search(written[max(0, found.start() - 30):found.start()])):
            return found.group(0)
        if abs(float(found.group("figure")) - index) <= THE_SAME_BODY_WITHIN_INDEX:
            return found.group(0)
        return found.group("opening") + the_figure_written(index, found.group("figure"))

    return STATES_A_BODY_MASS_INDEX.sub(one_index, written)


def however_it_is_spaced(phrase: str) -> re.Pattern:
    """A pattern matching `phrase` whatever kind of space the stored text used.

    Notes written through this corpus mix ordinary spaces with narrow and non-breaking ones, so a
    literal from a hand table matches nothing unless every gap in it is allowed to vary.

    Args:
        phrase: The sentence or fragment to match.

    Returns:
        The compiled pattern.
    """
    return re.compile(_GAP.join(re.escape(word) for word in phrase.split()))


def the_passage_rewritten(written: str, was: str, instead: str) -> str:
    """`written` with the passage `was` replaced by `instead`, however `was` was spaced."""
    return however_it_is_spaced(was).sub(instead.replace("\\", "\\\\"), written)


def _the_note(event: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (event.get("note") or {}).get("note") or {}


def the_hand_readings_applied(mrn: str, event: Dict[str, Any], tally: Counter) -> int:
    """Apply the transposed vitals and the weight-justified dose for this event.

    Args:
        mrn: The patient's medical record number.
        event: One EMR event, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    index = (event.get("metadata") or {}).get("event_index")
    changed = 0
    note = _the_note(event)
    for patient, was, instead in AS_THE_CHART_SHOULD_WEIGH_THE_BODY:
        if patient != mrn:
            continue
        vitals = event.setdefault("vitals", {})
        if vitals.get("weight_kg") == was:
            vitals["weight_kg"] = instead
            tally["a chart repeating the template's weight rather than a scale's"] += 1
            changed += 1
    for patient, at, weight in AS_THE_BODY_GAINED_WEIGHT:
        if patient == mrn and at == index:
            vitals = event.setdefault("vitals", {})
            if vitals.get("weight_kg") != weight:
                vitals["weight_kg"] = weight
                tally["a chart repeating the weight the note says was gained past"] += 1
                changed += 1
    for patient, at, stature in AS_THE_BODY_LOST_HEIGHT:
        if patient == mrn and at == index:
            vitals = event.setdefault("vitals", {})
            if vitals.get("height_cm") != stature:
                vitals["height_cm"] = stature
                tally["a chart still holding the height the note says was lost"] += 1
                changed += 1
    for patient, at, written, instead in AS_THE_VITAL_WAS_TRANSPOSED:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a vital written into the weight's slot"] += 1
                changed += 1
    for patient, at, written, instead in AS_THE_LINE_RESTATES_THE_CHART_ROW:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a vitals line restating the chart with one weight adrift"] += 1
                changed += 1
    for patient, at, written, instead in AS_THE_RATE_FOLLOWS_THE_BODY:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a rate restating a fixed dose over the wrong body"] += 1
                changed += 1
    for patient, at, written, instead in AS_THE_STAY_CHANGED_THE_BODY:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a stay whose later weight contradicts the one admitted"] += 1
                changed += 1
    for patient, at, written, instead, dosage in AS_THE_DOSE_FOLLOWS_THE_BODY:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a dose justified by a weight the chart contradicts"] += 1
                changed += 1
        for order in event.get("medications") or ():
            if "acyclovir" in (order.get("drug_name") or "").lower() and order["dosage"] != dosage:
                order["dosage"] = dosage
                changed += 1
    return changed


def the_weighings_of_one_field_settled(field: str, written: str,
                                      weighed: TheBodyTheChartWeighed) -> str:
    """One note field with the weights the chart answers for brought to the chart.

    Which weights those are depends on the field: a block written on the day of the weighing
    answers for all of them, a stay's narrative for the reading taken on arrival, and a discharge
    line for none, being written on a day the chart holds no weighing for. In every field a figure
    ten kilograms from the body admitted is the template's and comes to the chart regardless.

    Args:
        field: The note field's name.
        written: The field as stored.
        weighed: The weighings the prose may be quoting.

    Returns:
        The field, corrected.
    """
    if field in A_BLOCK_WRITTEN_ON_THE_DAY_WEIGHED:
        return the_weights_corrected(written, weighed)
    if field in A_STAYS_NARRATIVE:
        return the_arrival_weight_corrected(the_template_weights_corrected(written, weighed),
                                            weighed)
    return the_template_weights_corrected(written, weighed)


def the_notes_settled(emr: Dict[str, Any], tally: Counter) -> int:
    """Bring every note's measured weight to the weight its own encounter recorded.

    Args:
        emr: The cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for mrn, events in emr.items():
        for event in events:
            changed += the_hand_readings_applied(mrn, event, tally)
            if mrn in A_CHILDS_CASE_IN_AN_ADULT_RECORD:
                continue
            if not (event.get("vitals") or {}).get("weight_kg"):
                continue
            weighed = the_body_weighed_at(tuple(events), event)
            note = _the_note(event)
            for field, written in note.items():
                if not isinstance(written, str):
                    continue
                settled = the_weighings_of_one_field_settled(field, written, weighed)
                if settled != written:
                    tally["a note quoting a weight its own chart contradicts"] += 1
                if weighed.height_cm:
                    after_height = the_statures_corrected(settled, weighed.height_cm)
                    if after_height != settled:
                        tally["a note quoting a height its own chart contradicts"] += 1
                    settled = the_index_corrected(after_height, weighed.today_kg, weighed.height_cm)
                    if settled != after_height:
                        tally["a body-mass index the weight and the height deny"] += 1
                if settled != written:
                    note[field] = settled
                    changed += 1
            changed += the_class_words_settled(mrn, event, tally)
    return changed


def the_class_words_settled(mrn: str, event: Dict[str, Any], tally: Counter) -> int:
    """Bring a class word to the index now written beside it, in place.

    Args:
        mrn: The patient's medical record number.
        event: One EMR event, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many fields changed.
    """
    index = (event.get("metadata") or {}).get("event_index")
    changed = 0
    note = _the_note(event)
    for patient, at, written, instead in AS_THE_CLASS_FOLLOWS_THE_INDEX:
        if patient != mrn or at != index:
            continue
        for field, text in note.items():
            if not isinstance(text, str):
                continue
            settled = the_passage_rewritten(text, written, instead)
            if settled != text:
                note[field] = settled
                tally["a class word following the index it is written beside"] += 1
                changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    _, emr_file = COHORT_FILES[cohort]
    path = DATA_DIR / emr_file
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_notes_settled(emr, tally) and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} fields corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
