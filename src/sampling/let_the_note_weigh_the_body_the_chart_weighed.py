"""Make each note state the weight its own chart recorded.

Fifty vitals lines quote a weight the encounter's own `vitals` block contradicts, by anything
from eleven to forty-eight kilograms. The stored figure is the trustworthy one: every stored
weight sits at a possible body mass index for the stored height, while the prose carries
template defaults -- "weight 78.0 kg" appears in twenty-three different records, and "85.0",
"95.0" and "68.0" in most of the rest. So the prose is brought to the chart, not the other way
round.

Two of those lines are a transposition rather than a default. PT000880 reads "PR 66.2 bpm ...
weight 85.0 kg" where the chart holds a pulse of 85 and a weight of 66.2, and PT000898 reads
"SpO2 64.8% ... weight 78.0 kg" against a saturation of 78 and a weight of 64.8: the two numbers
were written into each other's slots, so both are put back.

A body mass index quoted beside a corrected weight is recomputed from the stored weight and
height rather than left to describe the weight that has gone, and a dose justified by the old
weight follows the new one.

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

Three vitals lines quote a weight the ten-kilogram rule above leaves alone, and give
themselves away by what is written beside it. PT000686's visit 1, EV000071's visit 4 and
EV000130's visit 14 each restate their own chart row -- blood pressure, pulse, temperature,
respiratory rate and saturation, and for two of them the stored height, every figure exact -- with
the weight 0.3 to 0.8 kg adrift and nothing else out. A line that is the chart written out holds
the chart's weight too, which is the reading PT000199's visit 25 above already rests on: there the
index in the same breath was what gave it away. These three are rostered rather than swept: the
0.05-to-ten-kilogram band holds a hundred and nineteen more weights in an `objective` block, and
whether a note may quote a weighing from another day is the question that tolerance exists to
answer, so that band wants its own census before anything moves in it.

Two statures go the other way. A note that records a four-centimetre loss beside the figure is the
measurement, and a chart still holding the height before it is the stale side, so for those two the
chart comes to the prose.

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
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

_GAP = r"[\s‑‐  ]*"
# A weight the clinician measured, as opposed to one they watched change.
A_MEASURED_WEIGHT = re.compile(
    r"(?<![a-z])(weigh(?:s|t|ing)?" + _GAP + r"(?:was|of|:|\s)?" + _GAP + r")"
    r"(\d+(?:\.\d+)?)(" + _GAP + r"kg)", re.IGNORECASE)
# A weight that rose or fell is a finding about the illness, not a measurement of the body.
IT_IS_A_WEIGHT_THAT_CHANGED = re.compile(
    r"(loss|gain|lost|gained|rise|rises|increase|increases|drop|fell|down|up|↓|↑"
    r"|beyond|over|/day|per day|monitor)", re.IGNORECASE)
# A birth weight belongs to the baby, not to the mother whose record holds it.
IT_IS_THE_BABYS = re.compile(r"(infant|neonate|newborn|baby|delivered|Apgar|birth)", re.IGNORECASE)
# How far prose may sit from the chart before it is quoting a different body.
THE_SAME_BODY_WITHIN_KG = 10.0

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


# Records whose entire note is a paediatric case: excluded, and rewritten by hand.
A_CHILDS_CASE_IN_AN_ADULT_RECORD = (
    "PT000782", "PT000982", "PT001096", "PT001209", "PT001421", "PT001428", "PT001429",
    "PT001440", "PT001442", "PT001455",
)

# Numbers written into the wrong slot of a vitals line, as (patient, event, written, instead).
AS_THE_VITAL_WAS_TRANSPOSED: Tuple[Tuple[str, int, str, str], ...] = (
    ("PT000880", 1, "PR 66.2 bpm", "PR 85 bpm"),
    ("PT000898", 1, "SpO2 64.8% on room air", "SpO2 78% on room air"),
)

# A dose whose own prose justifies it by a weight the chart contradicts. Aciclovir for suspected
# herpes encephalitis is 10 mg/kg eight-hourly, so the figure follows the body that was weighed.
AS_THE_DOSE_FOLLOWS_THE_BODY: Tuple[Tuple[str, int, str, str, float], ...] = (
    ("PT000826", 1, "IV acyclovir 850 mg every 8 hours (dose based on weight 85 kg)",
     "IV acyclovir 630 mg every 8 hours (dose based on weight 63 kg)", 630.0),
)

# Two stays where the admission weight is not the figure the later day wants. A nine-year-old
# diuresed out of anasarca leaves lighter than she arrived, not sixteen kilograms heavier; and
# four days of tuberculosis treatment move a weight by very little, in neither direction by ten
# kilograms, so the day the note calls a rise is brought back to the body that was admitted.
# A height the note measured and the chart did not follow, as (patient, event, the height the
# chart should hold). Both of these notes record a four-centimetre loss beside the figure, and the
# chart still holds the height before it: the note is the measurement and the chart is the stale
# side, which is the one place in this pass where the chart comes to the prose.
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


def the_weights_corrected(written: str, stored_kg: float, height_cm: Optional[float]) -> str:
    """One note field with every measured weight brought to the stored one.

    Args:
        written: The field as stored.
        stored_kg: The weight the encounter's chart holds.
        height_cm: The stored height, for any body mass index quoted beside the weight.

    Returns:
        The field, corrected.
    """
    corrected = False

    def one_weight(found: re.Match) -> str:
        nonlocal corrected
        opening, figure, unit = found.groups()
        around = written[max(0, found.start() - 60):found.end() + 20]
        if IT_IS_A_WEIGHT_THAT_CHANGED.search(around) or IT_IS_THE_BABYS.search(around):
            return found.group(0)
        if abs(float(figure) - stored_kg) <= THE_SAME_BODY_WITHIN_KG:
            return found.group(0)
        corrected = True
        return f"{opening}{the_figure_written(stored_kg, figure)}{unit}"

    settled = A_MEASURED_WEIGHT.sub(one_weight, written)
    if not corrected or not height_cm:
        return settled
    index = stored_kg / (height_cm / CENTIMETRES_PER_METRE) ** 2
    return A_BODY_MASS_INDEX.sub(
        lambda found: f"{found.group(1)}{the_figure_written(index, found.group(2))}", settled)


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
            vitals = event.get("vitals") or {}
            stored_kg, stored_cm = vitals.get("weight_kg"), vitals.get("height_cm")
            if not stored_kg:
                continue
            note = _the_note(event)
            for field, written in note.items():
                if not isinstance(written, str):
                    continue
                settled = the_weights_corrected(written, stored_kg, stored_cm)
                if settled != written:
                    tally["a note quoting a weight its own chart contradicts"] += 1
                if stored_cm:
                    after_height = the_statures_corrected(settled, stored_cm)
                    if after_height != settled:
                        tally["a note quoting a height its own chart contradicts"] += 1
                    settled = the_index_corrected(after_height, stored_kg, stored_cm)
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
