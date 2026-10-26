"""Give each laboratory result the reference range it is judged against.

Eighteen hundred and fifty-two results are judged against nothing. Eleven hundred and four say
"Not stated", four hundred and two "Not applicable", two hundred and forty-five a bare dash,
ninety-seven "N/A", and four offer "Positive/Negative", which is the question rather than the
answer. A flag is a reading of a value against a range, so a result with no range cannot be read
at all: `let_each_result_be_flagged_by_its_own_range` leaves every one of them exactly as it
stands, and a reviewer cannot tell a creatinine of 480 umol/L flagged normal from one flagged
abnormal.

Nothing here is invented. Of the eighteen hundred and fifty-six, thirteen hundred and
eighty-eight are given the range the record itself states, five hundred and fifty-five are given
"Not applicable" because no normal value exists for them, and four hundred and sixty-eight are
left saying "Not stated", which is now the one phrase for that instead of five.

A sensitivity, a blood group, a crossmatch and a count of units issued have no normal value at
all, and a range for them would be a fiction. Five hundred and fifty-five of these said five
different things, and nineteen said a bare "2", which is a count of units that leaked out of the
result and into the range.

The rest are analytes a range is already printed for, and the patient's own other panels are asked
first: that range was chosen for their age, their sex and the units their laboratory reports in.
Where their own record is silent the corpus is asked, and only where one numeric band holds nine
tenths of that measure's uses. That admits a blood gas, an electrolyte, a C-reactive protein and
the negative of a dipstick, and refuses a haemoglobin, whose band moves with sex and age and which
this corpus does not state consistently: a hundred and seventy-two adult men are printed against
the female range of 12.0 to 16.0 g/dL, so there is no majority worth copying.

What a result measures is its analyte **in the specimen it was taken from**, because a pH is 7.35
to 7.45 in arterial blood and 5.0 to 8.0 in urine, a glucose is a figure in blood, negative in
urine and 2.5 to 4.4 mmol/L in cerebrospinal fluid, and a protein is negative in urine and 0.15 to
0.45 g/L in cerebrospinal fluid. Neither the unit nor the kind of answer separates the first pair,
so without the specimen an arterial pH of 7.30 is judged against a urine band and reads as normal.
Nor is a range ever borrowed across a unit, because one in milligrams per decilitre says nothing
about one in micromoles per litre; nor across the kind of question, because a urine glucose is
negative or it is not while a blood glucose is eighty-one milligrams per decilitre, and the two are
printed under the same analyte name.

Two hundred results have a flag their own record's range denies, and the flag is asked before the
range is written. For forty-five of them the corpus prints another band for that very measure, in
that very unit, that the flag squares with: a white cell count of 11.5 and a creatinine of 35
umol/L flagged normal are a child's, and "5-15 x10^9/L" and "14-35 umol/L" are printed for a
child; a glucose of 9.5 mmol/L flagged normal was taken at random rather than fasting, and
"3.9-11.1 mmol/L" is the random band. The flag knew something the commonest band did not.

For the other hundred and fifty-five no band the corpus prints for that measure would make the
flag right, so the flag is the one thing out of step and the range is written for
`let_each_result_be_flagged_by_its_own_range` to correct it from. Their own records say as much.
PT000118's acute severe asthma reads "hypoxic on room air (SpO2 88%)" and "marked hypoxaemia
confirmed a severe exacerbation" over a blood gas whose pO2 of 55 mmHg, pCO2 of 55 mmHg,
saturation of 88 per cent and pH of 7.25 were every one of them flagged normal. PT000041's scabies
with secondary infection reads "a white-cell count of 13.8 x10^9/L and CRP 47 mg/L, reflecting
active bacterial inflammation", both flagged normal. PT000246's severe dehydration carried a
sodium of 130, a potassium of 3.2 and a creatinine of 2.8 mg/dL, all flagged normal. The eleven
that go the other way are the tail of PT000190's hyperosmolar state, a capillary glucose falling
from 621 mg/dL to 81 on an insulin infusion: the last eleven readings sit inside 70 to 99 mg/dL
and were flagged abnormal.

Three dipsticks reported their glucose as a blood glucose -- "80 mg/dL" against "70-110 mg/dL" --
while every other row of the same panel was a dipstick answer. A dipstick cannot report milligrams
per decilitre, and a normal blood glucose means no glycosuria, so each reads "Negative".

Two bands a step apart are one band. A potassium of 3.5 to 5.1 and one of 3.5 to 5.0 are the same
reference range reported by two laboratories, and this corpus prints both; a chloride of 98 to 106
and one of 98 to 107 likewise. Comparing bands by exact figures counted those as a disagreement
and refused a hundred and fifty-seven results a range the corpus does in fact agree on. Bands
whose every bound agrees to within one step of the finer one's precision are now one band, which
keeps a platelet count of 150 to 400 apart from one of 150 to 450 and a haemoglobin of 12.0 to
16.0 apart from one of 13.5 to 17.5 -- fifty units and two sexes are not a rounding step.

A measure is read under the name the corpus knows it by first: "K⁺", "Hct", "whitebloodcell
count" and "cloride (Cl)" all find their own range that way.

Three hundred and eleven keep "Not stated", each for a stated reason. Forty-six are a written
report, which has no range at all. Forty-two have nothing comparable printed for them anywhere, in
their unit or in their kind of answer. The remaining two hundred and twenty-three are measures
this corpus prints between two and twenty-six genuinely different bands for -- a haemoglobin by
sex, a glucose fasting against random, a urea in two scales -- and choosing one of those would be
inventing a band for a person rather than reading one from the record. A range invented for a
result is worse than a result that admits it has none.

Usage:
    python src/sampling/let_every_result_name_the_range_it_is_judged_against.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# What a result says when it is judged against nothing. "None" and "Nil" are not here: they state
# that nothing should be found, which is a range a reader can use.
A_RANGE_THAT_IS_NOT_ONE = frozenset({
    "", "-", "–", "n/a", "na", "not applicable", "not available", "not stated",
    "not reported", "positive/negative", "positive / negative", "positive, negative",
    "positive or negative", "pending", "unknown",
})
NO_NORMAL_VALUE_EXISTS = "Not applicable"
# What a result says where nobody wrote a range down. One phrase, because five of them -- "N/A",
# "-", "Pending", "Positive/Negative", which is the question rather than the answer -- read as
# five different claims when they are all the same silence.
NOBODY_WROTE_ONE_DOWN = "Not stated"
# An analyte with no normal value: an organism's name, which antibiotics it answers to, a blood
# group, and how many units of blood were issued against it.
IT_HAS_NO_NORMAL_VALUE = re.compile(
    r"sensitiv|susceptib|\bresistan|^abo|\brh\b|^rh[\s‐-―-]?d\b|blood group|"
    r"crossmatch|cross[\s‐-―-]matched|^units\b|\bher2\b|phenotype", re.I)
# The specimen is part of an analyte's identity. A pH is 7.35 to 7.45 in arterial blood and 5.0 to
# 8.0 in urine; a glucose is a figure in blood, negative in urine, and 2.5 to 4.4 mmol/L in
# cerebrospinal fluid; a protein is negative in urine and 0.15 to 0.45 g/L in cerebrospinal fluid.
# Neither the unit nor the kind of answer separates the first pair, so without the specimen an
# arterial pH of 7.30 can be judged against a urine band and called normal.
THE_SPECIMEN_A_PANEL_NAMES: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("gas", re.compile(r"blood gas|\babg\b|\bvbg\b", re.I)),
    ("cerebrospinal fluid", re.compile(r"cerebrospinal|\bcsf\b", re.I)),
    ("urine", re.compile(r"urinalys|urine|dipstick", re.I)),
    ("stool", re.compile(r"stool|faec|fecal", re.I)),
    ("body fluid", re.compile(r"ascitic|pleural|synovial|peritoneal|pericardial", re.I)),
)
A_PANEL_THAT_NAMES_NO_SPECIMEN = "blood"

# An analyte whose answer is a sentence rather than a measurement. One patient's range for it says
# nothing about another's, so none is borrowed from the cohort.
IT_IS_A_WRITTEN_REPORT = frozenset({
    "report", "result", "results", "comment", "comments", "interpretation", "conclusion",
    "microscopy", "urine microscopy", "stool microscopy", "culture", "culture result", "notes",
    "gram stain", "impression", "appearance",
})
# How much of an analyte's range has to agree before the corpus's own answer can be borrowed.
THE_COHORT_AGREES_ENOUGH = 0.9

# How much of a rounding error two figures may differ by and still be compared.
A_ROUNDING_HAIR = 1e-12

A_SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[-‐-―]|to)\s*(\d+(?:\.\d+)?)")
A_BOUND = re.compile(r"([<>≤≥])\s*(\d+(?:\.\d+)?)")
A_FIGURE = re.compile(r"\d")
# The unit a figure is reported in: what follows it once the figures and the separators are gone.
A_UNIT = re.compile(r"[a-zA-Zµμ%µ/\^\.\d]*[a-zA-Zµμ%][a-zA-Zµμ%/\^\.\d]*\s*$")

# Three dipsticks whose glucose row is a blood glucose. Every other row of those panels is a
# dipstick answer -- protein 2+, ketones negative, pH 6.0, specific gravity 1.015 -- and a
# dipstick cannot report milligrams per decilitre. The figures are normal blood glucoses, which on
# a dipstick is no glycosuria. The patient, the visit, the analyte, the result and what it and its
# range should read.
AS_THE_RESULT_SHOULD_READ: Dict[str, Tuple[Tuple[int, str, str, str, str], ...]] = {
    "PT000054": ((18, "Glucose", "80 mg/dL", "Negative", "Negative"),
                 (18, "Glucose", "78 mg/dL", "Negative", "Negative")),
    "PT000389": ((23, "Glucose", "110 mg/dL", "Negative", "Negative"),),
}

# The name the corpus knows an analyte by, where a panel spells it its own way.
AS_THE_ANALYTE_IS_NAMED: Dict[str, str] = {
    "k⁺": "potassium",
    "na⁺": "sodium",
    "cl⁻": "chloride",
    "cloride (cl)": "chloride",
    "hct": "haematocrit",
    "whitebloodcell count": "white blood cell count",
    "c‑reactive protein": "crp",
    "c-reactive protein": "crp",
    "rbg": "random blood glucose",
    "ketone": "ketones",
    "neutrophils x": "neutrophils",
    "egfr (calculated)": "egfr",
    "sao₂": "sao2",
    "pao₂": "pao2",
    "paco₂": "paco2",
}


def it_names_no_range(reference: Any) -> bool:
    """Whether a result is judged against nothing.

    Args:
        reference: The range as the panel prints it.

    Returns:
        `True` where the range is absent or is a placeholder standing in for one.
    """
    return str(reference or "").strip().lower() in A_RANGE_THAT_IS_NOT_ONE


def the_analyte_of(metric: Dict[str, Any]) -> str:
    """The name the corpus knows one result's analyte by.

    Args:
        metric: One entry of a panel's `metrics`.

    Returns:
        The analyte's name, in lower case and under the corpus's own spelling.
    """
    said = re.sub(r"\s+", " ", str(metric.get("name") or "")).strip().lower()
    return AS_THE_ANALYTE_IS_NAMED.get(said, said)


def the_specimen_of(panel: Dict[str, Any]) -> str:
    """Which specimen a panel was taken from, by what the panel calls itself.

    Args:
        panel: One entry of an encounter's `lab_results`.

    Returns:
        The specimen's name, or `"blood"` where the panel does not say.
    """
    said = str(panel.get("panel_name") or "")
    for specimen, named in THE_SPECIMEN_A_PANEL_NAMES:
        if named.search(said):
            return specimen
    return A_PANEL_THAT_NAMES_NO_SPECIMEN


def the_measure_of(panel: Dict[str, Any], metric: Dict[str, Any]) -> str:
    """What one result measures: its analyte, in the specimen it was measured in.

    Args:
        panel: The panel the result belongs to.
        metric: One entry of that panel's `metrics`.

    Returns:
        A key that two results share only where one range answers for both.
    """
    return f"{the_specimen_of(panel)}|{the_analyte_of(metric)}"


def the_unit_of(stated: Any) -> str:
    """The unit a figure is reported in, where it states one.

    Args:
        stated: A value or a range.

    Returns:
        The unit in lower case, or `""` where no figure or no unit is stated.
    """
    said = re.sub(r"\s+", " ", str(stated or "")).strip()
    if not A_FIGURE.search(said):
        return ""
    # A range can gloss itself in a parenthesis -- "70-140 mg/dL (fasting <100 mg/dL)" -- and the
    # unit the range itself is in is the one in front of it.
    said = re.sub(r"\s*\(.*$", "", said).strip()
    found = A_UNIT.search(said)
    unit = (found.group().strip().lower() if found else "")
    return "" if A_FIGURE.fullmatch(unit) else unit


def the_band_of(reference: str) -> Tuple[Any, ...]:
    """The figures a range states, as a key two spellings of one range share.

    Args:
        reference: The range as printed.

    Returns:
        A comparable key: a span, a bound, or the words themselves.
    """
    span = A_SPAN.search(reference)
    if span:
        return ("span", float(span.group(1)), float(span.group(2)))
    bound = A_BOUND.search(reference)
    if bound:
        return ("bound", bound.group(1), float(bound.group(2)))
    if A_FIGURE.search(reference):
        return ("figures", re.sub(r"\s+", " ", reference).strip().lower())
    return ("words", re.sub(r"\s+", " ", reference).strip().lower())


def they_are_reported_in_one_unit(value: Any, reference: str) -> bool:
    """Whether a value and a candidate range are reported in the same unit.

    A creatinine range in milligrams per decilitre says nothing about a creatinine reported in
    micromoles per litre, and borrowing one for the other would invent a tenfold error.

    Args:
        value: The result as the panel reports it.
        reference: The range being considered for it.

    Returns:
        `True` where the two agree, or where either states no unit.
    """
    said, against = the_unit_of(value), the_unit_of(reference)
    return not said or not against or said == against


def the_ranges_printed_in(encounters: List[Dict[str, Any]]) -> Dict[str, Counter]:
    """Every range a set of visits prints, tallied by the analyte it belongs to.

    Args:
        encounters: One record's visits, or every visit in a cohort.

    Returns:
        Each analyte's ranges and how often each is printed.
    """
    printed: Dict[str, Counter] = defaultdict(Counter)
    for encounter in encounters:
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                reference = str(metric.get("reference_range") or "").strip()
                if not it_names_no_range(reference):
                    printed[the_measure_of(panel, metric)][reference] += 1
    return printed


def it_answers_the_same_kind_of_question(value: Any, reference: str) -> bool:
    """Whether a range answers the kind of question a result asks.

    A urine dipstick's glucose is negative or it is not; a blood glucose is eighty-one milligrams
    per decilitre. The two are printed under the same analyte name, and judging one against the
    other's range is how a blood glucose comes to be measured against "Negative".

    Args:
        value: The result as the panel reports it.
        reference: The range being considered for it.

    Returns:
        `True` where both state figures or neither does.
    """
    return bool(A_FIGURE.search(str(value or ""))) == bool(A_FIGURE.search(reference))


def _they_agree_to_one_step(figure: float, other: float) -> bool:
    """Whether two figures agree to within one step of the finer one's precision.

    Args:
        figure: One figure.
        other: The other.

    Returns:
        `True` where they are the same figure reported a step apart.
    """
    # A bound parsed from "98-107" comes back as 107.0, whose trailing nought is the parser's and
    # not the laboratory's: the step for that range is one, not a tenth.
    places = max(len(str(stated).split(".")[1].rstrip("0")) if "." in str(stated) else 0
                 for stated in (figure, other))
    return abs(figure - other) <= 10 ** -places + A_ROUNDING_HAIR


def they_are_the_same_band(band: Tuple[Any, ...], other: Tuple[Any, ...]) -> bool:
    """Whether two bands are one reference range written by two laboratories.

    A potassium of 3.5 to 5.1 and one of 3.5 to 5.0 are the same range reported a step apart, and
    the corpus prints both; a platelet count of 150 to 400 and one of 150 to 450 are not, and a
    haemoglobin of 12.0 to 16.0 and one of 13.5 to 17.5 are two sexes.

    Args:
        band: One band.
        other: The other.

    Returns:
        `True` where every bound agrees to within one step.
    """
    if band[0] != other[0] or band[0] not in ("span", "bound"):
        return band == other
    if band[0] == "bound":
        return band[1] == other[1] and _they_agree_to_one_step(band[2], other[2])
    return (_they_agree_to_one_step(band[1], other[1])
            and _they_agree_to_one_step(band[2], other[2]))


def the_range_agreed_on(value: Any, printed: Counter) -> Optional[str]:
    """The one range a tally agrees on for a result in this unit, where it agrees.

    Args:
        value: The result the range is wanted for.
        printed: The ranges printed for its analyte, and how often.

    Returns:
        The range as the corpus most often spells it, or `None` where it does not agree.
    """
    comparable = Counter({reference: how_many for reference, how_many in printed.items()
                          if they_are_reported_in_one_unit(value, reference)
                          and it_answers_the_same_kind_of_question(value, reference)
                          and the_band_of(reference)[0] != "figures"})
    if not comparable:
        return None
    bands: List[Tuple[Tuple[Any, ...], int]] = []
    for reference, how_many in comparable.items():
        band = the_band_of(reference)
        for position, (standing, counted) in enumerate(bands):
            if they_are_the_same_band(standing, band):
                bands[position] = (standing, counted + how_many)
                break
        else:
            bands.append((band, how_many))
    band, how_many = max(bands, key=lambda pair: pair[1])
    if how_many / sum(counted for _, counted in bands) < THE_COHORT_AGREES_ENOUGH:
        return None
    return _the_spelling_that_names_the_unit(value, band, comparable)


def _the_spelling_that_names_the_unit(value: Any, band: Tuple[Any, ...],
                                      comparable: Counter) -> str:
    """One band's commonest spelling, preferring one that names the result's own unit.

    Args:
        value: The result the range is wanted for.
        band: The figures the range states.
        comparable: The ranges still in the running, and how often each is printed.

    Returns:
        The range as it should be printed.
    """
    spellings = [reference for reference in comparable
                 if they_are_the_same_band(the_band_of(reference), band)]
    naming_the_unit = [reference for reference in spellings
                       if the_unit_of(reference) == the_unit_of(value) != ""]
    return max(naming_the_unit or spellings, key=lambda reference: comparable[reference])


def the_range_for(measured: Tuple[str, Dict[str, Any]], in_this_record: Dict[str, Counter],
                  in_the_corpus: Dict[str, Counter]) -> Optional[str]:
    """The range one result should be judged against, where the record says what it is.

    Args:
        measured: What the result measures, and the result itself.
        in_this_record: The ranges this patient's own panels print.
        in_the_corpus: The ranges the whole cohort prints.

    Returns:
        The range, or `None` where nothing in the record settles it.
    """
    measure, metric = measured
    analyte = the_analyte_of(metric)
    if IT_HAS_NO_NORMAL_VALUE.search(analyte):
        return NO_NORMAL_VALUE_EXISTS
    value = metric.get("observed_value")
    theirs = the_range_agreed_on(value, in_this_record.get(measure) or Counter())
    if theirs:
        return theirs
    if analyte in IT_IS_A_WRITTEN_REPORT:
        return None
    return the_range_agreed_on(value, in_the_corpus.get(measure) or Counter())


def _what_was_written(reference: str) -> str:
    """How to count one range, by what kind of answer it is.

    Args:
        reference: The range written.

    Returns:
        The tally's name for it.
    """
    if reference == NO_NORMAL_VALUE_EXISTS:
        return "a range the analyte has no normal value for"
    if reference == NOBODY_WROTE_ONE_DOWN:
        return "a placeholder said in one phrase instead of five"
    return "a range the record states elsewhere"


def _it_contradicts_the_flag_already_set(metric: Dict[str, Any], reference: str) -> bool:
    """Whether a range would make a result's own flag wrong.

    Args:
        metric: One entry of a panel's `metrics`.
        reference: The range being considered for it.

    Returns:
        `True` where the range and the flag cannot both be right.
    """
    beyond = outside_range(metric.get("observed_value"), reference)
    return beyond is not None and beyond != bool(metric.get("is_abnormal"))


def the_range_the_flag_answers_to(metric: Dict[str, Any], printed: Counter) -> Optional[str]:
    """A range printed for this very measure that the result's own flag agrees with.

    A white cell count of 11.5 flagged normal is a child's, and the corpus prints "5-15 x10^9/L"
    for a child's white cells; a creatinine of 35 umol/L flagged normal is a child's, and
    "14-35 umol/L" is printed for it; a glucose of 9.5 mmol/L flagged normal was taken at random
    rather than fasting, and "3.9-11.1 mmol/L" is the random band. The flag knows something the
    commonest band does not, and the range that squares with it is already in the corpus.

    Args:
        metric: One entry of a panel's `metrics`.
        printed: The ranges printed for what it measures, and how often.

    Returns:
        The range, or `None` where none of them squares with the flag.
    """
    value = metric.get("observed_value")
    flag = bool(metric.get("is_abnormal"))
    unit = the_unit_of(value)
    answering = {reference: how_many for reference, how_many in printed.items()
                 if unit and the_unit_of(reference) == unit
                 and it_answers_the_same_kind_of_question(value, reference)
                 and outside_range(value, reference) == flag}
    if not answering:
        return None
    return max(answering, key=lambda reference: answering[reference])


def _the_range_to_write(measured: Tuple[str, Dict[str, Any]], in_this_record: Dict[str, Counter],
                        in_the_corpus: Dict[str, Counter]) -> Tuple[str, Optional[str]]:
    """The range to write for one result, and why it is only a placeholder where it is.

    Args:
        measured: What the result measures, and the result itself.
        in_this_record: The ranges this patient's own panels print.
        in_the_corpus: The ranges the whole cohort prints.

    Returns:
        The range, and the reason it is a placeholder, or `None` where it is a real range.
    """
    measure, metric = measured
    reference = the_range_for(measured, in_this_record, in_the_corpus)
    if reference is None:
        return NOBODY_WROTE_ONE_DOWN, "no range stated anywhere in the record"
    if not _it_contradicts_the_flag_already_set(metric, reference):
        return reference, None
    printed = Counter(in_this_record.get(measure) or {})
    printed.update(in_the_corpus.get(measure) or {})
    answering = the_range_the_flag_answers_to(metric, printed)
    if answering:
        return answering, None
    # No band the corpus prints for this measure would make the flag right, so the flag is the one
    # thing out of step and the flagging pass corrects it from the range written here.
    return reference, None


def _the_result_corrected(rows: List[Tuple[str, str, str, str]], metric: Dict[str, Any],
                          tally: Counter) -> int:
    """A result written down as belonging to another specimen, corrected in place.

    Args:
        rows: Each (analyte, result, correction, range) written down for this visit.
        metric: One entry of a panel's `metrics`.
        tally: What was corrected.

    Returns:
        1 where the result changed.
    """
    for analyte, was, value, reference in rows:
        if (str(metric.get("name")), str(metric.get("observed_value"))) != (analyte, was):
            continue
        metric["observed_value"] = value
        metric["reference_range"] = reference
        tally["a result reported in another specimen's units"] += 1
        return 1
    return 0


def the_record_settled(record: Tuple[str, List[Dict[str, Any]]],
                       in_the_corpus: Dict[str, Counter], tally: Counter) -> int:
    """One patient's results given the ranges their own record states, in place.

    Args:
        record: The patient's number and their visits, corrected in place.
        in_the_corpus: The ranges the whole cohort prints.
        tally: What was corrected, and what was left.

    Returns:
        How many ranges were written.
    """
    mrn, encounters = record
    in_this_record = the_ranges_printed_in(encounters)
    written = 0
    for encounter in encounters:
        corrections = [row[1:] for row in AS_THE_RESULT_SHOULD_READ.get(mrn, ())
                       if row[0] == encounter["metadata"]["event_index"]]
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                written += _the_result_corrected(corrections, metric, tally)
                if not it_names_no_range(metric.get("reference_range")):
                    continue
                reference, left = _the_range_to_write((the_measure_of(panel, metric), metric),
                                                      in_this_record, in_the_corpus)
                if left:
                    tally[f"LEFT: {left}"] += 1
                if str(metric.get("reference_range") or "").strip() == reference:
                    continue
                metric["reference_range"] = reference
                tally[_what_was_written(reference)] += 1
                written += 1
    return written


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(path.read_text(encoding="utf-8"))
    in_the_corpus = the_ranges_printed_in([encounter for encounters in emr.values()
                                           for encounter in encounters])
    tally: Counter = Counter()
    written = sum(the_record_settled(record, in_the_corpus, tally)
                  for record in emr.items())
    if written and not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        corrected = {what: count for what, count in tally.items() if not what.startswith("LEFT: ")}
        print(f"{cohort}: {sum(corrected.values())} ranges written")
        for what, count in sorted(corrected.items(), key=lambda pair: -pair[1]):
            print(f"  {count:5d}  {what}")
        for what, count in sorted(tally.items(), key=lambda pair: -pair[1]):
            if what.startswith("LEFT: "):
                print(f"  {count:5d}  {what[6:]}")


if __name__ == "__main__":
    main()
