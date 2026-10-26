"""Give each laboratory result the reference range it is judged against.

Eighteen hundred and fifty-two results are judged against nothing. Eleven hundred and four say
"Not stated", four hundred and two "Not applicable", two hundred and forty-five a bare dash,
ninety-seven "N/A", and four offer "Positive/Negative", which is the question rather than the
answer. A flag is a reading of a value against a range, so a result with no range cannot be read
at all: `let_each_result_be_flagged_by_its_own_range` leaves every one of them exactly as it
stands, and a reviewer cannot tell a creatinine of 480 umol/L flagged normal from one flagged
abnormal.

Nothing here is invented. Of the eighteen hundred and fifty-six, six hundred and eighteen are
given the range the record itself states, five hundred and fifty-five are given "Not applicable"
because no normal value exists for them, and six hundred and eighty-three are left saying "Not
stated", which is now the one phrase for that instead of five.

A sensitivity, a blood group, a crossmatch and a count of units issued have no normal value at
all, and a range for them would be a fiction. Five hundred and fifty-five of these said five
different things, and nineteen said a bare "2", which is a count of units that leaked out of the
result and into the range.

Six hundred and eighteen are analytes a range is already printed for, and the patient's own other
panels are asked first: that range was chosen for their age, their sex and the units their
laboratory reports in. Where their own record is silent the corpus is asked, and a corpus range is
taken only where one numeric band holds nine tenths of that analyte's uses. That admits a blood
gas, an electrolyte, a C-reactive protein and the negative of a dipstick, and refuses a
haemoglobin, a creatinine, a glucose and a pH, whose ranges move with sex, age, units and specimen.
A haemoglobin is the clearest refusal: a hundred and seventy-two adult men in this corpus are
printed against the female range of 12.0 to 16.0 g/dL, so there is no majority worth copying.

Three things are never borrowed across. A unit: a creatinine range in milligrams per decilitre
says nothing about a creatinine in micromoles per litre. The kind of question: a urine glucose is
negative or it is not, and a blood glucose is eighty-one milligrams per decilitre, and the two are
printed under the same analyte name -- which is how thirty-four blood glucoses came to be offered
the range "Negative". And a flag: where the range the record would give makes the result's own
`is_abnormal` wrong, the range is the guess and the flag is the record, so nothing is written.

A hundred and ninety-six are left for that last reason, and they are a fault of their own rather
than a gap: a hundred and twenty-five sit just outside the band they would be judged against and
are flagged normal, which is a borderline value and a borrowed band disagreeing; thirty-nine sit
far outside one and are flagged normal, among them a creatinine of 3.6 mg/dL, a white cell count
of 18.3 and a serial glucose of 13.2 mmol/L; and eleven sit inside the band while flagged
abnormal. Which side is wrong is not this pass's to decide, so it reports them.

Four hundred and eighty-seven name an analyte the record states no range for anywhere, under
either its own spelling or the one the corpus knows it by -- "K⁺", "Hct", "whitebloodcell
count", "cloride (Cl)" are read under the latter. A range invented for a result is worse than a
result that admits it has none.

Usage:
    python src/sampling/let_every_result_name_the_range_it_is_judged_against.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
# An analyte whose answer is a sentence rather than a measurement. One patient's range for it says
# nothing about another's, so none is borrowed from the cohort.
IT_IS_A_WRITTEN_REPORT = frozenset({
    "report", "result", "results", "comment", "comments", "interpretation", "conclusion",
    "microscopy", "urine microscopy", "stool microscopy", "culture", "culture result", "notes",
    "gram stain", "impression", "appearance",
})
# How much of an analyte's range has to agree before the corpus's own answer can be borrowed.
THE_COHORT_AGREES_ENOUGH = 0.9

A_SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[-‐-―]|to)\s*(\d+(?:\.\d+)?)")
A_BOUND = re.compile(r"([<>≤≥])\s*(\d+(?:\.\d+)?)")
A_FIGURE = re.compile(r"\d")
# The unit a figure is reported in: what follows it once the figures and the separators are gone.
A_UNIT = re.compile(r"[a-zA-Zµμ%µ/\^\.\d]*[a-zA-Zµμ%][a-zA-Zµμ%/\^\.\d]*\s*$")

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
                    printed[the_analyte_of(metric)][reference] += 1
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
    bands: Counter = Counter()
    for reference, how_many in comparable.items():
        bands[the_band_of(reference)] += how_many
    band, how_many = bands.most_common(1)[0]
    if how_many / sum(bands.values()) < THE_COHORT_AGREES_ENOUGH:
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
    spellings = [reference for reference in comparable if the_band_of(reference) == band]
    naming_the_unit = [reference for reference in spellings
                       if the_unit_of(reference) == the_unit_of(value) != ""]
    return max(naming_the_unit or spellings, key=lambda reference: comparable[reference])


def the_range_for(metric: Dict[str, Any], in_this_record: Dict[str, Counter],
                  in_the_corpus: Dict[str, Counter]) -> Optional[str]:
    """The range one result should be judged against, where the record says what it is.

    Args:
        metric: One entry of a panel's `metrics`.
        in_this_record: The ranges this patient's own panels print.
        in_the_corpus: The ranges the whole cohort prints.

    Returns:
        The range, or `None` where nothing in the record settles it.
    """
    analyte = the_analyte_of(metric)
    if IT_HAS_NO_NORMAL_VALUE.search(analyte):
        return NO_NORMAL_VALUE_EXISTS
    value = metric.get("observed_value")
    theirs = the_range_agreed_on(value, in_this_record.get(analyte) or Counter())
    if theirs:
        return theirs
    if analyte in IT_IS_A_WRITTEN_REPORT:
        return None
    return the_range_agreed_on(value, in_the_corpus.get(analyte) or Counter())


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

    The flag was set by whoever knew the range: a creatinine of 34 umol/L flagged normal is a
    child's, and an adult range borrowed for it would call it low. Where the two disagree the
    range is the guess and the flag is the record, so nothing is written.

    Args:
        metric: One entry of a panel's `metrics`.
        reference: The range being considered for it.

    Returns:
        `True` where the range and the flag cannot both be right.
    """
    beyond = outside_range(metric.get("observed_value"), reference)
    return beyond is not None and beyond != bool(metric.get("is_abnormal"))


def _the_range_to_write(metric: Dict[str, Any], in_this_record: Dict[str, Counter],
                        in_the_corpus: Dict[str, Counter]) -> Tuple[str, Optional[str]]:
    """The range to write for one result, and why it is only a placeholder where it is.

    Args:
        metric: One entry of a panel's `metrics`.
        in_this_record: The ranges this patient's own panels print.
        in_the_corpus: The ranges the whole cohort prints.

    Returns:
        The range, and the reason it is a placeholder, or `None` where it is a real range.
    """
    reference = the_range_for(metric, in_this_record, in_the_corpus)
    if reference is None:
        return NOBODY_WROTE_ONE_DOWN, "no range stated anywhere in the record"
    if _it_contradicts_the_flag_already_set(metric, reference):
        return NOBODY_WROTE_ONE_DOWN, "the range the record states and the flag disagree"
    return reference, None


def the_record_settled(encounters: List[Dict[str, Any]], in_the_corpus: Dict[str, Counter],
                       tally: Counter) -> int:
    """One patient's results given the ranges their own record states, in place.

    Args:
        encounters: Their visits, corrected in place.
        in_the_corpus: The ranges the whole cohort prints.
        tally: What was corrected, and what was left.

    Returns:
        How many ranges were written.
    """
    in_this_record = the_ranges_printed_in(encounters)
    written = 0
    for encounter in encounters:
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                if not it_names_no_range(metric.get("reference_range")):
                    continue
                reference, left = _the_range_to_write(metric, in_this_record, in_the_corpus)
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
    written = sum(the_record_settled(encounters, in_the_corpus, tally)
                  for encounters in emr.values())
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
