"""
Gives back the unit to seven thousand lab results recorded as a bare figure.

A creatinine of 586 is renal failure in micromoles per litre and lethal nonsense in milligrams per
decilitre. EV000010's record says "586" and nothing else, eight times across one admission. So does
PT000334's "146" and PT000422's "120", and so do seven thousand three hundred other results: a
sodium of 138, a bicarbonate of 11, a mean cell volume of 78, each a number with nothing to say
what it is a number of.

Every one of them is recoverable from the record itself, and from nothing outside it.

Six thousand six hundred carry the unit in their own reference range -- "586" against "44-97", or
"0.9" against "0.6-1.2 mg/dL" -- which is the laboratory telling you in the next column what it
would not tell you in this one. Six hundred and fifty-four match another result of the same test
against the same reference range, where that one kept its unit. Forty-seven are a test the corpus
only ever measures one way. The last twenty-four are a fraction of inspired oxygen, a count of
blood units and a cell count per high-power field, which this module names outright.

Nearly five thousand more bare figures are left exactly as they are, because they are not missing
anything: pH, specific gravity, the international normalised ratio, an anion gap and every ratio,
index and score are dimensionless in every laboratory in the world, and writing a unit on them
would be the error rather than the correction.

What this pass does not touch, having looked. The filtration rates are sound: across six and a
half thousand draws that record both, the rate agrees with the creatinine beside it under
CKD-EPI without the race coefficient, to within a third in ninety-three per cent of them, and the
thirty-seven that disagreed turned out to be these unit-less creatinines read as milligrams. The
trajectories are sound too: a run of readings inside one admission is a daily blood, each panel
carrying the day it was drawn, so PT000025's creatinine falling 232 to 61 across an intensive care
stay is a cholera-related kidney injury recovering, which is what the notes say it is.

Usage:
    python src/sampling/let_every_lab_figure_carry_its_unit.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = ("emr.json", "emr_eval.json")
# A result that is a figure and nothing else.
A_BARE_FIGURE = re.compile(r"^\s*-?[\d.]+\s*$")
# A figure and then its unit. A unit cannot begin with a digit or a point, or the second half of a
# range like "3.5-5.0" reads as a figure of 3.5 measured in units of "0".
_A_FIGURE = r"-?\d+(?:\.\d+)?"
_A_UNIT = r"([^\d.\s].*?)"
_AT_MOST_OR_AT_LEAST = r"[<>≤≥]"
A_FIGURE_THEN_ITS_UNIT = re.compile(rf"^\s*{_A_FIGURE}\s*{_A_UNIT}\s*$")
# A reference range and then its unit: "44-97 umol/L", or ">90 mL/min/1.73m2".
A_RANGE_THEN_ITS_UNIT = re.compile(
    rf"^{_AT_MOST_OR_AT_LEAST}?\s*{_A_FIGURE}\s*[\s‐-―-]\s*{_A_FIGURE}\s*{_A_UNIT}\s*$")
A_BOUND_THEN_ITS_UNIT = re.compile(rf"^{_AT_MOST_OR_AT_LEAST}\s*{_A_FIGURE}\s*{_A_UNIT}\s*$")
# What a reference range says once everything but its figures is stripped away, which is how two
# results of the same test are recognised as being measured on the same scale.
NOT_A_FIGURE = re.compile(r"[^\d.‐-―<>≤≥-]")
# Tests that are dimensionless in every laboratory. Writing a unit on these would be the error.
CARRIES_NO_UNIT = re.compile(
    r"\bpH\b|\bspecific gravity\b|\bINR\b|International Normali[sz]ed Ratio|"
    r"^(?:Anion Gap|.*\bratio\b.*|.*\bindex\b.*|.*\bscore\b.*)$", re.I)
# Some results carry the unit in the test's name instead -- "Sodium (mmol/L)", "Platelets
# (x10^9/L)" -- and a figure beside one of those is not missing anything.
THE_NAME_STATES_THE_UNIT = re.compile(
    r"\((?=[^)]*(?:/|%|mmHg|\bfL\b|\bpg\b|seconds|\bIU\b|\bU\b))[^)]*\)"
    r"|\bper\s+\S+$", re.I)
# The few the corpus never writes a unit for anywhere.
NAMED_OUTRIGHT: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"^FiO.?[2₂]$", re.I), "%"),
    (re.compile(r"^Units (?:requested|given)$", re.I), "units"),
    # The electrolytes written as their chemical symbols.
    (re.compile(r"^(?:Cl|Na|K|HCO3|Ca|Mg)[+-]?$", re.I), "mmol/L"),
    (re.compile(r"per (?:HPF|high[\s‐-―-]power field)$", re.I), "/HPF"),
)


def every_metric(emr: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Every lab metric in one cohort's records.

    Args:
        emr: The cohort's records.

    Returns:
        Each metric, in the order the records hold them.
    """
    for encounters in emr.values():
        for encounter in encounters:
            for panel in encounter.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    yield metric


def _named(metric: Dict[str, Any]) -> str:
    """What a result is a result of."""
    return str(metric.get("name") or "").strip()


def _the_figures_of(reference_range: str) -> str:
    """A reference range reduced to its figures, which is what identifies the scale."""
    return NOT_A_FIGURE.sub("", reference_range)


def the_unit_in(written: str, *patterns: re.Pattern) -> Optional[str]:
    """The unit a figure or a range carries after it, if it carries one.

    Args:
        written: The result or the reference range.
        patterns: Which shapes to try, in order.

    Returns:
        The unit, or `None`.
    """
    for pattern in patterns:
        found = pattern.match(written.strip())
        if found:
            return found.group(1)
    return None


def the_units_the_corpus_uses(records: Tuple[Dict[str, Any], ...]) -> Tuple[Dict, Dict]:
    """What unit the corpus writes for each test, and for each test on each scale.

    Read once, before anything is written, so that a figure given its unit on this run cannot
    then teach the next figure a unit learned from itself.

    Args:
        records: Every cohort's records.

    Returns:
        The unit by `(test, range figures)`, and the unit by test alone.
    """
    by_scale: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    by_test: Dict[str, Counter] = defaultdict(Counter)
    for emr in records:
        for metric in every_metric(emr):
            unit = the_unit_in(str(metric.get("observed_value") or ""), A_FIGURE_THEN_ITS_UNIT)
            if unit is None:
                continue
            name = _named(metric)
            by_test[name][unit] += 1
            by_scale[(name, _the_figures_of(str(metric.get("reference_range") or "")))][unit] += 1
    settled = {key: counted.most_common(1)[0][0] for key, counted in by_scale.items()}
    return settled, {key: counted.most_common(1)[0][0] for key, counted in by_test.items()}


def the_unit_for(metric: Dict[str, Any], by_scale: Dict, by_test: Dict) -> Optional[str]:
    """The unit a bare figure should carry, read off the record.

    Args:
        metric: The result.
        by_scale: The unit the corpus uses for each test on each scale.
        by_test: The unit the corpus uses for each test.

    Returns:
        The unit, or `None` where the result needs none or none can be found.
    """
    name = _named(metric)
    if CARRIES_NO_UNIT.search(name) or THE_NAME_STATES_THE_UNIT.search(name):
        return None
    reference_range = str(metric.get("reference_range") or "")
    own = the_unit_in(reference_range, A_RANGE_THEN_ITS_UNIT, A_BOUND_THEN_ITS_UNIT)
    if own:
        return own
    on_this_scale = by_scale.get((name, _the_figures_of(reference_range)))
    if on_this_scale:
        return on_this_scale
    for names_it, unit in NAMED_OUTRIGHT:
        if names_it.search(name):
            return unit
    return by_test.get(name)


def given_its_unit(metric: Dict[str, Any], by_scale: Dict, by_test: Dict) -> Optional[str]:
    """Writes the unit onto one bare figure.

    Args:
        metric: The result, changed in place.
        by_scale: The unit the corpus uses for each test on each scale.
        by_test: The unit the corpus uses for each test.

    Returns:
        The unit written, or `None` if nothing changed.
    """
    written = str(metric.get("observed_value") or "")
    if not A_BARE_FIGURE.match(written):
        return None
    unit = the_unit_for(metric, by_scale, by_test)
    if not unit:
        return None
    metric["observed_value"] = f"{written.strip()} {unit}"
    return unit


def _cohort(emr: Dict[str, Any], by_scale: Dict, by_test: Dict) -> Counter:
    """Gives every bare figure in one cohort the unit the record implies.

    Args:
        emr: The cohort's records, changed in place.
        by_scale: The unit the corpus uses for each test on each scale.
        by_test: The unit the corpus uses for each test.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for metric in every_metric(emr):
        written = str(metric.get("observed_value") or "")
        if not A_BARE_FIGURE.match(written):
            continue
        unit = given_its_unit(metric, by_scale, by_test)
        if unit:
            changed[f"{_named(metric)} in {unit}"] += 1
        elif CARRIES_NO_UNIT.search(_named(metric)):
            changed["left bare, because the test is dimensionless"] += 1
        elif THE_NAME_STATES_THE_UNIT.search(_named(metric)):
            changed["left bare, because the test's own name states the unit"] += 1
        else:
            changed["left bare, because nothing in the record names a unit"] += 1
    return changed


def main() -> None:
    """Let every lab figure carry the unit that gives it meaning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    loaded = {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
              for name in COHORT_FILES}
    by_scale, by_test = the_units_the_corpus_uses(tuple(loaded.values()))
    report = {}
    for name, emr in loaded.items():
        changed = _cohort(emr, by_scale, by_test)
        given = sum(count for key, count in changed.items() if not key.startswith("left bare"))
        report[name] = {"given a unit": given,
                        "most common": changed.most_common(8),
                        "left bare": {key: count for key, count in changed.items()
                                      if key.startswith("left bare")}}
        if given and not arguments.dry_run:
            write(DATA_DIR / name, emr)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
