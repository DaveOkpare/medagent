"""Let a result with no range be judged against the range its analyte has.

`let_every_result_name_the_range_it_is_judged_against` left 227 numeric results saying `Not stated`,
on the principle that a haemoglobin, a glucose or a urea has several honest bands and picking one
would invent a range for a person. For a handful of analytes that principle leaves a plain
fault behind, because the figure is outside every band the corpus prints for the measure and is
flagged normal all the same: a saturation of 88 per cent, a capillary glucose of 485 mg/dL, a white
count of 13.2, a haemoglobin of 8 in a 17-year-old boy, a lactate of 2.8. Thirty-eight results in ten
visits, six of them a capillary glucose or ketone series with a clock time for a name.

These analytes have one band wherever the corpus prints them in the unit the result is written in
-- saturation 95-100 %, lactate 0.5-2.0 mmol/L, a white count 4.0-11.0 x10^9/L, a platelet count
150-400 x10^9/L, a random glucose 70-140 mg/dL or 3.9-11.1 mmol/L, a blood ketone under 0.6
mmol/L, an arterial oxygen tension 80-100 mmHg, a bicarbonate 22-26 mmol/L -- and a haemoglobin has one
band for each adult sex, which the record gives (13.0-17.0 g/dL for a man, 12.0-16.0 for a woman). A child
under fifteen is not given an adult band, and a figure in a unit the table does not know is left alone.

So every numeric result of these analytes that names no range is given the band its analyte has in
its own unit, in the spelling the result is written in, and the flag is read against it. Nothing is
invented: the band is the corpus's, and where the corpus prints none that this reading agrees
with, the result is still `Not stated`.

Usage:
    python src/sampling/let_a_result_with_no_range_be_judged_against_the_range_its_analyte_has.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import outside_range
from sampling.correct_each_record import correct_each_record, tallied

NO_RANGE = frozenset({"", "not stated", "none", "n/a", "-"})
THE_OLDEST_CHILD_AN_ADULT_BAND_DOES_NOT_FIT = 15.0
A_CLOCK_TIME = re.compile(r"^\d{1,2}:\d{2}$")
A_UNIT_AFTER_THE_FIGURE = re.compile(r"^\s*[-+]?\d[\d,]*(?:\.\d+)?\s*(.*?)\s*$")


class Analyte(NamedTuple):
    """One analyte, how a result names it, and the band it has in each unit it is written in."""

    named: "re.Pattern[str]"
    bands: Dict[str, str]
    by_sex: bool = False


ANALYTES = (
    Analyte(re.compile(r"^(?:sa?o2|sao₂)$", re.I), {"%": "95-100 %"}),
    Analyte(re.compile(r"^lactate$", re.I), {"mmol/l": "0.5-2.0 mmol/L"}),
    Analyte(re.compile(r"^(?:wbc|white blood cells?(?: count)?)$", re.I),
            {"x10^9/l": "4.0-11.0 x10^9/L", "x10⁹/l": "4.0-11.0 x10⁹/L"}),
    Analyte(re.compile(r"^platelet(?:s| count)$", re.I),
            {"x10^9/l": "150-400 x10^9/L", "x10⁹/l": "150-400 x10⁹/L"}),
    Analyte(re.compile(r"^(?:capillary )?(?:blood )?glucose$", re.I),
            {"mg/dl": "70-140 mg/dL", "mmol/l": "3.9-11.1 mmol/L"}),
    Analyte(re.compile(r"^blood ketones?$", re.I), {"mmol/l": "<0.6 mmol/L"}),
    Analyte(re.compile(r"^(?:po2|po₂|partial pressure of oxygen)$", re.I), {"mmhg": "80-100 mmHg"}),
    Analyte(re.compile(r"^(?:bicarbonate|hco3|hco₃⁻?)$", re.I), {"mmol/l": "22-26 mmol/L"}),
    Analyte(re.compile(r"^(?:haemoglobin|hemoglobin|hb)$", re.I),
            {"g/dl": "{band} g/dL"}, by_sex=True))
A_HAEMOGLOBIN_BAND = {"M": "13.0-17.0", "F": "12.0-16.0"}


def _analyte_of(panel: Dict[str, Any], metric: Dict[str, Any]) -> Optional[Analyte]:
    """The analyte a result measures, read from the panel's name when the result's own is a clock time."""
    name = str(metric.get("name")).strip()
    if A_CLOCK_TIME.match(name):
        name = re.sub(r"^(?:capillary glucose|blood glucose)$", "capillary glucose",
                      str(panel.get("panel_name")).strip(), flags=re.I)
        name = re.sub(r"^blood ketones?.*$", "blood ketones", name, flags=re.I)
    return next((analyte for analyte in ANALYTES if analyte.named.match(name)), None)


def the_band_for(analyte: Analyte, patient: Dict[str, Any], observed: str) -> Optional[str]:
    """The band an analyte has in the unit a result is written in, for the patient it belongs to.

    Args:
        analyte: The analyte.
        patient: The patient, read for sex and age where the band depends on them.
        observed: The result as written.

    Returns:
        The band, or `None` where the unit is not one the analyte is banded in or the patient is too young.
    """
    found = A_UNIT_AFTER_THE_FIGURE.match(observed.replace(" ", " "))
    unit = (found.group(1) if found else "").lower().replace("×", "x")
    band = analyte.bands.get(unit)
    if band is None:
        return None
    if not analyte.by_sex:
        return band
    if float(patient.get("age") or 0) < THE_OLDEST_CHILD_AN_ADULT_BAND_DOES_NOT_FIT:
        return None
    figures = A_HAEMOGLOBIN_BAND.get(str(patient.get("sex")))
    return band.format(band=figures) if figures else None


def the_results_of_the_visit_judged(patient: Dict[str, Any], visit: Dict[str, Any]) -> int:
    """Give each numeric result with no range the band its analyte has, in place.

    Args:
        patient: The patient.
        visit: One visit, corrected in place.

    Returns:
        How many results were given a range.
    """
    changed = 0
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if str(metric.get("reference_range")).strip().lower() not in NO_RANGE:
                continue
            analyte = _analyte_of(panel, metric)
            band = the_band_for(analyte, patient, str(metric.get("observed_value"))) if analyte else None
            flag = outside_range(metric.get("observed_value"), band) if band else None
            if flag is None:
                continue
            metric["reference_range"], metric["is_abnormal"] = band, flag
            changed += 1
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Judge every rangeless result of one record against the range its analyte has.

    Args:
        patient: The patient.
        visits: The patient's visits, corrected in place.

    Returns:
        How many results were given a range.
    """
    return tallied({"results given the range their analyte has":
                    sum(the_results_of_the_visit_judged(patient, visit) for visit in visits)})


def main() -> None:
    """Let a result with no range be judged against the range its analyte has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
