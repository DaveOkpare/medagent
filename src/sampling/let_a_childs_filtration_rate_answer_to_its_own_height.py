"""Let a child's filtration rate be computed from the height their own chart records.

Schwartz's bedside equation estimates a child's filtration rate from their height and their
creatinine, so a rate, the creatinine beside it and the height in the chart imply the constant the
rate was computed with. This corpus's paediatric rates imply two published constants: Schwartz's
36.5 in most records, and the 41 to 46 of Counahan and Barratt in a dozen more. Thirteen panels in
three records imply 51 to 57, and they imply it steadily, which names the cause: in each record the
rate is Schwartz on the median height for the age the header states rather than on the height the
chart records.

    PT000521    six weeks old, 55.8 cm, six serial panels of a dehydration admission. Every rate
                implies a constant of 57 rather than 36.5, which is 36.5 on a height of 87 cm --
                the median for the two-year-old her header states.
    EV000187    53.7 cm, six serial panels. Every rate implies 51, which is 36.5 on 74.7 cm, the
                median height for a one-year-old.
    PT000553    60.2 cm, one panel. Its rate implies 54, which is 36.5 on 88.6 cm.

Because the drift is one constant per record, correcting it is a single scale on each series and
nothing inside a series moves relative to anything else: each rate stays exactly Schwartz on its
own panel's creatinine, and the fall and recovery the series describes is unchanged. PT000521's
reads 42, 52, 58, 29, 37 and 43 where it read 65, 81, 90, 45, 58 and 67.

Every corrected rate lands under the 90 this corpus writes as the band for the metric in 8,644
panels, so each is flagged against it again. That turns two of the thirteen from normal to
abnormal, PT000553's among them, where a normal creatinine of 32 µmol/L now sits beside a rate of
69. That pairing is not introduced here: 44 of the corpus's children's panels already report a
normal creatinine with a rate under the adult band, because an infant's filtration rate is
physiologically below an adult's and the band is the adult's.

The heights are not the side that moves. All three are on their own record's growth curve, and
PT000553's note says its age out loud -- "a 10-month-old toddler" -- against a header of two.

A rate at 120 is exempt, which is the figure `clinical_rules.THE_HIGHEST_RATE_REPORTED` names as
the highest a report states. PT000160's five panels hold 120 against creatinines falling from 30 to
25, so they imply constants from 43 to 51 without any of them having been computed: a ceiling says
only that the real rate is above it. PT000337's two imply 39 and 45, inside the range Counahan and
Barratt's constant covers, and are left as well.

Usage:
    python src/sampling/let_a_childs_filtration_rate_answer_to_its_own_height.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range
from data.paediatric_reference import ADULT_FROM_AGE, SCHWARTZ_CONSTANT, filtration_rate

import clinical_rules as viewer_rules

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

IT_IS_A_CREATININE = re.compile(r"^\s*(serum\s+)?creatinine\s*$", re.IGNORECASE)
IT_IS_A_FILTRATION_RATE = re.compile(r"glomerular filtration|eGFR", re.IGNORECASE)
IT_IS_IN_MICROMOLES = re.compile(r"[uµ]mol", re.IGNORECASE)
A_FIGURE = re.compile(r"\s*(-?\d+(?:\.\d+)?)")
# A rate, its own creatinine and the chart's height imply the constant the rate was computed with.
# This corpus's paediatric rates imply two published ones: Schwartz's 36.5 and, in a dozen records,
# the 41 to 46 of Counahan and Barratt. A rate implying more than that was computed on a height the
# chart does not hold. The same thirteen panels are caught anywhere from 46.5 to 50.
THE_LARGEST_CONSTANT_IN_USE = 46.5

PANELS_SCALED_FROM_ANOTHER_HEIGHT = 13
RECORDS_THEY_SIT_IN = 3
FLAGS_THAT_FOLLOW = 2


def the_figure_in(written: str) -> Optional[float]:
    """The leading number of a written result.

    Args:
        written: The result as the panel wrote it.

    Returns:
        The number, or `None` when the text opens with none.
    """
    found = A_FIGURE.match(written)
    return float(found.group(1)) if found else None


def the_creatinine_of(panel: Dict[str, Any]) -> Optional[float]:
    """One panel's creatinine in micromoles per litre.

    Args:
        panel: One laboratory panel.

    Returns:
        The figure, or `None` where the panel reports no creatinine in micromoles.
    """
    for metric in panel.get("metrics") or ():
        if not IT_IS_A_CREATININE.match(str(metric.get("name") or "")):
            continue
        written = str(metric.get("observed_value") or "")
        if not IT_IS_IN_MICROMOLES.search(written + str(metric.get("reference_range") or "")):
            continue
        figure = the_figure_in(written)
        if figure:
            return figure
    return None


def the_constant_implied(rate: float, creatinine_umol: float, height_cm: float) -> float:
    """The constant a reported rate was computed with, from the two figures beside it.

    Args:
        rate: The rate the panel reports.
        creatinine_umol: The panel's own creatinine.
        height_cm: The height recorded at the visit.

    Returns:
        The constant, which is `SCHWARTZ_CONSTANT` where the rate answers to this chart.
    """
    return rate * creatinine_umol / height_cm


def the_rates_scaled_from_another_height(
        encounters: Any, age: float) -> Iterator[Tuple[Dict[str, Any], float]]:
    """Every reported rate of one child's record that its own chart does not give.

    Args:
        encounters: The record's whole chart.
        age: The age the header states, used only to leave adults alone.

    Yields:
        Each rate metric and the rate the panel's own figures give.
    """
    if age >= ADULT_FROM_AGE:
        return
    for encounter in encounters:
        height = (encounter.get("vitals") or {}).get("height_cm")
        if not height:
            continue
        for panel in encounter.get("lab_results") or ():
            creatinine = the_creatinine_of(panel)
            if not creatinine:
                continue
            for metric in panel.get("metrics") or ():
                if not IT_IS_A_FILTRATION_RATE.search(str(metric.get("name") or "")):
                    continue
                held = the_figure_in(str(metric.get("observed_value") or ""))
                # A rate at the ceiling an analyser reports was not computed and says only that
                # the real one is above it, so there is nothing to check it against.
                if not held or held >= viewer_rules.THE_HIGHEST_RATE_REPORTED:
                    continue
                if the_constant_implied(held, creatinine, height) > THE_LARGEST_CONSTANT_IN_USE:
                    yield metric, filtration_rate(creatinine, height)


def the_rate_settled(metric: Dict[str, Any], wanted: float) -> int:
    """Write one rate as its own panel gives it, and read its flag again.

    Args:
        metric: The rate metric, edited in place.
        wanted: The rate the panel's own creatinine and the chart's height give.

    Returns:
        1 if the rate moved, 0 if it already reads that way.
    """
    written = str(metric.get("observed_value") or "")
    figure = the_figure_in(written)
    if figure is None:
        return 0
    instead = written.replace(A_FIGURE.match(written).group(1),
                              f"{int(wanted + 0.5)}", 1)
    if instead == written:
        return 0
    metric["observed_value"] = instead
    metric["is_abnormal"] = outside_range(instead, str(metric.get("reference_range")))
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    emr = json.loads(emr_path.read_text())
    moved = 0
    for patient in json.loads((DATA_DIR / patients_file).read_text()):
        mrn, age = str(patient["mrn_no"]), patient.get("age")
        if mrn not in emr or not isinstance(age, (int, float)):
            continue
        for metric, wanted in list(the_rates_scaled_from_another_height(emr[mrn], age)):
            moved += the_rate_settled(metric, wanted)
    if moved and not dry_run:
        write(emr_path, emr)
    return {"a rate scaled from a height the chart does not hold": moved} if moved else {}


def main() -> None:
    """Let a child's filtration rate be computed from the height their own chart records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
