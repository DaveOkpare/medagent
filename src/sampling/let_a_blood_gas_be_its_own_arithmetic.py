"""Let an arrival blood gas be the arithmetic of the figures beside it.

A blood gas states four things about one sample, and three of them are one equation: pH is
6.1 plus the log of the bicarbonate over 0.03 times the carbon dioxide in millimetres of mercury.
673 panels in the corpus state all three, and 657 agree within a tenth of a pH unit.

Five panels across four records are one template. Each is the arrival gas of a life-threatening
asthma, each reports a carbon dioxide of 7.4 kPa, and each states a raised pH beside a raised
bicarbonate beside a *negative* base excess -- which cannot all be true, because a base deficit is
what a low bicarbonate is:

    EV000111 visit 4   pH 7.80   bicarbonate 83.7   base excess -1
    EV000111 visit 6   pH 6.77   bicarbonate 83.7   base excess -1
    PT000111 visit 8   pH 7.65   bicarbonate 45.0   base excess -2.0
    PT000487 visit 4   pH 7.71   bicarbonate 68.1   base excess -2
    PT000699 visit 2   pH 7.66   bicarbonate 45.0   base excess -4.0

A bicarbonate of 83.7 is not a result at all, and 45.0 beside a base deficit is a contradiction
rather than a severe reading. Two of the five satisfy the equation exactly -- 7.80 is what a
bicarbonate of 83.7 gives at that carbon dioxide, and 7.71 is what 68.1 gives -- so the equation
alone does not find them and the bound has to come from what plasma can hold. The carbon dioxide and the base excess are the figures nothing
disputes, so they are the two that stay: a carbon dioxide of 7.4 kPa is 55.5 mmHg, and a base
excess of -1, -2 and -4 puts the bicarbonate at 23, 22 and 21, which puts the pH at 7.24, 7.22 and
7.20. That is an acute respiratory acidosis, which is what a life-threatening asthma that is
retaining carbon dioxide has.

Each record's own next gas agrees. PT000699's second reads pH 7.25 with a bicarbonate of 21.7 and
PT000111's reads 7.27 with 21.7, so an arrival two hundredths worse than the first improvement is
the series those records already describe, where a pH of 7.66 falling to 7.25 is not.

EV000111's plan quotes both of its gases in a lab highlight, so the figure has a third home there
and moves with the panel. PT000699's note states the arrival gas as well -- "ABG: pH 6.75, PaCO2 7.4 kPa" -- and 6.75 is no
more the arithmetic than 7.66 is, so it moves to the same figure as the panel.

The remaining thirteen split on one question: does the bicarbonate agree with the base excess? A
base excess of nought sits at a bicarbonate of about 24 and each millimole of deficit takes one
off, so where the two agree the bicarbonate is twice stated and the pH is the figure that moved.
Nine do, and their pH is recomputed from the bicarbonate and the carbon dioxide beside it: a
cardiac arrest at 6.78 becomes 7.22, a severe pneumonia's six gases at 7.36 become 7.47 and 7.48,
an alcohol intoxication at 7.25 becomes 7.40, and a pulseless arrest at 7.12 becomes 7.22. This is
a rule rather than a roster because a visit's panels have to be read one at a time: PT000313's
seventh gas states the same pH and bicarbonate as the six and its own carbon dioxide makes 7.36
right, so a roster keyed on the figures would have broken it.

Four are left and recorded. Three state a bicarbonate their base excess denies -- a ketoacidosis
at 5 against a deficit implying 9, a hypercapnic failure at 27 against 22, a cyanide poisoning at
6 against a deficit of 29 implying none at all -- so nothing in the panel says which side moved.
The fourth, PT000793's drowning, the arithmetic would take from 6.79 to 6.66, further from the
non-fatal outcome the record states, so its own outcome is a fourth statement neither side
satisfies.

Usage:
    python src/sampling/let_a_blood_gas_be_its_own_arithmetic.py
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files
from data.corpus_files import read
from data.lab_values import outside_range, reading

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
WHERE_THE_FLAG_IS = "is_abnormal"
WHERE_THE_RANGE_IS = "reference_range"
# How the three sit in a panel, however the panel spells their names.
IS_THE_ACIDITY = re.compile(r"^\s*pH\s*$", re.I)
IS_THE_CARBON_DIOXIDE = re.compile(r"pa?co2", re.I)
IS_THE_BICARBONATE = re.compile(r"bicarb", re.I)
IS_THE_BASE_EXCESS = re.compile(r"base excess", re.I)
MMHG_PER_KPA = 7.50062
# The Henderson-Hasselbalch constants for plasma.
THE_ACIDITY_CONSTANT = 6.1
WHAT_DISSOLVED_CARBON_DIOXIDE_WEIGHS = 0.03
# The equation is an approximation, so this much apart is agreement.
WHAT_THE_EQUATION_ALLOWS = 0.10
# A base excess of nought sits at a bicarbonate of about this, and each millimole of deficit takes
# one off, so a bicarbonate this far from what the base excess implies is a bicarbonate the panel's
# own metabolic figure agrees with.
WHAT_A_BASE_EXCESS_OF_NOUGHT_IMPLIES = 24.0
WHERE_THE_TWO_AGREE = 3.0
# Where the arithmetic would make a figure the record's outcome refuses. PT000793's drowning is
# recorded as non-fatal and its gas is already extreme; recomputing the pH from a bicarbonate of 6
# takes it from 6.79 to 6.66, further from a patient who walked out, so the record's own outcome
# is a fourth statement that neither side of the equation satisfies. It is left and recorded.
WHOSE_OUTCOME_REFUSES_THE_ARITHMETIC = (("PT000793", 1),)
# What the census found once the template above was settled.
WHAT_THE_CENSUS_RECOMPUTED = {"train": 8, "eval": 1}


class AsTheGasReads(NamedTuple):
    """One arrival gas whose pH and bicarbonate its own carbon dioxide and base excess deny."""

    mrn: str
    at: int
    acidity_was: str
    acidity_instead: str
    bicarbonate_was: str
    bicarbonate_instead: str


AS_THE_GAS_READS: Dict[str, Tuple[AsTheGasReads, ...]] = {
    "train": (
        AsTheGasReads("PT000111", 8, "7.65", "7.22", "45.0 mmol/L", "22.0 mmol/L"),
        AsTheGasReads("PT000487", 4, "7.71", "7.22", "68.1 mmol/L", "22.0 mmol/L"),
        AsTheGasReads("PT000699", 2, "7.66", "7.20", "45.0 mmol/L", "21.0 mmol/L"),
    ),
    "eval": (
        AsTheGasReads("EV000111", 4, "7.80", "7.26", "83.7 mmol/L", "24.0 mmol/L"),
        AsTheGasReads("EV000111", 6, "6.77", "7.24", "83.7 mmol/L", "23.0 mmol/L"),
    ),
}

# What plasma can hold. A severe metabolic alkalosis reaches the middle forties; a bicarbonate
# past that is not a reading, which is how the two panels that satisfy the equation were found.
WHAT_PLASMA_CAN_HOLD = 45.0

# The one note that writes an arrival gas out, and what it should say.
AS_THE_NOTE_STATES_IT: Dict[str, Tuple[Tuple[str, int, str, str, str], ...]] = {
    "train": (
        ("PT000699", 2, "daily_notes", "ABG: pH 6.75", "ABG: pH 7.20"),
        # PT000240's objective writes the arrest gas out and states a bicarbonate of 10 where its
        # own panel and base excess both say 12, so both figures in the sentence move.
        ("PT000240", 24, "objective", "pH 6.78, PaCO2 30 mmHg, PaO2 60 mmHg, HCO3- 10",
         "pH 7.22, PaCO2 30 mmHg, PaO2 60 mmHg, HCO3- 12"),
    ),
    "eval": (),
}

# EV000111's plan quotes both its gases in a lab highlight, which is the third home of the figure.
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_HIGHLIGHTS_ARE = "lab_highlights"
AS_THE_HIGHLIGHT_QUOTES_IT: Dict[str, Tuple[Tuple[str, int, str, str], ...]] = {
    "train": (
        ("PT000240", 24, "Arterial Blood Gas: pH 6.78, lactate 10 mmol/L",
         "Arterial Blood Gas: pH 7.22, lactate 10 mmol/L"),
        ("PT000424", 18, "Arterial Blood Gas: pH 7.25", "Arterial Blood Gas: pH 7.40"),
    ),
    "eval": (
        ("EV000111", 4, "Arterial Blood Gas: PaCO2 7.4 kPa, pH 7.80",
         "Arterial Blood Gas: PaCO2 7.4 kPa, pH 7.26"),
        ("EV000111", 6, "Arterial Blood Gas: PaCO2 7.4 kPa, pH 6.77",
         "Arterial Blood Gas: PaCO2 7.4 kPa, pH 7.24"),
    ),
}


def the_acidity_of(bicarbonate: float, carbon_dioxide_mmhg: float) -> Optional[float]:
    """The pH its own bicarbonate and carbon dioxide give.

    Args:
        bicarbonate: Millimoles per litre.
        carbon_dioxide_mmhg: The partial pressure in millimetres of mercury.

    Returns:
        The pH, or `None` where either figure cannot carry the equation.
    """
    if bicarbonate <= 0 or carbon_dioxide_mmhg <= 0:
        return None
    dissolved = WHAT_DISSOLVED_CARBON_DIOXIDE_WEIGHS * carbon_dioxide_mmhg
    return THE_ACIDITY_CONSTANT + math.log10(bicarbonate / dissolved)


def as_millimetres_of_mercury(written: object) -> Optional[float]:
    """One carbon dioxide reading in millimetres of mercury, whatever unit it is written in."""
    said = str(written or "")
    figure = reading(said)
    if figure is None:
        return None
    return figure * MMHG_PER_KPA if "kpa" in said.lower() else figure


def the_three_of(panel: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], ...]:
    """The pH, the carbon dioxide and the bicarbonate of one panel, each or `None`."""
    metrics = panel.get("metrics") or []
    return tuple(next((metric for metric in metrics
                       if names.search(str(metric.get("name") or ""))), None)
                 for names in (IS_THE_ACIDITY, IS_THE_CARBON_DIOXIDE, IS_THE_BICARBONATE))


def what_the_equation_denies(panel: Dict[str, Any]) -> Optional[float]:
    """How far one panel's pH sits from its own arithmetic, or `None` where it states no three."""
    acidity, carbon_dioxide, bicarbonate = the_three_of(panel)
    if not (acidity and carbon_dioxide and bicarbonate):
        return None
    said = reading(acidity.get(WHERE_THE_VALUE_IS))
    held = reading(bicarbonate.get(WHERE_THE_VALUE_IS))
    pressure = as_millimetres_of_mercury(carbon_dioxide.get(WHERE_THE_VALUE_IS))
    if said is None or held is None or pressure is None:
        return None
    asked = the_acidity_of(held, pressure)
    return None if asked is None else abs(asked - said)


def what_a_base_excess_implies(panel: Dict[str, Any]) -> Optional[float]:
    """How far a panel's bicarbonate sits from the one its base excess implies.

    Args:
        panel: One blood gas.

    Returns:
        The distance, or `None` where the panel states no base excess or no bicarbonate.
    """
    bicarbonate = the_three_of(panel)[2]
    stated = next((metric for metric in panel.get("metrics") or ()
                   if IS_THE_BASE_EXCESS.search(str(metric.get("name") or ""))), None)
    if bicarbonate is None or stated is None:
        return None
    held = reading(bicarbonate.get(WHERE_THE_VALUE_IS))
    excess = reading(stated.get(WHERE_THE_VALUE_IS))
    if held is None or excess is None:
        return None
    return abs((WHAT_A_BASE_EXCESS_OF_NOUGHT_IMPLIES + excess) - held)


def the_acidity_its_figures_ask_for(panel: Dict[str, Any]) -> Optional[str]:
    """The pH one panel's own bicarbonate and carbon dioxide give, where they are to be trusted.

    A panel qualifies only where its pH disagrees with the equation and its bicarbonate agrees
    with its base excess, which is what says the pH is the figure that moved.

    Args:
        panel: One blood gas.

    Returns:
        The pH to write, or `None` where this panel is not one to recompute.
    """
    gap = what_the_equation_denies(panel)
    if gap is None or gap <= WHAT_THE_EQUATION_ALLOWS:
        return None
    apart = what_a_base_excess_implies(panel)
    if apart is None or apart > WHERE_THE_TWO_AGREE:
        return None
    acidity, carbon_dioxide, bicarbonate = the_three_of(panel)
    del acidity
    asked = the_acidity_of(reading(bicarbonate.get(WHERE_THE_VALUE_IS)),
                           as_millimetres_of_mercury(carbon_dioxide.get(WHERE_THE_VALUE_IS)))
    return None if asked is None else f"{asked:.2f}"


def _written(metric: Dict[str, Any], instead: str) -> None:
    """One metric rewritten, with the flag its own band gives for the new figure."""
    metric[WHERE_THE_VALUE_IS] = instead
    flagged = outside_range(instead, metric.get(WHERE_THE_RANGE_IS))
    if flagged is not None:
        metric[WHERE_THE_FLAG_IS] = flagged


def settled(event: Dict[str, Any], row: AsTheGasReads) -> int:
    """Write one gas to the arithmetic of the figures beside it, in place.

    Args:
        event: The visit whose panel is corrected in place.
        row: The two readings and their replacements.

    Returns:
        How many panels moved, which is nought once the visit has settled.
    """
    moved = 0
    for panel in event.get("lab_results") or []:
        acidity, _carbon_dioxide, bicarbonate = the_three_of(panel)
        if acidity is None or bicarbonate is None:
            continue
        if str(acidity.get(WHERE_THE_VALUE_IS) or "") != row.acidity_was:
            continue
        if str(bicarbonate.get(WHERE_THE_VALUE_IS) or "") != row.bicarbonate_was:
            continue
        _written(acidity, row.acidity_instead)
        _written(bicarbonate, row.bicarbonate_instead)
        moved += 1
    return moved


def restated(event: Dict[str, Any], field: str, was: str, instead: str) -> int:
    """Write the arrival gas a note states to the figure its panel now holds, in place."""
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(field)
    if not isinstance(said, str) or was not in said:
        return 0
    body[field] = said.replace(was, instead)
    return 1


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of one record whose own event index is `at`."""
    return next((event for event in events or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def _highlights(cohort: str) -> int:
    """Quote the gas the panel now holds in every highlight that states it, in place.

    Args:
        cohort: `train` or `eval`.

    Returns:
        How many highlights moved, which is nought once they have settled.

    Raises:
        ValueError: If a measured record no longer holds the visit the highlight is for.
    """
    rows = AS_THE_HIGHLIGHT_QUOTES_IT[cohort]
    if not rows:
        return 0
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    held = {one["mrn_no"]: one for one in records}
    moved = 0
    for mrn, at, was, instead in rows:
        entries = [entry for entry in (held.get(mrn) or {}).get("expected_event_timeline") or ()
                   if entry.get("event_index") == at]
        if not entries:
            msg = f"No planned visit {at} of {mrn}"
            raise ValueError(msg)
        for entry in entries:
            said = (entry.get("key_highlights") or {}).get(WHERE_THE_HIGHLIGHTS_ARE)
            if not isinstance(said, list):
                continue
            for where, one in enumerate(said):
                if one == was:
                    said[where] = instead
                    moved += 1
    if moved:
        corpus_files.write(path, records)
    return moved


def _recomputed(cohort: str, charts: Dict[str, Any]) -> int:
    """Write every pH its own bicarbonate and carbon dioxide ask for, in place.

    Args:
        cohort: `train` or `eval`.
        charts: The cohort's records, corrected in place.

    Returns:
        How many panels moved.

    Raises:
        ValueError: If more panels qualify than the census measured, which means what counts as
            a figure to recompute has changed.
    """
    moved = 0
    for mrn, visits in charts.items():
        for event in visits:
            at = (event.get("metadata") or {}).get("event_index")
            if (mrn, at) in WHOSE_OUTCOME_REFUSES_THE_ARITHMETIC:
                continue
            for panel in event.get("lab_results") or []:
                asked = the_acidity_its_figures_ask_for(panel)
                if asked is None:
                    continue
                _written(the_three_of(panel)[0], asked)
                moved += 1
    allowed = WHAT_THE_CENSUS_RECOMPUTED[cohort]
    if moved > allowed:
        msg = (f"{cohort}: {moved} panels is more than the {allowed} measured, so what counts as "
               f"a pH to recompute has changed and the pass stops")
        raise ValueError(msg)
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle every gas one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for row in AS_THE_GAS_READS[cohort]:
        event = the_visit_at(charts.get(row.mrn), row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if settled(event, row):
            counted["a gas its own figures deny"] = counted.get("a gas its own figures deny", 0) + 1
    if (recomputed := _recomputed(cohort, charts)):
        counted["a pH its own figures ask for"] = recomputed
    for mrn, at, field, was, instead in AS_THE_NOTE_STATES_IT[cohort]:
        event = the_visit_at(charts.get(mrn), at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        if restated(event, field, was, instead):
            counted["a note stating the gas"] = counted.get("a note stating the gas", 0) + 1
    if counted:
        corpus_files.write(path, charts)
    if (quoted := _highlights(cohort)):
        counted["a highlight quoting the gas"] = quoted
    return counted


def main() -> Dict[str, Dict[str, int]]:
    """Settle every gas the roster names.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: counted for cohort in CHART_FILES if (counted := _cohort(cohort))}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
