"""
Stops one patient's abnormal laboratory report from being another's to the decimal place.

Two hundred and thirty reports carry a set of abnormal results that five or more other patients carry
identically: a white count of 18.6 x10^9/L with neutrophils at 80% and lymphocytes at 12% appears in
fifty-two records, and a creatinine of 486 umol/L beside a filtration rate of 11 appears in ten. Real
abnormal results do not agree to one decimal place across dozens of people. Normal ones cluster
honestly, which is why those are left alone.

Each stock value is redrawn inside the clinical band that already holds it, so a marked leucocytosis
stays a marked leucocytosis and end-stage renal failure stays end-stage. That is what keeps the
numbers appropriate to the encounter they belong to: the notes were written around the derangement,
not around the digits, and the derangement is what is preserved.

What follows from a redrawn value follows it. A haematocrit and a red cell count move with the
haemoglobin above them, which leaves the cell indices reading exactly as they did. Lymphocytes take
whatever the neutrophils leave of the differential. A filtration rate is recomputed from its
creatinine. And every place the record states the old figure in words -- the note that says
"leukocytosis (WBC 18.6 x10^9/L)", the timeline's laboratory highlights, the evaluation pilot's own
extract -- is restated with it, so no note disagrees with the panel it describes.

Usage:
    python src/sampling/redraw_the_shared_panel.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import FILTRATION_RATE, recomputed
from data.emr_refinement_seeds import canonical_panel
from data.lab_panels import in_canonical_unit, parameter_named
from data.lab_values import reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}
# The evaluation pilot embeds a copy of forty eval patients and their encounters.
PILOT_EXTRACT = "eval_pilot_40_sessions.json"

# A result the analyser measured, as opposed to "Negative" or "Clear".
MEASURED = re.compile(r"^\s*[<>]?\s*-?\d+(?:\.\d+)?(?![\d.]|\s*\+)")
LEADING_NUMBER = re.compile(r"^\s*([<>]?\s*)(\d+(?:\.\d+)?)")
# How many patients must share a set of abnormal results before it reads as one report pasted about.
SHARED_BY_AT_LEAST = 5
# Below this many abnormal results a set is too short to identify a report.
TELLING_FROM = 3


@dataclass(frozen=True)
class Analyte:
    """One measurement, and the clinical bands its derangement can sit in.

    Attributes:
        named: What the report calls it.
        bands: Non-overlapping bands, each holding one clinical class of this derangement.
        aliases: How a note refers to it, for restating a figure written in words.
    """

    named: re.Pattern
    bands: Tuple[Tuple[float, float], ...]
    aliases: Tuple[str, ...] = ()


WHITE_CELL_COUNT = re.compile(r"^(?:wbc|white (?:blood )?cells?(?: count)?|total wbc|leu[ck]ocyte count)$",
                              re.I)
NEUTROPHILS = re.compile(r"^neutrophils?(?: ?%| percentage)?$", re.I)
LYMPHOCYTES = re.compile(r"^lymphocytes?(?: ?%| percentage)?$", re.I)
HAEMOGLOBIN = re.compile(r"^(?:ha?emoglobin|hb)$", re.I)
HAEMATOCRIT = re.compile(r"^(?:h(?:a)?ematocrit|hct|packed cell volume|pcv)$", re.I)
RED_CELL_COUNT = re.compile(r"^(?:red (?:blood )?cell count|rbc(?: count)?)$", re.I)

# Each band holds one clinical class, so a value redrawn inside its own band still means what the
# notes say it means: the haemoglobin bands are the severities of anaemia, the creatinine bands the
# stages of kidney disease, and a note calling a leucocytosis marked still describes the figure
# beside it. A value outside every band is one this sweep has not reasoned about, and is left
# exactly as it is.
ANALYTES: Tuple[Analyte, ...] = (
    Analyte(WHITE_CELL_COUNT, ((11.2, 15.0), (16.0, 24.5)),
            ("wbc", "wcc", "white cell count", "white blood cell count", "white cell",
             "leucocyte count", "leukocyte count", "leucocytosis", "leukocytosis")),
    Analyte(NEUTROPHILS, ((12.0, 28.0), (76.0, 90.0)), ("neutrophil", "neutrophilia")),
    Analyte(HAEMOGLOBIN, ((5.2, 7.9), (8.0, 10.8), (10.9, 11.4)),
            ("hb", "haemoglobin", "hemoglobin", "anaemia", "anemia")),
    Analyte(re.compile(r"^creatinine$", re.I), ((120.0, 185.0), (430.0, 570.0)), ("creatinine",)),
    Analyte(re.compile(r"^urea$", re.I), ((8.0, 14.0), (23.0, 34.0)), ("urea",)),
    Analyte(re.compile(r"^sodium$", re.I), ((129.0, 134.0), (146.0, 152.0)),
            ("sodium", "hyponatraemia", "hyponatremia")),
    Analyte(re.compile(r"^potassium$", re.I), ((3.0, 3.4), (5.6, 6.9)),
            ("potassium", "hypokalaemia", "hyperkalaemia", "hyperkalemia")),
    Analyte(re.compile(r"^bicarbonate$", re.I), ((13.0, 20.5),), ("bicarbonate", "acidosis")),
    Analyte(re.compile(r"^(?:inr|international normalised ratio)$", re.I), ((1.35, 1.95),), ("inr",)),
    Analyte(re.compile(r"^prothrombin time$", re.I), ((15.5, 20.5),), ("prothrombin time",)),
    Analyte(re.compile(r"^activated partial thromboplastin time$", re.I), ((42.0, 55.0),),
            ("aptt", "activated partial thromboplastin time")),
    Analyte(re.compile(r"^total cholesterol$", re.I), ((196.0, 236.0), (5.1, 6.4)),
            ("total cholesterol", "cholesterol")),
    Analyte(re.compile(r"^ldl(?: cholesterol)?$", re.I), ((131.0, 160.0), (3.4, 4.4)),
            ("ldl", "ldl cholesterol")),
    Analyte(re.compile(r"^triglycerides?$", re.I), ((162.0, 206.0), (1.8, 2.6)), ("triglyceride",)),
    Analyte(re.compile(r"^crp|^c.reactive protein", re.I), ((11.0, 48.0), (48.0, 210.0)),
            ("crp", "c-reactive protein")),
)
# A differential leaves room for the cells that are neither neutrophils nor lymphocytes.
OTHER_WHITE_CELLS = re.compile(r"^(?:monocytes?|eosinophils?|basophils?)(?: ?%| percentage)?$", re.I)
A_WHOLE_DIFFERENTIAL = 100.0
# What the differential holds beside the two named lines, when the report does not say.
OTHER_WHITE_CELLS_SHARE = 8.0
# How many places inside a band a value can be drawn from.
STEPS = 96
# The space a note may put between a figure and its unit, including the narrow one the corpus uses.
A_GAP = r"(?:\s|\u202f|\u00a0)*"
# A count's unit carries an exponent, and the exponent is what says which count it is: a white cell
# count runs in x10^9/L and a red cell count in x10^12/L. Matching the two as one family let a red
# cell count's new figure be written over a white cell count that happened to hold the old one, so
# the exponent is read out of the unit and put back into the pattern.
AN_EXPONENT_UNIT = re.compile(r"[×x]\s*10\s*\^?\s*([0-9\u2070-\u2079]+)", re.I)
INTO_PLAIN_DIGITS = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079",
                                  "0123456789")
INTO_SUPERSCRIPTS = str.maketrans("0123456789",
                                  "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
# A unit as a report writes it, beside the same unit as a note writes it. A report says "x10^9/L"
# where a note says "×10⁹/L", so units are matched by family rather than character for character.
UNIT_FAMILIES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"g\s*/\s*dL", re.I), r"g\s*/\s*dL"),
    (re.compile(r"(?:u|µ)mol", re.I), r"(?:u|µ)mol\s*/\s*L"),
    (re.compile(r"mmol", re.I), r"mmol\s*/\s*L"),
    (re.compile(r"mg\s*/\s*dL", re.I), r"mg\s*/\s*dL"),
    (re.compile(r"mL\s*/\s*min", re.I), r"mL\s*/\s*min"),
)
# How far before a figure a note names the measurement it belongs to.
LABEL_REACH = 48


# A reference range as the reports write it: a span, or a ceiling for a result that is only ever high.
A_SPAN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:-|to|\u2013)\s*(-?\d+(?:\.\d+)?)")
A_CEILING = re.compile(r"^\s*<\s*(-?\d+(?:\.\d+)?)")


def _reference_bounds(metric: Dict[str, Any]) -> Optional[Tuple[Optional[float], float]]:
    """The low and high ends of a result's reference range, or `None` when it states none."""
    written = str(metric.get("reference_range") or "")
    span = A_SPAN.match(written)
    if span:
        return float(span.group(1)), float(span.group(2))
    ceiling = A_CEILING.match(written)
    return (None, float(ceiling.group(1))) if ceiling else None


def _kept_abnormal(metric: Dict[str, Any], value: float, original: float) -> float:
    """One value held on the side of normal that the result it replaces sat on, whichever side.

    A band's edge can meet a reference range's edge: a hypokalaemia drawn at 3.5 mmol/L lands inside
    a range that opens at 3.5, and a result the note calls deranged must not come back reading
    normal. Reports state their own ranges, so each result is held against its own.

    Args:
        metric: The result, read for its reference range and precision.
        value: The value drawn or derived.
        original: What the result read before.

    Returns:
        The value, moved just past the reference range when it had drifted inside it.
    """
    bounds = _reference_bounds(metric)
    if bounds is None:
        return value
    low, high = bounds
    step = 10.0 ** -_decimals_of(metric)
    if low is not None and original < low:
        return min(value, low - step)
    if original > high:
        return max(value, high + step)
    # And the other way about. A result the report called normal must not come back deranged: the
    # ranges are the report's own, and a man's haemoglobin range opens where a woman's is comfortably
    # inside it, so a figure moved without regard to the range beside it changes what it says.
    settled = value
    if low is not None:
        settled = max(settled, low)
    return min(settled, high)


def _value_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result opens with, or `None` when it records none."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    return float(found.group(2)) if found else None


def _decimals_of(metric: Dict[str, Any]) -> int:
    """How many decimal places the report wrote this result to."""
    found = LEADING_NUMBER.match(str(metric.get("observed_value") or ""))
    written = found.group(2) if found else ""
    return len(written.partition(".")[2])


def _rewritten(metric: Dict[str, Any], value: float) -> str:
    """One result written back in the unit, precision and shape the report used."""
    written = str(metric.get("observed_value") or "")
    figure = f"{value:.{_decimals_of(metric)}f}"
    return LEADING_NUMBER.sub(lambda found: f"{found.group(1)}{figure}", written, count=1)


def _within_the_band(key: str) -> float:
    """Where in its band a value sits, reproducibly from the key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def analyte_for(name: str) -> Optional[Analyte]:
    """The analyte a report's result is, or `None` when this sweep does not reason about it."""
    return next((analyte for analyte in ANALYTES if analyte.named.match(name.strip())), None)


def band_holding(analyte: Analyte, value: float) -> Optional[Tuple[float, float]]:
    """The clinical band this value already sits in, or `None` when it sits in none of them."""
    return next((band for band in analyte.bands if band[0] <= value <= band[1]), None)


@dataclass(frozen=True)
class Restated:
    """One figure that changed, and how a note would refer to it.

    Attributes:
        aliases: The names a note calls this measurement by.
        unit: The unit the report wrote after the figure.
        was: The figure as the report wrote it.
        now: The figure it now reads.
    """

    aliases: Tuple[str, ...]
    unit: str
    was: str
    now: str


def _figure_and_unit(written: str) -> Tuple[str, str]:
    """A result split into the figure it opens with and the unit that follows it."""
    found = LEADING_NUMBER.match(written)
    if not found:
        return "", written.strip()
    return found.group(2), written[found.end():].strip()


def abnormal_fingerprint(panel: Dict[str, Any]) -> Optional[Tuple]:
    """This report's abnormal measured results, or `None` when there are too few to identify it.

    Args:
        panel: One laboratory report.

    Returns:
        The abnormal name and value pairs, sorted, or `None`.
    """
    abnormal = sorted((str(metric.get("name")), str(metric.get("observed_value")))
                      for metric in panel.get("metrics") or []
                      if metric.get("is_abnormal") and MEASURED.match(str(metric.get("observed_value"))))
    return tuple(abnormal) if len(abnormal) >= TELLING_FROM else None


def shared_fingerprints(patients: List[Dict[str, Any]], emr: Dict[str, Any]) -> set:
    """Every set of abnormal results that too many patients hold identically.

    Args:
        patients: Every biodata entry in the cohort.
        emr: The cohort's encounters, keyed by record number.

    Returns:
        The fingerprints held by `SHARED_BY_AT_LEAST` patients or more.
    """
    holders: Dict[Tuple, set] = defaultdict(set)
    for patient in patients:
        for event in emr.get(patient["mrn_no"]) or []:
            for panel in event.get("lab_results") or []:
                fingerprint = abnormal_fingerprint(panel)
                if fingerprint:
                    holders[fingerprint].add(patient["mrn_no"])
    return {fingerprint for fingerprint, mrns in holders.items()
            if len(mrns) >= SHARED_BY_AT_LEAST}


def _redraw(metric: Dict[str, Any], analyte: Analyte, key: str) -> Optional[Restated]:
    """Redraw one result inside the band already holding it, in place.

    Args:
        metric: The result, corrected in place.
        analyte: What the result measures.
        key: The seed the draw is reproducible from.

    Returns:
        What changed, or `None` when the value sits in no band this sweep reasons about.
    """
    value = _value_of(metric)
    band = band_holding(analyte, value) if value is not None else None
    if band is None:
        return None
    low, high = band
    was, unit = _figure_and_unit(str(metric.get("observed_value")))
    settled = _kept_abnormal(metric, low + (high - low) * _within_the_band(key), value)
    metric["observed_value"] = _rewritten(metric, settled)
    if _figure_and_unit(str(metric["observed_value"]))[0] == was:
        stepped = _kept_abnormal(metric, _a_step_along(settled, band, metric), value)
        metric["observed_value"] = _rewritten(metric, stepped)
    now, _ = _figure_and_unit(str(metric["observed_value"]))
    named = (str(metric.get("name") or "").strip().lower(),)
    return Restated(analyte.aliases + named, unit, was, now) if now != was else None


def _a_step_along(value: float, band: Tuple[float, float], metric: Dict[str, Any]) -> float:
    """One value moved to the next figure its band can hold.

    A narrow band holds few figures at the precision the report writes -- mild anaemia spans six --
    so a draw sometimes lands back on the figure it was meant to replace. Stepping off it keeps the
    draw reproducible while making sure a shared report always changes.

    Args:
        value: The figure drawn.
        band: The band it must stay inside.
        metric: The result, read for the precision it is written to.

    Returns:
        The neighbouring figure inside the band.
    """
    decimals = _decimals_of(metric)
    step = 10.0 ** -decimals
    # The step is taken from the figure as it will be written, not from the draw behind it: stepping
    # from 11.15 reaches 11.25, and both are written "11.2".
    written = float(f"{value:.{decimals}f}")
    low, high = band
    return written - step if written + step > high else written + step


def _scaled(metric: Dict[str, Any], ratio: float) -> Optional[Restated]:
    """Move one result by the ratio its headline measurement moved by, in place."""
    value = _value_of(metric)
    if value is None:
        return None
    was, unit = _figure_and_unit(str(metric.get("observed_value")))
    metric["observed_value"] = _rewritten(metric, _kept_abnormal(metric, value * ratio, value))
    now, _ = _figure_and_unit(str(metric["observed_value"]))
    named = (str(metric.get("name") or "").strip().lower(),)
    return Restated(named, unit, was, now) if now != was else None


def _follow_the_haemoglobin(panel: Dict[str, Any], ratio: float) -> List[Restated]:
    """Move the haematocrit and red cell count with the haemoglobin above them.

    They are scaled rather than derived so that the cell indices, which are ratios of the three,
    read exactly as they did before.

    Args:
        panel: The report, corrected in place.
        ratio: How far the haemoglobin moved.

    Returns:
        What changed.
    """
    changed = []
    for metric in panel.get("metrics") or []:
        name = str(metric.get("name") or "").strip()
        if HAEMATOCRIT.match(name) or RED_CELL_COUNT.match(name):
            restated = _scaled(metric, ratio)
            if restated:
                changed.append(restated)
    return changed


def _follow_the_neutrophils(panel: Dict[str, Any]) -> List[Restated]:
    """Give the lymphocytes whatever the neutrophils leave of the differential.

    Args:
        panel: The report, corrected in place.

    Returns:
        What changed.
    """
    metrics = panel.get("metrics") or []
    neutrophils = next((_value_of(metric) for metric in metrics
                        if NEUTROPHILS.match(str(metric.get("name") or "").strip())), None)
    lymphocytes = next((metric for metric in metrics
                        if LYMPHOCYTES.match(str(metric.get("name") or "").strip())), None)
    if neutrophils is None or lymphocytes is None:
        return []
    others = sum(_value_of(metric) or 0.0 for metric in metrics
                 if OTHER_WHITE_CELLS.match(str(metric.get("name") or "").strip()))
    remainder = A_WHOLE_DIFFERENTIAL - neutrophils - (others or OTHER_WHITE_CELLS_SHARE)
    was, unit = _figure_and_unit(str(lymphocytes.get("observed_value")))
    settled = _kept_abnormal(lymphocytes, max(remainder, 1.0), _value_of(lymphocytes) or 0.0)
    lymphocytes["observed_value"] = _rewritten(lymphocytes, settled)
    now, _ = _figure_and_unit(str(lymphocytes["observed_value"]))
    named = ("lymphocyte", str(lymphocytes.get("name") or "").strip().lower())
    return [Restated(named, unit, was, now)] if now != was else []


def _restate_the_filtration_rate(patient: Dict[str, Any], panel: Dict[str, Any]) -> List[Restated]:
    """Recompute the filtration rate from the creatinine it is arithmetic on.

    Only the filtration rate is recomputed. The cell indices are ratios of three results that moved
    together, so they already read as they did, and recomputing anything else would restate values
    this sweep never touched.

    Args:
        patient: The patient, read for the age and sex the rate needs.
        panel: The report, corrected in place.

    Returns:
        What changed.
    """
    named = canonical_panel(str(panel.get("panel_name") or ""))
    held: Dict[str, float] = {}
    for metric in panel.get("metrics") or []:
        parameter = parameter_named(metric.get("name"), named)
        value = reading(metric.get("observed_value"))
        if parameter and value is not None:
            held.setdefault(parameter, in_canonical_unit(parameter, value, metric.get("observed_value")))
    wanted = recomputed(named, held, patient).get(FILTRATION_RATE)
    if not wanted:
        return []
    return [restated for metric in panel.get("metrics") or []
            if parameter_named(metric.get("name"), named) == FILTRATION_RATE
            for restated in _as_recomputed(metric, wanted)]


def _as_recomputed(metric: Dict[str, Any], wanted: Dict[str, Any]) -> List[Restated]:
    """Write one derived result as the arithmetic now gives it, in place."""
    was, unit = _figure_and_unit(str(metric.get("observed_value")))
    metric.update({key: value for key, value in wanted.items() if key != "name"})
    now, _ = _figure_and_unit(str(metric.get("observed_value")))
    named = ("egfr", "filtration rate", str(metric.get("name") or "").strip().lower())
    return [Restated(named, unit, was, now)] if now != was else []


def _redrawn_measurements(patient: Dict[str, Any], event: Dict[str, Any],
                          panel: Dict[str, Any]) -> List[Tuple[str, float, Restated]]:
    """Redraw every abnormal result in this report that sits in a band, in place.

    Args:
        patient: The patient, read for the record number the draw is seeded from.
        event: The encounter the report belongs to, read for its visit number.
        panel: The report, corrected in place.

    Returns:
        The name, the ratio it moved by, and what changed, one per result redrawn.
    """
    seed = f"{patient.get('mrn_no')}|{event['metadata'].get('event_index')}|{panel.get('panel_name')}"
    redrawn = []
    for metric in panel.get("metrics") or []:
        if not metric.get("is_abnormal") or not MEASURED.match(str(metric.get("observed_value") or "")):
            continue
        name = str(metric.get("name") or "").strip()
        analyte = analyte_for(name)
        before = _value_of(metric)
        if analyte is None or not before:
            continue
        restated = _redraw(metric, analyte, f"{seed}|{name}")
        if restated:
            redrawn.append((name, (_value_of(metric) or before) / before, restated))
    return redrawn


def redraw_panel(patient: Dict[str, Any], event: Dict[str, Any],
                 panel: Dict[str, Any]) -> List[Restated]:
    """Redraw one shared report, and move everything that follows from it, in place.

    Args:
        patient: The patient, read for the record number and for the filtration rate.
        event: The encounter the report belongs to.
        panel: The report, corrected in place.

    Returns:
        Every figure that changed, for restating the words that quote them.
    """
    redrawn = _redrawn_measurements(patient, event, panel)
    changed = [restated for _, _, restated in redrawn]
    for name, ratio, _ in redrawn:
        if HAEMOGLOBIN.match(name):
            changed += _follow_the_haemoglobin(panel, ratio)
        if NEUTROPHILS.match(name):
            changed += _follow_the_neutrophils(panel)
    return changed + _restate_the_filtration_rate(patient, panel)


# ---- restating the words that quote a figure ------------------------------------------------------

# A unit that does not say on its own which measurement a figure belongs to: an oxygen saturation and
# a neutrophil percentage are both written in per cent. Twelve measurements in this corpus are
# written in grams per decilitre -- a haemoglobin, a mean cell haemoglobin concentration, an
# albumin, a glucose -- so restating one by its unit alone rewrote the others standing beside it.
SHARED_UNITS = frozenset({"", "%", "s", "sec", "secs", "second", "seconds", "g/dl"})


def _the_exponent_pattern(unit: str) -> Optional[str]:
    """How a note would write this unit's own exponent, or `None` when it carries none.

    Args:
        unit: The unit as the report wrote it, e.g. `'x10^12/L'`.

    Returns:
        A pattern matching that exponent however a note writes it, or `None`.
    """
    found = AN_EXPONENT_UNIT.search(unit)
    if not found:
        return None
    digits = found.group(1).translate(INTO_PLAIN_DIGITS)
    return rf"(?:×|x)\s*10\s*(?:\^\s*{digits}|{digits.translate(INTO_SUPERSCRIPTS)})"


def _unit_pattern(unit: str) -> Optional[str]:
    """How a note would write this unit, or `None` when the unit belongs to several measurements.

    An oxygen saturation and a neutrophil percentage are both written in per cent, so a percentage
    says nothing about which measurement a figure is. Those are recognised by the measurement being
    named beside them instead.

    Args:
        unit: The unit as the report wrote it.

    Returns:
        A pattern matching the unit as a note writes it, or `None`.
    """
    if unit.strip().lower() in SHARED_UNITS:
        return None
    exponent = _the_exponent_pattern(unit)
    if exponent:
        return exponent
    return next((written for family, written in UNIT_FAMILIES if family.search(unit)), None)


def _with_figure_restated(text: str, restated: Restated) -> str:
    """One passage with a quoted figure brought into line with the report.

    A figure is recognised either by the unit written straight after it, when that unit belongs to
    one measurement only, or by the measurement being named just before it with no other figure in
    between.

    Args:
        text: The passage.
        restated: The figure that changed.

    Returns:
        The passage, restated.
    """
    figure = re.escape(restated.was)
    unit = _unit_pattern(restated.unit)
    if unit:
        text = re.sub(rf"(?<![\d.]){figure}(?={A_GAP}{unit})", restated.now, text)
    names = "|".join(sorted((re.escape(alias) for alias in set(restated.aliases) if alias),
                            key=len, reverse=True))
    if not names:
        return text
    beside = rf"(\b(?:{names})s?\b[^.\n\d]{{0,{LABEL_REACH}}}?(?<![\d.])){figure}(?![\d.])"
    return re.sub(beside, lambda found: found.group(1) + restated.now, text, flags=re.I)


def _restated_text(text: str, restatements: Sequence[Restated]) -> str:
    """One passage with every changed figure brought into line with the report."""
    for restated in restatements:
        text = _with_figure_restated(text, restated)
    return text


def _restate_throughout(holder: Any, restatements: Sequence[Restated]) -> int:
    """Restate every quoted figure in a record, leaving the reports themselves alone.

    Args:
        holder: Any part of a record, corrected in place.
        restatements: The figures that changed.

    Returns:
        How many passages were restated.
    """
    if isinstance(holder, dict):
        entries: Iterable = list(holder.items())
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    restated_here = 0
    for key, value in entries:
        if key == "lab_results":
            continue
        if isinstance(value, str):
            settled = _restated_text(value, restatements)
            if settled != value:
                holder[key] = settled
                restated_here += 1
        else:
            restated_here += _restate_throughout(value, restatements)
    return restated_here


def _restate_the_reports(event: Dict[str, Any], restatements: Sequence[Restated]) -> int:
    """Bring a copy of an encounter's reports into line with the figures the originals now hold.

    A copy is matched on the measurement's own name as well as the figure, so a creatinine of 486 is
    not confused with a cell count of 486.

    Args:
        event: A copy of an encounter, corrected in place.
        restatements: The figures that changed.

    Returns:
        How many results were restated.
    """
    restated_here = 0
    for panel in event.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            figure, _ = _figure_and_unit(str(metric.get("observed_value") or ""))
            named = str(metric.get("name") or "").strip().lower()
            wanted = next((restated for restated in restatements
                           if restated.was == figure and named in restated.aliases), None)
            if wanted:
                metric["observed_value"] = _rewritten(metric, float(wanted.now))
                restated_here += 1
    return restated_here


def _restate_the_timeline(patient: Dict[str, Any], event: Dict[str, Any],
                          restatements: Sequence[Restated]) -> int:
    """Restate the planned timeline's laboratory highlights for one visit.

    Args:
        patient: The patient, whose timeline is corrected in place.
        event: The encounter whose visit number the timeline entry carries.
        restatements: The figures that changed.

    Returns:
        How many passages were restated.
    """
    index = event["metadata"].get("event_index")
    planned = next((entry for entry in patient.get("expected_event_timeline") or []
                    if entry.get("event_index") == index), None)
    return _restate_throughout(planned, restatements) if planned else 0


def redraw_cohort(cohort: str, dry_run: bool) -> Dict[Tuple[str, int], List[Restated]]:
    """Redraw every shared report in one cohort, restating the words that quote it.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Visit to the figures that changed in it.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    shared = shared_fingerprints(patients, emr)
    changed: Dict[Tuple[str, int], List[Restated]] = {}
    for patient in patients:
        for event in emr.get(patient["mrn_no"]) or []:
            restatements = [restated for panel in event.get("lab_results") or []
                            if abnormal_fingerprint(panel) in shared
                            for restated in redraw_panel(patient, event, panel)]
            if not restatements:
                continue
            changed[(patient["mrn_no"], event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def restate_the_pilot_extract(restatements: Dict[Tuple[str, int], List[Restated]],
                              dry_run: bool) -> int:
    """Bring the evaluation pilot's embedded copies into line with the eval cohort.

    The extract holds its own copy of forty patients and their encounters, and that copy has drifted
    from the cohort, so the figures that changed are restated in it rather than the copy being
    replaced wholesale.

    Args:
        restatements: Visit to the figures that changed in it.
        dry_run: When set, report without writing.

    Returns:
        How many results and passages were restated.
    """
    extract = json.loads((DATA_DIR / PILOT_EXTRACT).read_text(encoding="utf-8"))
    restated_here = 0
    for session in extract:
        for event in session.get("emr_timeline") or []:
            wanted = restatements.get((session.get("mrn_no"), event["metadata"].get("event_index")))
            if not wanted:
                continue
            restated_here += _restate_the_reports(event, wanted)
            restated_here += _restate_throughout(event, wanted)
            if session.get("patient"):
                restated_here += _restate_the_timeline(session["patient"], event, wanted)
    if not dry_run:
        write(DATA_DIR / PILOT_EXTRACT, extract)
    return restated_here


def main() -> None:
    """Stops one patient's abnormal laboratory report from being another's to the decimal place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        changed = redraw_cohort(cohort, arguments.dry_run)
        figures = sum(len(restatements) for restatements in changed.values())
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {figures} figures redrawn across {len(changed)} visits, {len(patients)} patients")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
