"""
Stops one patient's laboratory figure from being hundreds of other patients' figure.

A white count of 12.0 x10^9/L stands in a hundred and fifty-nine records. A haemoglobin of 11.2 g/dL
stands in a hundred and twenty-three. A creatinine, a urea and a C-reactive protein repeat the same
way. These are the five measurements with a wide enough range that repetition is a tell rather than
arithmetic: a basophil count of 1% has to repeat, because there are only a handful of values a
laboratory can report, but a creatinine has hundreds and does not land on the same one for fifty
people.

What is wrong is not any single figure -- 12.0 is a perfectly good white count -- but that the same
figure was written for everybody. So the correction is per patient rather than per reading: each
patient's readings of one measurement are all moved by one small factor, drawn from the record number,
within a tenth either way. That is what keeps everything else true. The patient's own trajectory keeps
its exact shape, a creatinine held at a failed kidney's level stays at one level rather than
scattering across the band, a series inside one admission still rises or falls by the steps it did,
and no reading crosses from one side of its own reference range to the other.

A factor is scale-free, so it needs no unit conversion: it moves a creatinine written in milligrams
and one written in micromoles alike. What follows from a moved reading moves with it -- the
haematocrit and red cell count are scaled with the haemoglobin, which leaves the cell indices reading
exactly as they did, and a filtration rate is recomputed from its creatinine -- and every place the
record states the figure in words is restated.

Usage:
    python src/sampling/vary_the_shared_reading.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import FILTRATION_RATE, recomputed
from data.emr_refinement_seeds import canonical_panel
from data.lab_panels import in_canonical_unit, parameter_named
from data.lab_values import reading
from sampling.hold_the_kidney_on_its_level import THE_HIGHEST_RATE_REPORTED
from sampling.redraw_the_shared_panel import (
    HAEMATOCRIT,
    HAEMOGLOBIN,
    _decimals_of,
    MEASURED,
    RED_CELL_COUNT,
    Restated,
    _figure_and_unit,
    _kept_abnormal,
    _restate_the_timeline,
    _restate_throughout,
    _rewritten,
    _value_of,
    restate_the_pilot_extract,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The five measurements whose range is wide enough that landing on the same figure is a tell. Each is
# named with the words a report uses for it, and with the words a note uses when it quotes it.
WIDE_RANGED: Tuple[Tuple[str, re.Pattern, Tuple[str, ...]], ...] = (
    ("creatinine", re.compile(r"^(?:serum )?creatinine$", re.I), ("creatinine",)),
    ("haemoglobin", re.compile(r"^(?:ha?emoglobin|hb)$", re.I),
     ("hb", "haemoglobin", "hemoglobin", "anaemia", "anemia")),
    ("urea", re.compile(r"^(?:serum )?urea$|^blood urea nitrogen$|^bun$", re.I), ("urea", "bun")),
    ("white cell count", re.compile(r"^(?:wbc|white (?:blood )?cells?(?: count)?|total wbc"
                                    r"|leu[ck]ocyte count|white cell count)$", re.I),
     ("wbc", "wcc", "white cell count", "white blood cell count", "white cell",
      "leucocyte count", "leukocyte count", "leucocytosis", "leukocytosis")),
    ("CRP", re.compile(r"^(?:crp|c.reactive protein)$", re.I), ("crp", "c-reactive protein")),
    ("HDL cholesterol", re.compile(r"^(?:hdl(?: cholesterol| c)?"
                                   r"|high.density lipoprotein(?: cholesterol)?)$", re.I),
     ("hdl", "hdl cholesterol", "high-density lipoprotein")),
    ("triglycerides", re.compile(r"^(?:triglycerides?|tg)$", re.I), ("triglycerides", "triglyceride")),
    ("fibrinogen", re.compile(r"^fibrinogen$", re.I), ("fibrinogen",)),
    ("HbA1c", re.compile(r"^(?:hba1c|glycated h(?:a)?emoglobin)$", re.I),
     ("hba1c", "glycated haemoglobin", "glycated hemoglobin")),
    ("random glucose", re.compile(r"^(?:random|rbs|random blood sugar)(?: glucose)?$"
                                  r"|^random glucose$", re.I), ("random glucose", "blood sugar")),
    ("INR", re.compile(r"^(?:inr|international normali[sz]ed ratio)$", re.I),
     ("inr", "international normalised ratio")),
    ("lactate", re.compile(r"^(?:serum |blood )?lactate$", re.I), ("lactate",)),
    ("pH", re.compile(r"^ph$", re.I), ("ph", "acidosis", "acidaemia", "acidemia")),
    ("platelets", re.compile(r"^(?:platelets?|platelet count|plt)$", re.I),
     ("platelet", "platelets", "thrombocytopenia", "thrombocytosis")),
)
# A measurement whose name appears on more than one kind of report, and the report this one is on. A
# urine pH and a blood pH share a name and nothing else: one runs 5 to 7.5 by design and is never
# abnormal, the other is the patient's acid-base balance.
ONLY_ON = {"pH": re.compile(r"blood gas|\babg\b", re.I)}
# How many patients must hold the identical figure before it reads as one figure written for everybody.
# Five, which is where the viewer's own rule on copied reports fires: acting only at six left five
# patients sharing a whole blood count, which that rule then flagged and this sweep had passed over.
SHARED_BY_AT_LEAST = 5
# The clinical classes each measurement is read in, in the unit the panel relationships use. These are
# the bands a note's words describe -- mild, moderate and severe anaemia; a mild and a marked
# leucocytosis; the stages of kidney disease -- so a figure redrawn inside the band that already holds
# it still means what the note beside it says.
#
# They are also what makes the correction possible at all. A laboratory reports a haemoglobin to one
# decimal place, so "mild anaemia" holds ten figures and no more: a hundred and twenty-three patients
# with mild anaemia cannot have a hundred and twenty-three different haemoglobins. Some sharing is
# forced by the precision, and the defect was never that figures repeat -- it is that the corpus piled
# everybody onto one figure instead of spreading them over the ten the band allows.
BANDS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    # Haemoglobin in g/dL, by the severities of anaemia and above the range.
    "haemoglobin": ((3.0, 7.9), (8.0, 10.9), (11.0, 11.9), (12.0, 16.5), (16.6, 21.0)),
    # White cells in x10^9/L: a marked leucopenia, a leucopenia, normal, a mild then marked
    # leucocytosis, and the counts a leukaemia reaches.
    "white cell count": ((0.3, 1.9), (2.0, 3.9), (4.0, 11.0), (11.1, 15.0), (15.1, 25.0),
                         (25.1, 60.0), (60.1, 400.0)),
    # Creatinine in umol/L, by what each level of it does to the filtration rate.
    "creatinine": ((30.0, 110.0), (111.0, 150.0), (151.0, 250.0), (251.0, 400.0), (401.0, 700.0),
                   (701.0, 1400.0)),
    # Urea in mmol/L.
    "urea": ((1.5, 7.8), (7.9, 15.0), (15.1, 30.0), (30.1, 70.0)),
    # C-reactive protein in mg/L.
    "CRP": ((0.0, 5.0), (5.1, 40.0), (40.1, 100.0), (100.1, 400.0)),
    # HDL cholesterol in mmol/L: the level that counts as a risk factor, the borderline, and above.
    "HDL cholesterol": ((0.30, 0.99), (1.00, 1.29), (1.30, 2.50), (2.51, 4.00)),
    # Triglycerides in mmol/L, by the thresholds that change what is done about them.
    "triglycerides": ((0.30, 1.69), (1.70, 2.25), (2.26, 5.64), (5.65, 11.00), (11.01, 30.00)),
    # Fibrinogen in g/L: consumed, low, normal, and the acute-phase rise.
    "fibrinogen": ((0.30, 1.49), (1.50, 1.99), (2.00, 4.00), (4.01, 7.00), (7.01, 12.00)),
    # HbA1c as a percentage, by the diagnostic thresholds and the degrees of control above them.
    "HbA1c": ((4.0, 5.6), (5.7, 6.4), (6.5, 8.0), (8.1, 10.0), (10.1, 15.0)),
    # Random glucose in mmol/L: severe hypoglycaemia, hypoglycaemia, normal, impaired, diabetic, and
    # the levels a hyperosmolar state reaches.
    "random glucose": ((1.0, 2.7), (2.8, 3.9), (4.0, 7.7), (7.8, 11.0), (11.1, 20.0), (20.1, 50.0)),
    # INR, which is a ratio and has no unit: normal, raised, the anticoagulation range, and beyond.
    "INR": ((0.8, 1.1), (1.2, 1.9), (2.0, 3.0), (3.1, 5.0), (5.1, 12.0)),
    # Lactate in mmol/L, by what each level means for perfusion.
    "lactate": ((0.5, 1.9), (2.0, 3.9), (4.0, 10.0), (10.1, 20.0)),
    # Arterial pH, by the degrees of acidaemia and alkalaemia either side of the normal range.
    "pH": ((6.70, 7.24), (7.25, 7.34), (7.35, 7.45), (7.46, 7.55), (7.56, 7.80)),
    # Platelets in x10^9/L: the counts that bleed, the ones that are watched, normal, and a reactive
    # or myeloproliferative rise.
    "platelets": ((2.0, 19.0), (20.0, 49.0), (50.0, 99.0), (100.0, 149.0), (150.0, 400.0),
                  (401.0, 600.0), (601.0, 1500.0)),
}
# Which panel parameter each measurement is, for reading it in the unit the bands are written in.
AS_A_PARAMETER = {"haemoglobin": "Haemoglobin", "creatinine": "Creatinine",
                  "white cell count": "White Cell Count", "urea": "Urea", "CRP": "CRP",
                  "HDL cholesterol": "High-Density Lipoprotein Cholesterol",
                  "triglycerides": "Triglycerides", "fibrinogen": "Fibrinogen",
                  "HbA1c": "HbA1c", "random glucose": "Glucose", "INR": "INR",
                  "lactate": "Lactate", "pH": "pH", "platelets": "Platelet Count"}
CONCENTRATION = re.compile(r"^(?:mean cell h(?:a)?emoglobin concentration|mchc)$", re.I)
MEAN_CELL_HAEMOGLOBIN = re.compile(r"^(?:mean cell h(?:a)?emoglobin|mch)$", re.I)
# A concentration is a percentage of a percentage; a cell haemoglobin is picograms against cells.
CONCENTRATION_SCALE = 100.0
INDEX_SCALE = 10.0
# A concentration above this is written per litre rather than per decilitre.
A_CONCENTRATION_PER_LITRE_ABOVE = 100.0
# And an index outside these is not a figure to derive anything from: red cells hold haemoglobin at
# about a third of their volume, and a cell carries 20 to 40 picograms of it.
PHYSIOLOGICAL_CONCENTRATION = (28.0, 38.0)
PHYSIOLOGICAL_CELL_HAEMOGLOBIN = (18.0, 42.0)
# A haematocrit at or below this is written as a fraction rather than a percentage.
AS_A_FRACTION_AT_OR_BELOW = 1.0
STEPS = 97
# After the factor has moved a record, a reading can still sit on a shared figure: one factor serves
# the whole record, so where it lands the readings it was not drawn from is not controlled. Those are
# stepped off the figure by a few of the smallest steps the report writes, which vacates the figure
# without disturbing the trajectory by more than the report's own precision.
STEPPED_BY_AT_MOST = 4


def analyte_of(name: str, panel: Optional[Dict[str, Any]] = None
               ) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """Which wide-ranged measurement a result is, and how a note refers to it.

    Args:
        name: The result's own name.
        panel: The report it sits on, where the name alone does not say which measurement it is.

    Returns:
        (the measurement, the words a note uses for it), or `None`.
    """
    for label, pattern, aliases in WIDE_RANGED:
        if not pattern.match(name.strip()):
            continue
        only_on = ONLY_ON.get(label)
        if only_on and not only_on.search(str((panel or {}).get("panel_name") or "")):
            return None
        return label, aliases
    return None


def _where_in_the_band(key: str) -> float:
    """Where in its band a figure is placed, drawn from the record number."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def band_holding(label: str, value: float) -> Optional[Tuple[float, float]]:
    """The clinical class a figure already sits in, or `None` when it sits outside all of them."""
    return next((band for band in BANDS.get(label, ()) if band[0] <= value <= band[1]), None)


def _in_the_bands_unit(label: str, metric: Dict[str, Any], value: float) -> float:
    """One reading in the unit this measurement's bands are written in."""
    return in_canonical_unit(AS_A_PARAMETER.get(label, label), value, metric.get("observed_value"))


def factor_for(mrn: str, label: str, metric: Dict[str, Any]) -> Optional[float]:
    """How far to move every reading of one measurement in one record.

    The factor is taken from one reading, the first the record holds, and then applied to all of
    them, which is what keeps the patient's own trajectory its exact shape. The figure that reading
    is moved to is spread across the clinical class already holding it, so the patients piled on one
    figure end up spread over the band instead of landing together again.

    Args:
        mrn: The patient's record number.
        label: Which measurement this is.
        metric: The reading the factor is taken from.

    Returns:
        The factor, or `None` where the reading sits in no band this sweep reasons about.
    """
    value = _value_of(metric)
    if not value:
        return None
    standing = _in_the_bands_unit(label, metric, value)
    band = band_holding(label, standing)
    if band is None:
        return None
    low, high = band
    wanted = low + (high - low) * _where_in_the_band(f"{mrn}|{label}")
    return wanted / standing


def shared_figures(emr: Dict[str, Any]) -> Dict[Tuple[str, str], int]:
    """Every figure of a wide-ranged measurement that too many patients hold identically.

    Args:
        emr: The cohort's encounters, keyed by record number.

    Returns:
        (measurement, the figure as written) -> how many patients hold it.
    """
    holders: Dict[Tuple[str, str], set] = {}
    for mrn, events in emr.items():
        for event in events:
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    found = analyte_of(str(metric.get("name") or ""), panel)
                    written = str(metric.get("observed_value") or "")
                    if found is None or not metric.get("is_abnormal") or not MEASURED.match(written):
                        continue
                    holders.setdefault((found[0], written), set()).add(mrn)
    return {key: len(mrns) for key, mrns in holders.items() if len(mrns) >= SHARED_BY_AT_LEAST}


def _readings_of(events: List[Dict[str, Any]], label: str) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every reading of one measurement in a record, with the panel it sits in."""
    for event in events:
        for panel in event.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                found = analyte_of(str(metric.get("name") or ""), panel)
                if found and found[0] == label and _value_of(metric) is not None:
                    yield panel, metric


def holds_a_shared_figure(events: List[Dict[str, Any]], label: str, shared: Dict) -> bool:
    """Whether this record holds a figure of one measurement that too many patients share."""
    return any((label, str(metric.get("observed_value") or "")) in shared
               for _, metric in _readings_of(events, label))


def moved(mrn: str, patient: Dict[str, Any], events: List[Dict[str, Any]],
          shared: Dict) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Move each wide-ranged measurement this record shares with too many others, in place.

    Args:
        mrn: The patient's record number, which the factor is drawn from.
        patient: The patient, read for the age and sex a filtration rate needs.
        events: The patient's encounters, corrected in place.
        shared: The figures too many patients hold, from `shared_figures`.

    Returns:
        The encounter and the figures that changed in it.
    """
    changed: Dict[int, Tuple[Dict[str, Any], List[Restated]]] = {}
    for label, _, aliases in WIDE_RANGED:
        if not holds_a_shared_figure(events, label, shared):
            continue
        first = next((metric for _, metric in _readings_of(events, label)
                      if (label, str(metric.get("observed_value") or "")) in shared), None)
        factor = factor_for(mrn, label, first) if first is not None else None
        if factor is None:
            continue
        place = f"{mrn}"
        for event in events:
            restatements = _moved_in(event, label, aliases, (factor, place), patient)
            if not restatements:
                continue
            at = id(event)
            if at in changed:
                changed[at][1].extend(restatements)
            else:
                changed[at] = (event, restatements)
    return list(changed.values())


def _moved_in(event: Dict[str, Any], label: str, aliases: Tuple[str, ...],
              moving: Tuple[float, float], patient: Dict[str, Any]) -> List[Restated]:
    """Move one measurement through one visit, and everything that follows from it, in place."""
    factor, place = moving
    restatements: List[Restated] = []
    for panel, metric in _readings_of([event], label):
        was, unit = _figure_and_unit(str(metric.get("observed_value")))
        before = _value_of(metric)
        settled = _kept_abnormal(
            metric, _inside_its_class(label, metric, before * factor, place), before)
        metric["observed_value"] = _rewritten(metric, settled)
        now, _ = _figure_and_unit(str(metric["observed_value"]))
        if now == was:
            continue
        named = (str(metric.get("name") or "").strip().lower(),)
        restatements.append(Restated(aliases + named, unit, was, now))
        if label == "haemoglobin":
            restatements += _follow_the_haemoglobin(panel, (_value_of(metric) or before) / before)
        if label == "creatinine":
            restatements += _restate_the_filtration_rate(patient, panel)
    return restatements


def _inside_its_class(label: str, metric: Dict[str, Any], moved_to: float, place: float) -> float:
    """One moved reading held inside the clinical class it started in.

    One factor serves a whole record, so a reading far from the one the factor was taken from can be
    carried past the edge of its own class: a haemoglobin of 11.1 moved by the factor that suits a
    severe anaemia reads as 10.2, and a note calling it mild borderline anaemia is then wrong.

    Such a reading is placed where this record sits in its own band rather than pinned to the band's
    edge. Pinning looked right and was not: every record carried past the edge landed on the very
    same figure, which is how the correction put ninety-nine patients on a haemoglobin of 10.9.

    Args:
        label: Which measurement this is.
        metric: The reading, read for its unit.
        moved_to: Where the factor would put it.
        place: The seed this record's position in a band is drawn from.

    Returns:
        The figure, inside its own class.
    """
    before = _value_of(metric)
    if not before:
        return moved_to
    standing = _in_the_bands_unit(label, metric, before)
    band = band_holding(label, standing)
    if band is None:
        return moved_to
    scale = standing / before
    low, high = band[0] / scale, band[1] / scale
    if low <= moved_to <= high:
        return moved_to
    # Spread per band as well as per record. One place for the whole record put every patient carried
    # into the same band onto the same figure there, which is the pile the edge-pinning made.
    return low + (high - low) * _where_in_the_band(f"{place}|{label}|{band[0]}")


def _follow_the_haemoglobin(panel: Dict[str, Any], ratio: float) -> List[Restated]:
    """Put the haematocrit and red cell count where the moved haemoglobin and the indices place them.

    They are derived, not scaled. Scaling all three by one ratio preserves the indices in arithmetic
    but not in practice: each result is held inside its own reference range as it moves, and a range
    that bites on one of the three and not the others leaves the concentration reading something the
    three no longer support. Deriving each from the haemoglobin and the index that defines it keeps
    the panel true to itself whatever the ranges do.

    Args:
        panel: The report, corrected in place.
        ratio: How far the haemoglobin moved, used where an index is missing.

    Returns:
        What changed.
    """
    held = next((metric for metric in panel.get("metrics") or []
                 if HAEMOGLOBIN.match(str(metric.get("name") or "").strip())
                 and _value_of(metric) is not None), None)
    if held is None:
        return []
    # In the unit the indices are written against. A report giving the haemoglobin per litre says 141
    # where the arithmetic wants 14.1, and deriving from the larger figure put a haematocrit of four
    # hundred per cent into the record.
    haemoglobin = _in_the_bands_unit("haemoglobin", held, _value_of(held))
    changed = []
    for metric in panel.get("metrics") or []:
        name = str(metric.get("name") or "").strip()
        if _value_of(metric) is None:
            continue
        if HAEMATOCRIT.match(name):
            derived = _from_the_concentration(panel, haemoglobin)
            if derived is not None and _value_of(metric) <= AS_A_FRACTION_AT_OR_BELOW:
                derived /= 100.0
            wanted = derived if derived is not None else _value_of(metric) * ratio
        elif RED_CELL_COUNT.match(name):
            wanted = _from_the_cell_haemoglobin(panel, haemoglobin) or _value_of(metric) * ratio
        else:
            continue
        was, unit = _figure_and_unit(str(metric.get("observed_value")))
        metric["observed_value"] = _rewritten(metric, wanted)
        now, _ = _figure_and_unit(str(metric["observed_value"]))
        if now != was:
            changed.append(Restated((name.lower(),), unit, was, now))
    return changed


def _stated(panel: Dict[str, Any], named: re.Pattern) -> Optional[float]:
    """One index the panel states, or `None` when it states none."""
    return next((_value_of(metric) for metric in panel.get("metrics") or []
                 if named.match(str(metric.get("name") or "").strip())
                 and _value_of(metric) is not None), None)


def _from_the_concentration(panel: Dict[str, Any], haemoglobin: float) -> Optional[float]:
    """The haematocrit the stated cell haemoglobin concentration puts beside this haemoglobin.

    Args:
        panel: The report.
        haemoglobin: The haemoglobin in g/dL.

    Returns:
        The haematocrit as a percentage, or `None` where the panel states no usable concentration.
    """
    concentration = _stated(panel, CONCENTRATION)
    if not concentration:
        return None
    if concentration > A_CONCENTRATION_PER_LITRE_ABOVE:
        concentration /= 10.0
    if not PHYSIOLOGICAL_CONCENTRATION[0] <= concentration <= PHYSIOLOGICAL_CONCENTRATION[1]:
        return None
    return haemoglobin * CONCENTRATION_SCALE / concentration


def _from_the_cell_haemoglobin(panel: Dict[str, Any], haemoglobin: float) -> Optional[float]:
    """The red cell count the stated mean cell haemoglobin puts beside this haemoglobin."""
    cell_haemoglobin = _stated(panel, MEAN_CELL_HAEMOGLOBIN)
    if not cell_haemoglobin or not (PHYSIOLOGICAL_CELL_HAEMOGLOBIN[0] <= cell_haemoglobin
                                    <= PHYSIOLOGICAL_CELL_HAEMOGLOBIN[1]):
        return None
    return haemoglobin * INDEX_SCALE / cell_haemoglobin


def _restate_the_filtration_rate(patient: Dict[str, Any], panel: Dict[str, Any]) -> List[Restated]:
    """Recompute the filtration rate from the creatinine it is arithmetic on, in place."""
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
    changed = []
    for metric in panel.get("metrics") or []:
        if parameter_named(metric.get("name"), named) != FILTRATION_RATE:
            continue
        was, unit = _figure_and_unit(str(metric.get("observed_value")))
        metric.update({key: value for key, value in wanted.items() if key != "name"})
        # A laboratory reports no rate above this; above it the report reads ">90". Recomputing
        # without the ceiling wrote rates of two and three hundred into the record.
        settled = _value_of(metric)
        if settled is not None and settled > THE_HIGHEST_RATE_REPORTED:
            metric["observed_value"] = _rewritten(metric, THE_HIGHEST_RATE_REPORTED)
        now, _ = _figure_and_unit(str(metric.get("observed_value")))
        if now != was:
            changed.append(Restated(("egfr", "filtration rate"), unit, was, now))
    return changed


def stepped_off_shared_figures(mrn: str, events: List[Dict[str, Any]],
                               shared: Dict) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Step any reading still sitting on a shared figure off it, in place.

    Args:
        mrn: The patient's record number, which the step is drawn from.
        events: The patient's encounters, corrected in place.
        shared: The figures too many patients hold.

    Returns:
        The encounter and the figures that changed in it.
    """
    changed: Dict[int, Tuple[Dict[str, Any], List[Restated]]] = {}
    for label, _, aliases in WIDE_RANGED:
        for event in events:
            for panel, metric in _readings_of([event], label):
                if (label, str(metric.get("observed_value") or "")) not in shared:
                    continue
                restatements = _stepped(label, aliases, metric, f"{mrn}|{label}|{id(metric)}")
                if not restatements:
                    continue
                if label == "haemoglobin":
                    restatements += _follow_the_haemoglobin(panel, 1.0)
                at = id(event)
                if at in changed:
                    changed[at][1].extend(restatements)
                else:
                    changed[at] = (event, restatements)
    return list(changed.values())


def _stepped(label: str, aliases: Tuple[str, ...], metric: Dict[str, Any],
             key: str) -> List[Restated]:
    """Move one reading a few of the smallest steps its report writes, in place."""
    before = _value_of(metric)
    if not before:
        return []
    step = 10.0 ** -_decimals_of(metric)
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    places = digest % (2 * STEPPED_BY_AT_MOST) - STEPPED_BY_AT_MOST
    moved_to = before + (places if places else STEPPED_BY_AT_MOST) * step
    was, unit = _figure_and_unit(str(metric.get("observed_value")))
    settled = _kept_abnormal(metric, _inside_its_class(label, metric, moved_to, key), before)
    metric["observed_value"] = _rewritten(metric, settled)
    now, _ = _figure_and_unit(str(metric["observed_value"]))
    if now == was:
        return []
    named = (str(metric.get("name") or "").strip().lower(),)
    return [Restated(aliases + named, unit, was, now)]


def _only_the_wanted(shared: Dict[Tuple[str, str], int],
                     wanted: Optional[FrozenSet[str]]) -> Dict[Tuple[str, str], int]:
    """The shared figures of the measurements this run is for."""
    if wanted is None:
        return shared
    return {key: held for key, held in shared.items() if key[0] in wanted}


def vary_cohort(cohort: str, dry_run: bool,
                wanted: Optional[FrozenSet[str]] = None) -> Dict[Tuple[str, int], List[Restated]]:
    """Move every shared figure of the wide-ranged measurements in one cohort.

    A measurement already settled is not moved again. One run spreads a record's readings across the
    band its first reading sits in, and a second run has nothing to add -- but the haematocrit and
    red cell count carried along with a haemoglobin are recomputed from where it lands, and running
    twice walked 754 of them across their own reference ranges. So a later pass names the
    measurements it is for, and leaves the rest exactly as the earlier pass left them.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.
        wanted: The measurements to move, or `None` for all of them.

    Returns:
        Visit to the figures that changed in it.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    shared = _only_the_wanted(shared_figures(emr), wanted)
    changed: Dict[Tuple[str, int], List[Restated]] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        for event, restatements in moved(mrn, patient, events, shared):
            changed[(mrn, event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    # A second pass, after every record has been moved, for the readings the factors left behind.
    still = _only_the_wanted(shared_figures(emr), wanted)
    for patient in patients:
        mrn = patient["mrn_no"]
        for event, restatements in stepped_off_shared_figures(mrn, emr.get(mrn) or [], still):
            at = (mrn, event["metadata"].get("event_index"))
            changed.setdefault(at, []).extend(restatements)
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def main() -> None:
    """Stops one patient's laboratory figure from being hundreds of other patients' figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated measurements to move; all by default")
    arguments = parser.parse_args()
    named = frozenset(name.strip() for name in arguments.only.split(",") if name.strip()) or None
    unknown = sorted(named - set(BANDS)) if named else []
    if unknown:
        msg = f"no such measurement: {', '.join(unknown)}"
        raise SystemExit(msg)
    for cohort in COHORT_FILES:
        changed = vary_cohort(cohort, arguments.dry_run, named)
        figures = sum(len(restatements) for restatements in changed.values())
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {figures} figures moved across {len(changed)} visits, {len(patients)} patients")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
