"""
Settles a haemoglobin that every other figure in its own blood count contradicts.

Two hundred and nineteen full blood counts report a haemoglobin that the rest of the panel denies.
One reads haemoglobin 16.8 g/dL beside a haematocrit of 28.2%, a red cell count of 3.5, a mean cell
volume of 80.6 fL, a mean cell haemoglobin of 26.9 pg and a concentration of 33.3 g/dL. Those five
agree with each other: the volume is exactly the haematocrit over the cell count, and the mean cell
haemoglobin and the concentration each put the haemoglobin at 9.4 g/dL. Only the haemoglobin field
says 16.8, and a haematocrit of 28% with a haemoglobin of 16.8 is not a laboratory result -- it is
two different patients' blood in one report.

Which figure is wrong is not a judgement here, it is arithmetic. A blood count states its indices and
its measurements, and the indices are computed from the measurements, so a panel that disagrees with
itself says where the disagreement is. The haemoglobin is taken from the two indices that determine
it independently -- the concentration against the haematocrit, and the mean cell haemoglobin against
the red cell count -- and is only settled where those two agree with each other to within a tenth or
so. Where they do not agree, the panel does not determine an answer and is left alone.

Nothing else in the panel moves, because nothing else needs to: the indices were already right, and
it was the haemoglobin that had drifted away from them. A visit that repeats the same figure in
another report, an admission screen quoting the blood count beside it, has that repeat settled too,
and every place the record states the old figure in words moves with it.

Usage:
    python src/sampling/settle_the_haemoglobin_against_its_indices.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.hold_sickle_cell_haemoglobin import (
    HAEMOGLOBIN,
    _as_written,
    _in_grams_per_decilitre,
    _value_of,
)
from sampling.redraw_the_shared_panel import (
    Restated,
    _figure_and_unit,
    _restate_the_timeline,
    _restate_throughout,
    restate_the_pilot_extract,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

HAEMATOCRIT = re.compile(r"^(?:h(?:a)?ematocrit|hct|packed cell volume|pcv)$", re.I)
RED_CELL_COUNT = re.compile(r"^(?:red (?:blood )?cell count|rbc(?: count)?)$", re.I)
MEAN_CELL_HAEMOGLOBIN = re.compile(r"^(?:mean cell h(?:a)?emoglobin|mch)$", re.I)
CONCENTRATION = re.compile(r"^(?:mean cell h(?:a)?emoglobin concentration|mchc)$", re.I)

# A haematocrit at or below this is written as a fraction rather than a percentage, and the panel's
# arithmetic does not hold against it.
AS_A_FRACTION_AT_OR_BELOW = 1.0
# A concentration is a percentage of a percentage, so the haemoglobin follows from it by this scale.
CONCENTRATION_SCALE = 100.0
# A cell haemoglobin concentration runs about 32 to 36 g/dL, so one above this is written per litre.
CONCENTRATION_PER_LITRE_ABOVE = 100.0
# A mean cell haemoglobin is picograms per cell against cells per litre, so the haemoglobin follows
# from the two by this scale.
INDEX_SCALE = 10.0
# How far the two independent indices may be apart and still determine one haemoglobin.
INDICES_AGREE_WITHIN = 0.3
# How far the stated haemoglobin must be from the determined one before the panel is contradicting
# itself rather than rounding.
CONTRADICTS_BY = 1.0
# How a note refers to a haemoglobin, for restating a figure written in words.
AS_A_NOTE_WRITES_IT = ("hb", "haemoglobin", "hemoglobin", "anaemia", "anemia")


def _per_decilitre(concentration: float) -> float:
    """One cell haemoglobin concentration in g/dL, whichever unit the report wrote it in."""
    return concentration / 10.0 if concentration > CONCENTRATION_PER_LITRE_ABOVE else concentration


def _measured(panel: Dict[str, Any], named: re.Pattern) -> Optional[float]:
    """The first result of one measurement the panel reports, or `None` when it reports none."""
    return next((_value_of(metric) for metric in panel.get("metrics") or []
                 if named.match(str(metric.get("name") or "").strip())
                 and _value_of(metric) is not None), None)


def the_haemoglobin_in(panel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The panel's haemoglobin result, or `None` when it reports none."""
    return next((metric for metric in panel.get("metrics") or []
                 if HAEMOGLOBIN.match(str(metric.get("name") or "").strip())
                 and _value_of(metric) is not None), None)


def determined_haemoglobin(panel: Dict[str, Any]) -> Optional[float]:
    """The haemoglobin this panel's own indices determine, in g/dL.

    Two indices determine it independently: the cell haemoglobin concentration against the
    haematocrit, and the mean cell haemoglobin against the red cell count. Both are returned as one
    figure only when they agree with each other, because a panel whose indices disagree does not
    determine an answer.

    Args:
        panel: One laboratory report.

    Returns:
        The haemoglobin the indices determine, or `None` when they determine none.
    """
    haematocrit = _measured(panel, HAEMATOCRIT)
    concentration = _measured(panel, CONCENTRATION)
    cells = _measured(panel, RED_CELL_COUNT)
    cell_haemoglobin = _measured(panel, MEAN_CELL_HAEMOGLOBIN)
    if not haematocrit or not concentration or haematocrit <= AS_A_FRACTION_AT_OR_BELOW:
        return None
    against_the_haematocrit = _per_decilitre(concentration) * haematocrit / CONCENTRATION_SCALE
    if not cells or not cell_haemoglobin:
        return None
    against_the_cell_count = cell_haemoglobin * cells / INDEX_SCALE
    if abs(against_the_haematocrit - against_the_cell_count) > INDICES_AGREE_WITHIN:
        return None
    return against_the_haematocrit


def contradicts_its_indices(panel: Dict[str, Any]) -> bool:
    """Whether this panel's haemoglobin is one its own indices deny."""
    metric = the_haemoglobin_in(panel)
    determined = determined_haemoglobin(panel)
    if metric is None or determined is None:
        return False
    return abs(_in_grams_per_decilitre(_value_of(metric)) - determined) > CONTRADICTS_BY


def _settled(metric: Dict[str, Any], determined: float) -> Restated:
    """Write one haemoglobin as its indices determine it, in place."""
    was, unit = _figure_and_unit(str(metric.get("observed_value")))
    metric["observed_value"] = _as_written(metric, determined)
    now, _ = _figure_and_unit(str(metric["observed_value"]))
    named = (str(metric.get("name") or "").strip().lower(),)
    return Restated(AS_A_NOTE_WRITES_IT + named, unit, was, now)


def settled_in(event: Dict[str, Any]) -> List[Restated]:
    """Settle every haemoglobin in one visit that its own panel denies, in place.

    A visit often states the same figure twice, an admission screen quoting the blood count beside
    it, and the second report carries no indices of its own. Those repeats are settled from the
    panel that does determine the figure.

    Args:
        event: One encounter, corrected in place.

    Returns:
        Every figure that changed.
    """
    changed: List[Restated] = []
    determined_for: Dict[str, float] = {}
    for panel in event.get("lab_results") or []:
        if not contradicts_its_indices(panel):
            continue
        metric = the_haemoglobin_in(panel)
        figure, _ = _figure_and_unit(str(metric.get("observed_value")))
        determined_for[figure] = determined_haemoglobin(panel)
        changed.append(_settled(metric, determined_for[figure]))
    return changed + _settle_the_repeats(event, determined_for)


def _settle_the_repeats(event: Dict[str, Any], determined_for: Dict[str, float]) -> List[Restated]:
    """Settle a figure repeated in a report of the same visit that carries no indices.

    Args:
        event: The encounter, corrected in place.
        determined_for: The figure as written, to the haemoglobin the visit's indices determined.

    Returns:
        Every figure that changed.
    """
    changed = []
    for panel in event.get("lab_results") or []:
        metric = the_haemoglobin_in(panel)
        if metric is None or determined_haemoglobin(panel) is not None:
            continue
        figure, _ = _figure_and_unit(str(metric.get("observed_value")))
        if figure in determined_for:
            changed.append(_settled(metric, determined_for[figure]))
    return changed


def settle_cohort(cohort: str, dry_run: bool) -> Dict[Tuple[str, int], List[Restated]]:
    """Settle every self-contradicting blood count in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Visit to the figures that changed in it.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Dict[Tuple[str, int], List[Restated]] = {}
    for patient in patients:
        for event in emr.get(patient["mrn_no"]) or []:
            restatements = settled_in(event)
            if not restatements:
                continue
            changed[(patient["mrn_no"], event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def main() -> None:
    """Settles a haemoglobin that every other figure in its own blood count contradicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        changed = settle_cohort(cohort, arguments.dry_run)
        figures = sum(len(restatements) for restatements in changed.values())
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {figures} haemoglobins settled across {len(changed)} visits, "
              f"{len(patients)} patients")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
