"""Let three lab slips be repaired.

A review of the corpus found three result rows that disagree with themselves, each one a copy that kept
the wrong thing:

- EV000125's second visit (a diabetic ketoacidosis) reports a chloride of 6 mmol/L against a range of
  98-106, the bicarbonate written on the line above it. The patient's next two visits read 102 and 103
  mmol/L, and the nearest of them, 102, is what the line takes.
- EV000214's third visit, an infant's rotavirus gastroenteritis, writes creatinine in micromoles
  (35 and 99 umol/L) against a range in milligrams (0.3-0.6, which is 27-53 umol/L), so every draw is flagged
  abnormal, and its serial draws read 35, 35, 99, 99, 99, 99 while the note says "falling creatinine,
  indicating improving perfusion". The range is written in the unit of the figure, and the draws are read
  from the worst to the best, the way the note says it went; the eGFR beside each moves with its creatinine.
- PT001130's second visit writes its red cell count as `x10^12/L` against a range of `10^9/L`, the white count's
  unit, so the range is the one the first visit prints beside the same count: `4.5-5.9 x10^12/L`.

Each row is held by what it holds now, so a repaired row reports nothing and none can be applied twice.

Usage:
    python src/sampling/let_three_lab_slips_be_repaired.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHLORIDE_FROM_THE_NEXT_VISIT = "102 mmol/L"
INFANT_CREATININE_RANGE = "27-53 umol/L"
RANGE_IN_MILLIGRAMS = "0.3‑0.6 umol/L"
SICK_CREATININE, SICK_EGFR = "99 umol/L", "30 mL/min/1.73m2"
WELL_CREATININE, WELL_EGFR = "35 umol/L", "84 mL/min/1.73m2"
RED_CELL_RANGE_WRONG, RED_CELL_RANGE = "4.5-5.9 10⁹/L", "4.5-5.9 x10¹²/L"
EGFR_NAME = "Estimated Glomerular Filtration Rate"


def _visit(events: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """The visit a row names.

    Raises:
        ValueError: If the record has no such visit.
    """
    for event in events:
        if event["metadata"]["event_index"] == event_index:
            return event
    msg = f"No visit {event_index}"
    raise ValueError(msg)


def _metric(panel: Dict[str, Any], name: str) -> Dict[str, Any]:
    """One metric of a panel, by name, or an empty one where the panel has none."""
    return next((metric for metric in panel["metrics"] if metric["name"] == name), {})


def chloride_taken_from_the_next_visit(events: List[Dict[str, Any]]) -> int:
    """Replace a chloride that is the bicarbonate, in place.

    Args:
        events: EV000125's visits, corrected in place.

    Returns:
        How many results were changed.
    """
    changed = 0
    for panel in _visit(events, 2)["lab_results"]:
        chloride = _metric(panel, "Chloride")
        if chloride.get("observed_value") == "6 mmol/L":
            chloride["observed_value"], chloride["is_abnormal"] = CHLORIDE_FROM_THE_NEXT_VISIT, False
            changed += 1
    return changed


def _is_renal(panel: Dict[str, Any]) -> bool:
    return panel.get("panel_name") == "Electrolytes and Renal Function" and bool(_metric(panel, "Creatinine"))


def creatinine_read_in_its_own_unit_and_falling(events: List[Dict[str, Any]]) -> int:
    """Write the infant's creatinine range in micromoles and read the series from worst to best, in place.

    Args:
        events: EV000214's visits, corrected in place.

    Returns:
        How many panels were changed.
    """
    panels = [panel for panel in _visit(events, 3)["lab_results"] if _is_renal(panel)]
    changed = 0
    for panel in panels:
        creatinine = _metric(panel, "Creatinine")
        if creatinine["reference_range"] == RANGE_IN_MILLIGRAMS:
            creatinine["reference_range"] = INFANT_CREATININE_RANGE
            changed += 1
    if changed:
        _read_from_the_worst(panels)
    return changed


def _read_from_the_worst(panels: List[Dict[str, Any]]) -> None:
    """Give a series its creatinine and eGFR in descending order of severity, flags following the figures."""
    pairs = sorted(((_metric(p, "Creatinine")["observed_value"], _metric(p, EGFR_NAME)["observed_value"])
                    for p in panels), key=lambda pair: pair[0] != SICK_CREATININE)
    for panel, (creatinine, egfr) in zip(panels, pairs):
        _metric(panel, "Creatinine")["observed_value"] = creatinine
        _metric(panel, "Creatinine")["is_abnormal"] = creatinine == SICK_CREATININE
        _metric(panel, EGFR_NAME)["observed_value"] = egfr


def red_cell_range_in_its_own_unit(events: List[Dict[str, Any]]) -> int:
    """Write a red cell count's range in the unit its figure carries, in place.

    Args:
        events: PT001130's visits, corrected in place.

    Returns:
        How many ranges were changed.
    """
    changed = 0
    for panel in _visit(events, 2)["lab_results"]:
        metric = _metric(panel, "Red Blood Cell Count")
        if metric.get("reference_range") == RED_CELL_RANGE_WRONG:
            metric["reference_range"] = RED_CELL_RANGE
            changed += 1
    return changed


def _repair(file: str, mrn: str, repair: Any, dry_run: bool) -> int:
    """Run one repair against one record and write the file if it changed."""
    path = DATA_DIR / file
    charts = read(path)
    changed = repair(charts[mrn])
    if changed and not dry_run:
        write(path, charts)
    return changed


def main() -> None:
    """Repair the three slips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    dry = parser.parse_args().dry_run
    print(json.dumps({
        "chloride (EV000125)": _repair("emr_eval.json", "EV000125", chloride_taken_from_the_next_visit, dry),
        "infant creatinine panels (EV000214)": _repair(
            "emr_eval.json", "EV000214", creatinine_read_in_its_own_unit_and_falling, dry),
        "red cell ranges (PT001130)": _repair("emr.json", "PT001130", red_cell_range_in_its_own_unit, dry)}, indent=1))


if __name__ == "__main__":
    main()
