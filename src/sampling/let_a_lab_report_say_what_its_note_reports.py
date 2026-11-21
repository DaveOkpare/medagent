"""Let a lab report say what its note reports.

Three visits hold a lab report their own note contradicts or never filled, and in each the note says
which side is right.

- PT001152's first visit, a thunderclap headache, orders a `C-reactive Protein` panel that holds no
  result, while its objective reads "C-reactive protein 5 mg/L". The panel holds the figure, against the
  `0-5 mg/L` band the corpus writes for it, normal.
- PT000480's sixth visit, a femoral shaft fracture in a man with cirrhosis, holds a `Complete Blood Count`,
  a `Coagulation Profile` and a `Blood Type and Screen`, each an empty shell. The plan orders all three ("CBC, full
  coagulation profile (PT/INR, aPTT), liver function panel, type & screen") and the note quotes none of
  them; only the liver panel was resulted. An order with no result is the plan's, and a report with no
  results is not a report, so the three shells go and the liver panel stays. A blood count, a coagulation
  profile and a group are not invented for a man whose note never states one.
- PT000334's third visit, a dementia work-up, reports an HIV rapid test `Reactive`, flagged abnormal, and its
  timeline highlight says `Reactive`; the note's assessment says "HIV negative", its plan that every
  investigation "was within normal limits", and the whole argument -- reversible causes excluded -- stands
  on it. Nothing in the record gives her HIV (no registered condition, no antiretroviral in her orders),
  so the report is the side that moves: `Non-reactive`, flagged normal, and the highlight with it.

Each row is held by what it holds now, so a repaired report changes nothing the second time.

Usage:
    python src/sampling/let_a_lab_report_say_what_its_note_reports.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import (
    correct_each_record, rewritten_throughout, the_timeline_entry, tallied)

CRP_RECORD, CRP_EVENT = "PT001152", 1
CRP_PANEL = "C‑reactive Protein"
CRP_RESULT = {"name": "C-reactive protein (CRP)", "observed_value": "5 mg/L", "reference_range": "0-5 mg/L",
              "is_abnormal": False}
SHELLS_RECORD, SHELLS_EVENT = "PT000480", 6
HIV_RECORD, HIV_EVENT = "PT000334", 3
HIV_PANEL = "HIV Rapid Test"
HIV_WAS, HIV_NOW = "Reactive", "Non-reactive"
THE_HIGHLIGHT_WAS, THE_HIGHLIGHT_NOW = "HIV Rapid Test: Reactive", "HIV Rapid Test: Non-reactive"


def _visit_at(visits: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """The visit with an event index, or an empty one where the record has none."""
    return next((visit for visit in visits if visit["metadata"]["event_index"] == event_index),
                {"lab_results": []})


def the_crp_filled(visits: List[Dict[str, Any]]) -> int:
    """Give PT001152's empty C-reactive protein panel the figure its note quotes, in place."""
    panels = [panel for panel in _visit_at(visits, CRP_EVENT)["lab_results"]
              if panel.get("panel_name") == CRP_PANEL and not panel.get("metrics")]
    for panel in panels:
        panel["metrics"] = [dict(CRP_RESULT)]
    return len(panels)


def the_shells_removed(visits: List[Dict[str, Any]]) -> int:
    """Remove PT000480's panels that hold no result, in place."""
    visit = _visit_at(visits, SHELLS_EVENT)
    before = len(visit["lab_results"])
    visit["lab_results"][:] = [panel for panel in visit["lab_results"] if panel.get("metrics")]
    return before - len(visit["lab_results"])


def the_hiv_test_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> int:
    """Write PT000334's HIV rapid test as the negative its note reports, and its highlight, in place."""
    visit = _visit_at(visits, HIV_EVENT)
    changed = 0
    for panel in visit["lab_results"]:
        for metric in panel.get("metrics") or []:
            if panel.get("panel_name") == HIV_PANEL and metric.get("observed_value") == HIV_WAS:
                metric["observed_value"], metric["is_abnormal"] = HIV_NOW, False
                changed += 1
    entry = the_timeline_entry(patient, visit) if changed else None
    if entry:
        rewritten_throughout(entry, lambda passage: THE_HIGHLIGHT_NOW if passage == THE_HIGHLIGHT_WAS else passage)
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle the three reports of one record.

    Args:
        patient: The patient, whose timeline follows.
        visits: The patient's visits, corrected in place.

    Returns:
        How many reports changed, by reason.
    """
    mrn = patient.get("mrn_no")
    if mrn == CRP_RECORD:
        return tallied({"empty panels given the figure their note quotes": the_crp_filled(visits)})
    if mrn == SHELLS_RECORD:
        return tallied({"empty panels removed": the_shells_removed(visits)})
    if mrn == HIV_RECORD:
        return tallied({"HIV tests written as the note reports them": the_hiv_test_settled(patient, visits)})
    return {}


def main() -> None:
    """Let a lab report say what its note reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
