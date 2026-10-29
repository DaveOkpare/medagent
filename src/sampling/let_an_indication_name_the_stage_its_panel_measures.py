"""
Makes a lab panel's indication name the kidney stage its own figures measure.

A chronic kidney disease stage is a band of the filtration rate, so a panel that states both is
checkable against itself. Seventy panel indications in the two charts name a stage. Fifty-one of
them report a filtration rate in the same panel, and thirty-five of those name a stage the rate
denies, across fourteen records. Thirty-two of the thirty-five say stage 3, beside rates of seven,
eight, nine, ten, eleven, twelve, nineteen, twenty, twenty-two, twenty-three, twenty-four and
twenty-five: the drift of one template rather than thirty-five readings. The other three are a
stage 4 beside a rate of twelve, twice, and a stage 5 beside a rate of sixteen.

Which side moved is not in doubt in any of the records. PT000034's chart says stage 5 thirty-eight
times, PT000316's says stage 4 thirty-nine times, PT000209's says stage 5 thirty times, and in
each the visit's own coded diagnosis, its assessment and its rate agree with the chart and only
the indication does not.

Nineteen indications name a stage with no rate in their own panel. Twelve of those sit at a visit
whose coded diagnosis names a stage, ten of them the same one. Of the two that differ, PT000034's
visit 6 is the same stage 3 template beside a visit coded stage 5, and PT000150's visit 4 is the
other way round: the indication says stage 5 chronic kidney disease on dialysis, the creatinine is
10.4 mg/dL, every other visit in the chart says stage 5 -- and the coded diagnosis reads "Stage 1
Chronic Kidney Disease on Dialysis", which is a contradiction in four words, because nobody on
dialysis has a stage 1 kidney. That one is corrected on the diagnosis, in the wording the same
chart's other visits use.

The seven indications whose panel holds no rate and whose visit codes no stage are left: there is
nothing in the row to read them against.

Usage:
    python src/sampling/let_an_indication_name_the_stage_its_panel_measures.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_kidneys_rate_govern_what_is_written_beside_it import the_stage_of

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
A_STAGE_WRITTEN = re.compile(r"stage[\s  ]*([1-5])([ab])?", re.I)
A_RATE_IS_NAMED = re.compile(r"gfr", re.I)
A_FIGURE_OPENS = re.compile(r"\s*(\d+(?:\.\d+)?)")

# What was measured, as the docstring sets it out. A re-run finds nothing.
INDICATIONS_NAMING_A_STAGE = 70
OF_THOSE_WITH_A_RATE_IN_THEIR_OWN_PANEL = 51
INDICATIONS_THE_RATE_DENIES = 35
PATIENTS_WHOSE_INDICATIONS_THE_RATE_DENIES = 14
OF_THOSE_CLAIMING_STAGE_3 = 32
INDICATIONS_THE_CODED_DIAGNOSIS_DENIES = 1
DIAGNOSES_THE_INDICATION_DENIES = 1
INDICATIONS_SETTLED = 36
# Left, because the row holds nothing to read them against.
INDICATIONS_WITH_NEITHER_A_RATE_NOR_A_CODED_STAGE = 7


class AsTheDialysisSays(NamedTuple):
    """One coded diagnosis whose stage its own visit denies."""

    mrn: str
    index: int
    was: str
    instead: str
    reason: str


AS_THE_DIALYSIS_SAYS: Tuple[AsTheDialysisSays, ...] = (
    AsTheDialysisSays(
        "PT000150", 4,
        "Stage 1 Chronic Kidney Disease on Dialysis",
        "Stage 5 Chronic Kidney Disease on Dialysis",
        "a creatinine of 10.4 mg/dL, dialysis dependence coded beside it, and every other visit"
        " in the chart reading stage 5"),
)


def the_rate_a_panel_reports(panel: Dict[str, Any]) -> Optional[float]:
    """The filtration rate one panel measured, where it measured one.

    Args:
        panel: The lab panel.

    Returns:
        The rate, or `None` where the panel reports none.
    """
    for metric in panel.get("metrics") or []:
        if not A_RATE_IS_NAMED.search(str(metric.get("name") or "")):
            continue
        found = A_FIGURE_OPENS.match(str(metric.get("observed_value") or ""))
        if found:
            return float(found.group(1))
    return None


def the_stage_a_visit_codes(visit: Dict[str, Any]) -> Optional[int]:
    """The kidney stage one visit's own coded diagnoses name, where they name one.

    Args:
        visit: The encounter.

    Returns:
        The stage, or `None` where no diagnosis names one.
    """
    for found in ((visit.get("metadata") or {}).get("diagnoses") or []):
        said = A_STAGE_WRITTEN.search(str(found.get("name") or ""))
        if said:
            return int(said.group(1))
    return None


def the_stage_the_row_gives(panel: Dict[str, Any], visit: Dict[str, Any]) -> Optional[int]:
    """The stage one panel's own row supports: its rate first, else its visit's coded diagnosis.

    Args:
        panel: The lab panel.
        visit: The encounter it belongs to.

    Returns:
        The stage, or `None` where the row holds nothing to read.
    """
    rate = the_rate_a_panel_reports(panel)
    return the_stage_of(rate) if rate is not None else the_stage_a_visit_codes(visit)


def the_indication_settled(panel: Dict[str, Any], visit: Dict[str, Any]) -> bool:
    """Give one panel's indication the stage its own row supports, in place.

    A stage that changes loses any sub-band letter with it, because a 3b and a 4 are different
    bands and the letter belongs to the one it was written for.

    Args:
        panel: The lab panel, corrected in place.
        visit: The encounter it belongs to.

    Returns:
        Whether the indication changed.
    """
    written = str(panel.get("indication") or "")
    said = A_STAGE_WRITTEN.search(written)
    if said is None:
        return False
    supported = the_stage_the_row_gives(panel, visit)
    if supported is None or supported == int(said.group(1)):
        return False
    panel["indication"] = written[:said.start()] + f"stage {supported}" + written[said.end():]
    return True


def the_diagnosis_settled(visit: Dict[str, Any], row: AsTheDialysisSays) -> bool:
    """Give one coded diagnosis the stage its own visit measures, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the diagnosis changed.
    """
    changed = False
    for found in ((visit.get("metadata") or {}).get("diagnoses") or []):
        if str(found.get("name") or "") == row.was:
            found["name"] = row.instead
            changed = True
    return changed


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_chart_settled(mrn: str, events: Any) -> Dict[str, int]:
    """Settle one chart's indications and the one diagnosis a dialysis denies, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many indications and how many diagnoses moved.

    Raises:
        ValueError: If a hand-written row names a visit the chart no longer holds.
    """
    counted = {"indications": 0, "diagnoses": 0}
    # The diagnoses first: one indication is read against its visit's coded stage, and on the one
    # visit where that code is the drifted half it has to be right before the indication reads it.
    for row in AS_THE_DIALYSIS_SAYS:
        if row.mrn != mrn:
            continue
        visit = the_visit_at(events, row.index)
        if visit is None:
            msg = f"{row.mrn} holds no visit {row.index}"
            raise ValueError(msg)
        counted["diagnoses"] += the_diagnosis_settled(visit, row)
    for visit in events or []:
        for panel in visit.get("lab_results") or []:
            counted["indications"] += the_indication_settled(panel, visit)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's indications against the stage each panel's own row supports."""
    name = CHART_FILES[cohort]
    charts = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    counted = {"indications naming the stage their own panel measures": 0,
               "coded diagnoses whose stage their own visit denied": 0}
    for mrn, events in charts.items():
        settled = the_chart_settled(mrn, events)
        counted["indications naming the stage their own panel measures"] += settled["indications"]
        counted["coded diagnoses whose stage their own visit denied"] += settled["diagnoses"]
    if not dry_run:
        write(DATA_DIR / name, charts)
    return counted


def main() -> None:
    """Let an indication name the stage its own panel measures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
