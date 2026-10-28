"""Name every panel its own indication names, and drop the ones that are not panels.

Eighteen panels in three visits carry no name at all: `panel_name` reads "None" or is empty.

Sixteen of them are EV000011's twelfth visit, a seventy-two hour admission that draws electrolytes
at nought, six, twelve, eighteen, twenty-four, thirty, thirty-six, forty-two, forty-eight and
seventy-two hours, a blood count on each of three days, an albumin on two, and an arterial gas on
arrival. The name is on the page: each indication reads "Electrolytes and Renal Function - 0 h",
"Full Blood Count - Day 1", "Arterial Blood Gas - Arrival". So each is split at its dash, the
panel takes the name and the indication keeps what it was always for -- when in the stay the
sample was drawn, which is what makes a serial panel's trend readable.

The other two hold no metrics either. PT000111's eighth visit already reports six arterial gases,
three blood counts and two C-reactive proteins, and PT000428's twentieth a liver function test and
a blood count; the nameless twelfth and first are empty shells beside them. A panel with no name
and no result is not a panel that was run, so both are dropped -- and PT000111's timeline
summarises that shell as "None: repeated through the stay", a highlight naming no test at all,
which goes with the panel it was about.

Usage:
    python src/sampling/let_a_panel_carry_the_name_its_indication_gives.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
WHERE_RESULTS_GO = "lab_highlights"
# A panel that says it has no name, in each of the ways the corpus says it.
IT_HAS_NO_NAME = re.compile(r"^\s*(?:none|null|)\s*$", re.I)
# An indication that opens with the panel's name and then says when it was drawn, parted by a dash.
A_NAME_THEN_WHEN = re.compile(r"^\s*(.+?)\s*[-‐‑‒–—]\s*(.+?)\s*$")


def has_no_name(panel: Dict[str, Any]) -> bool:
    """Whether a panel carries no name of its own."""
    return bool(IT_HAS_NO_NAME.match(str(panel.get("panel_name") or "")))


def the_name_and_when(indication: str) -> Optional[Tuple[str, str]]:
    """The panel name and the draw its indication names, where the indication names both.

    Args:
        indication: The indication as recorded, e.g. `'Full Blood Count - Day 1'`.

    Returns:
        The name and when it was drawn, or `None` where the indication names only one thing.
    """
    found = A_NAME_THEN_WHEN.match(indication)
    return (found.group(1), found.group(2)) if found else None


def named(panel: Dict[str, Any]) -> Optional[str]:
    """Give one panel the name its indication gives it, in place.

    Args:
        panel: One panel, rewritten in place.

    Returns:
        A short word for what was put right, or `None` when nothing needed it.
    """
    if not has_no_name(panel):
        return None
    read = the_name_and_when(str(panel.get("indication") or ""))
    if read is None:
        return None
    panel["panel_name"], panel["indication"] = read
    return "a panel named by its own indication"


def the_panels_that_were_run(event: Dict[str, Any]) -> int:
    """Drop one visit's nameless empty panels, in place.

    Args:
        event: One visit, whose lab results are rewritten in place.

    Returns:
        How many were dropped.
    """
    panels = event.get("lab_results")
    if not panels:
        return 0
    kept = [panel for panel in panels
            if not (has_no_name(panel) and not (panel.get("metrics") or []))]
    dropped = len(panels) - len(kept)
    panels[:] = kept
    return dropped


def the_highlights_that_name_a_test(entry: Dict[str, Any]) -> int:
    """Drop one timeline entry's highlights that name no test at all, in place.

    A highlight reads "<panel>: <what it showed>", so one reading "None: repeated through the
    stay" summarises nothing. PT000111's does, about the nameless empty panel this pass drops.

    Args:
        entry: One timeline entry, whose highlights are rewritten in place.

    Returns:
        How many were dropped.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_RESULTS_GO)
    if not highlights:
        return 0
    kept = [line for line in highlights
            if not has_no_name({"panel_name": line.split(":", 1)[0]})]
    dropped = len(highlights) - len(kept)
    entry["key_highlights"][WHERE_RESULTS_GO] = kept
    return dropped


def the_entry_at(timeline: Any, at: Any) -> Optional[Dict[str, Any]]:
    """One entry of a record's timeline, found by the event index it numbers itself with."""
    return next((entry for entry in timeline or [] if entry.get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Name one cohort's nameless panels and drop the empty ones."""
    seeds_file, chart_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in seeds}
    counts: Dict[str, int] = {}
    for mrn, events in chart.items():
        patient = by_record.get(mrn) or {}
        for event in events:
            for panel in event.get("lab_results") or []:
                what = named(panel)
                if what:
                    counts[what] = counts.get(what, 0) + 1
            dropped = the_panels_that_were_run(event)
            if dropped:
                counts["a nameless panel with no result at all"] = counts.get(
                    "a nameless panel with no result at all", 0) + dropped
            entry = the_entry_at(patient.get("expected_event_timeline"),
                                 (event.get("metadata") or {}).get("event_index"))
            orphaned = the_highlights_that_name_a_test(entry) if entry else 0
            if orphaned:
                counts["a highlight naming no test at all"] = counts.get(
                    "a highlight naming no test at all", 0) + orphaned
    if not dry_run:
        write(DATA_DIR / chart_file, chart)
        write(DATA_DIR / seeds_file, seeds)
    return counts


def main() -> None:
    """Name every panel its own indication names, and drop the ones that are not panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
