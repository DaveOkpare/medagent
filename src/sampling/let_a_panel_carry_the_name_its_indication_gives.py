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
and no result is not a panel that was run, so both are dropped.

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
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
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


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Name one cohort's nameless panels and drop the empty ones."""
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for events in chart.values():
        for event in events:
            for panel in event.get("lab_results") or []:
                what = named(panel)
                if what:
                    counts[what] = counts.get(what, 0) + 1
            dropped = the_panels_that_were_run(event)
            if dropped:
                counts["a nameless panel with no result at all"] = counts.get(
                    "a nameless panel with no result at all", 0) + dropped
    if not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Name every panel its own indication names, and drop the ones that are not panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
