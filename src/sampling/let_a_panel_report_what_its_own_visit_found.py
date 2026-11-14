"""Let a panel report what its own visit found, and hold only the panels that visit drew.

Two faults a reader only sees once the lab panels are in view, one on each side of a panel.

EV000209's visit 14 reports a stool microscopy of "No abnormal findings". Its own assessment reads
"the presentation is consistent with mild amoebiasis; the history of sub-acute bloody diarrhoea and
the stool microscopy showing Entamoeba histolytica", and the visit is coded and treated as
amoebiasis. So the record argues from a result the panel denies, and what the panel should read is
what the corpus writes for that finding in fourteen other panels: trophozoites with red cells.
The flag goes with it, because a result naming an organism is not a normal one.

PT000458's visit 14 is a mixed dyslipidaemia review that carries two panels belonging to visit 11,
which is this record's nephrotic syndrome. Visit 11 holds a urine protein-creatinine ratio of
480 mg/mmol and a "Serum Albumin and Lipids" of albumin 18 g/L with a total cholesterol of
9.2 mmol/L; visit 14 holds the same albumin and cholesterol byte for byte, and a panel titled
"Urine Albumin-Creatinine Ratio" whose single metric is still called ACR while its value reads
"PCR 480 mg/mmol" -- the title changed and the figure did not.

Visit 14's own panels refute both copies: its liver function tests put the albumin at 40 g/L and
its fasting lipid profile puts the total cholesterol at 5.9 mmol/L, so the visit states two albumins
and two cholesterols that differ by a factor its own diagnosis cannot explain. Nothing is lost by
dropping the copies, because visit 11 holds the originals, which is why these are removed rather
than rewritten.

Usage:
    python src/sampling/let_a_panel_report_what_its_own_visit_found.py
"""

import json
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files
from data.corpus_files import read
from data.lab_values import outside_range

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
WHERE_THE_FLAG_IS = "is_abnormal"
WHERE_THE_RANGE_IS = "reference_range"
WHERE_THE_PANELS_ARE = "lab_results"
WHERE_THE_PANEL_IS_NAMED = "panel_name"


class AsTheResultReads(NamedTuple):
    """One reading its own visit's diagnosis denies, and the one that visit found."""

    mrn: str
    at: int
    measures: str
    was: str
    instead: str


class AsThePanelBelongsElsewhere(NamedTuple):
    """One panel a visit carries that belongs to another visit of the same record.

    `drawn_as` is the original, named as the visit that drew it names it: a copy may have been
    retitled on the way, which is how the protein-creatinine ratio arrived as an albumin one, so
    the original is stated rather than matched.
    """

    mrn: str
    at: int
    panel: str
    holds: Tuple[Tuple[str, str], ...]
    drawn_at: int
    drawn_as: Tuple[str, Tuple[Tuple[str, str], ...]]


AS_THE_RESULT_READS: Dict[str, Tuple[AsTheResultReads, ...]] = {
    "train": (),
    "eval": (
        AsTheResultReads("EV000209", 14, "Stool microscopy", "No abnormal findings",
                         "Entamoeba histolytica trophozoites with RBCs seen"),
    ),
}

AS_THE_PANEL_BELONGS_ELSEWHERE: Dict[str, Tuple[AsThePanelBelongsElsewhere, ...]] = {
    "train": (
        AsThePanelBelongsElsewhere(
            "PT000458", 14, "Urine Albumin-Creatinine Ratio", (("ACR", "PCR 480 mg/mmol"),), 11,
            ("Urine Protein-Creatinine Ratio", (("PCR", "480 mg/mmol"),))),
        AsThePanelBelongsElsewhere(
            "PT000458", 14, "Serum Albumin and Lipids",
            (("Albumin", "18 g/L"), ("Total cholesterol", "9.2 mmol/L")), 11,
            ("Serum Albumin and Lipids",
             (("Albumin", "18 g/L"), ("Total cholesterol", "9.2 mmol/L")))),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of one record whose own event index is `at`."""
    return next((event for event in events or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def what_a_panel_holds(panel: Dict[str, Any]) -> Tuple[Tuple[str, str], ...]:
    """One panel's metrics as name and written value, in the order it states them."""
    return tuple((str(metric.get("name") or ""), str(metric.get(WHERE_THE_VALUE_IS) or ""))
                 for metric in panel.get("metrics") or ())


def reported(event: Dict[str, Any], row: AsTheResultReads) -> int:
    """Write one reading to what its own visit found, in place.

    Args:
        event: The visit whose panel is corrected in place.
        row: The analyte and the two readings.

    Returns:
        How many metrics moved, which is nought once the visit has settled.
    """
    moved = 0
    for panel in event.get(WHERE_THE_PANELS_ARE) or []:
        for metric in panel.get("metrics") or []:
            if str(metric.get("name") or "") != row.measures:
                continue
            if str(metric.get(WHERE_THE_VALUE_IS) or "") != row.was:
                continue
            metric[WHERE_THE_VALUE_IS] = row.instead
            flagged = outside_range(row.instead, metric.get(WHERE_THE_RANGE_IS))
            metric[WHERE_THE_FLAG_IS] = True if flagged is None else flagged
            moved += 1
    return moved


def withdrawn(event: Dict[str, Any], row: AsThePanelBelongsElsewhere) -> int:
    """Take one panel out of the visit it does not belong to, in place.

    The panel is matched by its title and by every figure it holds, so a panel of the same name
    that the visit really did draw is left where it is.

    Args:
        event: The visit whose panels are corrected in place.
        row: The panel and what it holds.

    Returns:
        How many panels were taken out, which is nought once the visit has settled.
    """
    held = event.get(WHERE_THE_PANELS_ARE) or []
    keeping = [panel for panel in held
               if not (str(panel.get(WHERE_THE_PANEL_IS_NAMED) or "") == row.panel
                       and what_a_panel_holds(panel) == row.holds)]
    event[WHERE_THE_PANELS_ARE] = keeping
    return len(held) - len(keeping)


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle every panel one cohort's rosters name.

    Raises:
        ValueError: If a measured visit is no longer in the chart, or a withdrawn panel's
            original is no longer at the visit that drew it.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for row in AS_THE_RESULT_READS[cohort]:
        event = the_visit_at(charts.get(row.mrn), row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if reported(event, row):
            counted["a reading its own visit denies"] = counted.get(
                "a reading its own visit denies", 0) + 1
    for row in AS_THE_PANEL_BELONGS_ELSEWHERE[cohort]:
        event = the_visit_at(charts.get(row.mrn), row.at)
        drawn = the_visit_at(charts.get(row.mrn), row.drawn_at)
        if event is None or drawn is None:
            msg = f"No visit {row.at} or {row.drawn_at} of {row.mrn}"
            raise ValueError(msg)
        titled, figures = row.drawn_as
        if not any(str(panel.get(WHERE_THE_PANEL_IS_NAMED) or "") == titled
                   and what_a_panel_holds(panel) == figures
                   for panel in drawn.get(WHERE_THE_PANELS_ARE) or []):
            msg = (f"{row.mrn} visit {row.drawn_at} no longer holds the panel visit {row.at} "
                   f"copied, so dropping the copy would lose it")
            raise ValueError(msg)
        if withdrawn(event, row):
            counted["a panel belonging to another visit"] = counted.get(
                "a panel belonging to another visit", 0) + 1
    if counted:
        corpus_files.write(path, charts)
    return counted


def main() -> Dict[str, Dict[str, int]]:
    """Settle every panel the rosters name.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: counted for cohort in CHART_FILES if (counted := _cohort(cohort))}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
