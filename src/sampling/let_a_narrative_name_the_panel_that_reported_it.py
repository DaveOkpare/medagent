"""Let a narrative name the panel that reported the figure it quotes.

A full blood count counts cells. PT000838's day-1 line reads "Full blood count showed impaired
renal function (creatinine 409 µmol/L)", and the panel that reports that creatinine is the
visit's own Admission Screen, drawn the same day -- the only panel it has on day 1, carrying a
haemoglobin, a white cell count, a sodium, a potassium, that creatinine and a glucose together.

It is the only one of its kind. Asking which narratives name a blood count or a renal panel and
then report a result that panel does not measure -- with the reporting verb between the two, so a
list of panels ordered is not read as an attribution -- reports two passages, and PT000974's is
correct: "Daily monitoring of electrolytes, renal function and full blood count showed stable
renal parameters (creatinine 379-532 µmol/L)" names the renal panel as part of its own subject.

The figure is not touched. It is the record's in two places, the Admission Screen on day 1 and
the Full Blood Count on day 3, and nothing in the visit contradicts it; what was wrong was only
the panel the sentence credited it to.

Usage:
    python src/sampling/let_a_narrative_name_the_panel_that_reported_it.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"


class AsAPanelIsNamed(NamedTuple):
    """One narrative sentence crediting a result to a panel that does not report it."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_A_PANEL_IS_NAMED: Dict[str, Tuple[AsAPanelIsNamed, ...]] = {
    "train": (
        AsAPanelIsNamed(
            "PT000838", 1, "hospital_course_narrative",
            "Full blood count showed impaired renal function"
            f" (creatinine{BETWEEN_A_FIGURE_AND_ITS_UNIT}409{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
            "\u00b5mol/L).",
            "The admission screen showed impaired renal function"
            f" (creatinine{BETWEEN_A_FIGURE_AND_ITS_UNIT}409{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
            "\u00b5mol/L)."),
    ),
    "eval": (),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def named_as_the_panels_read(event: Dict[str, Any], row: AsAPanelIsNamed) -> int:
    """Name the panel that reported the figure, in place.

    Returns:
        How many sentences moved, which is nought once the narrative has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> int:
    """Name the panel in every sentence one cohort's roster holds.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    named = 0
    for row in AS_A_PANEL_IS_NAMED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        named += named_as_the_panels_read(event, row)
    if named:
        corpus_files.write(path, charts)
    return named


def main() -> Dict[str, int]:
    """Name the panel in every sentence the roster holds.

    Returns:
        How many moved in each cohort, empty where none did.
    """
    return {cohort: named for cohort in CHART_FILES if (named := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
