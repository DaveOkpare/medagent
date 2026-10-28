"""Answer every header that summarises a panel as normal where the panel is nothing of the kind.

A header's lab highlights summarise a panel two ways. "Full Blood Count: within normal limits" is
what a clinician writes, and a red cell count of 4.16 against a band of 4.2-5.4 does not stop it
being true; `let_the_header_state_the_result_the_chart_holds` leaves all of those alone for that
reason, and so does this pass. Eight hundred and seventeen of them sit beside a panel with some
figure outside its band, and in most of them the figure is at the edge of it.

A hundred and seventy-four are not that. "Electrolytes and Renal Function: within normal limits"
sits beside a creatinine of 1277 micromoles per litre and an estimated filtration rate of 12;
"Full Blood Count: within normal limits" sits beside a haemoglobin of 5.9 grams per decilitre.
These are grades of derangement that no summary holds -- a haemoglobin under eight is transfused,
a filtration rate under thirty is stage four kidney disease -- and a reader meeting the header
cannot tell that the patient is in renal failure from the one line of the record that is meant to
tell them.

The record settles it twice over. A hundred and sixty-nine of the hundred and seventy-four notes
name the derangement themselves, in a visit whose header denies it; the remaining five are
outpatient notes written about something else entirely -- lightheadedness, renal colic, a faint --
whose panel is the only witness there is, and it says the same thing. So the panel is the chart
and the header is brought to it, in the shape the other six hundred and seventy-seven numeric
highlights of this corpus already use: the metric's own name and the value recorded beside it.
Nothing is invented and no figure moves, which leaves `let_the_highlight_quote_the_figure_the_panel_recorded`
holding each new line to the panel it was read from.

Where a visit drew the panel more than once, the draw furthest outside its band is the one stated.
A header summarises a stay, and the figure worth reporting of a stay is its extreme.

Usage:
    python src/sampling/let_a_normal_header_answer_to_the_panel_beneath_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
WHERE_RESULTS_GO = "lab_highlights"
# What a header says of a panel it is summarising rather than quoting.
AS_THE_PANEL_IS_SUMMARISED = "within normal limits"


class AGradeNoSummaryHolds(NamedTuple):
    """A figure of a grade no clinician summarises as normal.

    These are not reference ranges and nothing is flagged against them. A band says whether a
    figure is abnormal; these say whether a reader who was told the panel was normal has been
    misled. Only the five analytes that the corpus's own headers deny are listed, because a grade
    no header denies has nothing to put right.
    """

    measures: str
    read_in: Optional[str]
    under: Optional[float]
    over: Optional[float]
    because: str


THE_GRADES_A_SUMMARY_CANNOT_HOLD: Tuple[AGradeNoSummaryHolds, ...] = (
    AGradeNoSummaryHolds("hemoglobin", "g/dL", 8.0, None, "a haemoglobin that is transfused"),
    AGradeNoSummaryHolds("haemoglobin", "g/dL", 8.0, None, "a haemoglobin that is transfused"),
    AGradeNoSummaryHolds("creatinine", "umol/L", None, 200.0, "a creatinine of renal failure"),
    AGradeNoSummaryHolds("creatinine", "\u00b5mol/L", None, 200.0, "a creatinine of renal failure"),
    AGradeNoSummaryHolds("creatinine", "mg/dL", None, 2.3, "a creatinine of renal failure"),
    AGradeNoSummaryHolds("serum creatinine", "umol/L", None, 200.0, "a creatinine of renal failure"),
    AGradeNoSummaryHolds("serum creatinine", "mg/dL", None, 2.3, "a creatinine of renal failure"),
    AGradeNoSummaryHolds("estimated glomerular filtration rate", None, 30.0, None,
                         "a filtration rate of stage four kidney disease"),
    AGradeNoSummaryHolds("urea", "mmol/L", None, 20.0, "a urea of renal failure"),
    AGradeNoSummaryHolds("bicarbonate", "mmol/L", 15.0, None, "a bicarbonate of metabolic acidosis"),
)


class AsTheHeaderAnswers(NamedTuple):
    """One header this pass measured, and the panel of its own visit that answers it."""

    mrn: str
    at: int
    panel: str


# Every header measured as summarising a panel of a grade no summary holds. The roster is the
# footprint, so a later run reports what it put right rather than a zero earned by its own work.
AS_THE_HEADER_ANSWERS: Dict[str, Tuple[AsTheHeaderAnswers, ...]] = {
    "train": (
        AsTheHeaderAnswers("PT000005", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000007", 11, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000008", 13, "Full Blood Count"),
        AsTheHeaderAnswers("PT000012", 17, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000012", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000022", 7, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000022", 25, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000041", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000041", 15, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000041", 17, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000041", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000041", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000051", 24, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000051", 27, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000054", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000054", 26, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000061", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000061", 24, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000073", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000081", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000081", 3, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000092", 4, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000092", 8, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000093", 29, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000112", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000112", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000115", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000115", 15, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000117", 14, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000117", 24, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000134", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000134", 10, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000134", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000134", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000134", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000143", 15, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000146", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000146", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000146", 23, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000150", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000167", 28, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000168", 5, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000173", 27, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000174", 8, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000175", 23, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000182", 17, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000182", 26, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000183", 14, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000191", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000197", 21, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000209", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000209", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000223", 22, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000228", 8, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000228", 10, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000228", 14, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000231", 15, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000251", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000251", 14, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000251", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000255", 22, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000255", 24, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000255", 25, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000260", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000265", 10, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000265", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000265", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000268", 1, "Full Blood Count"),
        AsTheHeaderAnswers("PT000268", 5, "Full Blood Count"),
        AsTheHeaderAnswers("PT000268", 16, "Full Blood Count"),
        AsTheHeaderAnswers("PT000271", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000272", 6, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000272", 7, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000276", 10, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000276", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000295", 3, "Full Blood Count"),
        AsTheHeaderAnswers("PT000295", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000296", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000325", 5, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000325", 8, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000347", 4, "Full Blood Count"),
        AsTheHeaderAnswers("PT000403", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000420", 10, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000431", 17, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000450", 7, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000461", 6, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000466", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000470", 5, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000472", 11, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000475", 15, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 5, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 17, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 21, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 23, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000494", 24, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000538", 1, "Full Blood Count"),
        AsTheHeaderAnswers("PT000545", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000546", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000691", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000784", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000789", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000793", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000808", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000833", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000834", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000855", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000880", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000881", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000933", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000942", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT000992", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001057", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001060", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001063", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001065", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001095", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001095", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001110", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001136", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001150", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001207", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001229", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001242", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001277", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001312", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001316", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001322", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001342", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("PT001349", 1, "Electrolytes and Renal Function"),
    ),
    "eval": (
        AsTheHeaderAnswers("EV000008", 17, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000008", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000018", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000026", 6, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000056", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000060", 4, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000060", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000060", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000060", 22, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000061", 4, "Full Blood Count"),
        AsTheHeaderAnswers("EV000063", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000069", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000099", 12, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000099", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000099", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000099", 23, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000099", 24, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000099", 25, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000125", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000127", 23, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000130", 9, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000130", 14, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000130", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000130", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000160", 16, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000160", 25, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000171", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000171", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000178", 13, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000182", 8, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000185", 19, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000185", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000212", 18, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000215", 15, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000215", 20, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000218", 3, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000314", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000314", 3, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000417", 1, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000417", 2, "Electrolytes and Renal Function"),
        AsTheHeaderAnswers("EV000420", 1, "Full Blood Count"),
        AsTheHeaderAnswers("EV000474", 2, "Electrolytes and Renal Function"),
    ),
}


def the_grade_denied(metric: Dict[str, Any]) -> Optional[AGradeNoSummaryHolds]:
    """The grade a reading carries, or `None` when a summary can honestly hold it.

    Args:
        metric: One reading, as recorded.

    Returns:
        The grade the figure reaches.
    """
    named = str(metric.get("name") or "").strip().lower()
    written = str(metric.get("observed_value") or "")
    figure = reading(written)
    if figure is None:
        return None
    for grade in THE_GRADES_A_SUMMARY_CANNOT_HOLD:
        if named != grade.measures:
            continue
        if grade.read_in and grade.read_in.lower() not in written.lower():
            continue
        if grade.under is not None and figure < grade.under:
            return grade
        if grade.over is not None and figure > grade.over:
            return grade
    return None


def the_grade_reached(metric: Dict[str, Any], grade: AGradeNoSummaryHolds) -> float:
    """How far past its grade a reading is, as a multiple of the grade's own limit.

    A multiple rather than a difference, because the readings compared are not in one unit: a
    creatinine 1077 micromoles past its limit and a bicarbonate 9 millimoles short of its own are
    six times and two and a half times past them, and that is the comparison a reader makes.

    Args:
        metric: One reading, as recorded.
        grade: The grade the reading carries.

    Returns:
        The multiple, which is above one for every reading that reaches its grade.
    """
    figure = reading(metric.get("observed_value"))
    if grade.under is not None:
        return grade.under / figure if figure else float("inf")
    return figure / grade.over


def the_reading_a_summary_denies(event: Dict[str, Any], panel_name: str) -> Optional[Dict[str, Any]]:
    """The furthest-out reading of one visit's draws of a panel, or `None` when it holds none.

    Args:
        event: One visit, as recorded.
        panel_name: The panel the header summarises.

    Returns:
        The reading to state in the header's place.
    """
    denied: List[Tuple[float, Dict[str, Any]]] = []
    for panel in event.get("lab_results") or []:
        if str(panel.get("panel_name") or "").strip().lower() != panel_name.strip().lower():
            continue
        for metric in panel.get("metrics") or []:
            grade = the_grade_denied(metric)
            if grade is not None:
                denied.append((the_grade_reached(metric, grade), metric))
    if not denied:
        return None
    return max(denied, key=lambda reached: reached[0])[1]


def the_header_restated(panel_name: str, metric: Dict[str, Any]) -> str:
    """One header highlight, stating the reading its panel holds.

    Args:
        panel_name: The panel, as the header names it.
        metric: The reading to state.

    Returns:
        The highlight, e.g. `'Full Blood Count: Hemoglobin 5.9 g/dL'`.
    """
    return f"{panel_name}: {metric['name']} {metric['observed_value']}"


def the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with.

    Found rather than indexed: three hundred and ninety-four records number their visits with
    gaps, so the entry numbered twelve is not the twelfth.
    """
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_entry_at(timeline: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One entry of a record's timeline, found by the event index it numbers itself with."""
    return next((entry for entry in timeline if entry.get("event_index") == at), None)


def answered(entry: Dict[str, Any], event: Dict[str, Any], panel_name: str) -> Optional[str]:
    """Bring one timeline entry's header to the panel beneath it, in place.

    Args:
        entry: The timeline entry holding the header. Modified in place.
        event: The visit whose panels answer it.
        panel_name: The panel the header summarises.

    Returns:
        What the header now states, or `None` when nothing needed it.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_RESULTS_GO)
    if not highlights:
        return None
    summarised = f"{panel_name}: {AS_THE_PANEL_IS_SUMMARISED}"
    if summarised not in highlights:
        return None
    metric = the_reading_a_summary_denies(event, panel_name)
    if metric is None:
        return None
    grade = the_grade_denied(metric)
    restated = the_header_restated(panel_name, metric)
    entry["key_highlights"][WHERE_RESULTS_GO] = [restated if line == summarised else line
                                                 for line in highlights]
    return grade.because


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Answer one cohort's headers, counting the grade each one had denied."""
    seeds_file, chart_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in seeds}
    counts: Dict[str, int] = {}
    for row in AS_THE_HEADER_ANSWERS[cohort]:
        patient = by_record.get(row.mrn)
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if patient is None or event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        entry = the_entry_at(patient.get("expected_event_timeline") or [], row.at)
        if entry is None:
            msg = f"No timeline entry {row.at} of {row.mrn}"
            raise ValueError(msg)
        because = answered(entry, event, row.panel)
        if because:
            counts[because] = counts.get(because, 0) + 1
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return counts


def main() -> None:
    """Answer every header that summarises a panel of a grade no summary holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
