"""
Brings nine panel haemoglobins to the figure the rest of their visit reasons from.

Thirty-two visits record a haemoglobin in the panel that differs by four grams a decilitre or more
from the one their note states. The side that is wrong is not the same side every time, and the
patient's own series settles most of them: where a patient's notes and panels agree at their other
visits, the panel is the spine and the stray note is the outlier.

Nine go the other way, and each of them has the panel contradicting a claim the record makes twice.

**Severe anaemia named as a criterion.** Four severe-malaria visits list severe anaemia among the
WHO criteria that make the disease severe, and give the figure in the same breath -- "severe
anaemia (haemoglobin 4.5 g/dL)" -- beside deep pallor, jaundice and a parasite count. Their panels
read 9.6 to 13.7, two of them flagged normal, which leaves the diagnosis asserting a criterion its
own chart denies.

**A figure no body holds.** A seven-year-old's two malaria visits record 18.9 and 18.6 g/dL, above
an adult's upper limit and flagged abnormal for being so, while her notes describe pallor and read
8.8 and 9.6.

**Anaemia the assessment names.** A tuberculosis visit reads 10.0 g/dL in a note that calls it
anaemia against a panel of 14.1; a chronic kidney disease review reads 9.9 with pallor against 16.0;
and an intensive-care visit names "anaemia (Hb 5.6 g/dL)" in a record whose first visit recorded
4.8.

A blood count is not five independent measurements. The haematocrit is the haemoglobin over the
cell haemoglobin concentration, and the red cell count is the haematocrit over the cell volume, so
moving the haemoglobin alone leaves the count contradicting itself -- which is what
`semantic_checks.check_blood_count_consistency` says when it reads 4.5 g/dL beside a haematocrit of
29.2%. So the figure goes in and `draw_the_blood_count_from_its_parts` redraws the rest of the count
around it, inside the morphology class the count already reports, restating any note or timeline
highlight that quoted a figure it moved.

**Eight visits were measured and left to a pass of their own.** A bleeding peptic ulcer's five
visits, and three more like them, record 3 to 9 g/dL while the note reads "pale, tachycardic,
melena, haemoglobin 12.4 g/dL" and every plan says "transfuse if haemoglobin falls below 7 g/dL" --
a conditional that cannot sit above the value it gates. The note looks like the side to move until
the corpus is asked: `semantic_checks._bleed_presenting_normally` holds a coded bleed to arriving
with a low haemoglobin, so there the panel is right and the note and its threshold are what need
correcting, which is prose this pass does not touch.

Two of the child's other panels hold the same impossible 18.6 g/dL with no note to contradict them,
and are reported rather than moved: nothing in those visits says what she was.

Usage:
    python src/sampling/let_the_panel_record_the_haemoglobin_the_visit_describes.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.draw_the_blood_count_from_its_parts import (
    A_BLOOD_COUNT, the_lines_of, the_red_cells_redrawn)
from sampling.let_the_highlight_quote_the_figure_the_panel_recorded import (
    the_abnormality_recomputed)
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}

# The names the corpus gives one haemoglobin.
AS_HAEMOGLOBIN_IS_NAMED = ("Hemoglobin", "Haemoglobin")


class AsTheVisitDescribesIt(NamedTuple):
    """One visit, the haemoglobin its panel holds, and the one its note reasons from."""

    event_index: int
    was: str
    instead: str


AS_THE_VISIT_DESCRIBES_IT: Dict[str, Tuple[AsTheVisitDescribesIt, ...]] = {
    # Anaemia the assessment names in words, beside a panel that denies it.
    "PT000047": (AsTheVisitDescribesIt(5, "13.8 g/dL", "5.6 g/dL"),),
    "PT000483": (AsTheVisitDescribesIt(13, "16 g/dL", "9.9 g/dL"),),
    "PT001069": (AsTheVisitDescribesIt(1, "14.1 g/dL", "10.0 g/dL"),),
    # A seven-year-old with pallor, recorded above an adult's upper limit.
    "PT000292": (AsTheVisitDescribesIt(3, "18.9 g/dL", "8.8 g/dL"),
                 AsTheVisitDescribesIt(8, "18.6 g/dL", "9.6 g/dL")),
    # Severe anaemia listed among the WHO criteria for severe malaria.
    "PT001080": (AsTheVisitDescribesIt(1, "13.7 g/dL", "4.9 g/dL"),
                 AsTheVisitDescribesIt(2, "10 g/dL", "4.6 g/dL")),
    "PT001324": (AsTheVisitDescribesIt(1, "11.7 g/dL", "4.8 g/dL"),),
    "EV000143": (AsTheVisitDescribesIt(7, "9.6 g/dL", "4.5 g/dL"),),
}


def the_blood_counts_of(visit: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    """Every blood count panel this visit holds, with the position that seeds its draw.

    Args:
        visit: One encounter.

    Returns:
        Each blood count panel and its position among the visit's panels.
    """
    return [(position, panel) for position, panel in enumerate(visit.get("lab_results") or [])
            if A_BLOOD_COUNT.search(str(panel.get("panel_name") or ""))]


def the_count_redrawn(patient: Dict[str, Any], visit: Dict[str, Any],
                      reading: AsTheVisitDescribesIt) -> int:
    """Record the haemoglobin this visit describes and redraw the count around it.

    Args:
        patient: The biodata record, read so a timeline highlight can be restated.
        visit: The encounter, corrected in place.
        reading: The figure its panel holds and the one its note reasons from.

    Returns:
        How many counts were redrawn, or `0` if the panel already reads that way.

    Raises:
        ValueError: If no blood count in the visit reads either figure, so the visit in front of
            the pass is not the one this row describes.
    """
    redrawn = 0
    already = False
    for position, panel in the_blood_counts_of(visit):
        metrics = panel.get("metrics") or []
        stated = [metric for metric in metrics
                  if str(metric.get("name")) in AS_HAEMOGLOBIN_IS_NAMED]
        if any(str(metric.get("observed_value")) == reading.instead for metric in stated):
            already = True
        if not any(str(metric.get("observed_value")) == reading.was for metric in stated):
            continue
        for metric in stated:
            if str(metric.get("observed_value")) == reading.was:
                metric["observed_value"] = reading.instead
                the_abnormality_recomputed(metric)
        key = f"{patient['mrn_no']}:{reading.event_index}:{position}"
        restated = the_red_cells_redrawn(the_lines_of(metrics), key)
        for metric in metrics:
            the_abnormality_recomputed(metric)
        if restated:
            _restate_throughout(visit, restated)
            _restate_the_timeline(patient, visit, restated)
        redrawn += 1
    if redrawn or already:
        return redrawn
    msg = f"event {reading.event_index} holds no blood count reading {reading.was!r}"
    raise ValueError(msg)


def the_record_corrected(patient: Dict[str, Any], visits: List[Dict[str, Any]],
                         tally: Counter) -> int:
    """Correct one patient's blood counts.

    Args:
        patient: The biodata record, corrected in place where a highlight quotes a figure.
        visits: Their encounters, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many counts were redrawn.
    """
    corrected = 0
    for reading in AS_THE_VISIT_DESCRIBES_IT.get(patient["mrn_no"], ()):
        for visit in visits:
            if visit["metadata"]["event_index"] != reading.event_index:
                continue
            moved = the_count_redrawn(patient, visit, reading)
            if moved:
                tally["a blood count redrawn around the haemoglobin its visit describes"] += moved
            corrected += moved
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's blood counts.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    chart_file, patient_file = COHORT_FILES[cohort]
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    corrected = sum(the_record_corrected(patient, chart[patient["mrn_no"]], tally)
                    for patient in roster
                    if patient["mrn_no"] in AS_THE_VISIT_DESCRIBES_IT
                    and patient["mrn_no"] in chart)
    if corrected and not dry_run:
        write(DATA_DIR / chart_file, chart)
        write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Let every panel record the haemoglobin its visit describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
