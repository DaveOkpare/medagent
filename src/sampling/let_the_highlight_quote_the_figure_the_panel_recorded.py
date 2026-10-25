"""Settle every figure a header highlight quotes against the panel and the note beside it.

A lab highlight names a measurement and gives its value: "Full Blood Count: Hemoglobin 4.1 g/dL",
"Fasting Lipid Profile: Total cholesterol 6.4 mmol/L, HDL cholesterol 0.4 mmol/L". Fifteen hundred
of those figures are not the figure the panel beside them holds. Some are a rounding apart -- a
white count of 12.1 against the chart's 12.0 -- and some are a different result altogether: a
haemoglobin of 4.1 against 4.7, a white count of 23.3 against 8.9.

Every metric a panel records carries its own `name`, and a highlight writes that name before the
value, so there is nothing to guess: the label picks the metric. What the label cannot settle is
which of the two figures is right, and for that there is a third witness -- the note, which quotes
its own results in prose.

  * Where the note quotes the panel's figure, or quotes neither, the panel is the chart and the
    highlight is brought to it. The whole recorded value is used, so a drifted unit and a
    parenthetical come right with the number: "White cells 4,048 cells/uL (neutrophils)" becomes
    the panel's "5,048 cells/uL (neutrophils)".
  * Where the note quotes the highlight's figure and not the panel's, two witnesses stand against
    one and the panel is the line that moves. `is_abnormal` is recomputed against the range beside
    it, because a corrected figure can cross it. A random glucose charted at 42.1 mmol/L, which
    nobody survives untreated, is charted so against a note and a header that both say 24.6.
  * Two figures are never moved this way. A haemoglobin is what the red-cell lines of its own
    blood count are arithmetic on -- the haematocrit is the haemoglobin over the mean cell
    haemoglobin concentration -- so moving it alone leaves a panel that cannot have come off one
    sample. And a mean cell volume outside the blood count is a copy of one that
    `let_one_sample_give_one_cell_volume` holds to the count that measured it; correcting it here
    from the prose would only set the two passes against each other. For both, the highlight
    follows the panel instead.

Four things are left alone. A highlight whose label matches no metric of that panel is not quoting
one. The summaries ("within normal limits") belong to
`let_the_header_state_the_result_the_chart_holds`. A panel run several times in one admission has
no single figure to be brought to, and the figure the highlight gives is usually the one worth
reporting -- the nadir haemoglobin, the peak transaminase, the white count on arrival -- so taking
any one draw in its place would overwrite the summary with an arbitrary day of the stay. And a
highlight whose value is the opening of a longer recorded value, as "Stool microscopy Occasional
WBCs" is of "Occasional WBCs, no blood or parasites", is quoting the panel correctly as far as it
goes.

Usage:
    python src/sampling/let_the_highlight_quote_the_figure_the_panel_recorded.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.clinical_text import folded
from data.corpus_files import write
from data.lab_values import outside_range, reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# How a highlight separates the measurements it lists. A comma with no space after it is a thousands
# separator, so "HBV DNA 1,800 IU/mL" stays one item.
BETWEEN_MEASUREMENTS = ", "
# The leading figure of a recorded value and whatever unit follows it, which is what the note would
# quote. The unit has to be quoted too: a bare "7" appears in almost any note by accident, while
# "7 x10^9/L" is a platelet count and nothing else.
THE_FIGURE_AND_UNIT_OF = re.compile(r"^[<>≤≥]?\s*(-?[\d,]+(?:\.\d+)?)\s*([^\s(,;]*)")
_GAP = r"[\s\u202f\u00a0]*"
# How far before a figure its own label may sit, for a value with no unit to quote -- "protein 2+".
A_LABEL_SITS_WITHIN = 40
# What this pass corrects, as against what it reports having left alone.
A_HIGHLIGHT_CORRECTED = "a highlight quoting a figure its own panel does not hold"
A_PANEL_CORRECTED = "a panel figure the note and the header both contradict"
# Metrics this pass must not move. A haemoglobin is what the rest of its own panel is calculated
# from, so it cannot go alone; and a cell volume outside the blood count is a copy of one, which
# `let_one_sample_give_one_cell_volume` holds to the count that measured it.
A_FIGURE_ANOTHER_PASS_HOLDS = {
    ("Full Blood Count", "hemoglobin"),
    ("Iron Studies", "mcv"),
    ("Liver Function Tests", "mcv"),
}
# A urea is held to the creatinine printed beside it by
# `let_the_urea_follow_the_creatinine_beside_it`, whatever panel reports it, so it is never moved
# here to match a note. In two records a bicarbonate of 10 and a BUN copied from another patient's
# panel read as the note backing the old figure, and pulled a stage 5 urea back to normal.
A_UREA_ANOTHER_PASS_HOLDS = re.compile(r"\burea\b|\bbun\b", re.I)


def the_values_by_name(encounter: Dict[str, Any]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Every named metric of one encounter, keyed by panel name and folded metric name.

    Args:
        encounter: One EMR event.

    Returns:
        `(panel name, folded metric name)` to the metrics recorded under it.
    """
    recorded: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for panel in encounter.get("lab_results") or ():
        name = (panel.get("panel_name") or "").strip()
        for metric in panel.get("metrics") or ():
            labelled = folded(metric.get("name") or "")
            if labelled:
                recorded.setdefault((name, labelled), []).append(metric)
    return recorded


def the_metric_the_label_names(panel: str, item: str,
                              recorded: Dict[Tuple[str, str], List[Dict[str, Any]]]
                              ) -> Optional[str]:
    """The folded metric name this highlight item opens with, or `None` if it opens with none.

    The longest match wins, so "Direct Bilirubin" is not read as "Bilirubin".

    Args:
        panel: The panel the highlight names.
        item: One measurement of the highlight, label and value together.
        recorded: What the encounter recorded, from `the_values_by_name`.

    Returns:
        The folded metric name, or `None`.
    """
    folded_item = folded(item)
    longest: Optional[str] = None
    for named_panel, labelled in recorded:
        if named_panel != panel or not folded_item.startswith(labelled):
            continue
        if longest is None or len(labelled) > len(longest):
            longest = labelled
    return longest


def the_value_as_written(item: str, labelled: str) -> Optional[str]:
    """The part of a highlight item that follows its label, or `None` if the label does not end.

    Args:
        item: One measurement of the highlight.
        labelled: The folded metric name the item opens with.

    Returns:
        The value as the highlight writes it, or `None`.
    """
    words = item.split()
    for cut in range(1, len(words) + 1):
        if folded(" ".join(words[:cut])) == labelled:
            return " ".join(words[cut:])
    return None


def they_are_the_same_reading(written: str, stored: str) -> bool:
    """Whether two recorded values differ only in how the number is written.

    "6.0 mmol/L" and "6 mmol/L" are one result, and so are "1860 pg/mL" and "1,860 pg/mL"; moving
    the chart to match a header's punctuation is not a correction.

    Args:
        written: The value as the highlight writes it.
        stored: The value the panel recorded.

    Returns:
        Whether they are the same reading in the same unit.
    """
    pair = [THE_FIGURE_AND_UNIT_OF.match(value.strip()) for value in (written, stored)]
    if not all(pair):
        return False
    if folded(pair[0].group(2)) != folded(pair[1].group(2)):
        return False
    figures = [reading(found.group(1)) for found in pair]
    return None not in figures and figures[0] == figures[1]


def the_note_quotes(prose: str, value: Optional[str], labelled: str) -> bool:
    """Whether the note quotes this recorded value, with the unit or the label that identifies it.

    A figure on its own is not a quotation: single digits and round numbers turn up in any note by
    coincidence, so the note has to give the unit beside the figure, or the metric's own name close
    enough in front of it to be reading from that line.

    Args:
        prose: Every note field of the encounter, run together.
        value: A recorded value, e.g. `'4.7 g/dL'` or `'2+'`.
        labelled: The folded metric name, for a value with no unit to quote.

    Returns:
        Whether the note quotes it.
    """
    found = THE_FIGURE_AND_UNIT_OF.match((value or "").strip())
    if not found:
        return False
    figure, unit = found.group(1), found.group(2)
    written = rf"(?<![\d.]){re.escape(figure)}(?![\d])"
    if unit:
        spaced = _GAP.join(re.escape(part) for part in unit.split())
        return re.search(rf"{written}{_GAP}{spaced}", prose, re.IGNORECASE) is not None
    word = labelled.split()[-1] if labelled else ""
    if not word:
        return False
    return re.search(rf"{re.escape(word)}.{{0,{A_LABEL_SITS_WITHIN}}}?{written}",
                     prose, re.IGNORECASE) is not None


def the_abnormality_recomputed(metric: Dict[str, Any]) -> None:
    """Set `is_abnormal` from the metric's own value and range, where the two can be compared."""
    beyond = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if beyond is not None:
        metric["is_abnormal"] = beyond


def the_panel_corrected(metrics: List[Dict[str, Any]], instead: str, tally: Counter) -> int:
    """Write the agreed figure into every run of one metric in this encounter.

    Args:
        metrics: The metric as recorded, one entry per run of its panel.
        instead: The value the note and the highlight agree on.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many metrics changed.
    """
    changed = 0
    for metric in metrics:
        if metric.get("observed_value") == instead:
            continue
        metric["observed_value"] = instead
        the_abnormality_recomputed(metric)
        tally[A_PANEL_CORRECTED] += 1
        changed += 1
    return changed


def _the_item_rewritten(item: str, written: str, instead: str) -> str:
    """`item` with the value part replaced, keeping the label exactly as it was written."""
    return f"{item[:len(item) - len(written)].rstrip()} {instead}".strip()


def the_item_settled(panel: str, item: str, recorded: Dict[Tuple[str, str], List[Dict[str, Any]]],
                     prose: str, tally: Counter) -> str:
    """One highlight item settled against the panel beside it and the note around it.

    Args:
        panel: The panel the highlight names.
        item: One measurement of the highlight.
        recorded: What the encounter recorded.
        prose: Every note field of the encounter, run together.
        tally: Counter of what was corrected or left alone, updated in place.

    Returns:
        The item, corrected where the panel settles it; the panel is corrected in place instead
        where the note sides with the item.
    """
    labelled = the_metric_the_label_names(panel, item, recorded)
    if labelled is None:
        return item
    metrics = recorded[(panel, labelled)]
    charted = {metric.get("observed_value") for metric in metrics}
    written = the_value_as_written(item, labelled)
    if written is None:
        return item
    if len(charted) > 1:
        tally["a metric the encounter answered more than one way, left alone"] += 1
        return item
    stored = next(iter(charted))
    if not stored or written.strip() == stored.strip():
        return item
    if they_are_the_same_reading(written, stored):
        return item
    if stored.strip().startswith(written.strip()):
        tally["a highlight giving the opening of a longer recorded value, left alone"] += 1
        return item
    backs_the_item = the_note_quotes(prose, written, labelled)
    if backs_the_item and the_note_quotes(prose, stored, labelled):
        tally["a note quoting both figures, left alone"] += 1
        return item
    if backs_the_item and (panel, labelled) not in A_FIGURE_ANOTHER_PASS_HOLDS \
            and not A_UREA_ANOTHER_PASS_HOLDS.search(labelled):
        the_panel_corrected(metrics, written.strip(), tally)
        return item
    rewritten = _the_item_rewritten(item, written, stored)
    if rewritten != item:
        tally[A_HIGHLIGHT_CORRECTED] += 1
    return rewritten


def the_highlight_settled(highlight: str, recorded: Dict[Tuple[str, str], List[Dict[str, Any]]],
                          prose: str, tally: Counter) -> str:
    """One lab highlight with every quoted figure settled.

    Args:
        highlight: The highlight as stored, in "Panel: measurements" form.
        recorded: What the encounter recorded.
        prose: Every note field of the encounter, run together.
        tally: Counter of what was corrected, updated in place.

    Returns:
        The highlight, corrected.
    """
    if ":" not in highlight:
        return highlight
    panel, measurements = highlight.split(":", 1)
    named = panel.strip()
    settled = [the_item_settled(named, item.strip(), recorded, prose, tally)
               for item in measurements.split(BETWEEN_MEASUREMENTS)]
    return f"{named}: {BETWEEN_MEASUREMENTS.join(settled)}"


def the_prose_of(encounter: Dict[str, Any]) -> str:
    """Every note field of one encounter, run together for searching."""
    note = (encounter.get("note") or {}).get("note") or {}
    return " ".join(written for written in note.values() if isinstance(written, str))


def _the_encounter_at(encounters: List[Dict[str, Any]], event_index: Optional[int]
                      ) -> Optional[Dict[str, Any]]:
    """The encounter a timeline entry refers to, or `None` where the record holds no such event.

    The visit is found by the number it carries rather than by counting into the list. Three
    hundred and ninety-four records number their visits with gaps in them -- a record running
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 17 -- and counting fourteen places into that list
    arrives at visit 17, so a highlight was read against a visit three admissions later than its
    own, or against nothing at all where the number ran past the end.
    """
    if not event_index:
        return None
    return next((encounter for encounter in encounters
                 if (encounter.get("metadata") or {}).get("event_index") == event_index), None)


def the_highlights_settled(patients: List[Dict[str, Any]], emr: Dict[str, Any],
                           tally: Counter) -> int:
    """Settle every quoted figure in one cohort, in the headers and in the panels.

    Args:
        patients: The cohort's patients, corrected in place.
        emr: The cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many highlights and panel figures changed.
    """
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        for entry in patient.get("expected_event_timeline") or ():
            highlights = (entry.get("key_highlights") or {}).get("lab_highlights")
            encounter = _the_encounter_at(encounters, entry.get("event_index"))
            if not highlights or encounter is None:
                continue
            recorded = the_values_by_name(encounter)
            prose = the_prose_of(encounter)
            for position, highlight in enumerate(highlights):
                settled = the_highlight_settled(highlight, recorded, prose, tally)
                if settled != highlight:
                    highlights[position] = settled
    return tally[A_HIGHLIGHT_CORRECTED] + tally[A_PANEL_CORRECTED]


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path = DATA_DIR / patient_file
    emr_path = DATA_DIR / emr_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    corrected = the_highlights_settled(patients, emr, tally)
    if corrected and not dry_run:
        write(patient_path, patients)
        write(emr_path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} figures settled")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
