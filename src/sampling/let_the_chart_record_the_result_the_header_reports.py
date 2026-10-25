"""Write into the chart the results its own header already reports.

Two thousand two hundred and ninety-seven lab highlights state a result for a test their encounter
holds no panel for. `let_the_header_name_the_panel_the_chart_ran` left them alone deliberately: a
finding is worth more than a tidy header, and the alternative on offer then was to delete it.

For nine hundred and thirty-two of them there is a third answer. The header states the result in
full -- "HIV Rapid Test: Non-reactive", "C-Reactive Protein: CRP 82 mg/L", "Cerebrospinal Fluid
Analysis: Appearance Purulent, White cells 5,800 cells/uL, Protein 3.8 g/L, Glucose 0.5 mmol/L,
Gram stain Gram-positive diplococci" -- and the corpus holds that same panel in other records, so
what each line is called, what specimen it is drawn from and what range it is judged against are
all already decided. Nothing is invented: the values come from the header, and everything around
them from the way the rest of the corpus writes that panel. `is_abnormal` is then computed from the
two.

A panel is only written when every line the corpus reports for it is stated. A full blood count
whose header gives a haemoglobin and nothing else would be a panel with one of fourteen lines in
it, which is not a blood count; those are left for `jobs/lab_completion`, which exists to fill a
panel out. A line is also only taken when it is stated in the form its own range is written in. A numeric
range wants a number, so "Blood glucose: severely elevated" against "3.9-7.8 mmol/L" is not a
reading any laboratory produced and is not written into one. Also left alone: a header that states
no result at all ("within normal limits"), one whose finding is prose rather than a value ("Urine
microscopy: pyuria"), and a panel the corpus never writes anywhere, so there is no vocabulary to
borrow.

Usage:
    python src/sampling/let_the_chart_record_the_result_the_header_reports.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.clinical_text import folded
from data.corpus_files import write
from data.lab_values import outside_range, reading
from sampling.let_the_header_name_the_panel_the_chart_ran import (
    IT_STATES_NO_RESULT, the_panels_the_chart_ran, the_test_named)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# How a header separates the lines of one panel.
BETWEEN_LINES = ", "


class Template:
    """How the corpus writes one panel: its name, its specimen and each line it reports."""

    def __init__(self, panel_name: str, specimen: Optional[str],
                 lines: Tuple[Tuple[str, str], ...]) -> None:
        self.panel_name = panel_name
        self.specimen = specimen
        self.lines = lines


def the_templates_of(cohorts: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Template]:
    """How the corpus writes each panel, taken from the shape it writes most often.

    The commonest shape is the panel as the corpus means it. The rarest is as likely to be a
    degenerate one -- a blood count reduced to a single haemoglobin with no range beside it -- and
    borrowing that would put a white cell count under the name of a haemoglobin.

    Args:
        cohorts: Every cohort's EMR, by cohort.

    Returns:
        The test's group name to its template.
    """
    shapes: Dict[str, Counter] = defaultdict(Counter)
    written: Dict[Tuple[str, Any], Tuple[str, Optional[str]]] = {}
    for emr in cohorts.values():
        for events in emr.values():
            for event in events:
                for panel in event.get("lab_results") or ():
                    name = (panel.get("panel_name") or "").strip()
                    lines = tuple((metric.get("name"), metric.get("reference_range"))
                                  for metric in panel.get("metrics") or ())
                    test = the_test_named(name)
                    if not test or not lines or not all(line[0] for line in lines):
                        continue
                    shapes[test][lines] += 1
                    written.setdefault((test, lines), (name, panel.get("specimen")))
    templates = {}
    for test, counted in shapes.items():
        lines = counted.most_common(1)[0][0]
        name, specimen = written[(test, lines)]
        templates[test] = Template(name, specimen, lines)
    return templates


def the_lines_the_header_states(summary: str, template: Template) -> Optional[Dict[str, str]]:
    """Each line of the panel the header states a value for, or `None` if it does not state them all.

    A single-line panel may be given as a bare value, because "HIV Rapid Test: Non-reactive" names
    the test in front of the colon and has nothing left to label.

    Args:
        summary: Everything the highlight says after the panel name.
        template: How the corpus writes this panel.

    Returns:
        Line name to the value stated, or `None`.
    """
    items = [item.strip() for item in summary.split(BETWEEN_LINES) if item.strip()]
    if not items:
        return None
    if len(template.lines) == 1 and len(items) == 1:
        named = template.lines[0][0]
        rest = items[0][len(named):].strip() if folded(items[0]).startswith(folded(named)) \
            else items[0]
        return {named: rest} if rest and it_reads_against(rest, template.lines[0][1]) else None
    stated: Dict[str, str] = {}
    for item in items:
        matching = [name for name, _ in template.lines
                    if name and folded(item).startswith(folded(name))]
        if not matching:
            continue
        named = max(matching, key=len)
        value = item[len(named):].strip()
        limits = next(limits for line, limits in template.lines if line == named)
        if value and it_reads_against(value, limits):
            stated[named] = value
    if len(stated) != len(template.lines):
        return None
    return stated


def it_reads_against(value: str, limits: str) -> bool:
    """Whether a value can be judged against the range this line is reported with.

    A numeric range wants a number: "severely elevated" against "3.9-7.8 mmol/L" is a reading no
    laboratory produced and no check can test. A qualitative range wants a word.

    Args:
        value: The value the header states.
        limits: The reference range the corpus reports this line with.

    Returns:
        Whether the two are the same kind of answer.
    """
    return (reading(limits) is None) == (reading(value) is None)


def the_abnormality_of(value: str, limits: str) -> bool:
    """Whether a value falls outside the range beside it, by number or by word.

    A qualitative range states the normal answer, so anything else is abnormal: a malaria antigen
    reported Positive against a range of Negative is not a normal result, and `outside_range` has
    no numbers to tell it so.

    Args:
        value: The value the header states.
        limits: The reference range the corpus reports this line with.

    Returns:
        Whether the result is abnormal.
    """
    beyond = outside_range(value, limits)
    if beyond is not None:
        return beyond
    return folded(value) != folded(limits)


def the_panel_written(template: Template, stated: Dict[str, str]) -> Dict[str, Any]:
    """One lab panel, holding the values the header stated and the rest from the template.

    Args:
        template: How the corpus writes this panel.
        stated: Line name to the value the header gives it.

    Returns:
        The panel, ready to be filed with the encounter's own results.
    """
    metrics = []
    for name, limits in template.lines:
        value = stated[name]
        metrics.append({"name": name, "observed_value": value, "reference_range": limits,
                        "is_abnormal": the_abnormality_of(value, limits)})
    panel: Dict[str, Any] = {"panel_name": template.panel_name, "metrics": metrics}
    if template.specimen:
        panel["specimen"] = template.specimen
    return panel


def the_results_recorded(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                         templates: Dict[str, Template], tally: Counter) -> int:
    """File into each encounter the panels its own header reports results for.

    Args:
        patient: The patient, read for the highlights.
        encounters: Their whole record, corrected in place.
        templates: How the corpus writes each panel.
        tally: Counter of what was recorded or left, updated in place.

    Returns:
        How many panels were filed.
    """
    filed = 0
    for entry in patient.get("expected_event_timeline") or ():
        highlights = (entry.get("key_highlights") or {}).get("lab_highlights") or ()
        # Found by the number the visit carries: three hundred and ninety-four records number
        # their visits with gaps in them, and counting into the list arrives at a later visit.
        encounter = next((held for held in encounters
                          if (held.get("metadata") or {}).get("event_index")
                          == entry.get("event_index")), None)
        if not highlights or encounter is None:
            continue
        for highlight in highlights:
            if ":" not in highlight:
                continue
            name, summary = highlight.split(":", 1)
            summary = summary.strip()
            test = the_test_named(name.strip())
            if test in the_panels_the_chart_ran(encounter):
                continue
            if summary in IT_STATES_NO_RESULT:
                tally["a header stating no result, left alone"] += 1
                continue
            template = templates.get(test)
            if template is None:
                tally["a panel the corpus writes nowhere, left alone"] += 1
                continue
            stated = the_lines_the_header_states(summary, template)
            if stated is None:
                tally["a header stating some of the panel or none of it, left alone"] += 1
                continue
            encounter.setdefault("lab_results", []).append(the_panel_written(template, stated))
            tally["a result the header reports and the chart did not hold"] += 1
            filed += 1
    return filed


def correct(cohort: str, dry_run: bool, templates: Dict[str, Template]) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.
        templates: How the corpus writes each panel.

    Returns:
        What was recorded.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    filed = sum(the_results_recorded(patient, emr.get(patient["mrn_no"]) or [], templates, tally)
                for patient in patients)
    if filed and not dry_run:
        write(emr_path, emr)
    return tally


def the_corpus() -> Dict[str, List[Dict[str, Any]]]:
    """Every cohort's EMR, by cohort, for the templates to be read from all of it."""
    return {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
            for cohort, files in COHORT_FILES.items()}


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    templates = the_templates_of(the_corpus())
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run, templates)
        print(f"{cohort}: {sum(tally.values())} highlights considered")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
