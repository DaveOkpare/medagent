"""State a qualitative test's own result where the header summarises it as a range.

The header's lab highlights describe a test one of two ways: "within normal limits", or "repeated
through the stay". Both read correctly of a full blood count. Neither reads at all of a test whose
only possible answers are reactive and non-reactive. An HIV rapid test has no normal limits to sit
within, and nobody repeats one through a five-day admission; so a reader meeting "HIV Rapid Test:
within normal limits" beside a note that records a negative result cannot tell whether the header
is agreeing with the note or contradicting it. Eight hundred and ninety-one highlights read this
way, across HIV serology, malaria rapid tests, GeneXpert, syphilis serology, cryptococcal antigen,
pregnancy tests and a handful of others.

The answer is already in the chart. Most of these highlights name a panel the same encounter
holds, and that panel holds one qualitative value, so the highlight is made to state it. Another
four hundred and fifty-three name a panel the encounter does not hold but another encounter of the
same record does, and there the record's own single answer is used: a patient's HIV status is not
a property of the day they were asked about it. Where a record answered the same test two
different ways -- a malaria test positive at one visit and negative at the next -- nothing is
stated, and the highlight is left as it was.

A highlight that states an answer outright but disagrees with the panel beside it is restated the
same way, from that encounter's own panel only: a test can honestly answer differently at two
visits, so the record-wide answer has no business overruling one that was stated.

Numeric panels are left alone. "Full blood count: within normal limits" is what a clinician
writes, and repeating one through a stay is what a ward does.

Usage:
    python src/sampling/let_the_header_state_the_result_the_chart_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# A highlight may also state an answer outright, and then disagree with the panel beside it.
IT_STATES_AN_ANSWER = re.compile(
    r"^(Negative|Positive|Reactive|Non-reactive|Nonreactive|Not detected|Indeterminate"
    r"|Equivocal|Trace)$", re.IGNORECASE)
# The two phrases that say nothing about a test with no scale.
IT_SAYS_NOTHING_OF_A_QUALITATIVE_TEST = ("within normal limits", "repeated through the stay")
# A result that is a word rather than a number, and so has no range to be within.
IT_IS_AN_ANSWER_NOT_A_MEASUREMENT = re.compile(
    r"^(Negative|Positive|Reactive|Non-reactive|Nonreactive|Not detected|Indeterminate"
    r"|Equivocal|Trace)$", re.IGNORECASE)


def the_panels_of(encounter: Dict[str, Any]) -> Dict[str, List[Optional[str]]]:
    """Every value each lab panel of one encounter recorded, keyed by panel name.

    A panel run more than once in an encounter contributes all of its values, so a test that
    answered differently on two days is not mistaken for one with a single answer.

    Args:
        encounter: One EMR event.

    Returns:
        Panel name to the observed values recorded under it.
    """
    panels: Dict[str, List[Optional[str]]] = {}
    for panel in encounter.get("lab_results") or ():
        name = (panel.get("panel_name") or "").strip()
        values = [metric.get("observed_value") for metric in panel.get("metrics") or ()]
        panels.setdefault(name, []).extend(values)
    return panels


def the_one_answer_of(panel: str, panels: Dict[str, List[Optional[str]]]) -> Optional[str]:
    """The single qualitative result this panel recorded, or `None` if it has no single one.

    Args:
        panel: The panel name the highlight gives.
        panels: What the encounter's panels recorded, from `the_panels_of`.

    Returns:
        The result as the chart words it, or `None`.
    """
    values = set(panels.get(panel) or ())
    if len(values) != 1:
        return None
    answer = next(iter(values))
    if answer and IT_IS_AN_ANSWER_NOT_A_MEASUREMENT.match(answer):
        return answer
    return None


def the_highlight_stated(highlight: str, panels: Dict[str, List[Optional[str]]],
                         across_the_record: Dict[str, List[Optional[str]]]) -> Optional[str]:
    """One lab highlight rewritten to the result the chart holds, or `None` to leave it.

    Args:
        highlight: The highlight as stored, in "Panel: summary" form.
        panels: What the encounter's panels recorded.
        across_the_record: What every encounter of the record recorded, for a panel this one
            did not run.

    Returns:
        The rewritten highlight, or `None`.
    """
    if ":" not in highlight:
        return None
    panel, summary = highlight.split(":", 1)
    stated = summary.strip()
    if stated not in IT_SAYS_NOTHING_OF_A_QUALITATIVE_TEST:
        if not IT_STATES_AN_ANSWER.match(stated):
            return None
        here = the_one_answer_of(panel.strip(), panels)
        return f"{panel.strip()}: {here}" if here and here != stated else None
    named = panel.strip()
    answer = the_one_answer_of(named, panels) or the_one_answer_of(named, across_the_record)
    return f"{named}: {answer}" if answer else None


def _the_encounter_at(encounters: List[Dict[str, Any]], event_index: Optional[int]
                      ) -> Optional[Dict[str, Any]]:
    """The encounter a timeline entry refers to, or `None` where the record holds no such event.

    A timeline is what the record was planned to hold, so its last entries can point past the
    encounters that were written. Such an entry still has highlights to settle, from the rest of
    the record.

    The visit is found by the number it carries rather than by counting into the list. Three
    hundred and ninety-four records number their visits with gaps in them, so counting
    `event_index` places into one arrives at a visit several admissions later than its own.
    """
    if not event_index:
        return None
    return next((encounter for encounter in encounters
                 if (encounter.get("metadata") or {}).get("event_index") == event_index), None)


def the_highlights_settled(patients: List[Dict[str, Any]], emr: Dict[str, Any],
                           tally: Counter) -> int:
    """Rewrite every vague highlight of a qualitative test in one cohort.

    Args:
        patients: The cohort's patients, corrected in place.
        emr: The cohort's EMR, read for the results.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many highlights changed.
    """
    changed = 0
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        across_the_record: Dict[str, List[Optional[str]]] = {}
        for encounter in encounters:
            for name, values in the_panels_of(encounter).items():
                across_the_record.setdefault(name, []).extend(values)
        for entry in patient.get("expected_event_timeline") or ():
            highlights = (entry.get("key_highlights") or {}).get("lab_highlights")
            if not highlights:
                continue
            encounter = _the_encounter_at(encounters, entry.get("event_index"))
            panels = the_panels_of(encounter) if encounter else {}
            for position, highlight in enumerate(highlights):
                stated = the_highlight_stated(highlight, panels, across_the_record)
                if stated:
                    highlights[position] = stated
                    tally["a qualitative result summarised as a range"] += 1
                    changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    path = DATA_DIR / patient_file
    patients = json.loads(path.read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_highlights_settled(patients, emr, tally) and not dry_run:
        write(path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} highlights corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
