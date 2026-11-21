"""Let a malaria rapid test be positive where its own assessment names it positive.

Four eval visits of uncomplicated malaria -- EV000067's eighth, EV000127's nineteenth, EV000141's fifth and
EV000219's second -- diagnose the illness on a test their panel contradicts. Each assessment reads
"in an endemic setting a positive malaria rapid diagnostic test together with fever and the absence of danger
signs meets the criteria for uncomplicated malaria" (or "Positive malaria RDT in a febrile patient from
an endemic area ... fulfills criteria"), the plan treats with artemether-lumefantrine on it, and the
`Malaria Diagnostics` panel beside it reports the rapid test `Negative`, flagged normal.

The assessment is what the visit acts on and what the diagnosis is built from, so the panel is the side
that moves: the test reads `Positive`, against its `Negative` range, flagged abnormal, and the planned
timeline's `Malaria Rapid Diagnostic Test (RDT) Negative` highlight reads Positive with it. Left alone are
the other nine negative rapid tests of eval malaria visits, whose notes treat presumptively on
clinical grounds and never call the test positive, and the parasite-density results of two train
visits, which fall to nothing under treatment beside a positive rapid test and are a different
measurement.

Usage:
    python src/sampling/let_a_malaria_test_be_positive_where_its_assessment_names_it_positive.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import (
    correct_each_record, rewritten_throughout, the_timeline_entry, tallied)

POSITIVE = "Positive"
A_MALARIA_RAPID_TEST = re.compile(r"malaria.*(?:rapid|RDT)|^RDT", re.I)
IT_IS_A_NEGATIVE_ANSWER = re.compile(r"^\s*negative", re.I)
THE_NOTE_CALLS_IT_POSITIVE = re.compile(
    r"positive malaria (?:RDT|rapid diagnostic test)|malaria (?:RDT|rapid diagnostic test)[^.]{0,20}positive",
    re.I)
THE_NOTE_DENIES_IT = re.compile(r"(?:no|not|without|negative)[^.]{0,20}positive malaria|if (?:the )?(?:RDT|test)", re.I)
THE_HIGHLIGHT = re.compile(r"^(Malaria Diagnostics: Malaria Rapid Diagnostic Test \(RDT\))(?: Negative)?$")


def _assessment_of(visit: Dict[str, Any]) -> str:
    """The assessment and plan of one visit, the passages a diagnosis is argued in."""
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict):
        return ""
    return " ".join(str(note.get(field) or "") for field in ("assessment", "plan"))


def the_notes_positive_test(visit: Dict[str, Any]) -> bool:
    """Whether a visit's own assessment calls its malaria rapid test positive.

    Args:
        visit: One visit.

    Returns:
        `True` where it does, and does not deny it in the same breath.
    """
    prose = _assessment_of(visit)
    return bool(THE_NOTE_CALLS_IT_POSITIVE.search(prose)) and not THE_NOTE_DENIES_IT.search(prose)


def the_tests_of_the_visit_settled(visit: Dict[str, Any]) -> int:
    """Write `Positive` for each negative malaria rapid test of a visit that calls it positive, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many results changed.
    """
    if not the_notes_positive_test(visit):
        return 0
    changed = 0
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if A_MALARIA_RAPID_TEST.search(str(metric.get("name"))) \
                    and IT_IS_A_NEGATIVE_ANSWER.match(str(metric.get("observed_value"))):
                metric["observed_value"], metric["is_abnormal"] = POSITIVE, True
                changed += 1
    return changed


def _the_highlight_positive(passage: str) -> str:
    """A rapid test highlight written as a positive one."""
    found = THE_HIGHLIGHT.match(passage)
    return f"{found.group(1)} {POSITIVE}" if found else passage


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle the malaria rapid tests of one record against what its assessments say.

    Args:
        patient: The patient, whose timeline follows.
        visits: The patient's visits, corrected in place.

    Returns:
        How many results and highlights changed.
    """
    results = highlights = 0
    for visit in visits:
        moved = the_tests_of_the_visit_settled(visit)
        results += moved
        entry = the_timeline_entry(patient, visit)
        if moved and entry:
            highlights += rewritten_throughout(entry.get("key_highlights"), _the_highlight_positive)
    return tallied({"malaria rapid tests written positive": results,
                    "highlights written positive": highlights})


def main() -> None:
    """Let a malaria rapid test be positive where its assessment names it positive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
