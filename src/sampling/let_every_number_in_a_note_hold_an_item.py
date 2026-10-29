"""
Lets every number in a note hold an item.

A hundred and sixty-five numbered items across a hundred and three records are a number and
nothing else, in a hundred and eighteen fields: seventy-four assessments, thirty-four plans, eight
post-discharge plans and two hospital course narratives.

Forty-six of them end a field. An assessment lists "1. Foreign body airway obstruction --
life-threatening upper airway obstruction ... 2." and stops there; a plan runs to "4. Discharge
advice ... 5." and stops.

The other hundred and nineteen sit in the middle, often in runs: "3. Metabolic lactic acidosis
(lactate 7.4 mmol/L). 4. 5. Ongoing ART adherence concern", and one assessment opens on
"1. 2. 3. 4." before its first sentence. A middle one leaves a gap in the numbering as well as an
empty item, so the items after it come down by as many numbers as were dropped before them, and
the whitespace that introduced the run goes to the item that survives it. They come down rather
than being counted again from one, because ninety-six numbered fields in this corpus open on an
item no boundary marks -- "09:45 -- Investigations: 1." -- and counting again would move every
item in those.

In a hundred and sixty-two of the hundred and sixty-five, what the item would have said is not
recoverable, and inventing it would be writing a clinical judgment the record does not make. The
number comes off and the numbering closes over it.

Three are recoverable, in two fields. Olumide's choking attendance -- the record a review named --
codes two diagnoses, the airway obstruction and his type 2 diabetes, and his note's subjective
opens on the diabetes and the tablets that continue through the episode, so the assessment's
missing second item is the one the chart already numbers. And one assessment is nothing but
"1. 2.", which closing would leave blank: a fresh outpatient note with no assessment at all, which
the content audit faults and which is worse than the numbers were. Chiamaka's own pages write it --
a recurrent pneumococcal meningitis after an otitis media, with the cerebrospinal fluid, the coma
scale and the recurrence workup her plan already orders. Olumide's plan stops on a fifth ordinal
with nothing behind it and no counterpart anywhere in his record, so that one comes off like the
rest.

Usage:
    python src/sampling/let_every_number_in_a_note_hold_an_item.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
NUMBERS_HOLDING_NO_ITEM = 165
FIELDS_THEY_SIT_IN = 118
RECORDS_THEY_SIT_IN = 103
OF_THOSE_AT_THE_END_OF_A_FIELD = 46
OF_THOSE_IN_THE_MIDDLE = 119
OF_THE_FIELDS_AN_ASSESSMENT = 74
OF_THE_FIELDS_A_PLAN = 34
OF_THE_FIELDS_A_POST_DISCHARGE_PLAN = 8
OF_THE_FIELDS_A_HOSPITAL_COURSE_NARRATIVE = 2
NUMBERS_THE_RECORD_RECOVERS = 3
ITEMS_THE_RECORD_RECOVERS = 2
NUMBERS_DROPPED = 162
FIELDS_THE_CLOSING_WOULD_LEAVE_BLANK = 1
# Numbered fields whose first item's ordinal no boundary marks, which is why the numbering closes
# over a gap instead of being counted again from one.
FIELDS_OPENING_ON_AN_UNMARKED_ORDINAL = 96

# An item's number, with the whitespace that introduces it. A boundary before it is required, or
# any decimal in the prose -- a potassium of 5.1 -- reads as an ordinal.
AN_ITEMS_NUMBER = re.compile(r"(?:(?<=[.;])\s+|(?<=\n)\s*|^)(\d{1,2})\.(?=\s|$)")


class AsTheItemShouldRead(NamedTuple):
    """One numbered item the record recovers, written where the note left the number alone."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str
    reason: str


AS_THE_ITEM_SHOULD_READ: Tuple[AsTheItemShouldRead, ...] = (
    AsTheItemShouldRead(
        "PT000947", 1, "assessment",
        "resolved after direct laryngoscopy with Magill forceps. 2.",
        "resolved after direct laryngoscopy with Magill forceps. 2. Type 2 diabetes mellitus -- "
        "background, on his usual oral agents, with sliding-scale cover while he was not eating "
        "and no decompensation through the episode.",
        "the visit codes the diabetes as its second diagnosis and the note's own subjective opens "
        "on it and on the tablets that continue"),
    AsTheItemShouldRead(
        "PT001404", 2, "assessment", "1. 2.",
        "1. Recurrent pneumococcal meningitis, severe – a cerebrospinal fluid white‑cell "
        "count of 9,267 cells/µL with neutrophil predominance, a glucose of 0.6 mmol/L and "
        "gram‑positive diplococci on Gram stain, following the otitis media she describes, and "
        "complicated by a Glasgow Coma Scale of 8 with witnessed seizures, bilateral sixth nerve "
        "palsies and hypotension at 84/53 mmHg. 2. A second episode a year and a half after "
        "the first, which the recurrence workup below is for: the HIV test is non‑reactive, so "
        "a skull‑base defect or cerebrospinal fluid leak is the question.",
        "closing the numbering here would leave a fresh outpatient note with no assessment, and "
        "the subjective, the fluid, the examination and the plan write both items"),
)


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_note_of(visit: Dict[str, Any]) -> Dict[str, Any]:
    """The written note of one visit, or an empty one where it holds none."""
    note = (visit.get("note") or {}).get("note")
    return note if isinstance(note, dict) else {}


def the_numbering_settled(written: str) -> str:
    """One note field with its empty numbered items dropped and the numbering closed over them.

    The items after a gap come down by as many as were dropped before them, rather than being
    counted again from one, because a field may open on an ordinal no boundary marks.

    Args:
        written: The field as it stands.

    Returns:
        The field with every number holding an item.
    """
    found = list(AN_ITEMS_NUMBER.finditer(written))
    if not found:
        return written
    kept, dropped, went, inherited = [], 0, False, None
    for where, number in enumerate(found):
        ends = found[where + 1].start() if where + 1 < len(found) else len(written)
        content = written[number.end():ends]
        lead = number.group(0)[:-(len(number.group(1)) + 1)]
        went = not content.strip()
        if went:
            dropped += 1
            # The first of a run of dropped numbers holds the whitespace that introduced the run,
            # so the next item that survives takes it rather than the space left behind.
            inherited = lead if inherited is None else inherited
            continue
        kept.append((inherited if inherited is not None else lead, number, content, dropped))
        inherited = None
    if not dropped:
        return written
    settled = written[:found[0].start()]
    for lead, number, content, before in kept:
        settled += f"{lead}{int(number.group(1)) - before}.{content}"
    return settled.rstrip() if went else settled


def holds_a_number_with_no_item(written: str) -> bool:
    """Whether a note field numbers an item whose whole content is nothing, or the next number."""
    return the_numbering_settled(written) != written


def the_item_of(visit: Dict[str, Any], row: AsTheItemShouldRead) -> bool:
    """Write the numbered item one record recovers, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the field changed.
    """
    note = the_note_of(visit)
    written = str(note.get(row.field) or "")
    if row.instead in written or row.was not in written:
        return False
    note[row.field] = written.replace(row.was, row.instead)
    return True


def the_numbers_dropped(visit: Dict[str, Any]) -> int:
    """Close one visit's numbering over every number that holds no item, in place.

    Args:
        visit: The encounter, corrected in place.

    Returns:
        How many fields hold an item at every number afterwards that did not before.
    """
    dropped = 0
    note = the_note_of(visit)
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        settled = the_numbering_settled(written)
        if settled == written:
            continue
        note[field] = settled
        dropped += 1
    return dropped


def the_chart_settled(mrn: str, events: Any) -> Dict[str, int]:
    """Let every numbered note on one chart end on an item, in place.

    The recovered items are written first, so the sweep that follows no longer finds their
    numbers and a second run of the pass changes nothing.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many items were written and how many fields closed over a number.

    Raises:
        ValueError: If a row names a visit the chart no longer holds.
    """
    counted = {"items": 0, "numbers": 0}
    for row in AS_THE_ITEM_SHOULD_READ:
        if row.mrn != mrn:
            continue
        visit = the_visit_at(events, row.index)
        if visit is None:
            msg = f"{mrn} holds no visit {row.index}"
            raise ValueError(msg)
        counted["items"] += the_item_of(visit, row)
    for visit in events or []:
        counted["numbers"] += the_numbers_dropped(visit)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every number in one cohort's notes hold an item."""
    chart_file = CHART_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    counted = {"numbered items the record recovers": 0,
               "note fields closed over a number that held no item": 0}
    keys = list(counted)
    for mrn, events in charts.items():
        for key, value in zip(keys, the_chart_settled(mrn, events).values()):
            counted[key] += value
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
    return counted


def main() -> None:
    """Let every number in a note hold an item."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
