"""Let the generator's plan restate the record the service actually serves.

Each profile in `patients.json` carries an `expected_event_timeline`: the plan each visit was
generated from, holding an `encounter_summary` and a set of `key_highlights` per visit. Two things
read it rather than the chart -- `extract_details_context` hands both to the brief generator
unaltered, and the viewer renders the medication and note highlights -- so a figure the plan keeps
after the chart has moved is a figure that reaches a reader as though it were the record. A review
round reported PT000773's artesunate at 138 mg and EV000209's amoxicillin at 875 mg as live faults
when the served orders had already been corrected to 31.5 mg and 440 mg: the plan was what they
were reading.

**A medication highlight the chart has moved past: 281 of them, in 151 records.** Every
weight-based dose pass this corpus has run corrected the order and the sentence and left the
plan's highlight behind, which is why paracetamol accounts for 144 of them, artesunate 51,
enoxaparin 44 and amoxicillin 25. The note's own prose arbitrates, and needs no clinical rule to
do it: in all 281 the note writes the drug at the order's dose and never at the plan's, so the
order is the record and the highlight is restated from it. Only the figure moves; the frequency
the plan phrases its own way is left alone.

Measured and left:

    26 highlights     The note states neither figure, so nothing in the record decides between
                      them. Nine of these are the opposite fault and belong to a dose pass rather
                      than here -- the plan's figure is the one that fits the child's weight at the
                      rule the corpus doses them at, and the order's is not: PT000196's and
                      EV000032's ibuprofen, PT000430's and EV000111's artesunate, EV000087's
                      paracetamol.
    7 highlights      The plan states the same dose in another unit -- "glyceryl trinitrate
                      400 mcg" against an order of 0.4 mg, "ceftriaxone 2 g" against 2000 mg -- or
                      states a per-kilogram rule rather than a dose ("Activated charcoal 1 g/kg").
    1 highlight       The note states both figures.
    393 highlights    Name a drug the visit orders more than once, and every one of them matches
                      one of those orders -- which is what the rehydration passes left when they
                      replaced a single order with an hour's litre and its continuation. The plan
                      is partial there rather than wrong, so none of these is a disagreement.

**A summary quoting a weight the record does not support: 2.** `encounter_summary` is otherwise
faithful -- 769 of its 781 stated weights agree with the `vitals` of the visit they describe -- and
seven differ by 0.3 to 2.3 kg. Comparing a summary against `vitals` is not enough to fault it,
though, and the note is the arbiter here as it is for the highlights. It leaves two:

    PT001448 visit 1    The summary says 51.6 kg where the note says "Her weight is 53 kg, height
                        155.6 cm giving a BMI of 21.7". Its index already reads as the note does.
    PT001452 visit 1    The summary says 61.6 kg and an index of 27.1 where the note says "She
                        weighs 60.1 kg, giving a BMI of 21.4", so the index moves with the weight.

The other five are the summary's own figure, not a stale one:

    PT000780 visit 1    A five-night admission. The note has both figures and the summary quotes
                        each in its place -- "arrived lethargic ... weight 54.0 kg" and
                        "Discharged ... weight 56.3 kg" -- while `vitals` holds the discharge
                        weight. `let_a_summary_restate_the_visit_it_sums_up` authors that whole
                        summary, and already says it correctly.
    PT000411 visit 7    The note states the summary's figure and not the chart's, as do PT000686's
    PT000686 visit 1    visit 1, EV000071's visit 4 and EV000130's visit 14. There the note and the
    EV000071 visit 4    plan agree and the `vitals` field is the odd one, which is a question about
    EV000130 visit 14   the chart rather than about the plan, and
                        `let_the_note_weigh_the_body_the_chart_weighed` is where it belongs.

Because `details` quotes `encounter_summary` verbatim in 5,269 briefs,
`let_a_brief_quote_the_visit_it_cites` has to run after this pass.

Usage:
    python src/sampling/let_the_plan_restate_the_record_it_was_built_from.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# A highlight is assembled as "{drug} {dose:g} {unit} {however the plan phrases the schedule}".
A_HIGHLIGHT = re.compile(r"^(?P<drug>.+?)\s(?P<dose>\d+(?:\.\d+)?)\s(?P<unit>[^\s]+)\s(?P<rest>.+)$")
# What a figure may differ by and still be the same figure, once both are rounded for printing.
THE_SAME_FIGURE = 0.01
# The corpus writes a narrow no-break space between a figure and its unit in note prose.
A_NARROW_SPACE = " "


class ASummaryFigureSettled(NamedTuple):
    """One figure a planned visit's summary states, and the one its own chart holds."""

    mrn: str
    at: int
    was: str
    instead: str


A_SUMMARY_FIGURE_SETTLED: Tuple[ASummaryFigureSettled, ...] = (
    ASummaryFigureSettled("PT001448", 1, "weight 51.6 kg", "weight 53.0 kg"),
    ASummaryFigureSettled("PT001452", 1, "weight 61.6 kg", "weight 60.1 kg"),
    # Its index is computed from the weight beside it, so it moves onto the 21.4 the note gives.
    # PT001448's index already reads as its own note does, and is left.
    ASummaryFigureSettled("PT001452", 1, "BMI 27.1", "BMI 21.4"),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_note_of(event: Dict[str, Any]) -> str:
    """Every passage of a visit's note, joined, with the corpus's narrow spaces widened.

    Args:
        event: The visit whose note is read.

    Returns:
        The note's prose, which is what arbitrates between a plan and an order.
    """
    body = (event.get("note") or {}).get("note") or {}
    written = " ".join(one for one in body.values() if isinstance(one, str))
    return written.replace(A_NARROW_SPACE, " ")


def the_note_states(written: str, drug: str, dose: float, unit: str) -> bool:
    """Whether a note writes one drug at one dose, in either order and either spacing.

    Args:
        written: The note's prose, as `the_note_of` gives it.
        drug: The drug's name as the order and the highlight both spell it.
        dose: The figure to look for.
        unit: The unit that figure is written in.

    Returns:
        Whether the note puts that figure and that drug inside one clause.
    """
    figure, name = re.escape(f"{dose:g}"), re.escape(drug)
    beside = (rf"{name}[^.;]{{0,40}}?{figure}\s*{re.escape(unit)}"
              rf"|{figure}\s*{re.escape(unit)}[^.;]{{0,30}}?{name}")
    return bool(re.search(beside, written, re.I))


def the_orders_named(event: Dict[str, Any], drug: str) -> List[Dict[str, Any]]:
    """Every order of one visit for one drug, by the name the highlight spells it with."""
    return [one for one in event.get("medications") or ()
            if str(one.get("drug_name", "")).lower() == drug.lower()]


def the_dose_the_record_holds(event: Dict[str, Any], line: str) -> Optional[str]:
    """One medication highlight rewritten to the dose the visit's own record holds.

    A highlight is left alone unless exactly one order names its drug, that order's dose differs
    from the highlight's, both are written in the same unit, and the note states the order's
    figure and not the highlight's.

    Args:
        event: The visit the highlight describes.
        line: The highlight as the plan holds it.

    Returns:
        The rewritten highlight, or `None` where the record does not settle it.
    """
    found = A_HIGHLIGHT.match(line)
    if not found:
        return None
    same = the_orders_named(event, found.group("drug"))
    doses = [one["dosage"] for one in same if one.get("dosage") is not None]
    if len(doses) != 1 or abs(doses[0] - float(found.group("dose"))) <= THE_SAME_FIGURE:
        return None
    if found.group("unit") != same[0].get("dosage_unit"):
        return None
    written = the_note_of(event)
    if not the_note_states(written, found.group("drug"), doses[0], found.group("unit")):
        return None
    if the_note_states(written, found.group("drug"), float(found.group("dose")),
                       found.group("unit")):
        return None
    return (f"{found.group('drug')} {doses[0]:g} "
            f"{found.group('unit')} {found.group('rest')}")


def the_highlights_settled(planned: Dict[str, Any], event: Dict[str, Any]) -> int:
    """Restate one planned visit's medication highlights from the orders it describes, in place.

    Args:
        planned: The timeline entry whose highlights are rewritten in place.
        event: The visit it describes.

    Returns:
        How many highlights were restated.
    """
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
    settled, written = 0, []
    for line in highlights:
        instead = the_dose_the_record_holds(event, line)
        written.append(instead if instead else line)
        settled += instead is not None
    if settled:
        planned["key_highlights"]["medication_highlights"] = written
    return settled


def the_summary_settled(planned: Dict[str, Any], row: ASummaryFigureSettled) -> bool:
    """Write one figure of a planned visit's summary to the one its chart holds, in place.

    Args:
        planned: The timeline entry whose summary is rewritten in place.
        row: The figure as the plan states it and as the chart holds it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the summary does not hold the old figure exactly once.
    """
    written = planned.get("encounter_summary") or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} planned visit {row.at} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    planned["encounter_summary"] = written.replace(row.was, row.instead)
    return True


def every_planned_visit(profiles: List[Dict[str, Any]],
                        chart: Dict[str, Any]) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each planned visit of a cohort beside the visit it describes."""
    for profile in profiles:
        charted = {(one.get("metadata") or {}).get("event_index"): one
                   for one in chart.get(profile["mrn_no"], ())}
        for planned in profile.get("expected_event_timeline") or ():
            event = charted.get(planned.get("event_index"))
            if event is not None:
                yield planned, event


def the_planned_visit_of(profiles: List[Dict[str, Any]], mrn: str, at: int) -> Dict[str, Any]:
    """One profile's planned visit, which the cohort must still hold.

    Raises:
        ValueError: If the cohort no longer plans that visit.
    """
    profile = next((one for one in profiles if one.get("mrn_no") == mrn), None)
    planned = next((one for one in (profile or {}).get("expected_event_timeline") or ()
                    if one.get("event_index") == at), None)
    if planned is None:
        msg = f"No planned visit {at} of {mrn}"
        raise ValueError(msg)
    return planned


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's plan restate the record its own chart serves."""
    profiles_path = DATA_DIR / COHORT_FILES[cohort][0]
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / COHORT_FILES[cohort][1]).read_text(encoding="utf-8"))
    doses = sum(the_highlights_settled(planned, event)
                for planned, event in every_planned_visit(profiles, chart))
    figures = sum(the_summary_settled(the_planned_visit_of(profiles, row.mrn, row.at), row)
                  for row in A_SUMMARY_FIGURE_SETTLED if the_cohort_of(row.mrn) == cohort)
    if (doses or figures) and not dry_run:
        write(profiles_path, profiles)
    counted = {"a highlight the chart has moved past": doses,
               "a summary figure the chart does not hold": figures}
    return {name: count for name, count in counted.items() if count}


def main() -> None:
    """Let every planned visit restate the record the service serves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
