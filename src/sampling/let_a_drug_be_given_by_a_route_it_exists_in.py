"""Let a drug be given by a route it exists in.

**No order in the corpus gives a parenteral-only drug by mouth.** All 134 "oral artemether"
entries are artemether-lumefantrine, which is a tablet; all 103 "oral cloxacillin" are
flucloxacillin or dicloxacillin, which are capsules; and tranexamic acid and phenobarbital both
have oral forms. Matching a drug name on a word boundary rather than a substring takes the order
census to nought, so this fault lives only in prose, where the route is written as a word rather
than chosen from a field.

Twenty-two notes put the word "oral", "orally" or "PO" near a drug that has no oral formulation,
and **thirteen are the other drug in the sentence**: "oseltamivir 75 mg PO bd and ceftriaxone 2 g
IV od" says IV in as many words (PT000002, PT000266, PT000813); "doxycycline 100 mg PO BID and
streptomycin 1 g IM daily" likewise (PT000290, PT001260 twice, PT001289); "lisinopril 10 mg PO
daily and insulin glargine 8 units subcutaneously" likewise (PT000250, PT000321, PT000389); and
"a second oral agent or insulin" names a class and its alternative, not an oral insulin
(PT000035, PT000043, PT001136).

The nine that remain each have their answer in their own record.

**Two malarias.** EV000092's and EV000443's orders both read "3 days then oral switch", and
EV000092's own assessment and discharge line say "oral ACT" twice, which is the drug the switch
goes to. Artesunate has no oral form; the artemisinin combination therapy that completes the
course does.

**Four ceftriaxones.** PT000005's order is intramuscular for five days, so his discharge completes
that course rather than starting an oral one. PT001032 and PT001170 are each discharged on day
five of a seven-day course and need an oral agent for the remainder, which the corpus writes as
cefixime 200 mg once daily in twenty-six of its orders; the order is recorded beside the plan that
names it. PT000322's "oral ceftriaxone prescribed at the prior visit" has no prior prescription at
all: her previous visit is an upper respiratory infection whose only order is paracetamol, so the
clause goes and the herbal preparation stands alone.

**One ampicillin.** PT000137's blood culture grows *E. coli* sensitive to ceftriaxone and
ampicillin, and the regimen is narrowed to intravenous ampicillin. The oral agent that sensitivity
predicts is amoxicillin, which the corpus orders at 500 mg three times daily thirty-seven times.

**One insulin.** PT000169's next daily note reads "Switched to subcutaneous insulin regimen", so
the regimen added in preparation for that transition is subcutaneous.

Usage:
    python src/sampling/let_a_drug_be_given_by_a_route_it_exists_in.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class ARouteSettled(NamedTuple):
    """One sentence giving a drug by a route that drug has no formulation for."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


A_ROUTE_SETTLED: Tuple[ARouteSettled, ...] = (
    ARouteSettled("PT000005", 23, "daily_notes",
                  "Discharged home with oral ceftriaxone to complete 5‑day course",
                  "Discharged home to complete the 5‑day course of intramuscular ceftriaxone"),
    ARouteSettled("PT000137", 4, "hospital_course_narrative",
                  "discharged home on oral ampicillin",
                  "discharged home on oral amoxicillin"),
    ARouteSettled("PT000137", 4, "post_discharge_plan",
                  "Ampicillin 500 mg oral every 6 hours",
                  "Amoxicillin 500 mg oral three times daily"),
    ARouteSettled("PT000169", 13, "daily_notes",
                  "Added oral insulin regimen", "Added subcutaneous insulin regimen"),
    ARouteSettled("PT000322", 21, "subjective",
                  " in addition to the oral ceftriaxone prescribed at the prior visit,", ","),
    ARouteSettled("PT001032", 1, "post_discharge_plan",
                  "Complete 7‑day course of oral ceftriaxone as prescribed.",
                  "Complete the 7‑day antibiotic course with oral cefixime 200 mg once "
                  "daily as prescribed."),
    ARouteSettled("PT001170", 1, "post_discharge_plan",
                  "Complete the prescribed oral ceftriaxone course",
                  "Complete the prescribed oral cefixime course"),
    ARouteSettled("EV000092", 2, "daily_notes",
                  "oral artesunate commenced", "oral ACT commenced"),
    ARouteSettled("EV000443", 1, "daily_notes",
                  "Switched to oral artesunate after third IV dose.",
                  "Switched to oral ACT after third IV dose."),
)


class AnOralCourseOrdered(NamedTuple):
    """The oral agent a discharge plan completes its course with, and never ordered."""

    mrn: str
    at: int
    order: Dict[str, Any]


# Cefixime 200 mg once daily is the corpus's own oral cephalosporin, in 26 of its orders.
AS_THE_COURSE_IS_COMPLETED = {"drug_name": "cefixime", "dosage": 200.0, "dosage_unit": "mg",
                              "route": "oral", "frequency": "once daily",
                              "duration": "2 days to complete a 7-day course",
                              "adherence_status_verified": True}
AN_ORAL_COURSE_ORDERED: Tuple[AnOralCourseOrdered, ...] = (
    AnOralCourseOrdered("PT001032", 1, AS_THE_COURSE_IS_COMPLETED),
    AnOralCourseOrdered("PT001170", 1, AS_THE_COURSE_IS_COMPLETED),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: ARouteSettled) -> bool:
    """Write one route to one the drug exists in, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The sentence as written and as its own record settles it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def ordered(event: Dict[str, Any], row: AnOralCourseOrdered) -> bool:
    """Record the oral agent the discharge plan completes its course with, in place.

    Args:
        event: The visit whose orders are appended to in place.
        row: The order recorded.

    Returns:
        Whether it was recorded, which is `False` once the visit already orders that drug.
    """
    orders = event.get("medications") or []
    event["medications"] = orders
    if any(one.get("drug_name") == row.order["drug_name"] for one in orders):
        return False
    orders.append(dict(row.order))
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's drugs be given by routes they exist in.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    counted = {
        "a drug given by a route it has no formulation for":
            sum(settled(visit_of(row.mrn, row.at), row) for row in A_ROUTE_SETTLED
                if the_cohort_of(row.mrn) == cohort),
        "an oral course the plan names and never ordered":
            sum(ordered(visit_of(row.mrn, row.at), row) for row in AN_ORAL_COURSE_ORDERED
                if the_cohort_of(row.mrn) == cohort),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
    return written


def main() -> None:
    """Let every drug be given by a route it exists in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
