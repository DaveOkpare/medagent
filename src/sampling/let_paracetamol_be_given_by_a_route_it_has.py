"""Let paracetamol be given by a route it has, and stepped down to a dose it has.

Paracetamol has no intramuscular formulation. Five orders give it that way, 500 mg once, in
three outpatient renal colics and two emergency forearm fractures, and the corpus settles the
route itself: PT000136's plan, one of the five, reads "a single intravenous dose of paracetamol
500 mg", and the corpus writes 49 intravenous paracetamol orders elsewhere. So the route becomes
intravenous, and the four notes that say intramuscular or IM follow it.

Two of the five step down to a dose paracetamol does not have. Their duration reads "single dose
then oral 50 mg three times daily for 5 days", which is a diclofenac step-down: the corpus uses
that exact string for eight diclofenac orders, where 50 mg three times daily is right, and the
renal-colic template was swapped to paracetamol without the dose following. PT000136's own
paracetamol order already reads 500 mg, and no adult in the corpus takes a paracetamol dose under
a gram anywhere else, so the fifty becomes five hundred -- in the duration and in the one plan
that writes it out.

Usage:
    python src/sampling/let_paracetamol_be_given_by_a_route_it_has.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"
BY_INJECTION = "intramuscular"
BY_INFUSION = "intravenous"
A_DICLOFENAC_STEP_DOWN = "single dose then oral 50 mg three times daily for 5 days"
WHAT_PARACETAMOL_STEPS_DOWN_TO = "single dose then oral 500 mg three times daily for 5 days"


class AsARouteIsGiven(NamedTuple):
    """One paracetamol order by a route it has no formulation for, with the prose that says so.

    `said` is empty where the note names no route for it, which is the case for the one order
    whose own plan already reads intravenous.
    """

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_A_ROUTE_IS_GIVEN: Dict[str, Tuple[AsARouteIsGiven, ...]] = {
    "train": (
        AsARouteIsGiven("PT000086", 18, "plan",
                        f"paracetamol 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg intramuscular",
                        f"paracetamol 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg intravenous"),
        AsARouteIsGiven("PT000136", 16, "plan", "", ""),
        AsARouteIsGiven("PT000313", 15, "plan",
                        f"paracetamol 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg IM single dose, then"
                        f" 50{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg orally",
                        f"paracetamol 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg IV single dose, then"
                        f" 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg orally"),
    ),
    "eval": (
        AsARouteIsGiven("EV000103", 8, "daily_notes",
                        "an intramuscular dose of paracetamol",
                        "an intravenous dose of paracetamol"),
        AsARouteIsGiven("EV000154", 17, "plan",
                        f"paracetamol 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg IM once now",
                        f"paracetamol 500{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg IV once now"),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def given_by_a_route_it_has(event: Dict[str, Any]) -> Dict[str, int]:
    """Move a visit's intramuscular paracetamol onto the route it has, in place.

    Returns:
        What moved in the orders, empty where the visit has already settled.
    """
    moved: Dict[str, int] = {}
    for order in event.get("medications") or ():
        if (order.get("route") != BY_INJECTION
                or "paracetamol" not in (order.get("drug_name") or "").lower()):
            continue
        order["route"] = BY_INFUSION
        moved["an order by a route it has"] = moved.get("an order by a route it has", 0) + 1
        if order.get("duration") == A_DICLOFENAC_STEP_DOWN:
            order["duration"] = WHAT_PARACETAMOL_STEPS_DOWN_TO
            moved["a step-down to a dose it has"] = moved.get("a step-down to a dose it has",
                                                              0) + 1
    return moved


def said_by_a_route_it_has(event: Dict[str, Any], row: AsARouteIsGiven) -> int:
    """Name the route in the prose that said the other one, in place.

    Returns:
        How many sentences moved, which is nought where the row names no prose.
    """
    if not row.said:
        return 0
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> Dict[str, int]:
    """Move every paracetamol one cohort's roster names onto a route it has.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    written: Dict[str, int] = {}
    for row in AS_A_ROUTE_IS_GIVEN[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        counted = given_by_a_route_it_has(event)
        if said_by_a_route_it_has(event, row):
            counted["the prose naming the route"] = 1
        for because, count in counted.items():
            written[because] = written.get(because, 0) + count
    if written:
        corpus_files.write(path, charts)
    return written


def main() -> Dict[str, Dict[str, int]]:
    """Move every paracetamol the roster names onto a route it has.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: written for cohort in CHART_FILES if (written := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
