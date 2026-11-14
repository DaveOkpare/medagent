"""Let a note say a chronic drug was continued where its record already holds it.

A note that says a drug was started is checkable against the visits before it. Most of the time
the claim is right even when the drug appears earlier, because an acute drug is started afresh at
every admission: a paracetamol, an antibiotic, a bag of fluid. Asking the question without that
distinction reports 29 passages in the eval cohort alone, nearly all of them a new course of
something the patient has had before.

What cannot be started twice is a drug an earlier visit put the patient on for good. Restricting
the question to a drug whose earlier order reads indefinite, long-term, lifelong or ongoing
leaves 28, and reading those leaves 11: the same drug, at the same dose, by the same route, at
the same frequency, said to be started at a visit whose predecessor already prescribed it. The
other 17 change something -- a furosemide moved to the intravenous route during a decompensation,
a nebulised salbutamol in an exacerbation -- and starting those is a real clinical act.

Each of the 11 keeps its sentence and changes its verb. Two need more than the verb. PT000731's
"Initiated tenofovir 300 mg od and morphine oral solution 5 mg q6h" starts two drugs in one
clause and only the tenofovir is old, so the morphine keeps its own initiation. And EV000240's
hypertensive emergency says its whole three-drug regimen "was started" where two of the three
were already long-term and the losartan is the new one, so the regimen is continued and the
losartan added.

Usage:
    python src/sampling/let_a_chronic_drug_be_continued_not_started.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"


class AsADrugIsContinued(NamedTuple):
    """One claim that a chronic drug was started, and the visit that already prescribed it."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str
    ordered_at: int


def mg(figure: float) -> str:
    """A dose with the narrow space the corpus writes before its unit."""
    return f"{figure:g}{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg"


AS_A_DRUG_IS_CONTINUED: Dict[str, Tuple[AsADrugIsContinued, ...]] = {
    "train": (
        AsADrugIsContinued("PT000178", 26, "hospital_course_narrative",
                           f"initiated tenofovir disoproxil fumarate {mg(300)} orally once",
                           f"continued tenofovir disoproxil fumarate {mg(300)} orally once", 25),
        AsADrugIsContinued("PT000357", 13, "hospital_course_narrative",
                           f"oral bisoprolol {mg(5)} was commenced",
                           f"oral bisoprolol {mg(5)} was continued", 12),
        AsADrugIsContinued("PT000364", 14, "plan",
                           f"He will be started on atorvastatin {mg(20)}",
                           f"He will be continued on atorvastatin {mg(20)}", 10),
        AsADrugIsContinued("PT000442", 2, "hospital_course_narrative",
                           f"Tenofovir {mg(300)} PO od was started",
                           f"Tenofovir {mg(300)} PO od was continued", 1),
        AsADrugIsContinued("PT000442", 4, "hospital_course_narrative",
                           f"Tenofovir {mg(300)} daily was started",
                           f"Tenofovir {mg(300)} daily was continued", 2),
        AsADrugIsContinued("PT000463", 9, "hospital_course_narrative",
                           "Quetiapine was initiated", "Quetiapine was continued", 7),
        AsADrugIsContinued("PT000495", 10, "hospital_course_narrative",
                           f"Oral carbamazepine {mg(200)} BID was started",
                           f"Oral carbamazepine {mg(200)} BID was continued", 8),
        AsADrugIsContinued("PT000496", 13, "hospital_course_narrative",
                           f"Tenofovir {mg(300)} daily was started",
                           f"Tenofovir {mg(300)} daily was continued", 7),
        AsADrugIsContinued("PT000730", 2, "hospital_course_narrative",
                           f"oral levodopa/carbidopa {mg(100)} TID was started",
                           f"oral levodopa/carbidopa {mg(100)} TID was continued", 1),
        # Two drugs in one clause, and only the tenofovir is old.
        AsADrugIsContinued("PT000731", 7, "hospital_course_narrative",
                           f"Initiated tenofovir {mg(300)}"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}od and morphine oral solution",
                           f"Continued tenofovir {mg(300)}"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}od and initiated morphine oral"
                           " solution", 6),
    ),
    "eval": (
        # Two of the three were long-term already; the losartan is the one that is new.
        AsADrugIsContinued("EV000240", 3, "hospital_course_narrative",
                           f"hydrochlorothiazide {mg(25)}) was started",
                           f"hydrochlorothiazide {mg(25)}) was continued with losartan added", 2),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def continued(event: Dict[str, Any], row: AsADrugIsContinued) -> int:
    """Say the drug was continued, in place.

    Returns:
        How many claims moved, which is nought once the note has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> int:
    """Settle every claim one cohort's roster names.

    Raises:
        ValueError: If a measured visit, or the visit that already prescribed the drug, is gone.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    moved = 0
    for row in AS_A_DRUG_IS_CONTINUED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None or the_visit_at(charts, row.mrn, row.ordered_at) is None:
            msg = f"No visit {row.at} of {row.mrn}, or no visit {row.ordered_at} holding the drug"
            raise ValueError(msg)
        moved += continued(event, row)
    if moved:
        corpus_files.write(path, charts)
    return moved


def main() -> Dict[str, int]:
    """Settle every claim the roster names.

    Returns:
        How many moved in each cohort, empty where none did.
    """
    return {cohort: moved for cohort in CHART_FILES if (moved := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
