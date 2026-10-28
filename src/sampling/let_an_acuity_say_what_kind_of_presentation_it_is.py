"""Let an acuity say what kind of presentation its visit is.

`MetadataEvent.acuity` is assembled programmatically from the `EncounterPlanItem` it was expanded
from, so the two cannot disagree -- and in twenty-three visits they do, fourteen in the train
cohort and nine in eval, which `audit_emr_content` does not read. The audit auto-fixes every train
drift to the plan on the grounds that the plan is authoritative. That is right thirteen times out
of fourteen, and in eval the plan is the stale side more often than not, so all twenty-three are
settled by hand instead.

Fifteen records hold a chronic label on an illness nobody has chronically. `schema/base.py` states
the rule itself: a chronic acuity "is a null label with no chronic condition to be stable about". A
dog bite whose post-exposure prophylaxis is complete, a cholera with some dehydration, a
meningococcal meningitis, an enteric fever with suspected perforation, a typhoid fever and a
bacterial meningitis under treatment are all acute illnesses, and a tuberculous lymphadenitis
admitted to an inpatient ward at severe is not a routine follow-up either. Three more are an
illness evolving over weeks rather than a chronic one decompensating: a pulmonary tuberculosis
found from a cough of over two weeks, that cough itself once tuberculosis was excluded, and a neck
lump suspicious for malignancy. Each takes the plan's reading.

Eight plans are the stale side. Four call a closed limb fracture from a road traffic injury a
decompensation of a chronic disease, which it plainly is not. PT000132's visit 12 is the second
thyroid storm in a known hyperthyroid patient -- the note reads "This is the second episode,
occurring about thirty days after the thyroid storm treated in the emergency department", and visit
11, thirty days earlier, is that storm -- so the record's `Chronic - Acute Decompensation /
Exacerbation` is exactly what the visit is, and the plan's own summary still calling the
palpitations "new" is settled with it. EV000394's visit 2 is "the fourth such episode" of
life-threatening cholera on a background of diabetes and alcohol dependence, which is a
decompensation and not something evolving over weeks.

Two visits are ones where neither side is right, and both are tuberculosis admitted at severe
during a course already running: EV000177's visit 6, whose tuberculosis was confirmed at visits 3
and 4, and PT000463's visit 21, admitted two weeks ago with the lymphadenitis treated at visit 19.
Neither is a routine follow-up and neither is a new presentation. `let_one_course_be_started_once`
settles it: `the_visits_inside_a_running_course` names both, and a visit inside a running course is
a review, so both sides take the reading the corpus uses for exactly this -- a chronic illness
acutely decompensating. Taking the plan's `Acute / New Presentation` for PT000463 instead broke
`test_no_review_on_treatment_is_filed_as_a_new_presentation`, which is how the rule was found.

Usage:
    python src/sampling/let_an_acuity_say_what_kind_of_presentation_it_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_ACUITY_IS = "acuity"
ACUTE_NEW = "Acute / New Presentation"
SUBACUTE = "Subacute (Days-to-Weeks Evolving)"
CHRONIC_DECOMPENSATED = "Chronic - Acute Decompensation / Exacerbation"
CHRONIC_STABLE = "Chronic - Stable / Routine Follow-up"


class AsTheAcuityIsSettled(NamedTuple):
    """One visit whose acuity does not say what kind of presentation it is."""

    mrn: str
    at: int
    was: str
    instead: str
    because: str


AS_THE_RECORD_IS_SETTLED: Dict[str, Tuple[AsTheAcuityIsSettled, ...]] = {
    "train": (
        AsTheAcuityIsSettled("PT000026", 6, CHRONIC_STABLE, ACUTE_NEW,
                             "a dog bite whose prophylaxis is complete, called chronic"),
        AsTheAcuityIsSettled("PT000252", 11, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a meningococcal meningitis called chronic"),
        AsTheAcuityIsSettled("PT000325", 7, CHRONIC_STABLE, ACUTE_NEW,
                             "a cholera with dehydration called chronic"),
        AsTheAcuityIsSettled("PT000355", 14, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "severe dog bite injuries called chronic"),
        AsTheAcuityIsSettled("PT000386", 11, CHRONIC_STABLE, CHRONIC_DECOMPENSATED,
                             "a worsening spinal tuberculosis called a routine follow-up"),
        AsTheAcuityIsSettled("PT000393", 4, CHRONIC_DECOMPENSATED, SUBACUTE,
                             "an illness of weeks called chronic"),
        AsTheAcuityIsSettled("PT000456", 9, CHRONIC_STABLE, ACUTE_NEW,
                             "a cholera with dehydration called chronic"),
        AsTheAcuityIsSettled("PT000463", 21, CHRONIC_STABLE, CHRONIC_DECOMPENSATED,
                             "a severe illness admitted as a routine follow-up"),
        AsTheAcuityIsSettled("PT000534", 1, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "an enteric fever with suspected perforation called chronic"),
        AsTheAcuityIsSettled("PT000740", 2, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a cholera with dehydration called chronic"),
        AsTheAcuityIsSettled("PT000817", 2, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a cholera with dehydration called chronic"),
        AsTheAcuityIsSettled("PT000932", 2, CHRONIC_DECOMPENSATED, SUBACUTE,
                             "an illness of weeks called chronic"),
        AsTheAcuityIsSettled("PT001345", 1, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a bacterial meningitis under treatment called chronic"),
    ),
    "eval": (
        AsTheAcuityIsSettled("EV000009", 13, CHRONIC_STABLE, ACUTE_NEW,
                             "a typhoid fever called chronic"),
        AsTheAcuityIsSettled("EV000039", 7, CHRONIC_DECOMPENSATED, SUBACUTE,
                             "an illness of weeks called chronic"),
        AsTheAcuityIsSettled("EV000128", 19, CHRONIC_STABLE, ACUTE_NEW,
                             "a typhoid fever called chronic"),
        AsTheAcuityIsSettled("EV000177", 6, CHRONIC_STABLE, CHRONIC_DECOMPENSATED,
                             "a severe illness admitted as a routine follow-up"),
    ),
}

AS_THE_PLAN_IS_SETTLED: Dict[str, Tuple[AsTheAcuityIsSettled, ...]] = {
    "train": (
        AsTheAcuityIsSettled("PT000132", 12, ACUTE_NEW, CHRONIC_DECOMPENSATED,
                             "a second thyroid storm planned as a new presentation"),
        AsTheAcuityIsSettled("PT000463", 21, ACUTE_NEW, CHRONIC_DECOMPENSATED,
                             "a severe illness admitted as a routine follow-up"),
    ),
    "eval": (
        AsTheAcuityIsSettled("EV000066", 6, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a road traffic fracture planned as a decompensation"),
        AsTheAcuityIsSettled("EV000103", 8, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a road traffic fracture planned as a decompensation"),
        AsTheAcuityIsSettled("EV000153", 9, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a road traffic fracture planned as a decompensation"),
        AsTheAcuityIsSettled("EV000164", 24, CHRONIC_DECOMPENSATED, ACUTE_NEW,
                             "a road traffic fracture planned as a decompensation"),
        AsTheAcuityIsSettled("EV000177", 6, ACUTE_NEW, CHRONIC_DECOMPENSATED,
                             "a severe illness admitted as a routine follow-up"),
        AsTheAcuityIsSettled("EV000394", 2, SUBACUTE, CHRONIC_DECOMPENSATED,
                             "a fourth cholera on a chronic background planned as subacute"),
    ),
}

# The plan phrase PT000132's own note contradicts, settled with its acuity.
AS_THE_SUMMARY_FOLLOWS = ("described new, pounding palpitations",
                          "described pounding palpitations again")


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One entry of a record's expected event timeline, found by its event index."""
    return next((item for item in patient.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def settled(holder: Dict[str, Any], row: AsTheAcuityIsSettled) -> bool:
    """Write one acuity to what its visit is, in place.

    Args:
        holder: The visit's metadata, or the plan item, whichever holds the acuity.
        row: The two readings and the visit they belong to.

    Returns:
        Whether the acuity was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the field carries neither reading.
    """
    written = holder.get(WHERE_THE_ACUITY_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} is {written!r}, not {row.was!r}"
        raise ValueError(msg)
    holder[WHERE_THE_ACUITY_IS] = row.instead
    return True


def the_summary_settled(item: Dict[str, Any]) -> bool:
    """Say in a plan's summary that the palpitations had come back, as its own note does."""
    was, instead = AS_THE_SUMMARY_FOLLOWS
    summary = item.get("encounter_summary") or ""
    if was not in summary:
        return False
    item["encounter_summary"] = summary.replace(was, instead)
    return True


def _the_chart_settled(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's recorded acuities that do not say what their visit is.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_RECORD_IS_SETTLED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if settled(event["metadata"], row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if counts and not dry_run:
        write(path, chart)
    return counts


def _the_record_settled(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's plan items whose visits read them the other way.

    Raises:
        ValueError: If a measured record or its plan item is gone.
    """
    path = DATA_DIR / RECORD_FILES[cohort]
    patients: List[Dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    by_record = {one.get("mrn_no"): one for one in patients}
    counts: Dict[str, int] = {}
    for row in AS_THE_PLAN_IS_SETTLED[cohort]:
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if item is None:
            msg = f"No planned visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if settled(item, row):
            counts[row.because] = counts.get(row.because, 0) + 1
        if the_summary_settled(item):
            counts["a summary still calling a returning symptom new"] = 1
    if counts and not dry_run:
        write(path, patients)
    return counts


def main() -> None:
    """Let every acuity say what kind of presentation its own visit is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: {"chart": _the_chart_settled(cohort, arguments.dry_run),
                               "record": _the_record_settled(cohort, arguments.dry_run)}
                      for cohort in CHART_FILES}, indent=1))


if __name__ == "__main__":
    main()
