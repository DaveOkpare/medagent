"""Let a count be one the counts either side of it allow.

Three records state a CD4 count that both its neighbours refute, and two more argue from a band
their own last count denies. A CD4 count moves slowly. An acute illness depresses it, by roughly
half at worst, and it recovers over months; it does not fall to a tenth of a stable baseline and
return within weeks, and it does not climb four hundred cells in two months.

The counts:

PT000054's fifteenth visit, an emergency attendance for fever and night sweats, reports a CD4 of
under 50. Her count was 486 two weeks earlier and 486 again five months later, with sixteen
readings between 340 and 620 across seven years and no change of therapy. A count of under 50 is
also an AIDS-defining threshold the rest of the visit then argues from: the assessment calls her
profoundly immunocompromised and the plan starts cotrimoxazole "(CD4 <200)". The figure is put at
250, about half the baseline on either side, which is what sepsis does to a count and what the
record's own neighbours allow. The prophylaxis stays, because WHO gives it for a stage 3
presentation whatever the count, and the plan now says so.

PT000167's thirtieth visit reports 120, between 620 six months before and 452 six weeks after. It
is put at 310, and the infection it is used to explain -- a bacterial pneumonia -- goes back to
being community-acquired rather than opportunistic.

Its twentieth reports a point-of-care count under 150 during a severe sepsis, between readings of
550 and 560. A septic illness halves a count; it does not take three quarters of one. That is put
at 290, and the visit stops calling the HIV uncontrolled.

PT000260's fifteenth visit reports 560 sixty days after a documented virological failure at 142
with a viral load of 86,000. The failure is the richly recorded side: a lab row, an assessment, a
highlight, a restarted prophylaxis and a regimen review all rest on the 142, while nothing but the
lab row rests on the 560. So the 560 moves, to 210 -- an early rise after resuppression, climbing
to 520 a year later, which is the next count the record holds. The viral load stays suppressed,
because a dolutegravir switch does that inside two months even when the count has not caught up.

The bands:

PT000054's fifteenth visit and PT000167's fifteenth both argue from "CD4 <200" while ordering the
count that would establish it. The last count each record holds is 486 and 550. Both say so
instead, and PT000167's lab highlight stops reporting a result its own panel does not contain.

What the measurement refuted. One more passage reads "cryptococcal antigen only if CD4 <200" in a
record whose count is 650. It is not a claim: the same sentence closes with "not indicated now".
A threshold named in order to be ruled out is the chart working properly.

Another reads "CD4 <50" in a record whose only other count is 486. That count is five and a half
years earlier, and the visit is a life-threatening sepsis with a haemoglobin of 4 and an
AIDS-defining diagnosis coded beside it. A count that old says nothing about today, so a band is
only refuted by a count within about a year of it.

Usage:
    python src/sampling/let_a_count_be_one_its_neighbours_allow.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

A_COUNT_OF_HELPER_CELLS = re.compile(r"\bCD4\b", re.IGNORECASE)
IT_MEASURES_A_SHARE = re.compile(r"%|percent|ratio", re.IGNORECASE)
AS_A_FIGURE_IS_WRITTEN = re.compile(r"(\d{1,4})")
AS_A_COUNT_IS_WRITTEN_IN_PROSE = re.compile(
    r"CD4[^0-9<>≤≥%]{0,34}?(\d{1,4})\s*cells", re.IGNORECASE)
# A count this far below both its neighbours is not a fall the immune system makes and undoes.
A_NEIGHBOUR_REFUTES_A_COUNT_UNDER = 0.5

THE_LAB_HIGHLIGHTS = "the planned lab highlights"


class AResultTheSeriesRefutes(NamedTuple):
    """One reported count the readings either side of it do not allow."""

    mrn: str
    at: int
    panel: str
    metric: str
    was: str
    instead: str
    abnormal: bool


# A creatinine, like a count, is read against its own series. Two visits report one their
# neighbours refute: a routine monitoring panel calling a man normal three weeks before and after
# readings of 227 and 228, and an admission screen calling a woman normal the day after a 405 and
# a month before the next one, with its own narrative calling the 142 beside it an improvement.
#
# Four more records were measured and are right. PT000125 runs normal except for two cholera
# admissions with severe dehydration; PT000250's three raised runs are a urinary infection and two
# hypertensive emergencies, one of which codes the acute injury itself; PT000406's are a
# hyperosmolar state and a urinary infection in an eighty-five-year-old; PT000495's one low reading
# sits inside the normal range. A kidney that fails and recovers with each acute illness is a chart
# working properly.
AS_THE_RESULT_READS: Tuple[AResultTheSeriesRefutes, ...] = (
    AResultTheSeriesRefutes("PT000054", 15, "CD4 Count", "CD4+ T‑cell count",
                            "<50 cells/µL", "250 cells/µL", True),
    AResultTheSeriesRefutes("PT000260", 15, "HIV Monitoring", "CD4 Count",
                            "560 cells/µL", "210 cells/µL", True),
    AResultTheSeriesRefutes("PT000073", 18, "Routine Monitoring Panel (CBC + CMP + Vitamin D)",
                            "Serum Creatinine", "1.0 mg/dL", "2.6 mg/dL", True),
    AResultTheSeriesRefutes("PT000295", 10, "Admission Screen", "Creatinine",
                            "96 umol/L", "405 umol/L", True),
    AResultTheSeriesRefutes("PT000295", 10, "Full Blood Count", "Creatinine",
                            "142 umol/L", "405 umol/L", True),
)


class APassageQuotingTheCount(NamedTuple):
    """One passage arguing from a count or a band the record's own readings deny."""

    mrn: str
    at: int
    where: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[APassageQuotingTheCount, ...] = (
    APassageQuotingTheCount(
        "PT000054", 15, "assessment",
        "in an immunocompromised patient with CD4 <50 raises",
        "in a patient whose CD4 count has fallen to 250 from 486 two weeks ago raises"),
    APassageQuotingTheCount(
        "PT000054", 15, "plan",
        "orally daily (CD4 <200) pending definitive diagnosis",
        "orally daily (WHO clinical stage 3 presentation) pending definitive diagnosis"),
    APassageQuotingTheCount(
        "PT000054", 15, THE_LAB_HIGHLIGHTS,
        "CD4 count estimated <50 cells/µL",
        "CD4 count 250 cells/µL, down from 486 two weeks ago"),
    APassageQuotingTheCount(
        "PT000167", 15, "assessment",
        "in the setting of uncontrolled HIV (CD4 <200) with leukopenia",
        "in the setting of HIV with a CD4 count of 550 cells/µL at the last check, with "
        "leukopenia"),
    APassageQuotingTheCount(
        "PT000167", 15, THE_LAB_HIGHLIGHTS,
        "CD4 count <200 cells/µL",
        "CD4 count pending; last count 550 cells/µL"),
    APassageQuotingTheCount(
        "PT000295", 10, "hospital_course_narrative",
        "Renal function remained impaired but improved modestly (creatinine 142\u202fµmol/L)",
        "Renal function remained impaired and unchanged (creatinine 405\u202fµmol/L)"),
    APassageQuotingTheCount(
        "PT000167", 20, "objective",
        " CD4 count <150 cells/µL (from point‑of‑care).",
        " CD4 count 290 cells/µL (from point‑of‑care)."),
    APassageQuotingTheCount(
        "PT000167", 20, "assessment",
        "in the setting of uncontrolled HIV (CD4 <150).",
        "in the setting of HIV with a point‑of‑care CD4 of 290 cells/µL."),
    APassageQuotingTheCount(
        "PT000167", 20, THE_LAB_HIGHLIGHTS,
        "CD4 count <150 cells/µL", "CD4 count 290 cells/µL (point‑of‑care)"),
    APassageQuotingTheCount(
        "PT000167", 30, "objective", "CD4 count 120 cells/µL", "CD4 count 310 cells/µL"),
    APassageQuotingTheCount(
        "PT000167", 30, "assessment",
        "an opportunistic respiratory infection (likely bacterial pneumonia)",
        "a community-acquired respiratory infection (likely bacterial pneumonia)"),
    APassageQuotingTheCount(
        "PT000167", 30, "assessment",
        "patient with CD4 120 cells/µL", "patient with CD4 310 cells/µL"),
    APassageQuotingTheCount(
        "PT000167", 30, THE_LAB_HIGHLIGHTS,
        "CD4 count 120 cells/µL", "CD4 count 310 cells/µL"),
)


def the_counts_in(encounter: Dict[str, Any]) -> List[int]:
    """Every CD4 count one visit reports, from its panels first and its prose only if it has none.

    A visit that files the count in a panel also recites it in prose, so reading both would weigh
    one visit twice.

    Args:
        encounter: The visit.

    Returns:
        The counts, in the order they are written.
    """
    counted = [int(found.group(1))
               for panel in encounter.get("lab_results") or ()
               for metric in panel.get("metrics") or ()
               if A_COUNT_OF_HELPER_CELLS.search(str(metric.get("name") or ""))
               and not IT_MEASURES_A_SHARE.search(str(metric.get("name") or ""))
               for found in [AS_A_FIGURE_IS_WRITTEN.search(str(metric.get("observed_value") or ""))]
               if found]
    if counted:
        return counted
    said = json.dumps(encounter.get("note"), ensure_ascii=False)
    return [int(found.group(1)) for found in AS_A_COUNT_IS_WRITTEN_IN_PROSE.finditer(said)]


def the_counts_their_neighbours_refute(
        encounters: Sequence[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """Every count in one record that both the counts either side of it refute.

    Args:
        encounters: The patient's visits.

    Returns:
        One row per count, as the event number and the count.
    """
    series = sorted(((_when(one), (one.get("metadata") or {}).get("event_index"), min(counted))
                     for one in encounters for counted in [the_counts_in(one)] if counted),
                    key=lambda row: -row[0])
    refuted = []
    for place in range(1, len(series) - 1):
        before, here, after = series[place - 1], series[place], series[place + 1]
        if here[2] < min(before[2], after[2]) * A_NEIGHBOUR_REFUTES_A_COUNT_UNDER:
            refuted.append((here[1], here[2]))
    return refuted


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def the_result_settled(encounters: Sequence[Dict[str, Any]],
                       row: AResultTheSeriesRefutes) -> Optional[bool]:
    """Put one reported count where its own series allows, in place.

    Args:
        encounters: The patient's visits.
        row: The result, and how it should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    for panel in _the_panels_of(encounters, row.at, row.panel):
        for metric in panel.get("metrics") or ():
            if str(metric.get("name")) != row.metric:
                continue
            if str(metric.get("observed_value")) == row.instead:
                return None
            if str(metric.get("observed_value")) != row.was:
                return False
            metric["observed_value"] = row.instead
            metric["is_abnormal"] = row.abnormal
            return True
    return False


def _the_panels_of(encounters: Sequence[Dict[str, Any]], at: int,
                   panel: str) -> List[Dict[str, Any]]:
    """Every panel of one named kind at one visit."""
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == at), None)
    return [one for one in (visit or {}).get("lab_results") or ()
            if str(one.get("panel_name")) == panel]


def the_passage_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                        row: APassageQuotingTheCount) -> Optional[bool]:
    """Put one passage on the count the record holds, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.
        row: The passage, and how it should read.

    Returns:
        `True` where it was settled, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    if row.where == THE_LAB_HIGHLIGHTS:
        listed = ((_the_planned_visit(patient, row.at) or {}).get("key_highlights")
                  or {}).get("lab_highlights")
        if listed is None:
            return False
        if row.instead in listed:
            return None
        if row.was not in listed:
            return False
        listed[listed.index(row.was)] = row.instead
        return True
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    body = ((visit or {}).get("note") or {}).get("note") or {}
    written = str(body.get(row.where) or "")
    if row.instead in written:
        return None
    if written.count(row.was) != 1:
        return False
    body[row.where] = written.replace(row.was, row.instead)
    return True


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline holds no such event."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") == at:
            return entry
    return None


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's counts against the readings either side of them."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    held = {str(patient["mrn_no"]): patient for patient in patients}
    counted = {"a reported count its own series refutes": 0,
               "a passage arguing from a count the record denies": 0}
    for result in AS_THE_RESULT_READS:
        if result.mrn not in held:
            continue
        settled = the_result_settled(emr.get(result.mrn) or [], result)
        if settled is None:
            continue
        key = "a reported count its own series refutes" if settled else "RESULTS NOT FOUND"
        counted[key] = counted.get(key, 0) + 1
    for passage in AS_THE_PASSAGE_READS:
        if passage.mrn not in held:
            continue
        settled = the_passage_settled(held[passage.mrn], emr.get(passage.mrn) or [], passage)
        if settled is None:
            continue
        key = ("a passage arguing from a count the record denies" if settled
               else "PASSAGES NOT FOUND")
        counted[key] = counted.get(key, 0) + 1
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a count be one its neighbours allow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
