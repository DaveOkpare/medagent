"""Judge an adult's result against an adult's reference band.

A hundred and thirty-six results in thirty-two records print a child's reference band beside an
adult's result: a creatinine of 167 micromoles measured against 16-40, a mean cell volume of 94
femtolitres against 70-86, a white cell count against 5-15. Those five bands are the paediatric
ones `let_a_childs_blood_count_be_a_childs` and `audit_emr_content` know, and the records are
patients from eighteen to eighty-seven.

The band is what moves, and for the plainest reason: the patient is an adult, so an adult's band is
the only one the result can be read against. Each replacement is the band the corpus itself uses
for that metric in its other adult panels, counted rather than chosen -- a creatinine against
53-106 micromoles in 3,969 of them, a mean cell volume against 80-100 femtolitres in 7,058, a mean
cell haemoglobin against 27-33 picograms in 6,573, a white cell count against 4.0-11.0 in 495, and
a haemoglobin against 12.0-16.0 grams per decilitre, which is the plurality for both sexes.

The flags are nobody's work here. `let_each_result_be_flagged_by_its_own_range` reads each value
against the band printed beside it, and running it after this pass settles them: 35 results were
called abnormal only because a child's band said so and are normal for an adult -- a creatinine of
68 in a man of forty-eight, a mean cell volume of 89 -- and 44 were called normal by a band that
did not apply. Of those 44, thirty-three are a microcytosis or a hypochromia the figures plainly
show: PT001016 runs a mean cell volume of 70.9 with a cell haemoglobin of 25.0, PT001300 72.1, and
PT001444 71. A band that calls those normal is the only thing hiding an iron deficiency the panel
measured. Five are a mild anaemia, which 10.9 grams per decilitre at eighty-seven is.

Measured and left: six creatinines of 34 to 40 micromoles, in adults from thirty-two to
seventy-eight, which the record calls normal and no adult band can. There the figure is the child's
and not only the band, and two of them say so themselves -- PT001241's panel derives an estimated
filtration of 91 from a creatinine of 37, and PT001443's a filtration of 96 from 36, where
CKD-EPI at those ages gives both closer to 120. A filtration of 91 and 96 is what a creatinine near
55 to 60 produces, so the figure wants re-deriving from the rate beside it, which is a repair with
its own arithmetic and its own pass.

Usage:
    python src/sampling/let_an_adults_result_be_judged_against_an_adults_band.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}
# The paediatric band each metric carries, which an adult's panel cannot be read against.
A_CHILDS_BAND = {
    "Creatinine": "16-40 umol/L",
    "White cell count": "5-15 x10^9/L",
    "Haemoglobin": "10.5-13.5 g/dL",
    "Mean Cell Volume": "70-86 fL",
    "Mean Cell Haemoglobin": "24-30 pg"}
# Below this age the paediatric band is the right one.
AN_ADULT = 18.0
# How many other adult panels a band needs before it is the corpus's answer for that metric.
A_BAND_MUST_BE_USED = 20
A_YEAR_OF = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365.25}
AN_OFFSET = re.compile(r"-?(\d+(?:\.\d+)?)\s*(year|month|week|day)s?")

# What the census above found, so that a test can hold the corpus to it.
RESULTS_AGAINST_A_CHILDS_BAND = 136
THE_RECORDS_THEY_SIT_IN = 32
THE_VISITS_THEY_SIT_IN = 34
OF_THOSE_CALLED_ABNORMAL_ONLY_BY_THAT_BAND = 35
OF_THOSE_CALLED_NORMAL_BY_A_BAND_THAT_DID_NOT_APPLY = 44
CREATININES_WHOSE_FIGURE_IS_ALSO_A_CHILDS = 6
# The six readings sit in five visits, because PT001241's panel records its 37 twice. Each is a
# creatinine this pass gave an adult's band and whose figure no adult band can call normal, named
# as the record, the visit and the reading.
AS_A_LOW_CREATININE_IS_LEFT: Tuple[Tuple[str, int, str], ...] = (
    ("PT000779", 1, "34 umol/L"),
    ("PT000998", 1, "40 umol/L"),
    ("PT000998", 2, "40 umol/L"),
    ("PT001241", 1, "37 \u00b5mol/L"),
    ("PT001443", 1, "36 \u00b5mol/L"),
)
# Corpus-wide, 204 adult creatinines sit under the floor of whatever band is printed beside them,
# in both milligrams per decilitre and micromoles; the six above are only the ones this pass's own
# band move exposed, and the rest are a class of their own.
ADULT_CREATININES_UNDER_THEIR_OWN_FLOOR = 204


def the_years_before(offset: Any) -> float:
    """How long before today a visit's date offset puts it.

    Args:
        offset: The offset as the metadata holds it.

    Returns:
        The interval in years.
    """
    return sum(float(figure) * A_YEAR_OF[unit]
               for figure, unit in AN_OFFSET.findall(str(offset or "")))


def the_age_at(record: Dict[str, Any], visit: Dict[str, Any]) -> float:
    """How old the patient was at one visit.

    Args:
        record: The patient, read for the header age.
        visit: The visit, read for its date offset.

    Returns:
        The age in years.
    """
    return float(record.get("age") or 0) - the_years_before(
        (visit.get("metadata") or {}).get("date_offset"))


def every_metric_of(visit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every metric of every panel of one visit.

    Args:
        visit: The visit.

    Returns:
        The metrics, in place.
    """
    return [metric for panel in visit.get("lab_results") or ()
            for metric in panel.get("metrics") or ()]


def the_bands_the_corpus_uses(cohorts: Any) -> Dict[str, str]:
    """The band the corpus reads each of these metrics against in its other adult panels.

    Args:
        cohorts: Each cohort's chart paired with its patients by record number.

    Returns:
        The band per metric, for every metric enough adult panels agree on.
    """
    votes: Dict[str, Counter] = defaultdict(Counter)
    for chart, by_record in cohorts:
        for mrn, visits in chart.items():
            record = by_record.get(mrn)
            if record is None:
                continue
            for visit in visits:
                if the_age_at(record, visit) < AN_ADULT:
                    continue
                for metric in every_metric_of(visit):
                    name, band = metric.get("name"), metric.get("reference_range")
                    if name in A_CHILDS_BAND and band != A_CHILDS_BAND[name]:
                        votes[name][band] += 1
    settled = {}
    for name, counted in votes.items():
        best = max(counted.values())
        if best >= A_BAND_MUST_BE_USED:
            settled[name] = sorted(band for band, count in counted.items() if count == best)[0]
    return settled


def the_results_against_a_childs_band(record: Dict[str, Any],
                                      encounters: Any) -> List[Tuple[int, str, Any]]:
    """Every result of one patient read against a child's band after they grew up.

    Args:
        record: The patient.
        encounters: Their visits.

    Returns:
        One row per result, as the event index, the metric and the value.
    """
    found = []
    for visit in encounters or ():
        if the_age_at(record, visit) < AN_ADULT:
            continue
        for metric in every_metric_of(visit):
            if A_CHILDS_BAND.get(metric.get("name")) == metric.get("reference_range"):
                found.append(((visit.get("metadata") or {}).get("event_index"),
                              metric["name"], metric.get("observed_value")))
    return found


def judged_against_an_adults_band(record: Dict[str, Any], visit: Dict[str, Any],
                                  bands: Dict[str, str]) -> int:
    """Read one adult visit's results against an adult's bands, in place.

    Args:
        record: The patient.
        visit: The visit, whose panels are corrected.
        bands: The band the corpus uses per metric.

    Returns:
        How many results changed.
    """
    if the_age_at(record, visit) < AN_ADULT:
        return 0
    changed = 0
    for metric in every_metric_of(visit):
        name = metric.get("name")
        if A_CHILDS_BAND.get(name) != metric.get("reference_range") or name not in bands:
            continue
        metric["reference_range"] = bands[name]
        changed += 1
    return changed


def _settle(dry_run: bool) -> Dict[str, int]:
    """Read every adult's result against an adult's band."""
    charts, rosters = {}, {}
    for cohort, (chart_file, record_file) in COHORT_FILES.items():
        charts[cohort] = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        rosters[cohort] = {record["mrn_no"]: record for record in
                           json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))}
    bands = the_bands_the_corpus_uses([(charts[cohort], rosters[cohort]) for cohort in COHORT_FILES])
    counted: Counter = Counter()
    for cohort in COHORT_FILES:
        for mrn, visits in charts[cohort].items():
            record = rosters[cohort].get(mrn)
            if record is None:
                continue
            for visit in visits:
                moved = judged_against_an_adults_band(record, visit, bands)
                if moved:
                    counted["a result read against an adult's band"] += moved
                    counted["visits"] += 1
    if counted and not dry_run:
        for cohort, (chart_file, _) in COHORT_FILES.items():
            write(DATA_DIR / chart_file, charts[cohort])
    return dict(counted)


def main() -> None:
    """Let an adult's result be judged against an adult's band."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
