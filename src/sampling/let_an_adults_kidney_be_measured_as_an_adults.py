"""
Lifts 173 adult creatinines out of a child's range and settles the 227 bands they are read against.

**A creatinine no adult body makes.** Measured against the reference range printed beside it, 233
adult creatinine results sit below their own floor -- but 232 of the 233 are flagged abnormal, so
the flag agrees with the figure and nothing in the record contradicts itself. The corpus's own
distribution names the real fault: adult creatinines cluster from 40 micromoles a litre upward
(196 results at 40 to 44, 1475 at 50 to 54) and are sparse below it, so a figure under forty is
one no adult body makes. There are 173 of them, 14 to 39 micromoles a litre in patients of
twenty-nine to ninety-two. The 80 results between forty and their printed floor are left alone:
low-normal is what a small elderly adult measures.

**Why no pass saw them.** `hold_the_creatinine_to_its_rate` keeps a creatinine and the filtration
rate beside it consistent, and 14 micromoles a litre genuinely does give a rate of 120 under
CKD-EPI, so the pair agrees. `hold_the_kidney_on_its_level` then clamps the rate at its ceiling of
120, which hides the absurdity rather than showing it: an estimated filtration rate of 120 in a
ninety-year-old. The pair is self-consistent and both halves of it are wrong.

**A series is the thing that moves, not a figure.** Most of these sit at the foot of a falling
series -- a kidney injury recovering, 357 then 186 then 155 then 72 then 19 -- so replacing each
figure with a sensible one on its own would turn "creatinine fell to 71 and then 25" into a rise
and flatten a four-day trend into one value. Each series is taken whole, inside the one panel and
the one printed band it runs in: where the series never reaches an adult level it is lifted
bodily, so its lowest point reaches the band's floor; where only its tail falls through the floor
that tail is mapped onto the foot of the band, keeping its order and its direction. Forty-three
series were lifted whole and twenty-seven had a tail lifted. No figure was lowered, no rise became
a fall and no fall became a rise.

**The band these are read against.** 227 adult results are judged against a child's reference
range, in fifteen spellings the corpus also prints for children -- 22-55, 18-45, 16-40, 14-35 and
26-65 micromoles a litre, 0.3-0.7, 0.18-0.45 and 0.25-0.62 milligrams a decilitre. Each becomes
the band this corpus prints for adults most often in that scale: 53-106 umol/L, which it uses 4014
times, and 0.6-1.2 mg/dL, which it uses 1348. A value already written for an adult keeps its
figure and only gains the right band, so a raised creatinine stays raised.

**What follows a lifted figure.** Every estimated filtration rate in a panel whose creatinine
moved is recomputed from it with `data.derived_results.filtration_rate` rather than imputed, and
clamped at the 120 this corpus reports as its ceiling; the rate now runs from 42 to 120 across the
set, against a median of 92. Every flag is re-read with `data.lab_values.outside_range`. And 23
passages in 16 places quote one of these figures and are brought to it.

**A urine creatinine is a different analyte.** Two results in one visit read "2.8 mg/dL": a serum
creatinine, which against 0.6-1.2 is raised and flagged, and a urine creatinine, which against the
30-120 its own specimen is measured in is low. They are not one measurement, and the second is not
an adult's serum creatinine written low, so this pass reads serum only -- no urine, no dialysate,
no cerebrospinal fluid, no clearance, no kinase, no ratio. A band whose numbers contradict its own
unit, a ceiling of 120 under a mg/dL label, is a unit fault this pass leaves to the pass that owns
units.

**What was refuted.** None of the 116 records holding an implausible figure carries a coded kidney
diagnosis, so a normal creatinine contradicts no diagnosis any of them states; the 23 that mention
a kidney in passing do so in a drug caution or a return precaution. None of them is pregnant --
every header reads "No current or prior pregnancy" or "Not applicable" -- so the fall a pregnancy
brings explains none of these. Thirteen visits mention cachexia, paralysis or liver failure, which
do lower a creatinine, but none by the margin seen here: a wasted body measures forty or fifty
micromoles a litre, not fourteen.

Usage:
    python src/sampling/let_an_adults_kidney_be_measured_as_an_adults.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.derived_results import MICROMOLES_PER_MG_PER_DL, filtration_rate
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

AN_ADULT = 18.0
# No adult body makes a creatinine below this, in micromoles a litre.
AN_ADULTS_FLOOR_IS_AT_LEAST = 40.0
# A band whose ceiling is under this is a child's, whatever patient it is printed for.
A_BANDS_CEILING_IS_AT_LEAST = 80.0
# The band this corpus prints for adults most often, in each scale it writes creatinines in.
THE_ADULT_BAND = {"umol": (53.0, 106.0), "mg": (0.6, 1.2)}
# The highest rate this corpus reports, which `hold_the_kidney_on_its_level` also holds to.
THE_HIGHEST_RATE_REPORTED = 120.0
# A lifted tail sits at least this far under the lowest figure its series keeps.
A_MARGIN_UNDER_THE_NEIGHBOUR = {"umol": 4.0, "mg": 0.03}
# ...or a quarter of the way from that figure down to the band's floor, whichever is the wider gap.
A_QUARTER_OF_THE_WAY_DOWN = 4
PLACES = {"umol": 0, "mg": 2}

# What the census measured, so a test can say the pass still answers the class it was built for.
ADULT_CREATININES_BELOW_THEIR_PRINTED_FLOOR = 233
OF_THOSE_FLAGGED_ABNORMAL = 232
FIGURES_NO_ADULT_BODY_MAKES = 173
LEFT_AS_LOW_NORMAL = 80
# Settling the bands puts more figures under a floor than were under one before, because a value
# an adult's band calls low a child's band called normal. None of them is under forty. One has
# since left the class: PT000031's 0.47 mg/dL was flagged abnormal beside a note calling the same
# result "normal renal function", and the rate that note states is the one 0.65 gives.
LOW_NORMAL_ONCE_THE_BANDS_ARE_SETTLED = 110
BANDS_A_CHILD_IS_READ_AGAINST = 227
RECORDS_THEY_SIT_IN = 116
SERIES_LIFTED_WHOLE = 43
SERIES_WITH_A_TAIL_LIFTED = 27
PASSAGES_THIS_PASS_MOVES = 23

A_CREATININE = re.compile(r"creatinine", re.I)
# A urine creatinine is a different analyte against a different range, and a clearance, a kinase
# and a ratio are not creatinine concentrations at all.
NOT_A_SERUM_CREATININE = re.compile(r"clearance|kinase|ratio|urin|urinary|csf|dialysate", re.I)
# A band must carry numbers its own unit can hold, or the two are not on one scale and the result
# is a unit fault this pass does not own.
A_MILLIGRAM_BAND_CEILING_IS_UNDER = 20.0
A_FILTRATION_RATE = re.compile(r"glomerular|egfr", re.I)
A_FIGURE = re.compile(r"(-?\d+(?:\.\d+)?)")
A_DASH = r"[-‐‑‒–—−]"
A_BAND = re.compile(rf"(\d+(?:\.\d+)?)\s*{A_DASH}\s*(\d+(?:\.\d+)?)")
A_YEAR_IN = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365.25}
AN_OFFSET = re.compile(r"-?(\d+(?:\.\d+)?)\s*(year|month|week|day)s?")

# The passage, by patient: the visit, the note field, what it said and what it says instead.
AS_THE_PASSAGE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "EV000071": (
        (21, "assessment",
         'creatinine (peak 39',
         'creatinine (peak 60'),
    ),
    "EV000408": (
        (1, "hospital_course_narrative",
         'creatinine 0.28',
         'creatinine 1.05'),
        (1, "hospital_course_narrative",
         'creatinine improving to 0.28',
         'creatinine improving to 1.05'),
    ),
    "PT000088": (
        (16, "assessment",
         'creatinine 0.39',
         'creatinine 0.60'),
    ),
    "PT000265": (
        (4, "objective",
         'creatinine 0.4',
         'creatinine 0.7'),
    ),
    "PT000817": (
        (2, "hospital_course_narrative",
         'creatinine at 23',
         'creatinine at 53'),
        (2, "hospital_course_narrative",
         'creatinine fell to 71 and then 25',
         'creatinine fell to 71 and then 66'),
        (2, "hospital_course_narrative",
         'creatinine of 23',
         'creatinine of 53'),
    ),
    "PT000840": (
        (1, "daily_notes",
         'creatinine 21',
         'creatinine 84'),
    ),
    "PT000903": (
        (1, "objective",
         'Creatinine\u202f0.40',
         'Creatinine\u202f0.60'),
    ),
    "PT000936": (
        (1, "hospital_course_narrative",
         'creatinine rose from 23',
         'creatinine rose from 66'),
    ),
    "PT000966": (
        (1, "hospital_course_narrative",
         'creatinine 28',
         'creatinine 70'),
        (1, "hospital_course_narrative",
         'creatinine 29',
         'creatinine 71'),
        (1, "hospital_course_narrative",
         'creatinine 31',
         'creatinine 73'),
        (1, "hospital_course_narrative",
         'creatinine of 37',
         'creatinine of 79'),
    ),
    "PT001009": (
        (2, "hospital_course_narrative",
         'creatinine 0.27',
         'creatinine 0.60'),
    ),
    "PT001075": (
        (1, "hospital_course_narrative",
         'creatinine fell from 23',
         'creatinine fell from 53'),
    ),
    "PT001148": (
        (1, "hospital_course_narrative",
         'creatinine 0.17',
         'creatinine 1.05'),
        (1, "hospital_course_narrative",
         'creatinine improved to 0.17',
         'creatinine improved to 1.05'),
    ),
    "PT001272": (
        (1, "hospital_course_narrative",
         'creatinine\u202f38',
         'creatinine\u202f61'),
    ),
    "PT001298": (
        (1, "hospital_course_narrative",
         'creatinine rose from 0.24',
         'creatinine rose from 0.92'),
    ),
    "PT001375": (
        (1, "hospital_course_narrative",
         'creatinine remained at 0.24',
         'creatinine remained at 0.60'),
    ),
    "PT001414": (
        (1, "hospital_course_narrative",
         'creatinine 39',
         'creatinine 76'),
    ),
}


def years_before(offset: Any) -> float:
    """How long before the present a visit's date offset puts it."""
    return sum(float(size) * A_YEAR_IN[unit] for size, unit in AN_OFFSET.findall(str(offset or "")))


def is_a_serum_creatinine(name: str) -> bool:
    """Whether a metric name is the serum creatinine rather than a clearance or a ratio."""
    return bool(A_CREATININE.search(name)) and not NOT_A_SERUM_CREATININE.search(name)


def the_band(written_range: str) -> Optional[Tuple[float, float]]:
    """The floor and ceiling a reference range states, on the scale its own unit names.

    Args:
        written_range: The reference range as recorded.

    Returns:
        The band, or `None` where it states none or its numbers contradict its unit.
    """
    found = A_BAND.search(written_range)
    if found is None:
        return None
    floor, ceiling = float(found.group(1)), float(found.group(2))
    in_milligrams = "mg/dl" in written_range.lower()
    if in_milligrams and ceiling >= A_MILLIGRAM_BAND_CEILING_IS_UNDER:
        return None
    if not in_milligrams and ceiling < A_MILLIGRAM_BAND_CEILING_IS_UNDER:
        return None
    return floor, ceiling


def written(value: float, like: str) -> str:
    """A figure written with the decimal places the one it replaces was written in."""
    places = len(like.split(".")[1]) if "." in like else 0
    return f"{value:.{places}f}"


def under(neighbour: float, floor: float, margin: float) -> float:
    """A figure clearly below the lowest one its series keeps, but not below the band."""
    step = max(margin, (neighbour - floor) / A_QUARTER_OF_THE_WAY_DOWN)
    return neighbour - step if neighbour - step >= floor else neighbour


class ACreatinineSeries:
    """The creatinine results of one panel, read against the one band they are printed with."""

    def __init__(self, written_range: str, metrics: List[Dict[str, Any]]) -> None:
        """Hold the metrics and the band, and work out the scale they are written in.

        Args:
            written_range: The reference range all of these results are printed with.
            metrics: The serum creatinine metrics, in the order the chart holds them.
        """
        self.metrics = metrics
        self.printed = the_band(written_range) or (0.0, 0.0)
        self.scale = "umol" if self.printed[0] > 10 else "mg"
        self.per_litre = 1.0 if self.scale == "umol" else MICROMOLES_PER_MG_PER_DL
        self.a_childs_band = self.printed[1] * self.per_litre < A_BANDS_CEILING_IS_AT_LEAST
        self.band = THE_ADULT_BAND[self.scale] if self.a_childs_band else self.printed

    def figures(self) -> List[float]:
        """Every figure the series holds, in chart order."""
        return [float(A_FIGURE.search(str(one.get("observed_value"))).group(1))
                for one in self.metrics]

    def below_the_floor(self) -> List[float]:
        """The figures that fall through the floor of the band the series is read against."""
        return [one for one in self.figures() if one < self.band[0]]

    def holds_a_figure_no_adult_makes(self) -> bool:
        """Whether any figure in the series is one no adult body makes."""
        return any(one * self.per_litre < AN_ADULTS_FLOOR_IS_AT_LEAST for one in self.figures())

    def lifted(self) -> Dict[float, float]:
        """Where each figure that must move goes, keyed by the figure it moves from.

        A series that never reaches an adult level is lifted bodily, so its lowest figure
        reaches the band's floor and every difference it holds is kept. A series whose tail
        alone falls through the floor has that tail mapped onto the foot of the band, below
        the lowest figure the series keeps, in the order the tail already runs in.

        Returns:
            The figures to move, each to the figure that replaces it.
        """
        floor, ceiling = self.band
        figures = self.figures()
        if max(figures) < floor:
            offset = floor - min(figures)
            return {one: round(one + offset, PLACES[self.scale]) for one in set(figures)}
        tail = self.below_the_floor()
        if not tail:
            return {}
        kept = [one for one in figures if one >= floor]
        top = (under(min(kept), floor, A_MARGIN_UNDER_THE_NEIGHBOUR[self.scale]) if kept
               else (floor + ceiling) / 2)
        lowest, highest = min(tail), max(tail)
        base = min(floor, top)
        slope = (top - base) / (highest - lowest) if highest > lowest else 0.0
        return {one: round(base + (one - lowest) * slope if slope else top, PLACES[self.scale])
                for one in set(tail)}

    def settled(self) -> Tuple[int, List[Dict[str, Any]]]:
        """Put the series in an adult's band at an adult's figures, in place.

        Returns:
            How many metrics changed, and those whose figure moved, so the rate beside each
            can follow it. A metric that gained an adult's band without its figure moving
            keeps the rate it was written with.
        """
        moves = self.lifted() if self.holds_a_figure_no_adult_makes() else {}
        settled, changed = 0, []
        for metric in self.metrics:
            said = str(metric.get("observed_value") or "")
            figure = float(A_FIGURE.search(said).group(1))
            before = (said, str(metric.get("reference_range")), metric.get("is_abnormal"))
            if figure in moves:
                metric["observed_value"] = said.replace(
                    A_FIGURE.search(said).group(1), written(moves[figure], A_FIGURE.search(said).group(1)), 1)
            if self.a_childs_band:
                metric["reference_range"] = self.as_an_adults_band()
            flagged = outside_range(metric["observed_value"], metric["reference_range"])
            if flagged is not None:
                metric["is_abnormal"] = flagged
            if before != (str(metric["observed_value"]), str(metric["reference_range"]),
                          metric.get("is_abnormal")):
                settled += 1
            if before[0] != str(metric["observed_value"]):
                changed.append(metric)
        return settled, changed

    def as_an_adults_band(self) -> str:
        """The adult band, written with the unit spelling the child's band used."""
        said = str(self.metrics[0].get("reference_range") or "")
        unit = said.rsplit(" ", 1)[-1] if " " in said else (
            "umol/L" if self.scale == "umol" else "mg/dL")
        floor, ceiling = THE_ADULT_BAND[self.scale]
        return f"{floor:g}-{ceiling:g} {unit}"


def the_series_of(visit: Dict[str, Any]) -> List[ACreatinineSeries]:
    """One visit's creatinine series, one per panel name and printed band.

    Args:
        visit: The encounter.

    Returns:
        A series for each panel name and band the visit prints creatinines against.
    """
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            name = str(metric.get("name") or "")
            written_range = str(metric.get("reference_range") or "")
            if not is_a_serum_creatinine(name) or not A_FIGURE.search(str(metric.get("observed_value") or "")):
                continue
            if the_band(written_range) is None:
                continue
            grouped[(str(panel.get("panel_name") or ""), written_range)].append(metric)
    return [ACreatinineSeries(band, metrics) for (_, band), metrics in grouped.items()]


def the_rates_recomputed(visit: Dict[str, Any], moved: Sequence[Dict[str, Any]],
                         who: Tuple[float, str]) -> int:
    """Recompute the filtration rate of each panel whose creatinine moved, in place.

    A rate is arithmetic on the creatinine, the age and the sex, so a panel whose creatinine
    this pass lifted no longer holds the rate that creatinine gives. Panels this pass left
    alone keep the rate they were written with, whatever it is.

    Args:
        visit: The encounter.
        moved: The creatinine metrics this pass changed, by identity.
        who: The patient's age on the day of the visit, and `F` or `M`.

    Returns:
        How many rates changed.
    """
    lifted = {id(one) for one in moved}
    changed = 0
    for panel in visit.get("lab_results") or []:
        metrics = panel.get("metrics") or []
        creatinine = next((one for one in metrics
                           if is_a_serum_creatinine(str(one.get("name") or ""))
                           and id(one) in lifted), None)
        said = _the_rate_it_gives(creatinine, who) if creatinine is not None else None
        if said is None:
            continue
        changed += sum(_written_as(metric, said) for metric in metrics
                       if A_FILTRATION_RATE.search(str(metric.get("name") or "")))
    return changed


def _the_rate_it_gives(creatinine: Dict[str, Any], who: Tuple[float, str]) -> Optional[str]:
    """The filtration rate one creatinine gives, written as this corpus writes one."""
    band = the_band(str(creatinine.get("reference_range") or ""))
    figure = A_FIGURE.search(str(creatinine.get("observed_value") or ""))
    if band is None or figure is None:
        return None
    per_litre = 1.0 if band[0] > 10 else MICROMOLES_PER_MG_PER_DL
    rate = filtration_rate(float(figure.group(1)) * per_litre, *who)
    return None if rate is None else f"{min(rate, THE_HIGHEST_RATE_REPORTED):.0f}"


def _written_as(metric: Dict[str, Any], said: str) -> bool:
    """Write one rate and re-read its flag, in place, reporting whether it changed."""
    holds = str(metric.get("observed_value") or "")
    found = A_FIGURE.search(holds)
    if found is None or found.group(1) == said:
        return False
    metric["observed_value"] = holds.replace(found.group(1), said, 1)
    flagged = outside_range(metric["observed_value"], metric.get("reference_range"))
    if flagged is not None:
        metric["is_abnormal"] = flagged
    return True


def the_passages_corrected(record: Tuple[str, Any]) -> int:
    """Make one patient's prose state the creatinine their panel now holds, in place.

    Args:
        record: The patient's medical record number and their visits.

    Returns:
        How many passages were corrected.
    """
    mrn, encounters = record
    corrected = 0
    for event_index, field, was, instead in AS_THE_PASSAGE_READS.get(mrn, ()):
        visit = next((one for one in encounters or []
                      if one["metadata"]["event_index"] == event_index), None)
        written_note = ((visit or {}).get("note") or {}).get("note") or {}
        if was not in str(written_note.get(field) or ""):
            continue
        written_note[field] = str(written_note[field]).replace(was, instead)
        corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Measure one cohort's adult kidneys as an adult's.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    roster = {one["mrn_no"]: one
              for one in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for mrn, encounters in emr.items():
        patient = roster.get(mrn) or {}
        header, sex = float(patient.get("age") or 0), str(patient.get("sex") or "")
        for visit in encounters:
            age = header - years_before((visit.get("metadata") or {}).get("date_offset"))
            if age < AN_ADULT:
                continue
            settled = [series.settled() for series in the_series_of(visit)]
            lifted = [one for _, metrics in settled for one in metrics]
            if not any(count for count, _ in settled):
                continue
            tally["a creatinine an adult body makes, in an adult's band"] += sum(
                count for count, _ in settled)
            tally["a filtration rate recomputed from it"] += the_rates_recomputed(
                visit, lifted, (age, sex))
        tally["a passage stating the creatinine the panel holds"] += the_passages_corrected((mrn, encounters))
    if sum(tally.values()) and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return +tally


def main() -> None:
    """Let an adult's kidney be measured as an adult's."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
