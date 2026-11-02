"""Let a blood count be drawn once, not twice into the same panel.

Five full blood counts across two admissions each hold two copies of themselves. One copy writes
its units as x10⁹/L and the other as x10^9/L, and where the two disagree the panel states two
results for one draw. No other panel in either cohort names an analyte twice, apart from the
hourly glucose and ketone series of a diabetic emergency, which repeat an analyte on purpose.

**PT000294's visit 7** is a five-day admission whose three counts state haemoglobin 15.5 and
14 g/dL on day 1, 13 and 14 on day 2, and a white cell count of 12.9 and 11.5. Nothing in the
record quotes any of these figures, so there is no prose to follow -- only the panel. Each count's
haematocrit sits beside its haemoglobin at about three times it, and in all three it is the first
copy that agrees: 45.3 % beside 15.5, 39.3 % beside 13, and 43.5 % beside 15.5. So the first
reading of each analyte is the draw and the second is the duplicate.

Two of the three then hold a differential in the wrong unit. Having lost the duplicated neutrophil
and lymphocyte lines, days 2 and 3 are left with monocytes, eosinophils and basophils written
"0.15 %", "0.04 %" and "0.01 %" -- which are absolute counts with a share's sign on them, as their
own bands of 0.2-0.8 and 0.0-0.5 say. They take the unit their bands are written in and the unit
the neutrophils beside them already use.

That leaves one figure derived rather than observed. A white cell count is the sum of the five
lines of its own differential, and in each of these three it was not: 12.9 against a differential
of 11.9, 7.0 against 9.5, 5.6 against 7.8. The differential is five measurements and the total is
one, so the total is what moves, and it moves to the sum of the figures already in the panel. The
series reads 11.9, 9.5 and 7.8 across the admission, which is the resolving count the stay
describes, and each sits inside its own band.

**PT000495's visit 22** is decided the other way, because its discharge summary quotes the count:
"Full blood count showed a leukocytosis of 14.8 ×10⁹/L (neutrophils 9.0)" on day 1 and "WBC
8.4 ×10⁹/L, neutrophils 4.5" on day 3. 14.8 is the *second* copy's figure -- the first says 12.8,
which against a band of 4.5-13.5 is not a leukocytosis at all -- so here the quoted copy survives
and the total is not recomputed. Two of her readings also hide a flag behind an absent band: the
surviving neutrophil count of 9.0 and platelet count of 171 were written against "Not stated"
while their duplicates carried 1.5-7.5 and 150-400, and 9.0 against 1.5-7.5 is the raised
neutrophil count the narrative's leukocytosis describes. A stated band beats an absent one, so
each survivor takes it, and the flag is read again against it. Her bands are the adult's: she is
forty-three, and the 4.5-13.5 beside the discarded copy is a child's.

Her day-1 differential sums to 12.5 rather than to the quoted 14.8. That gap is left: the
narrative fixes the total, and a differential that does not add to a quoted total belongs to the
blood count drawn from its parts.

Usage:
    python src/sampling/let_a_blood_count_be_drawn_once.py [--dry-run]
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
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

WHERE_THE_TOTAL_IS = "White Blood Cell Count"
AS_THE_DIFFERENTIAL_IS_NAMED = ("Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils",
                                "Basophils")
# The absolute-count band each of the three smallest lines is written against, which is what says
# the figure beside it is a count and not a share.
AS_A_COUNT_IS_BANDED: Dict[str, str] = {"Monocytes": "0.2-0.8 x10⁹/L",
                                        "Eosinophils": "0.0-0.5 x10⁹/L",
                                        "Basophils": "0.0-0.2 x10⁹/L"}
A_COUNTS_UNIT = "x10⁹/L"
A_SHARES_SIGN = "%"
PANELS_NAMING_ONE_ANALYTE_TWICE = 5
READINGS_DRAWN_TWICE = 25


class AsThePanelIsDrawn(NamedTuple):
    """One panel holding two copies of its own blood count."""

    cohort: str
    mrn: str
    at: int
    panel: int


AS_THE_PANEL_IS_DRAWN: Tuple[AsThePanelIsDrawn, ...] = (
    AsThePanelIsDrawn("main", "PT000294", 7, 7),
    AsThePanelIsDrawn("main", "PT000294", 7, 8),
    AsThePanelIsDrawn("main", "PT000294", 7, 9),
    AsThePanelIsDrawn("main", "PT000495", 22, 0),
    AsThePanelIsDrawn("main", "PT000495", 22, 1),
)

# The panels whose own narrative quotes no figure, so their total is the sum of their differential.
THE_PANELS_WHOSE_TOTAL_IS_ITS_DIFFERENTIAL: Tuple[AsThePanelIsDrawn, ...] = \
    AS_THE_PANEL_IS_DRAWN[:3]


class AsTheReadingSurvives(NamedTuple):
    """One contested analyte, as the panel holds it once the duplicate goes."""

    name: str
    observed_value: str
    reference_range: str
    is_abnormal: bool


# PT000495's two counts, where the discharge summary quotes the total and a stated band replaces
# an absent one. Stated in full because neither the first copy nor the second is right throughout.
AS_THE_NARRATIVE_QUOTES_IT: Dict[Tuple[str, int, int], Tuple[AsTheReadingSurvives, ...]] = {
    ("PT000495", 22, 0): (
        AsTheReadingSurvives(WHERE_THE_TOTAL_IS, "14.8 x10⁹/L", "4.0-11.0 x10⁹/L", True),
        AsTheReadingSurvives("Neutrophils", "9.0 x10⁹/L", "1.5-7.5 x10⁹/L", True),
        AsTheReadingSurvives("Lymphocytes", "2.5 x10⁹/L", "1.0-3.0 x10⁹/L", False),
        AsTheReadingSurvives("Haemoglobin", "15.4 g/dL", "12.0-15.5 g/dL", False),
        AsTheReadingSurvives("Platelet Count", "171 x10⁹/L", "150-400 x10⁹/L", False),
    ),
    ("PT000495", 22, 1): (
        AsTheReadingSurvives(WHERE_THE_TOTAL_IS, "8.4 x10⁹/L", "4.0-11.0 x10⁹/L", False),
        AsTheReadingSurvives("Neutrophils", "4.5 x10⁹/L", "1.5-7.5 x10⁹/L", False),
        AsTheReadingSurvives("Lymphocytes", "2.5 x10⁹/L", "1.0-3.0 x10⁹/L", False),
        AsTheReadingSurvives("Haemoglobin", "14.5 g/dL", "12.0-15.5 g/dL", False),
        AsTheReadingSurvives("Platelet Count", "171 x10⁹/L", "150-400 x10⁹/L", False),
    ),
}


def the_figure_in(written: str) -> Optional[float]:
    """The leading number of a written result.

    Args:
        written: The result as the panel wrote it.

    Returns:
        The number, or `None` when the text opens with none.
    """
    found = re.match(r"\s*(-?\d+(?:\.\d+)?)", written)
    return float(found.group(1)) if found else None


def the_quoted_reading_kept(panel: Dict[str, Any],
                            rows: Tuple[AsTheReadingSurvives, ...]) -> int:
    """Bring the first reading of each contested analyte to what the record's narrative names.

    Args:
        panel: The panel, edited in place.
        rows: The contested analytes and the reading each should hold.

    Returns:
        How many of the surviving readings moved. The duplicates themselves are dropped by
        `the_duplicates_dropped`, which runs after this.
    """
    named = {row.name: row for row in rows}
    settled = 0
    seen = set()
    for metric in panel.get("metrics") or ():
        name = str(metric.get("name"))
        row = named.get(name)
        if row is None or name in seen:
            continue
        seen.add(name)
        held = (metric.get("observed_value"), metric.get("reference_range"),
                metric.get("is_abnormal"))
        if held == (row.observed_value, row.reference_range, row.is_abnormal):
            continue
        metric["observed_value"] = row.observed_value
        metric["reference_range"] = row.reference_range
        metric["is_abnormal"] = row.is_abnormal
        settled += 1
    return settled


def the_duplicates_dropped(panel: Dict[str, Any]) -> int:
    """Keep the first reading of each analyte in one panel and drop the rest.

    Args:
        panel: The panel, edited in place.

    Returns:
        How many duplicated readings went.
    """
    kept: List[Dict[str, Any]] = []
    named = set()
    for metric in panel.get("metrics") or ():
        name = str(metric.get("name"))
        if name in named:
            continue
        named.add(name)
        kept.append(metric)
    dropped = len(panel.get("metrics") or ()) - len(kept)
    panel["metrics"] = kept
    return dropped


def the_counts_unit_restored(panel: Dict[str, Any]) -> int:
    """Write the three smallest cell lines in the unit their own bands are written in.

    Args:
        panel: The panel, edited in place.

    Returns:
        How many lines took the counts unit.
    """
    settled = 0
    for metric in panel.get("metrics") or ():
        name = str(metric.get("name"))
        written = str(metric.get("observed_value") or "")
        if name not in AS_A_COUNT_IS_BANDED or not written.rstrip().endswith(A_SHARES_SIGN):
            continue
        figure = the_figure_in(written)
        if figure is None:
            continue
        metric["observed_value"] = f"{figure:g} {A_COUNTS_UNIT}"
        metric["reference_range"] = AS_A_COUNT_IS_BANDED[name]
        metric["is_abnormal"] = outside_range(metric["observed_value"],
                                              metric["reference_range"])
        settled += 1
    return settled


def the_total_recomputed(panel: Dict[str, Any]) -> int:
    """Let the white cell count be the sum of its own differential.

    Args:
        panel: The panel, edited in place.

    Returns:
        1 if the total moved, 0 if it already reads that way.
    """
    lines = [the_figure_in(str(metric.get("observed_value") or ""))
             for metric in panel.get("metrics") or ()
             if str(metric.get("name")) in AS_THE_DIFFERENTIAL_IS_NAMED]
    total = next((metric for metric in panel.get("metrics") or ()
                  if str(metric.get("name")) == WHERE_THE_TOTAL_IS), None)
    if total is None or len(lines) != len(AS_THE_DIFFERENTIAL_IS_NAMED) or None in lines:
        return 0
    written = f"{round(sum(lines), 1):g} {A_COUNTS_UNIT}"
    if total.get("observed_value") == written:
        return 0
    total["observed_value"] = written
    total["is_abnormal"] = outside_range(written, str(total.get("reference_range")))
    return 1


def _the_panel(encounters: Sequence[Dict[str, Any]],
               row: AsThePanelIsDrawn) -> Optional[Dict[str, Any]]:
    """One panel of one visit.

    Args:
        encounters: The record's whole chart.
        row: The visit and the panel's place in it.

    Returns:
        The panel, or `None` where the record does not hold it.
    """
    encounter = next((one for one in encounters
                      if (one.get("metadata") or {}).get("event_index") == row.at), None)
    panels = (encounter or {}).get("lab_results") or ()
    return panels[row.panel] if row.panel < len(panels) else None


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_PANEL_IS_DRAWN:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        panel = _the_panel(emr[row.mrn], row)
        if panel is None:
            continue
        quoted = AS_THE_NARRATIVE_QUOTES_IT.get((row.mrn, row.at, row.panel))
        if quoted:
            tally("a reading its own narrative decides", the_quoted_reading_kept(panel, quoted))
        tally("a reading drawn twice into one panel", the_duplicates_dropped(panel))
        tally("a count written with a share's sign", the_counts_unit_restored(panel))
        if row in THE_PANELS_WHOSE_TOTAL_IS_ITS_DIFFERENTIAL:
            tally("a total that is not the sum of its differential", the_total_recomputed(panel))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a blood count be drawn once, not twice into the same panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
