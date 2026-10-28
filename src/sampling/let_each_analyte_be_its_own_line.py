"""Give each of a panel's analytes its own line, where three of them share one.

Fifteen metrics report three results in one field: `Electrolytes (Na+, K+, Cl-)` holding
"Na 138 mmol/L, K 4.2 mmol/L, Cl 102 mmol/L", judged against "Na 135-145, K 3.5-5.0, Cl 98-107
mmol/L". Read the way every audit of this corpus reads a result, that is a figure of 138 against a
range that does not begin with a limit, so `outside_range` returns nothing at all and the flag
beside it means nothing: three results are hidden behind a line that cannot be checked.

Eight of the fifteen are also the panel's second statement of the same three figures. PT000199's
electrolytes and renal function records Sodium 138, Potassium 4.2 and Chloride 102 on their own
lines and the composite above them, all of one draw; PT000467's does it at two separate visits.
Those composites are dropped, because the panel already says what they say, line by line and
readable.

The other seven are the only statement the panel makes, so they are read apart into the three
lines they already contain. Each analyte's own figure and its own limits are in the text -- the
composite is one sentence of three results, not a summary of them -- so nothing is invented and no
figure moves; each gets the unit written at the end of the range where its own limits carry none,
which is how the corpus writes "Na 135-145, K 3.5-5.0, Cl 98-107 mmol/L", and a flag read from the
two by `outside_range` like any other line.

One is left as it stands. PT000437's composite answers "Normal" against a reference of "Normal",
which hides no figures and reads as the qualitative line it is.

Usage:
    python src/sampling/let_each_analyte_be_its_own_line.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# A metric naming several analytes in one line, however the corpus punctuates the initials.
SEVERAL_ANALYTES_IN_ONE_NAME = re.compile(r"\(\s*Na\+?\s*,?\s*K\+?\s*,?\s*Cl", re.I)
# No electrolyte figure or limit carries a thousands separator, and allowing one lets a figure
# swallow the comma that ends it and read the next analyte's initials as its unit.
A_FIGURE = r"-?\d+(?:\.\d+)?"
A_RESULT_IN_THE_LINE = re.compile(r"\b(Na|K|Cl)\b\s*(" + A_FIGURE + r")\s*([^\s,;]*)", re.I)
A_BAND_IN_THE_LINE = re.compile(
    r"\b(Na|K|Cl)\b\s*(" + A_FIGURE + r"\s*-\s*" + A_FIGURE + r")\s*([^\s,;]*)", re.I)


class AsTheAnalyteIsNamed(NamedTuple):
    """One analyte of a composite line, under the initials the line writes it by."""

    initials: str
    measures: str


THE_ANALYTES_SHARING_A_LINE: Tuple[AsTheAnalyteIsNamed, ...] = (
    AsTheAnalyteIsNamed("na", "Sodium"),
    AsTheAnalyteIsNamed("k", "Potassium"),
    AsTheAnalyteIsNamed("cl", "Chloride"),
)
THE_ANALYTE_NAMED = {row.initials: row.measures for row in THE_ANALYTES_SHARING_A_LINE}


def shares_its_line(metric: Dict[str, Any]) -> bool:
    """Whether a metric names several analytes and reports a figure for them."""
    if not SEVERAL_ANALYTES_IN_ONE_NAME.search(str(metric.get("name") or "")):
        return False
    return bool(re.search(r"\d", str(metric.get("observed_value") or "")))


def the_unit_at_the_end_of(written: str) -> str:
    """The unit a line writes once, after the last of its results."""
    found = re.search(r"([A-Za-zµ/%][A-Za-zµ/%\d^]*)\s*$", written.strip())
    return found.group(1) if found else ""


def the_lines_read_apart(metric: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The separate lines a composite metric already contains.

    Args:
        metric: One composite reading, as recorded.

    Returns:
        One metric per analyte, in the order the composite writes them.

    Raises:
        ValueError: If the line does not report a figure and a band for every analyte it names.
    """
    value, reference = str(metric.get("observed_value") or ""), str(metric.get("reference_range") or "")
    results = {found.group(1).lower(): (found.group(2), found.group(3))
               for found in A_RESULT_IN_THE_LINE.finditer(value)}
    bands = {found.group(1).lower(): (found.group(2), found.group(3))
             for found in A_BAND_IN_THE_LINE.finditer(reference)}
    spoken_for = {row.initials for row in THE_ANALYTES_SHARING_A_LINE}
    if set(results) != spoken_for or set(bands) != spoken_for:
        msg = f"Not three results and three bands: {value!r} against {reference!r}"
        raise ValueError(msg)
    for_the_value = the_unit_at_the_end_of(value)
    for_the_band = the_unit_at_the_end_of(reference)
    apart = []
    for row in THE_ANALYTES_SHARING_A_LINE:
        figure, beside = results[row.initials]
        limits, after = bands[row.initials]
        observed = f"{figure} {beside or for_the_value}".strip()
        judged = f"{limits} {after or for_the_band}".strip()
        apart.append({"name": row.measures, "observed_value": observed,
                      "reference_range": judged,
                      "is_abnormal": bool(outside_range(observed, judged))})
    return apart


def the_panel_already_says_it(panel: Dict[str, Any]) -> bool:
    """Whether a panel states every shared analyte on a line of its own as well."""
    named = {str(metric.get("name") or "").strip().lower() for metric in panel.get("metrics") or []}
    return all(row.measures.lower() in named for row in THE_ANALYTES_SHARING_A_LINE)


def apart(panel: Dict[str, Any]) -> Optional[str]:
    """Give each analyte of one panel its own line, in place.

    Args:
        panel: One panel, whose metrics are rewritten in place.

    Returns:
        A short word for what was put right, or `None` when nothing needed it.
    """
    metrics = panel.get("metrics") or []
    shared = next((metric for metric in metrics if shares_its_line(metric)), None)
    if shared is None:
        return None
    at = metrics.index(shared)
    if the_panel_already_says_it(panel):
        metrics.pop(at)
        return "a composite the panel already states line by line"
    metrics[at:at + 1] = the_lines_read_apart(shared)
    return "a composite read apart into its own analytes"


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Read one cohort's composite lines apart, counting what each one was."""
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for events in chart.values():
        for event in events:
            for panel in event.get("lab_results") or []:
                what = apart(panel)
                if what:
                    counts[what] = counts.get(what, 0) + 1
    if not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Give each of a panel's analytes its own line, where three of them share one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
