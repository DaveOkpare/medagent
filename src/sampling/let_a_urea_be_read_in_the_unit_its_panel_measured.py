"""Read every urea in the unit its own panel measured it in.

A urea is reported two ways and this corpus uses both: seven and a half thousand in millimoles per
litre, two thousand in milligrams per decilitre as a blood urea nitrogen, the latter against the
band `7-20 mg/dL` fifteen hundred times over. Neither is wrong. What is wrong is a hundred and
fifty results where the unit on the figure and the unit on the band are not the same unit, so the
figure means one thing and is judged as another.

Ninety-eight carry a milligram label beside a millimole band -- `5 mg/dL` against `2-6.5 mmol/L`.
Fifty-one carry a milligram label on both sides, where the band gives it away: no laboratory prints
a urea range topping out at 7 milligrams per decilitre, and `2.5-7.1 mg/dL` is the `2.5-7.1 mmol/L`
this corpus prints six hundred and ninety-seven times with its unit mistyped. One is written in
micromoles, which no laboratory reports a urea in at all: `5000 umol/L` against `2500-7100 umol/L`
is one band and one figure both multiplied by a thousand.

Which unit the figure is in is the panel's to say, and it says it with the creatinine and the
filtration rate beside it. Thirty-eight visits read in millimoles: an infant's `4 mg/dL` is 1.4
millimoles, which is a urea below anything a kidney produces, and the same records state 2.6 to 7.1
millimoles at every other visit. Four read in milligrams: PT000308's `13 mg/dL` sits beside a
creatinine of 0.58 and a rate of 120, and thirteen millimoles is a raised urea that normal
filtration contradicts, while thirteen milligrams is the 4.6 millimoles that record states
elsewhere. PT000117's `181 mg/dL` sits beside a creatinine of 7.6 and a rate of 9, where a urea
that high is the only reading that fits.

Two have no reading that fits either way, so the figure itself is redrawn from the record. PT000298
loses a factor of a thousand. EV000130's `5.7` is a normal urea in a patient filtering at 11
mL/min, whose visits on both sides of it -- at the same rate, the same creatinine -- state 20.4 and
21.0 millimoles.

Nothing here is inferred from a note: not one of these results is quoted in its own note, its
timeline summary or its highlights, which is why the figure can move at all.

Usage:
    python src/sampling/let_a_urea_be_read_in_the_unit_its_panel_measured.py [--dry-run]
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
from data.lab_values import outside_range, reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

MILLIMOLES = "mmol/L"
MILLIGRAMS = "mg/dL"
# The band this corpus prints for a urea in milligrams per decilitre, fifteen hundred times over.
A_UREA_IN_MILLIGRAMS_IS_JUDGED_AGAINST = "7-20 mg/dL"
# Every band this corpus prints for a urea in millimoles per litre, by its bounds alone, because two
# of them are printed wearing a milligram label and one wearing a micromole one.
A_UREA_IN_MILLIMOLES_IS_JUDGED_AGAINST: Tuple[str, ...] = (
    "2-6.5", "2-7", "2.5-7.0", "2.5-7.1", "2.5-7.5", "3-7", "4-10", "2500-7100")
# A urea goes by four names in this corpus, and a blood urea nitrogen by several spellings of one.
A_UREA_NAMED = re.compile(r"\burea\b|\bbun\b|urea nitrogen", re.I)
# The corpus writes a non-breaking hyphen inside some bands, which is the same dash to read.
A_HYPHEN = re.compile(r"[‐‑‒–—]")


class AsThePanelReadsItsUrea(NamedTuple):
    """The unit one visit's own creatinine and filtration rate read its urea in.

    `reads` is `MILLIMOLES` where the figure is a urea in millimoles whatever label it wears, and
    `MILLIGRAMS` where it is a blood urea nitrogen and the band is the side that moved.
    """

    mrn: str
    at: int
    reads: str


class AsTheUreaIsRedrawn(NamedTuple):
    """One urea whose figure no unit makes a reading, and what the record states instead."""

    mrn: str
    at: int
    was: str
    instead: str
    judged_against: str


AS_THE_PANEL_READS_ITS_UREA: Dict[str, Tuple[AsThePanelReadsItsUrea, ...]] = {
    "train": (
        AsThePanelReadsItsUrea("PT000019", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000023", 16, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000038", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000105", 12, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000117", 30, MILLIGRAMS),
        AsThePanelReadsItsUrea("PT000124", 23, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000137", 8, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000137", 9, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000170", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000196", 6, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000204", 10, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000213", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000213", 6, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000271", 12, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000275", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000308", 19, MILLIGRAMS),
        AsThePanelReadsItsUrea("PT000320", 7, MILLIGRAMS),
        AsThePanelReadsItsUrea("PT000327", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000340", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000361", 9, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000370", 3, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000390", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000390", 4, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000408", 13, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000452", 10, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000466", 4, MILLIGRAMS),
        AsThePanelReadsItsUrea("PT000491", 5, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000491", 7, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000554", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT000999", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT001016", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT001041", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT001165", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT001375", 1, MILLIMOLES),
        AsThePanelReadsItsUrea("PT001375", 2, MILLIMOLES),
        AsThePanelReadsItsUrea("PT001421", 1, MILLIMOLES),
    ),
    "eval": (
        AsThePanelReadsItsUrea("EV000049", 6, MILLIMOLES),
        AsThePanelReadsItsUrea("EV000080", 4, MILLIMOLES),
        AsThePanelReadsItsUrea("EV000118", 8, MILLIMOLES),
        AsThePanelReadsItsUrea("EV000217", 5, MILLIMOLES),
    ),
}

AS_THE_UREA_IS_REDRAWN: Dict[str, Tuple[AsTheUreaIsRedrawn, ...]] = {
    "train": (
        AsTheUreaIsRedrawn("PT000298", 11, "5000 µmol/L", "5.0 mmol/L", "2.5-7.1 mmol/L"),
    ),
    "eval": (
        AsTheUreaIsRedrawn("EV000130", 17, "5.7 mg/dL", "20.7 mmol/L", "2.5-7.8 mmol/L"),
    ),
}


def is_a_urea(metric: Dict[str, Any]) -> bool:
    """Whether a reading measures a urea, under any of the names the corpus gives it."""
    return bool(A_UREA_NAMED.search(str(metric.get("name") or "")))


def _the_unit_after_the_figure(written: str) -> str:
    """Whatever a figure writes after itself, as the figure is written."""
    found = re.match(r"\s*-?\d[\d,]*(?:\.\d+)?", written)
    return "" if found is None else written[found.end():].strip()


def the_bounds_of(written_range: str) -> str:
    """The two limits of a range without the unit after them, with one dash for all of them."""
    plain = A_HYPHEN.sub("-", written_range).strip()
    found = re.match(r"\d[\d,]*(?:\.\d+)?\s*-\s*\d[\d,]*(?:\.\d+)?", plain)
    return "" if found is None else found.group(0).replace(" ", "")


def is_a_band_for_a_urea_in_millimoles(written_range: str) -> bool:
    """Whether a range's limits are those of a urea in millimoles, whatever unit it claims."""
    return the_bounds_of(written_range) in A_UREA_IN_MILLIMOLES_IS_JUDGED_AGAINST


def _reflagged(metric: Dict[str, Any]) -> None:
    """Read one result against the range now beside it."""
    abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if abnormal is not None:
        metric["is_abnormal"] = abnormal


def the_urea_read_in_millimoles(metric: Dict[str, Any]) -> bool:
    """Write one urea and its band in millimoles per litre, in place.

    The figure is not touched: its bounds are already the millimoles they say, and only the unit
    printed after them is not.

    Args:
        metric: One urea reading, as recorded. Modified in place.

    Returns:
        Whether anything needed it.
    """
    written = str(metric.get("observed_value") or "")
    band = str(metric.get("reference_range") or "")
    if reading(written) is None or not is_a_band_for_a_urea_in_millimoles(band):
        return False
    said = _the_unit_after_the_figure(written)
    if said == MILLIMOLES and band.endswith(MILLIMOLES):
        return False
    figure = written[:len(written) - len(said)].strip()
    metric["observed_value"] = f"{figure} {MILLIMOLES}"
    metric["reference_range"] = f"{the_bounds_of(band)} {MILLIMOLES}"
    _reflagged(metric)
    return True


def the_urea_judged_in_milligrams(metric: Dict[str, Any]) -> bool:
    """Give one blood urea nitrogen the band a laboratory prints for it, in place.

    Args:
        metric: One urea reading, as recorded. Modified in place.

    Returns:
        Whether anything needed it.
    """
    if not is_a_band_for_a_urea_in_millimoles(str(metric.get("reference_range") or "")):
        return False
    metric["reference_range"] = A_UREA_IN_MILLIGRAMS_IS_JUDGED_AGAINST
    _reflagged(metric)
    return True


THE_UNIT_THE_PANEL_READS_IN = {MILLIMOLES: the_urea_read_in_millimoles,
                               MILLIGRAMS: the_urea_judged_in_milligrams}


def _the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by the index it is numbered with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def _the_ureas_of(event: Dict[str, Any]):
    """Every urea reading in one visit, across all of its panels."""
    for panel in event.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if is_a_urea(metric):
                yield metric


def _as_the_panel_reads(emr: Dict[str, Any], roster, tally: Dict[str, int]) -> None:
    """Read each rostered visit's ureas in the unit its own panel measured them in."""
    for row in roster:
        events = emr.get(row.mrn)
        if events is None:
            msg = f"No such record: {row.mrn}"
            raise ValueError(msg)
        event = _the_visit_at(events, row.at)
        if event is None:
            msg = f"{row.mrn} has no visit {row.at}"
            raise ValueError(msg)
        settled = THE_UNIT_THE_PANEL_READS_IN[row.reads]
        for metric in _the_ureas_of(event):
            if settled(metric):
                tally[f"a urea read in {row.reads}"] = tally.get(f"a urea read in {row.reads}", 0) + 1


def _as_the_urea_is_redrawn(emr: Dict[str, Any], roster, tally: Dict[str, int]) -> None:
    """Redraw each urea whose figure no unit makes a reading of."""
    for row in roster:
        event = _the_visit_at(emr.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"{row.mrn} has no visit {row.at}"
            raise ValueError(msg)
        for metric in _the_ureas_of(event):
            if str(metric.get("observed_value")) != row.was:
                continue
            metric["observed_value"] = row.instead
            metric["reference_range"] = row.judged_against
            _reflagged(metric)
            tally["a urea redrawn from its own record"] = (
                tally.get("a urea redrawn from its own record", 0) + 1)


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's ureas, counting what each repair put right."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    tally: Dict[str, int] = {}
    _as_the_panel_reads(emr, AS_THE_PANEL_READS_ITS_UREA[cohort], tally)
    _as_the_urea_is_redrawn(emr, AS_THE_UREA_IS_REDRAWN[cohort], tally)
    if not dry_run:
        write(path, emr)
    return tally


def main() -> None:
    """Read every urea in the unit its own panel measured it in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
