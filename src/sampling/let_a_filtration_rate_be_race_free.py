"""Let a filtration rate be the one the race-free equation gives.

An estimated glomerular filtration rate is computed from a creatinine, an age and a sex, and the
corpus computes it: of the 4,480 adult pairs where the two figures can be compared and the answer
is not simply "over ninety", 4,130 agree with CKD-EPI 2021 within a tenth. That is also the
equation `data/derived_results.filtration_rate` implements, and it beats CKD-EPI 2009 (7,331
within a tenth across all pairs) and MDRD (4,239) on the corpus's own numbers.

Of the 350 that disagree, 213 disagree the same way: the recorded rate is the race-free answer
multiplied by 1.159, which is the Black-race coefficient CKD-EPI 2021 removed. The ratios cluster
between 1.22 and 1.25 once rounding is allowed for, and no other equation explains them. In a
cohort of African patients that coefficient is not a rounding difference. It is the bias the 2021
equation was published to remove, because reading a Black patient's kidneys as working better than
they are delays referral, delays transplant listing and delays dialysis.

Eighty-five of the 213 are recomputed here, the ones where nothing else in the record answers to
the figure: the rate is quoted nowhere in the note, the new rate falls in the same CKD stage as the
old, and the note says nothing about a stage or chronic kidney disease at all. Each takes the rate
its own creatinine gives, with the unit left exactly as the record spells it.

The remaining 128 are reported rather than moved, and they are a corpus-level decision rather than
a row-level one. Ninety-six of them cross a CKD stage boundary, eighteen of those across the sixty
that decides whether a patient has chronic kidney disease at all, and fifty are quoted in prose
that argues clinically from the figure. For those the question is not arithmetic: a stage is
steadier than a rate, so where a record states a stage repeatedly it may be the creatinine that
should move and not the rate. That is a judgement about the cohort, not about a cell.

A further 137 rates disagree with the equation by between a tenth and a quarter in both directions
with no single explanation, which is its own question and not this one.

Usage:
    python src/sampling/let_a_filtration_rate_be_race_free.py [--dry-run]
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
WHERE_THE_VALUE_IS = "observed_value"
# What the retired coefficient multiplied a Black patient's rate by.
THE_COEFFICIENT_THAT_WAS_REMOVED = 1.159


class AsTheRateIsRecomputed(NamedTuple):
    """One filtration rate carrying the coefficient the 2021 equation removed."""

    mrn: str
    at: int
    panel: int
    metric: int
    was: str
    instead: str


AS_THE_RATE_IS_RECOMPUTED: Dict[str, Tuple[AsTheRateIsRecomputed, ...]] = {
    "train": (
        AsTheRateIsRecomputed("PT000049", 16, 21, 7,
                              "40 mL/min/1.73m2", "36 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000069", 9, 0, 6,
                              "53 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000069", 10, 2, 6,
                              "53 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000098", 6, 0, 2,
                              "78 mL/min/1.73m2", "67 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000136", 20, 1, 6,
                              "55 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000190", 12, 1, 8,
                              "58 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000222", 15, 0, 6,
                              "28 mL/min/1.73m2", "23 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 11, 2, 8,
                              "57 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000240", 24, 1, 6,
                              "37 mL/min/1.73m2", "33 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000250", 11, 0, 7,
                              "25 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000288", 6, 1, 1,
                              "58 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000364", 12, 3, 7,
                              "55 mL/min/1.73m²", "48 mL/min/1.73m²"),
        AsTheRateIsRecomputed("PT000405", 11, 14, 6,
                              "70 mL/min/1.73m2", "61 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000458", 16, 14, 6,
                              "78 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000191", 2, 1, 6,
                              "37 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000787", 1, 3, 6,
                              "89 mL/min/1.73m2", "81 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 0, 6,
                              "38 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 1, 6,
                              "55 mL/min/1.73m2", "48 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000796", 1, 4, 6,
                              "87 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 5, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 6, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 7, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 8, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000844", 1, 9, 6,
                              "78 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 12, 6,
                              "51 mL/min/1.73m2", "45 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 14, 6,
                              "74 mL/min/1.73m2", "65 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000885", 1, 15, 6,
                              "86 mL/min/1.73m2", "75 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000900", 1, 2, 6,
                              "86 mL/min/1.73m2", "70 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT000926", 2, 3, 6,
                              "89 mL/min/1.73m2", "75 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001005", 1, 0, 6,
                              "26 mL/min/1.73m2", "22 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 4, 6,
                              "71 mL/min/1.73m2", "61 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 5, 6,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 6, 6,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001018", 1, 7, 6,
                              "78 mL/min/1.73m2", "66 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001064", 1, 0, 6,
                              "87 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001064", 2, 0, 6,
                              "87 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 4, 6,
                              "27 mL/min/1.73m2", "23 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 5, 6,
                              "37 mL/min/1.73m2", "31 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 6, 6,
                              "37 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001122", 1, 7, 6,
                              "37 mL/min/1.73m2", "32 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001177", 1, 1, 6,
                              "59 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001177", 1, 2, 6,
                              "84 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001203", 1, 14, 6,
                              "39 mL/min/1.73m2", "34 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001229", 1, 1, 6,
                              "58 mL/min/1.73m2", "52 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001285", 1, 7, 6,
                              "59 mL/min/1.73m2", "50 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001285", 1, 8, 6,
                              "59 mL/min/1.73m2", "49 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001286", 1, 0, 6,
                              "38 mL/min/1.73m2", "34 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001286", 1, 2, 6,
                              "59 mL/min/1.73m2", "53 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001298", 1, 16, 6,
                              "73 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001298", 1, 18, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001304", 1, 6, 6,
                              "102 mL/min/1.73m2", "90 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001304", 1, 8, 6,
                              "102 mL/min/1.73m2", "90 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 2, 6,
                              "82 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 5, 6,
                              "81 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 1, 6, 6,
                              "81 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 4, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 5, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 6, 6,
                              "82 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 7, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001336", 2, 9, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001354", 1, 15, 6,
                              "53 mL/min/1.73m2", "47 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001366", 1, 2, 6,
                              "43 mL/min/1.73m2", "39 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001378", 1, 9, 6,
                              "83 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001378", 1, 10, 6,
                              "83 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001378", 1, 11, 6,
                              "83 mL/min/1.73m2", "73 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001384", 1, 3, 6,
                              "88 mL/min/1.73m2", "74 mL/min/1.73m2"),
        AsTheRateIsRecomputed("PT001119", 1, 7, 6,
                              "73 mL/min/1.73m2", "65 mL/min/1.73m2"),
    ),
    "eval": (
        AsTheRateIsRecomputed("EV000083", 1, 1, 6,
                              "88 mL/min/1.73m²", "71 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000119", 2, 2, 6,
                              "78 mL/min/1.73m2", "69 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000119", 7, 3, 6,
                              "85 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000119", 7, 4, 6,
                              "86 mL/min/1.73m2", "72 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000144", 1, 2, 6,
                              "85 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000172", 14, 2, 6,
                              "78 mL/min/1.73m²", "64 mL/min/1.73m²"),
        AsTheRateIsRecomputed("EV000220", 2, 2, 6,
                              "85 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 4, 6,
                              "73 mL/min/1.73m2", "61 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 5, 6,
                              "75 mL/min/1.73m2", "63 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000392", 1, 6, 6,
                              "78 mL/min/1.73m2", "64 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000436", 1, 1, 6,
                              "80 mL/min/1.73m2", "71 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000460", 1, 0, 6,
                              "23 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000460", 1, 1, 6,
                              "23 mL/min/1.73m2", "20 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 12, 6,
                              "70 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 13, 6,
                              "73 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000467", 1, 14, 6,
                              "73 mL/min/1.73m2", "62 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000491", 1, 5, 6,
                              "72 mL/min/1.73m2", "65 mL/min/1.73m2"),
        AsTheRateIsRecomputed("EV000491", 1, 6, 6,
                              "72 mL/min/1.73m2", "63 mL/min/1.73m2"),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_metric_at(event: Dict[str, Any], panel: int, metric: int) -> Optional[Dict[str, Any]]:
    """One metric of one panel of a visit, found by where it sits."""
    panels = event.get("lab_results") or []
    if panel >= len(panels):
        return None
    metrics = panels[panel].get("metrics") or []
    return metrics[metric] if metric < len(metrics) else None


def recomputed(event: Dict[str, Any], row: AsTheRateIsRecomputed) -> bool:
    """Write one filtration rate to the one its own creatinine gives, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: Where the rate sits and the two readings of it.

    Returns:
        Whether the rate was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the metric is gone, or reads neither value.
    """
    metric = the_metric_at(event, row.panel, row.metric)
    if metric is None:
        msg = f"{row.mrn} visit {row.at} has no metric {row.metric} in panel {row.panel}"
        raise ValueError(msg)
    written = metric.get(WHERE_THE_VALUE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metric[WHERE_THE_VALUE_IS] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Recompute one cohort's race-adjusted filtration rates.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for row in AS_THE_RATE_IS_RECOMPUTED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += recomputed(event, row)
    if written and not dry_run:
        write(path, chart)
    return {"a rate carrying the coefficient that was removed": written} if written else {}


def main() -> None:
    """Let every filtration rate this pass measured be the race-free one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
