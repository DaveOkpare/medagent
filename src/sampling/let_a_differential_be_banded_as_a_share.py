"""Let a differential written as a share be banded as a share.

A full blood count reports its white cells twice: as absolute counts in x10^9/L and as the share of
the total each cell line holds. One hundred and fifty-four metrics across sixteen visits write the
share and then print the absolute-count band beside it, so a neutrophil of 61 % is judged against
"2.0-7.5 %" and a monocyte of 7 % against "0.2-0.8 %". A hundred and thirty-eight of them are
flagged abnormal on that reading.

The values are shares, and their own panel proves it: in each of these panels the five cell lines
sum to exactly 100. So the band is the side that moves, and it moves to the band this corpus writes
for that cell line everywhere else -- 40-70 % of neutrophils, 20-40 % of lymphocytes, 2-8 % of
monocytes, 1-4 % of eosinophils and 0-1 % of basophils, each of them the plurality spelling among
several thousand. The flag is then read again against the band that replaces it, which leaves a
hundred and three of those hundred and thirty-eight normal and the other thirty-five abnormal,
because a share of 85 % neutrophils is outside its band whichever band is printed.

The sum is the guard as well as the argument. Two panels of PT000294's visit 7 also print a
percentage sign on a differential, and theirs sum to 9.5 and 7.8 rather than to 100, because what
they hold is the absolute count duplicated from the same panel's other copy of itself. Those ten
metrics are not shares and are not banded here; `let_a_blood_count_be_drawn_once` resolves them as
the duplicates they are, which is why that pass runs before this one and why this one asks the
differential to sum to a hundred before touching its band.

A second wrong band joined the first on 2026-11-21: 180 results in 36 differentials of 14 visits print `0-100 %`,
the whole span a share can take, beside shares that sum to a hundred, so five of them that were abnormal
read normal; and ten shares of EV000145's sixth visit print the absolute-count band spelled with a
non-breaking hyphen, which the first pattern did not read. Both are banded as the others are (190 results).

Usage:
    python src/sampling/let_a_differential_be_banded_as_a_share.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

# The band this corpus writes for each cell line's share of the total, by plurality.
AS_A_SHARE_IS_BANDED: Dict[str, str] = {"Neutrophils": "40-70 %", "Lymphocytes": "20-40 %",
                                        "Monocytes": "2-8 %", "Eosinophils": "1-4 %",
                                        "Basophils": "0-1 %"}
# An absolute-count band, which is written to a decimal place where a share's band is not. The dash
# is any of the corpus's dashes, which includes the non-breaking hyphen EV000145's bands are spelled with.
AS_A_COUNT_IS_BANDED = re.compile(r"^\s*\d+\.\d+\s*[-\u2010-\u2014]\s*\d+\.\d+\s*%\s*$")
# The whole of a share's possible span, which bands nothing: 180 results in 36 differentials read it.
AS_THE_WHOLE_SPAN = re.compile(r"^\s*0\s*[-\u2010-\u2014]\s*100\s*%\s*$")
A_SHARE_OF_THE_TOTAL = 100.0
# The five lines sum to the whole, give or take the rounding each one carries.
WHAT_ROUNDING_ALLOWS = 1.0

METRICS_BANDED_AS_A_COUNT = 154
OF_THOSE_WRITING_A_SHARE = 144
THE_VISITS_THEY_SIT_IN = 15
FLAGS_READ_AS_DERANGED = 138
OF_THOSE_THE_SHARE_IS_NORMAL = 103
# PT000294's visit 7, whose two panels print the share's sign on a duplicated absolute count and
# are settled by `let_a_blood_count_be_drawn_once` instead.
PANELS_WHOSE_FIGURES_ARE_COUNTS = 2


def the_figure_in(written: str) -> float:
    """The leading number of a written result or bound.

    Args:
        written: The result as the panel wrote it.

    Returns:
        The number, or 0.0 when the text opens with none.
    """
    found = re.match(r"\s*(-?\d+(?:\.\d+)?)", written)
    return float(found.group(1)) if found else 0.0


def it_is_banded_wrongly(reference: str) -> bool:
    """Whether a share is printed against a band that is not a share's: a count's, or the whole span.

    Args:
        reference: The reference range as the panel wrote it.

    Returns:
        `True` for an absolute-count band or for `0-100 %`.
    """
    return bool(AS_A_COUNT_IS_BANDED.match(reference) or AS_THE_WHOLE_SPAN.match(reference))


def the_shares_of(panel: Dict[str, Any]) -> Tuple[Dict[str, Any], ...]:
    """Every metric of one panel that writes a cell line's share against a count's band.

    The whole differential is summed, not only the mis-banded part of it, because a panel can carry
    one line against a count's band and the other four against the share's. A lone basophil cannot
    be read on its own; its four panel-mates say whether the panel reports shares at all.

    Args:
        panel: One laboratory panel.

    Returns:
        Those metrics, or an empty tuple when the panel's figures are counts rather than shares.
    """
    differential = tuple(metric for metric in panel.get("metrics") or ()
                         if str(metric.get("name")) in AS_A_SHARE_IS_BANDED
                         and str(metric.get("observed_value") or "").rstrip().endswith("%"))
    whole = sum(the_figure_in(str(metric.get("observed_value"))) for metric in differential)
    if abs(whole - A_SHARE_OF_THE_TOTAL) > WHAT_ROUNDING_ALLOWS:
        return ()
    return tuple(metric for metric in differential
                 if it_is_banded_wrongly(str(metric.get("reference_range") or "")))


def the_band_settled(metric: Dict[str, Any]) -> int:
    """Band one cell line's share as a share, and read its flag again against that band.

    Args:
        metric: The metric, edited in place.

    Returns:
        1 if the band moved, 0 if it already reads that way.
    """
    band = AS_A_SHARE_IS_BANDED[str(metric["name"])]
    if metric.get("reference_range") == band:
        return 0
    metric["reference_range"] = band
    metric["is_abnormal"] = outside_range(str(metric.get("observed_value")), band)
    return 1


def the_panels_settled(encounters: Sequence[Dict[str, Any]]) -> int:
    """Band every share of one record as a share.

    Args:
        encounters: The record's whole chart, edited in place.

    Returns:
        How many bands moved.
    """
    return sum(the_band_settled(metric)
               for encounter in encounters
               for panel in encounter.get("lab_results") or ()
               for metric in the_shares_of(panel))


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = read(emr_path)
    moved = sum(the_panels_settled(encounters) for encounters in emr.values())
    if moved and not dry_run:
        write(emr_path, emr)
    return {"a share banded as an absolute count": moved} if moved else {}


def main() -> None:
    """Let a differential written as a share be banded as a share."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
