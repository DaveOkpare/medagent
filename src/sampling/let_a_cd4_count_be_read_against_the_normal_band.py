"""Let a CD4 count be read against the band this corpus calls normal.

A hundred and sixty-two panels report a CD4 count, and they spell its reference band forty-one
ways. Nearly all of them end it where the normal adult range ends: fifty-five write ">500 cells/uL"
and sixty-eight more write some spelling of 500-1500. Three end it at 500 instead, so the count
immediately above that figure reads as though it were over the top of the range:

    PT000260    visit 26, 550 cells/µL against "200-500 cells/µL (adequate for HIV control)"
    PT000294    visit 3, 550 cells/µL against "200-500 cells/µL (normal >200)"
    PT000296    visit 9, 520 cells/mm³ against "200-500 cells/mm3"

All three are flagged abnormal on that reading, and all three notes say the opposite in the same
visit. PT000294's own objective line writes "CD4 count 550 cells/µL (within normal range)";
PT000296's assessment calls 520 "good immune recovery"; PT000260's calls the patient "stable with
viral suppression" at 550. A band of 200-500 is the band of adequate immune function on treatment,
not the normal range, and the three records use it as though it were the second. Each takes the
500-1500 its own unit is written in, and its flag is read again against that.

Usage:
    python src/sampling/let_a_cd4_count_be_read_against_the_normal_band.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

IT_IS_A_CD4_COUNT = re.compile(r"\bCD4\b", re.IGNORECASE)
PANELS_REPORTING_A_CD4_COUNT = 162
WAYS_THEY_SPELL_ITS_BAND = 41


class AsTheBandReads(NamedTuple):
    """One CD4 count whose band ends where adequate immune function begins, not where normal does."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_BAND_READS: Tuple[AsTheBandReads, ...] = (
    AsTheBandReads("main", "PT000260", 26,
                   "200-500 cells/µL (adequate for HIV control)", "500-1500 cells/µL"),
    AsTheBandReads("main", "PT000294", 3,
                   "200-500 cells/µL (normal >200)", "500-1500 cells/µL"),
    AsTheBandReads("main", "PT000296", 9,
                   "200-500 cells/mm3", "500-1500 cells/mm3"),
)

COUNTS_BANDED_AT_FIVE_HUNDRED = len(AS_THE_BAND_READS)


def the_band_settled(encounters: Sequence[Dict[str, Any]], row: AsTheBandReads) -> int:
    """Band one visit's CD4 count where the corpus bands it, and read its flag again.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The band as it reads and as it should.

    Returns:
        1 if the band moved, 0 if it already reads that way.
    """
    for encounter in encounters:
        if (encounter.get("metadata") or {}).get("event_index") != row.at:
            continue
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                if not IT_IS_A_CD4_COUNT.search(str(metric.get("name") or "")):
                    continue
                if metric.get("reference_range") != row.was:
                    continue
                metric["reference_range"] = row.instead
                metric["is_abnormal"] = outside_range(str(metric.get("observed_value")),
                                                      row.instead)
                return 1
    return 0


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
    moved = sum(the_band_settled(emr[row.mrn], row) for row in AS_THE_BAND_READS
                if row.cohort == cohort and row.mrn in emr)
    if moved and not dry_run:
        write(emr_path, emr)
    return {"a count banded where adequacy begins, not where normal does": moved} if moved else {}


def main() -> None:
    """Let a CD4 count be read against the band this corpus calls normal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
