"""Let three more lab slips be repaired.

A second review of the corpus found three records with results that disagree with the unit or the band printed beside
them. Each sits in one visit, so each is held by what it holds now and a repaired row reports nothing.

- PT001108's first visit writes six mean cell haemoglobin concentrations in `g/L` against a band of
  `32-36 g/L`. A concentration of 33.7 g/L is a tenth of a normal one, and the corpus writes it in
  `g/dL` everywhere else (the same record's other counts, and every count of 7,000 more), so the
  unit and the band are the ones that move.
- EV000099's ninth visit writes two albumins as `38 g/dL` and `30 g/dL` against a band of
  `3.5-5.0 g/dL`, both flagged high. They are grams per litre: its own burn narrative reads "Albumin
  fell to 30 g/L", and the liver panels of every other record write 35-50 g/L. So the unit and the
  band are the ones that move and the flags are read again (38 is normal, 30 is low).
- PT001421's first visit prints `77-76.6 fL` beside three mean cell volumes, a band whose upper limit
  is below its lower. A man of 62 is judged against the corpus's own `80-100 fL`; the 98 and the 85 are
  then normal and the 78 is a little low, which is what a band that can be read says.

A fourth slip of the same review, a differential banded as the absolute count (EV000145's sixth
visit), is the work of `let_a_differential_be_banded_as_a_share`, whose dash pattern now reads
the non-breaking hyphen that record's bands are spelled with.

Usage:
    python src/sampling/let_three_more_lab_slips_be_repaired.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import outside_range
from sampling.correct_each_record import correct_each_record, tallied

CONCENTRATION_NAME = "Mean Cell Haemoglobin Concentration"
CONCENTRATION_BAND_WRONG, CONCENTRATION_BAND = "32-36 g/L", "32-36 g/dL"
ALBUMIN_BAND_WRONG, ALBUMIN_BAND = "3.5-5.0 g/dL", "35-50 g/L"
VOLUME_NAME = "Mean Cell Volume"
VOLUME_BAND_WRONG, VOLUME_BAND = "77-76.6 fL", "80-100 fL"
# The visit each slip sits in, by record number and event index.
CONCENTRATION_VISIT = ("PT001108", 1)
ALBUMIN_VISIT = ("EV000099", 9)
VOLUME_VISIT = ("PT001421", 1)


def _metrics_named(visit: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    """Every metric of the visit that carries one name."""
    return [metric for panel in visit.get("lab_results") or []
            for metric in panel.get("metrics") or [] if metric.get("name") == name]


def _read_again(metric: Dict[str, Any]) -> None:
    """Set a metric's flag from its own figure and band, where the two can be read together."""
    flag = outside_range(metric["observed_value"], metric["reference_range"])
    if flag is not None:
        metric["is_abnormal"] = flag


def the_concentrations_in_their_own_unit(visit: Dict[str, Any]) -> int:
    """Write a mean cell haemoglobin concentration in grams per decilitre, in place."""
    changed = 0
    for metric in _metrics_named(visit, CONCENTRATION_NAME):
        if str(metric["observed_value"]).endswith("g/L") and metric["reference_range"] == CONCENTRATION_BAND_WRONG:
            metric["observed_value"] = metric["observed_value"].replace("g/L", "g/dL")
            metric["reference_range"] = CONCENTRATION_BAND
            changed += 1
    return changed


def the_albumins_in_grams_per_litre(visit: Dict[str, Any]) -> int:
    """Write an albumin of 38 or 30 as grams per litre against the band that unit has, in place."""
    changed = 0
    for metric in _metrics_named(visit, "Albumin"):
        if str(metric["observed_value"]).endswith("g/dL") and metric["reference_range"] == ALBUMIN_BAND_WRONG:
            metric["observed_value"] = metric["observed_value"].replace("g/dL", "g/L")
            metric["reference_range"] = ALBUMIN_BAND
            _read_again(metric)
            changed += 1
    return changed


def the_volumes_in_a_band_that_reads(visit: Dict[str, Any]) -> int:
    """Give a mean cell volume the adult band in place of the inverted one."""
    changed = 0
    for metric in _metrics_named(visit, VOLUME_NAME):
        if metric["reference_range"] == VOLUME_BAND_WRONG:
            metric["reference_range"] = VOLUME_BAND
            _read_again(metric)
            changed += 1
    return changed


REPAIRS = ((CONCENTRATION_VISIT, "concentrations written in their own unit", the_concentrations_in_their_own_unit),
           (ALBUMIN_VISIT, "albumins written in grams per litre", the_albumins_in_grams_per_litre),
           (VOLUME_VISIT, "cell volumes given a band that reads", the_volumes_in_a_band_that_reads))


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Repair the slips of one record.

    Args:
        patient: The patient, read for the record number.
        visits: The patient's visits, corrected in place.

    Returns:
        How many results each repair changed.
    """
    tallies = []
    for (mrn, event_index), reason, repair in REPAIRS:
        if patient.get("mrn_no") != mrn:
            continue
        tallies.append({reason: sum(repair(visit) for visit in visits
                                    if visit["metadata"]["event_index"] == event_index)})
    return tallied(*tallies)


def main() -> None:
    """Repair the three lab slips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
