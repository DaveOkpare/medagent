"""Every urine specific gravity is one urine can have.

Covers `let_a_specific_gravity_be_one_urine_can_have`, and carries the audit itself: no reading in
either cohort is lighter than water or heavier than the most concentrated urine a kidney makes.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.lab_values import outside_range, reading
from sampling.let_a_specific_gravity_be_one_urine_can_have import (
    AS_THE_GRAVITY_READS, CHART_FILES, THE_MEASUREMENT, WHAT_URINE_CAN_WEIGH,
    every_gravity_in, is_one_urine_can_have, the_visit_at)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
# What the corpus holds today, so a redraw that loses the measurement is caught as a number.
# 1192 until `let_a_draw_be_reported_once` took out PT000184's second dipstick, which reported
# this patient's one gravity for the second time.
EVERY_GRAVITY_IN_THE_CORPUS = 1191
READINGS_THE_ROSTER_MOVED = 17


def every_gravity() -> Iterator[Tuple[str, str, int, Dict[str, Any]]]:
    """Every specific gravity of both cohorts, with the record and visit it sits in."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, visits in charts.items():
            for visit in visits:
                at = (visit.get("metadata") or {}).get("event_index")
                for metric in every_gravity_in(visit):
                    yield cohort, mrn, at, metric


def test_the_audit_reads_the_measurement_rather_than_finding_none() -> None:
    assert len(list(every_gravity())) == EVERY_GRAVITY_IN_THE_CORPUS


def test_the_roster_names_as_many_readings_as_were_measured() -> None:
    assert sum(len(rows) for rows in AS_THE_GRAVITY_READS.values()) == READINGS_THE_ROSTER_MOVED


def test_no_reading_is_one_urine_cannot_have() -> None:
    """The invariant. Water is 1.000 and the kidney's limit is about 1.035."""
    impossible = [f"{mrn} e{at} reads {metric.get('observed_value')!r} [{cohort}]"
                  for cohort, mrn, at, metric in every_gravity()
                  if is_one_urine_can_have(metric.get("observed_value")) is False]
    assert not impossible, impossible[:5]


def test_every_reading_the_roster_moved_now_reads_the_new_way() -> None:
    for cohort, rows in AS_THE_GRAVITY_READS.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            assert visit is not None, f"{row.mrn} has no visit {row.at}"
            written = [str(metric.get("observed_value") or "")
                       for metric in every_gravity_in(visit)]
            assert row.was not in written, f"{row.mrn} e{row.at} still reads {row.was}"
            assert row.instead in written, f"{row.mrn} e{row.at} does not read {row.instead}"


def test_every_reading_is_flagged_the_way_its_own_band_reads() -> None:
    """A figure inside the band its panel states is not an abnormal one."""
    adrift = []
    for cohort, mrn, at, metric in every_gravity():
        asked = outside_range(metric.get("observed_value"), metric.get("reference_range"))
        if asked is not None and bool(metric.get("is_abnormal")) != asked:
            adrift.append(f"{mrn} e{at} reads {metric.get('observed_value')!r} "
                          f"against {metric.get('reference_range')!r} [{cohort}]")
    assert not adrift, adrift[:5]


@pytest.mark.parametrize("written, allowed", [
    ("1.000", True), ("1.040", True), ("1.015", True), ("1.035", True),
    ("0.999", False), ("0.957", False), ("1.041", False), ("1.073", False),
])
def test_the_bounds_are_read_at_their_own_edges(written: str, allowed: bool) -> None:
    assert is_one_urine_can_have(written) is allowed


def test_a_reading_with_no_figure_is_neither_allowed_nor_refused() -> None:
    assert is_one_urine_can_have("not done") is None
    assert is_one_urine_can_have(None) is None


def test_the_bounds_are_the_ones_water_and_the_kidney_set() -> None:
    assert WHAT_URINE_CAN_WEIGH == (1.000, 1.040)
    assert THE_MEASUREMENT == "specific gravity"
    assert reading("1.015") == 1.015
