"""Every platelet count written per litre is one blood can hold.

Covers `let_a_platelet_count_be_written_on_its_own_scale`, and carries the audit: no count in
either cohort reads as the per-microlitre figure under a per-litre unit.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from data.lab_values import outside_range
from sampling.let_a_platelet_count_be_written_on_its_own_scale import (
    AS_THE_COUNT_READS, CHART_FILES, WHAT_A_COUNT_CAN_REACH, every_count_in,
    is_one_blood_can_hold, the_visit_at)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
COUNTS_THE_ROSTER_MOVED = 4


def every_count() -> Iterator[Tuple[str, str, int, Dict[str, Any]]]:
    """Every platelet count of both cohorts, with the record and visit it sits in."""
    for cohort, charts in THE_CHARTS.items():
        for mrn, visits in charts.items():
            for visit in visits:
                at = (visit.get("metadata") or {}).get("event_index")
                for metric in every_count_in(visit):
                    yield cohort, mrn, at, metric


def test_the_audit_reads_the_counts_rather_than_finding_none() -> None:
    assert sum(1 for _ in every_count()) > 8000


def test_the_roster_names_as_many_counts_as_were_measured() -> None:
    assert sum(len(rows) for rows in AS_THE_COUNT_READS.values()) == COUNTS_THE_ROSTER_MOVED


def test_no_count_is_one_blood_cannot_hold() -> None:
    """The invariant. Extreme thrombocytosis reaches about 2,000 x10^9/L."""
    beyond = [f"{mrn} e{at} reads {metric.get('observed_value')!r} [{cohort}]"
              for cohort, mrn, at, metric in every_count()
              if is_one_blood_can_hold(metric.get("observed_value")) is False]
    assert not beyond, beyond[:5]


def test_no_band_is_written_on_a_scale_its_own_analyte_denies() -> None:
    """A band whose own top is past what blood can hold is the same fault on the other side."""
    beyond = [f"{mrn} e{at} is judged against {metric.get('reference_range')!r} [{cohort}]"
              for cohort, mrn, at, metric in every_count()
              if is_one_blood_can_hold(metric.get("reference_range")) is False]
    assert not beyond, beyond[:5]


def test_every_count_the_roster_moved_now_reads_the_new_way() -> None:
    for cohort, rows in AS_THE_COUNT_READS.items():
        for row in rows:
            visit = the_visit_at(THE_CHARTS[cohort].get(row.mrn), row.at)
            assert visit is not None, f"{row.mrn} has no visit {row.at}"
            written = [str(metric.get("observed_value") or "") for metric in every_count_in(visit)]
            bands = [str(metric.get("reference_range") or "") for metric in every_count_in(visit)]
            assert row.was not in written, f"{row.mrn} e{row.at} still reads {row.was}"
            assert row.instead in written, f"{row.mrn} e{row.at} does not read {row.instead}"
            assert row.band_was not in bands, f"{row.mrn} e{row.at} keeps its old band"


def test_the_roster_keeps_each_records_own_punctuation() -> None:
    """One record writes its band with a hyphen and the other with a non-breaking one."""
    spellings = {row.band_instead for rows in AS_THE_COUNT_READS.values() for row in rows}
    assert "150-450 x10^9/L" in spellings
    assert "150‑450 x10^9/L" in spellings


def test_every_count_is_flagged_the_way_its_own_band_reads() -> None:
    adrift = [f"{mrn} e{at} reads {metric.get('observed_value')!r} "
              f"against {metric.get('reference_range')!r} [{cohort}]"
              for cohort, mrn, at, metric in every_count()
              if (asked := outside_range(metric.get("observed_value"),
                                         metric.get("reference_range"))) is not None
              and bool(metric.get("is_abnormal")) != asked]
    assert not adrift, adrift[:5]


@pytest.mark.parametrize("written, allowed", [
    ("350 x10^9/L", True), ("2000 x10^9/L", True), ("1,100 x10^9/L", True),
    ("350000 x10^9/L", False), ("340000 x10^9/L", False),
])
def test_the_bound_is_read_at_its_own_edge(written: str, allowed: bool) -> None:
    assert is_one_blood_can_hold(written) is allowed


def test_a_count_in_another_unit_is_not_judged_on_this_scale() -> None:
    """Per microlitre, 350,000 is the ordinary reading, so the bound does not apply."""
    assert is_one_blood_can_hold("350,000 /uL") is None
    assert is_one_blood_can_hold("not done") is None
    assert WHAT_A_COUNT_CAN_REACH == 2000.0
