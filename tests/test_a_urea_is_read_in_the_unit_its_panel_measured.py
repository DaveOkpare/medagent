"""Every urea is written in the unit the band beside it is written in.

Covers `let_a_urea_be_read_in_the_unit_its_panel_measured`, and carries the audit itself: no urea
in either cohort carries a unit its own range does not, no urea is reported in micromoles, and no
urea in millimoles is judged against a band in milligrams or the other way about.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.lab_values import outside_range
from sampling.let_a_urea_be_read_in_the_unit_its_panel_measured import (
    AS_THE_PANEL_READS_ITS_UREA, AS_THE_UREA_IS_REDRAWN, A_HYPHEN, MILLIGRAMS, MILLIMOLES,
    _the_unit_after_the_figure, is_a_band_for_a_urea_in_millimoles, is_a_urea, the_bounds_of,
    the_urea_judged_in_milligrams, the_urea_read_in_millimoles)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
# A band's two limits, however they are spaced, so what follows them is the unit it carries.
THE_LIMITS = re.compile(r"^\s*\d[\d,]*(?:\.\d+)?\s*-\s*\d[\d,]*(?:\.\d+)?\s*")


def the_unit_the_band_carries(metric):
    """Whatever a range writes after its limits, which for many of them is nothing at all.

    A band written `2.5-7.5` with no unit is a different gap from a band written in the wrong one,
    and belongs to whichever pass gives a bare range its unit back.
    """
    band = A_HYPHEN.sub("-", str(metric.get("reference_range") or ""))
    found = THE_LIMITS.match(band)
    return "" if found is None else band[found.end():].strip()


def the_ureas_of(chart):
    """Every urea reading in one chart, with the patient and visit it was drawn at."""
    for mrn, events in chart.items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    if is_a_urea(metric):
                        yield mrn, at, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_urea_carries_a_unit_its_own_band_does_not(cohort):
    disagreeing = [(mrn, at, metric.get("name"), metric.get("observed_value"),
                    metric.get("reference_range"))
                   for mrn, at, metric in the_ureas_of(THE_CHARTS[cohort])
                   if the_unit_the_band_carries(metric)
                   and the_unit_the_band_carries(metric)
                   != _the_unit_after_the_figure(str(metric.get("observed_value") or ""))]
    assert disagreeing == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_urea_is_reported_in_micromoles(cohort):
    in_micromoles = [(mrn, at, metric.get("observed_value"))
                     for mrn, at, metric in the_ureas_of(THE_CHARTS[cohort])
                     if "mol" in _the_unit_after_the_figure(str(metric.get("observed_value") or ""))
                     and _the_unit_after_the_figure(str(metric.get("observed_value") or "")) != MILLIMOLES]
    assert in_micromoles == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_milligram_urea_is_judged_against_a_millimole_band(cohort):
    misjudged = [(mrn, at, metric.get("observed_value"), metric.get("reference_range"))
                 for mrn, at, metric in the_ureas_of(THE_CHARTS[cohort])
                 if _the_unit_after_the_figure(str(metric.get("observed_value") or "")) == MILLIGRAMS
                 and is_a_band_for_a_urea_in_millimoles(str(metric.get("reference_range") or ""))]
    assert misjudged == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_urea_is_flagged_by_the_band_beside_it(cohort):
    denied = [(mrn, at, metric.get("observed_value"), metric.get("reference_range"),
               metric.get("is_abnormal"))
              for mrn, at, metric in the_ureas_of(THE_CHARTS[cohort])
              if outside_range(metric.get("observed_value"), metric.get("reference_range"))
              not in (None, bool(metric.get("is_abnormal")))]
    assert denied == []


@pytest.mark.parametrize("cohort, roster", sorted(AS_THE_PANEL_READS_ITS_UREA.items()))
def test_every_rostered_visit_is_one_visit_of_one_record(cohort, roster):
    chart = THE_CHARTS["emr" if cohort == "train" else "emr_eval"]
    for row in roster:
        drawn = [metric for mrn, at, metric in the_ureas_of(chart)
                 if mrn == row.mrn and at == row.at]
        assert drawn, (row.mrn, row.at)


@pytest.mark.parametrize("cohort, roster", sorted(AS_THE_UREA_IS_REDRAWN.items()))
def test_no_redrawn_urea_still_reads_as_it_did(cohort, roster):
    chart = THE_CHARTS["emr" if cohort == "train" else "emr_eval"]
    for row in roster:
        reads = [str(metric.get("observed_value")) for mrn, at, metric in the_ureas_of(chart)
                 if mrn == row.mrn and at == row.at]
        assert row.was not in reads
        assert row.instead in reads


@pytest.mark.parametrize("band, expected", [
    ("2-6.5 mmol/L", "2-6.5"), ("4‑10 mg/dL", "4-10"), ("2500-7100 µmol/L", "2500-7100"),
    ("7 - 20 mg/dL", "7-20"), ("Not stated", ""),
])
def test_a_band_reads_the_same_whatever_dash_it_is_written_with(band, expected):
    assert the_bounds_of(band) == expected


def test_a_milligram_band_for_a_urea_is_not_a_millimole_one():
    assert not is_a_band_for_a_urea_in_millimoles("7-20 mg/dL")
    assert is_a_band_for_a_urea_in_millimoles("2.5-7.1 mg/dL")


def test_a_urea_read_in_millimoles_keeps_its_figure():
    reading = {"name": "BUN", "observed_value": "5 mg/dL",
               "reference_range": "2-6.5 mmol/L", "is_abnormal": True}
    assert the_urea_read_in_millimoles(reading)
    assert reading == {"name": "BUN", "observed_value": "5 mmol/L",
                       "reference_range": "2-6.5 mmol/L", "is_abnormal": False}


def test_a_urea_read_in_millimoles_moves_a_band_wearing_milligrams():
    reading = {"name": "Urea", "observed_value": "4.2 mg/dL", "reference_range": "2.5-7.1 mg/dL"}
    assert the_urea_read_in_millimoles(reading)
    assert reading["observed_value"] == "4.2 mmol/L"
    assert reading["reference_range"] == "2.5-7.1 mmol/L"


def test_a_urea_already_read_in_millimoles_is_left_alone():
    assert not the_urea_read_in_millimoles(
        {"name": "Urea", "observed_value": "5.6 mmol/L", "reference_range": "2.5-7.1 mmol/L"})


def test_a_blood_urea_nitrogen_is_given_the_band_printed_for_it():
    reading = {"name": "Urea", "observed_value": "181 mg/dL",
               "reference_range": "2.5-7.1 mg/dL", "is_abnormal": True}
    assert the_urea_judged_in_milligrams(reading)
    assert reading["reference_range"] == "7-20 mg/dL"
    assert reading["is_abnormal"] is True


def test_a_blood_urea_nitrogen_keeps_a_band_already_printed_for_it():
    assert not the_urea_judged_in_milligrams(
        {"name": "BUN", "observed_value": "15 mg/dL", "reference_range": "7-20 mg/dL"})


def test_a_narrow_space_before_the_unit_is_not_part_of_it():
    assert _the_unit_after_the_figure("5" + chr(0x202F) + "mg/dL") == MILLIGRAMS


def test_a_creatinine_is_not_a_urea():
    assert not is_a_urea({"name": "Creatinine"})
    assert is_a_urea({"name": "Blood Urea Nitrogen (BUN)"})
