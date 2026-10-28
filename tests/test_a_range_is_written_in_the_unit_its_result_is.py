"""Every reference range is written in the unit the result it bounds is written in.

Covers `let_a_range_be_written_in_the_unit_its_result_is`, and carries the audit itself: no
creatinine, haemoglobin or haematocrit in either cohort is judged against a band in another unit
or against one that names its unit and not its scale, and every flag agrees with the band beside
it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.lab_values import outside_range
from sampling.let_a_range_be_written_in_the_unit_its_result_is import (
    THE_BANDS_THAT_CONVERT, restated, the_analyte_of, the_band_restated,
    the_conversion_the_record_settles, the_result_restated, the_scale_the_record_settles,
    the_unit_the_range_carries, the_unit_the_result_carries)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
MICROMOLES, GRAMS_PER_LITRE, A_FRACTION = THE_BANDS_THAT_CONVERT


def the_results_of(chart):
    """Every reading in one chart, with the patient and visit it was drawn at."""
    for mrn, events in chart.items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    yield mrn, at, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_result_is_judged_against_a_band_in_another_unit(cohort):
    judged_elsewhere = [
        (mrn, at, metric.get("name"), metric.get("observed_value"), metric.get("reference_range"))
        for mrn, at, metric in the_results_of(THE_CHARTS[cohort])
        if the_conversion_the_record_settles(metric) is not None]
    assert judged_elsewhere == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_converted_band_leaves_its_result_flagged_against_it(cohort):
    denied = [(mrn, at, metric.get("name"), metric.get("observed_value"),
               metric.get("reference_range"), metric.get("is_abnormal"))
              for mrn, at, metric in the_results_of(THE_CHARTS[cohort])
              if the_analyte_of(metric) is not None
              and the_unit_the_range_carries(metric) == the_unit_the_result_carries(metric)
              and outside_range(metric.get("observed_value"), metric.get("reference_range"))
              not in (None, bool(metric.get("is_abnormal")))]
    assert denied == []


@pytest.mark.parametrize("band, conversion, expected", [
    ("16-40 umol/L", MICROMOLES, "0.18-0.45 mg/dL"),
    ("22-55 umol/L", MICROMOLES, "0.25-0.62 mg/dL"),
    ("130-170 g/L", GRAMS_PER_LITRE, "13.0-17.0 g/dL"),
    ("115-155 g/L", GRAMS_PER_LITRE, "11.5-15.5 g/dL"),
    ("0.40-0.50 L/L", A_FRACTION, "40-50 %"),
])
def test_a_band_converts_to_the_unit_its_result_is_written_in(band, conversion, expected):
    assert the_band_restated(band, conversion) == expected


def test_a_band_keeps_whatever_it_says_after_its_unit():
    assert the_band_restated("130-170 g/L (male)", GRAMS_PER_LITRE) == "13.0-17.0 g/dL (male)"


def test_a_band_that_is_not_a_band_is_refused():
    with pytest.raises(ValueError, match="Not a band"):
        the_band_restated("Not stated", GRAMS_PER_LITRE)


def test_a_result_the_record_does_not_settle_is_left_alone():
    ambiguous = {"name": "Urea", "observed_value": "5 mg/dL", "reference_range": "2-6.5 mmol/L"}
    assert restated(ambiguous) is None
    assert ambiguous["reference_range"] == "2-6.5 mmol/L"


def test_a_mean_cell_haemoglobin_is_not_a_haemoglobin():
    assert the_analyte_of({"name": "Mean Cell Haemoglobin Concentration"}) is None
    assert the_analyte_of({"name": "Haemoglobin"}) == "haemoglobin"


def test_a_result_keeps_the_zero_it_was_written_with():
    assert the_unit_the_result_carries({"observed_value": "0.30 mg/dL"}) == "mg/dL"
    assert the_unit_the_result_carries({"observed_value": "41.3" + chr(0x202F) + "%"}) == "%"


def test_a_restated_band_takes_the_flag_with_it():
    low = {"name": "Creatinine", "observed_value": "0.3 mg/dL",
           "reference_range": "16-40 umol/L", "is_abnormal": True}
    assert restated(low) == "a creatinine whose flag the band in its own unit denies"
    assert low == {"name": "Creatinine", "observed_value": "0.3 mg/dL",
                   "reference_range": "0.18-0.45 mg/dL", "is_abnormal": False}


def test_a_result_already_in_its_own_unit_is_untouched():
    settled = {"name": "Haemoglobin", "observed_value": "14 g/dL",
               "reference_range": "11.5-15.0 g/dL", "is_abnormal": False}
    assert restated(settled) is None


# A floor under the audits above, so that a run reading no bands at all cannot report no faults.
A_BAND_WORTH_TRUSTING = {"emr": 15000, "emr_eval": 3000}


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_bands_rather_than_finding_none(cohort):
    read = [metric for _, _, metric in the_results_of(THE_CHARTS[cohort])
            if the_analyte_of(metric) is not None]
    assert len(read) >= A_BAND_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_result_is_judged_against_a_band_on_another_scale(cohort):
    off_the_scale = [
        (mrn, at, metric.get("name"), metric.get("observed_value"), metric.get("reference_range"))
        for mrn, at, metric in the_results_of(THE_CHARTS[cohort])
        if the_scale_the_record_settles(metric) is not None]
    assert off_the_scale == []


def test_a_haematocrit_is_a_percentage_whatever_is_printed_beside_it():
    printed = {"name": "Haematocrit", "observed_value": "48.9 L/L",
               "reference_range": "0.40-0.50 L/L", "is_abnormal": True}
    assert restated(printed) == "a haematocrit whose flag the band in its own unit denies"
    assert printed == {"name": "Haematocrit", "observed_value": "48.9 %",
                       "reference_range": "40-50 %", "is_abnormal": False}


def test_a_band_on_another_scale_keeps_a_flag_its_own_limits_earn():
    low = {"name": "Hct", "observed_value": "26.6 L/L", "reference_range": "0.40-0.50 L/L",
           "is_abnormal": True}
    assert restated(low) == "a haematocrit band brought onto its result's scale"
    assert low == {"name": "Hct", "observed_value": "26.6 %", "reference_range": "40-50 %",
                   "is_abnormal": True}


def test_a_band_already_naming_the_scale_moves_its_limits_alone():
    printed = {"name": "Haematocrit", "observed_value": "39.8 %",
               "reference_range": "0.40-0.52 %", "is_abnormal": True}
    assert restated(printed) == "a haematocrit band brought onto its result's scale"
    assert printed["observed_value"] == "39.8 %"
    assert printed["reference_range"] == "40-52 %"


def test_a_haemoglobin_band_in_grams_per_litre_is_brought_to_its_result():
    printed = {"name": "Hemoglobin", "observed_value": "17.3 g/dL",
               "reference_range": "120-150 g/dL", "is_abnormal": True}
    assert restated(printed) == "a haemoglobin band brought onto its result's scale"
    assert printed["reference_range"] == "12.0-15.0 g/dL"


def test_a_childs_creatinine_inside_its_own_band_is_left_alone():
    settled = {"name": "Creatinine", "observed_value": "17 umol/L",
               "reference_range": "16-40 umol/L", "is_abnormal": False}
    assert the_scale_the_record_settles(settled) is None
    assert restated(settled) is None


def test_a_band_and_its_result_on_one_scale_settle_each_other():
    settled = {"name": "Haematocrit", "observed_value": "48.9 %", "reference_range": "40-50 %",
               "is_abnormal": False}
    assert the_scale_the_record_settles(settled) is None


def test_a_result_with_no_band_at_all_is_left_alone():
    bare = {"name": "Haematocrit", "observed_value": "39.0 %", "reference_range": "Not stated"}
    assert the_scale_the_record_settles(bare) is None


def test_a_result_carries_its_figure_through_a_restated_unit():
    assert the_result_restated("48.9 L/L", A_FRACTION) == "48.9 %"
    assert the_result_restated("17.3 g/dL", GRAMS_PER_LITRE) == "17.3 g/dL"


def test_a_packed_cell_volume_answers_to_its_initials():
    assert the_analyte_of({"name": "Hct"}) == "haematocrit"
    assert the_analyte_of({"name": "Hematocrit (Hct)"}) == "haematocrit"
    assert the_analyte_of({"name": "Hemoglobin A1c"}) is None
