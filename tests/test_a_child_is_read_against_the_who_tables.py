"""A child's weight, height and BMI are read against the WHO LMS tables, and the tables are what WHO published."""

import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from data.corpus_files import read
from data.who_growth import Indicator, percentile_of, read_against_who, z_score_of
from jobs.fetch_who_growth_tables import download_list, monthly_lms, spreadsheet_rows
from sandbox.api import app
from sandbox.growth_reading import (bmi_for_age_band, height_for_age_band, weight_for_age_band, who_readings)

TABLES = read(Path(__file__).resolve().parents[1] / "src" / "data" / "who_growth_lms.json")["tables"]
CLIENT = TestClient(app)


# ---- the tables ------------------------------------------------------------------------------------

def test_weight_is_published_to_ten_years_and_height_and_bmi_to_nineteen():
    assert TABLES["weight_for_age"]["boys"][-1][0] == 120
    assert TABLES["length_height_for_age"]["girls"][-1][0] == 228
    assert TABLES["bmi_for_age"]["girls"][-1][0] == 228


@pytest.mark.parametrize("indicator", sorted(TABLES))
@pytest.mark.parametrize("sex", ["boys", "girls"])
def test_every_table_has_one_row_per_whole_month_with_a_positive_median_and_spread(indicator, sex):
    rows = TABLES[indicator][sex]
    assert [row[0] for row in rows] == list(range(rows[-1][0] + 1))
    assert all(row[2] > 0 and row[3] > 0 for row in rows)


def test_the_boys_median_weight_at_one_year_is_the_published_9_65_kg():
    assert read_against_who(Indicator.WEIGHT_FOR_AGE, "M", 1.0, 9.65).z_score == 0.0


def test_the_girls_median_length_at_birth_is_the_published_49_1_cm():
    assert read_against_who(Indicator.LENGTH_HEIGHT_FOR_AGE, "F", 0.0, 49.1477).z_score == 0.0


# ---- the arithmetic --------------------------------------------------------------------------------

def test_a_measurement_at_the_median_is_z_zero_and_the_fiftieth_percentile():
    assert z_score_of(10.0, (0.3, 10.0, 0.12), restricted=True) == 0.0
    assert percentile_of(0.0) == 50.0


def test_a_zero_shape_uses_the_log_form():
    assert z_score_of(11.0, (0.0, 10.0, 0.1), restricted=False) == pytest.approx(0.953, abs=1e-3)


def test_one_standard_deviation_above_the_median_stands_at_the_84th_percentile():
    shape, median, spread = 0.3, 10.0, 0.12
    one_above = median * (1 + shape * spread) ** (1 / shape)
    assert z_score_of(one_above, (shape, median, spread), restricted=False) == pytest.approx(1.0)
    assert percentile_of(1.0) == pytest.approx(84.1, abs=0.1)


def test_past_three_deviations_a_weight_is_read_in_the_units_of_the_tail():
    lms = (0.3, 10.0, 0.12)
    far_above = 10 * (1 + 0.3 * 0.12 * 4) ** (1 / 0.3)
    assert 3.0 < z_score_of(far_above, lms, restricted=True) != pytest.approx(4.0, abs=0.01)
    assert z_score_of(10 * (1 + 0.3 * 0.12 * 4) ** (1 / 0.3), lms, restricted=False) == pytest.approx(4.0)


def test_a_height_is_not_restricted():
    lms = (1.0, 100.0, 0.04)
    assert z_score_of(100 * (1 - 0.04 * 4), lms, restricted=False) == pytest.approx(-4.0)


def test_a_severely_underweight_child_has_a_z_score_below_minus_three_and_a_tiny_percentile():
    reading = read_against_who(Indicator.WEIGHT_FOR_AGE, "F", 2.0, 8.5)
    assert -3 < reading.z_score < -2
    severe = read_against_who(Indicator.WEIGHT_FOR_AGE, "F", 2.0, 6.0)
    assert severe.z_score < -3 and severe.percentile < 0.2


def test_the_tail_restriction_keeps_the_sign_below_the_median():
    lms = (0.3, 10.0, 0.12)
    far_below = 10 * (1 - 0.3 * 0.12 * 4) ** (1 / 0.3)
    assert z_score_of(far_below, lms, restricted=True) < -3.0


# ---- the boundaries --------------------------------------------------------------------------------

def test_weight_has_no_reading_past_ten_years_and_height_still_does():
    assert read_against_who(Indicator.WEIGHT_FOR_AGE, "M", 11.0, 35.0) is None
    assert read_against_who(Indicator.LENGTH_HEIGHT_FOR_AGE, "M", 11.0, 143.0) is not None


def test_birth_and_the_last_month_of_each_table_are_inside_it():
    assert read_against_who(Indicator.WEIGHT_FOR_AGE, "M", 0.0, 3.3) is not None
    assert read_against_who(Indicator.WEIGHT_FOR_AGE, "M", 10.0, 32.0) is not None
    assert read_against_who(Indicator.BMI_FOR_AGE, "F", 19.0, 21.0) is not None


def test_the_join_of_the_two_who_products_at_five_years_is_continuous():
    before = read_against_who(Indicator.WEIGHT_FOR_AGE, "M", 4.99, 18.3).median
    after = read_against_who(Indicator.WEIGHT_FOR_AGE, "M", 5.1, 18.3).median
    assert abs(after - before) < 0.6


def test_a_sex_other_than_m_or_f_is_refused():
    with pytest.raises(ValueError, match="Sex must be"):
        read_against_who(Indicator.WEIGHT_FOR_AGE, "X", 3.0, 14.0)


# ---- the bands -------------------------------------------------------------------------------------

@pytest.mark.parametrize("z, band", [(-3.1, "severely"), (-2.5, "underweight"), (0.0, "normal range"),
                                     (2.5, "high for age")])
def test_a_weight_z_score_is_read_as_a_band(z, band):
    assert band in weight_for_age_band(z)


@pytest.mark.parametrize("z, band", [(-3.5, "severely stunted"), (-2.1, "stunted"), (-1.9, "normal")])
def test_a_height_z_score_is_read_as_a_band(z, band):
    assert band in height_for_age_band(z)


def test_the_overweight_cut_off_of_a_bmi_moves_at_five_years():
    assert bmi_for_age_band(1.5, 4.0) == "BMI within the normal range"
    assert bmi_for_age_band(1.5, 8.0) == "overweight"
    assert bmi_for_age_band(2.5, 4.0) == "overweight"
    assert bmi_for_age_band(3.5, 4.0) == "obese"
    assert bmi_for_age_band(2.5, 8.0) == "obese"


def test_a_bmi_is_worked_out_from_the_weight_and_height_given():
    block = who_readings("M", 8.0, 25.0, 128.0)
    assert block["bmi_for_age"]["measurement"] == 15.3


def test_with_no_height_there_is_only_a_weight_reading():
    assert set(who_readings("F", 3.0, 14.0, None)) == {"weight_for_age"}


# ---- the endpoint ----------------------------------------------------------------------------------

def test_the_endpoint_gives_a_percentile_when_it_is_told_the_sex():
    answered = CLIENT.get("/growth-percentile", params={"age_years": 2, "weight_kg": 8.0, "sex": "F"}).json()
    assert answered["weight_for_age"]["z_score"] < -2
    assert "ratio" not in answered["source"]
    assert "weight_for_age_ratio" not in answered


def test_the_endpoint_keeps_the_ratio_answer_when_the_sex_is_not_given():
    answered = CLIENT.get("/growth-percentile", params={"age_years": 2, "weight_kg": 11}).json()
    assert "weight_for_age_ratio" in answered and "weight_for_age" not in answered


def test_the_endpoint_refuses_a_sex_it_cannot_use():
    assert CLIENT.get("/growth-percentile", params={"age_years": 2, "weight_kg": 11, "sex": "X"}).status_code == 422


def test_the_endpoint_adds_height_and_bmi_when_height_is_given():
    answered = CLIENT.get("/growth-percentile",
                          params={"age_years": 8, "weight_kg": 25, "sex": "M", "height_cm": 128}).json()
    assert {"weight_for_age", "height_for_age", "bmi_for_age"} <= set(answered)


def test_the_endpoint_says_where_weight_has_no_table():
    answered = CLIENT.get("/growth-percentile", params={"age_years": 12, "weight_kg": 40, "sex": "M"}).json()
    assert "not read" in answered["weight_for_age"]["reading"]


# ---- the builder -----------------------------------------------------------------------------------

def _workbook(path: Path, header: list, rows: list) -> bytes:
    """A one-sheet spreadsheet with every cell a shared string or a number."""
    strings = header
    cells = "".join(f'<c t="s"><v>{i}</v></c>' for i in range(len(header)))
    body = f'<row>{cells}</row>' + "".join(
        "<row>" + "".join(f"<c><v>{value}</v></c>" for value in row) + "</row>" for row in rows)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/sharedStrings.xml", "<sst xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'>"
                         + "".join(f"<si><t>{name}</t></si>" for name in strings) + "</sst>")
        archive.writestr("xl/worksheets/sheet1.xml", "<worksheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'>"
                         f"<sheetData>{body}</sheetData></worksheet>")
    return path.read_bytes()


def test_a_spreadsheet_is_read_as_rows_keyed_by_its_header(tmp_path):
    content = _workbook(tmp_path / "a.xlsx", ["Day", "L", "M", "S"], [[0, 0.3, 3.3, 0.14], [30, 0.2, 4.4, 0.13]])
    rows = spreadsheet_rows(content, tmp_path / "scratch")
    assert rows == [{"Day": "0", "L": "0.3", "M": "3.3", "S": "0.14"}, {"Day": "30", "L": "0.2", "M": "4.4", "S": "0.13"}]


def test_daily_rows_are_taken_at_the_day_nearest_each_month():
    rows = [{"Day": str(day), "L": "1", "M": str(day), "S": "0.1"} for day in range(0, 70)]
    assert [row[0] for row in monthly_lms(rows, 0, 2)] == [0, 1, 2]
    assert monthly_lms(rows, 0, 2)[1][2] == 30.0 and monthly_lms(rows, 0, 2)[2][2] == 61.0


def test_a_month_the_table_does_not_reach_is_left_out():
    rows = [{"Month": str(month), "L": "1", "M": "10", "S": "0.1"} for month in (61, 62)]
    assert [row[0] for row in monthly_lms(rows, 61, 70)] == [61, 62]


def test_every_table_the_job_reads_is_named_once_for_each_sex_and_part():
    names = [item["save_as"] for item in download_list()]
    assert len(names) == len(set(names)) == 12
    assert all(item["url"].startswith("https://cdn.who.int/") for item in download_list())


# ---- what the review found --------------------------------------------------------------------------

@pytest.mark.parametrize("params", [
    {"age_years": 5, "weight_kg": 0.01, "sex": "M", "height_cm": 300},
    {"age_years": 5, "weight_kg": "inf", "sex": "M"},
    {"age_years": 5, "weight_kg": 15, "sex": "M", "height_cm": "inf"},
    {"age_years": 5, "weight_kg": 15, "sex": "M", "height_cm": 5},
    {"age_years": 5, "weight_kg": 500, "sex": "M"},
])
def test_an_impossible_measurement_is_refused_not_computed(params):
    assert CLIENT.get("/growth-percentile", params=params).status_code == 422


def test_the_largest_honest_measurement_is_still_read():
    answered = CLIENT.get("/growth-percentile", params={"age_years": 5, "weight_kg": 60, "sex": "M",
                                                        "height_cm": 150})
    assert answered.status_code == 200
