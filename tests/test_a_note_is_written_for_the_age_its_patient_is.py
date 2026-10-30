"""A note is written for the age its own patient is.

Covers `let_a_note_be_written_for_the_age_its_patient_is`: an eighty-one-year-old's two scabies
admissions written throughout for a two-year-old, and a three-and-a-half-year-old called two.
"""

import json
import pathlib

import pytest

from sampling.let_a_note_be_written_for_the_age_its_patient_is import (
    AN_ADMISSION_SCREEN,
    AN_ADULT_GENERALIST,
    AS_A_DOSE_IS_WRITTEN,
    AS_A_HIGHLIGHT_READS,
    AS_A_RESULT_IS_READ,
    AS_THE_AUTHOR_IS_CREDITED,
    AS_THE_PASSAGE_READS,
    WHERE_THE_PLAN_SUMS_IT_UP,
    AsADoseIsWritten,
    AsAResultIsRead,
    AsThePassageReads,
    credited_to_an_adults_clinician,
    read_against_an_adults_band,
    read_for_the_patient,
    the_metric_in,
    the_passage_holding,
    the_plan_item_at,
    the_visit_at,
    written_at_an_adults_dose,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
A_CHILDS_BAND = ("10.5-13.5 g/dL", "5-15 x10^9/L", "16-40 umol/L", "70-86 fL", "24-30 pg",
                 "3.3-6.5 mmol/L")
A_CHILDS_WORDS = ("two‑year‑old", "two-year-old", "her mother", "parents and sibling",
                  "playing", "able to play", "12.9", "weight gain", "feeding well")
# The six baseline abnormalities PT001216's second narrative names, as its panel should read them.
AS_THE_SECOND_ADMISSION_READS = ("10.0 g/dL", "16.7 x10^9/L", "130 mmol/L", "3.2 mmol/L",
                                 "163 umol/L", "3.2 mmol/L")


@pytest.fixture(scope="module")
def chart():
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records():
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}


def the_note_of(chart, mrn, at):
    """One visit's note body."""
    return (the_visit_at(chart[mrn], at).get("note") or {}).get("note") or {}


def test_every_passage_row_reads_the_new_way(chart, records):
    for row in AS_THE_PASSAGE_READS:
        holder, key = the_passage_holding(the_visit_at(chart[row.mrn], row.at),
                                          the_plan_item_at(records[row.mrn], row.at), row.field)
        written = str(holder.get(key) or "")
        assert row.instead in written, f"{row.mrn} E{row.at} {row.field}"


def test_no_passage_row_still_reads_the_old_way(chart, records):
    for row in AS_THE_PASSAGE_READS:
        holder, key = the_passage_holding(the_visit_at(chart[row.mrn], row.at),
                                          the_plan_item_at(records[row.mrn], row.at), row.field)
        assert row.was not in str(holder.get(key) or ""), f"{row.mrn} E{row.at} {row.field}"


@pytest.mark.parametrize("at", [1, 2])
def test_the_elderly_patients_notes_hold_no_childs_words(chart, at):
    written = json.dumps(the_note_of(chart, "PT001216", at), ensure_ascii=False)
    assert [word for word in A_CHILDS_WORDS if word in written] == []


def test_the_second_admission_names_the_patients_own_age(chart):
    narrative = the_note_of(chart, "PT001216", 2)["hospital_course_narrative"]
    assert "an eighty‑one‑year‑old Ghanaian woman" in narrative


def test_the_ward_weight_is_the_one_the_chart_records(chart):
    visit = the_visit_at(chart["PT001216"], 2)
    assert "steady at 53.6" in visit["note"]["note"]["hospital_course_narrative"]
    assert visit["vitals"]["weight_kg"] == 53.6


@pytest.mark.parametrize("mrn, at", AS_THE_AUTHOR_IS_CREDITED)
def test_no_paediatric_cadre_authors_the_elderly_admission(chart, mrn, at):
    author = the_visit_at(chart[mrn], at)["note"]["author_role"]
    assert author["specialty"] == AN_ADULT_GENERALIST


@pytest.mark.parametrize("at", [1, 2])
def test_no_childs_band_is_printed_on_the_elderly_panels(chart, at):
    bands = [metric.get("reference_range")
             for panel in the_visit_at(chart["PT001216"], at).get("lab_results") or []
             for metric in panel.get("metrics") or []]
    assert [band for band in bands if band in A_CHILDS_BAND] == []


def test_the_second_admission_screen_states_what_its_narrative_names(chart):
    panel = next(one for one in the_visit_at(chart["PT001216"], 2)["lab_results"]
                 if one["panel_name"] == AN_ADMISSION_SCREEN)
    read = [metric["observed_value"] for metric in panel["metrics"]]
    assert read == list(AS_THE_SECOND_ADMISSION_READS)


def test_every_result_of_the_second_screen_is_flagged(chart):
    panel = next(one for one in the_visit_at(chart["PT001216"], 2)["lab_results"]
                 if one["panel_name"] == AN_ADMISSION_SCREEN)
    assert all(metric["is_abnormal"] for metric in panel["metrics"])


def test_the_first_haemoglobin_is_under_the_one_it_rose_to(chart):
    visit = the_visit_at(chart["PT001216"], 1)
    screen = next(one for one in visit["lab_results"] if one["panel_name"] == AN_ADMISSION_SCREEN)
    admitted = float(next(metric["observed_value"] for metric in screen["metrics"]
                          if metric["name"] == "Haemoglobin").split()[0])
    assert "risen to 9.0" in visit["note"]["note"]["hospital_course_narrative"]
    assert admitted < 9.0


@pytest.mark.parametrize("row", AS_A_DOSE_IS_WRITTEN, ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_order_holds_the_adult_dose(chart, row):
    ordered = next(one for one in the_visit_at(chart[row.mrn], row.at)["medications"]
                   if one["drug_name"] == row.drug)
    assert ordered["dosage"] == row.instead


@pytest.mark.parametrize("row", AS_A_HIGHLIGHT_READS, ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_highlight_follows_the_record_beneath_it(records, row):
    listed = (the_plan_item_at(records[row.mrn], row.at).get("key_highlights") or {})[row.field]
    assert [one for one in listed if row.was in one] == []
    assert any(row.instead in one for one in listed)


def test_the_young_childs_note_names_the_age_the_visit_makes_him(chart):
    assert "a three‑year‑old boy" in the_note_of(chart, "PT000781", 1)["subjective"]


def test_the_mother_is_the_one_who_denies_the_sick_contacts(chart):
    assert "She denies any known sick contacts" in the_note_of(chart, "PT000781", 1)["subjective"]


def test_the_danger_sign_is_the_half_that_applies_at_three(chart):
    assert "unable to drink" in the_note_of(chart, "PT000781", 1)["objective"]


def test_no_copy_of_the_young_childs_record_still_says_breastfeed():
    for name in ("emr.json", "patients.json", "session_seeds.json"):
        held = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
        mine = held.get("PT000781") if isinstance(held, dict) else [
            one for one in held if one.get("mrn_no") == "PT000781"]
        assert "breastfe" not in json.dumps(mine, ensure_ascii=False), name


def test_a_passage_already_read_the_new_way_is_left_alone():
    row = AsThePassageReads("PT000000", 1, "subjective", "a two-year-old boy", "a three-year-old boy")
    holder = {"subjective": "The mother brings a three-year-old boy."}
    assert read_for_the_patient(holder, "subjective", row) is False


def test_a_passage_holding_neither_reading_is_refused():
    row = AsThePassageReads("PT000000", 1, "subjective", "a two-year-old boy", "a three-year-old boy")
    with pytest.raises(ValueError, match="neither reading"):
        read_for_the_patient({"subjective": "The mother brings a boy."}, "subjective", row)


def test_a_summary_row_is_held_by_the_plan_item():
    item = {"encounter_summary": "unable to breastfeed, stiff neck"}
    holder, key = the_passage_holding({}, item, WHERE_THE_PLAN_SUMS_IT_UP)
    assert holder is item and key == WHERE_THE_PLAN_SUMS_IT_UP


def test_a_dose_already_written_for_an_adult_is_left_alone():
    row = AsADoseIsWritten("PT000000", 1, "flucloxacillin", 125.0, 500.0)
    visit = {"medications": [{"drug_name": "flucloxacillin", "dosage": 500.0}]}
    assert written_at_an_adults_dose(visit, row) is False


def test_a_dose_at_neither_figure_is_refused():
    row = AsADoseIsWritten("PT000000", 1, "flucloxacillin", 125.0, 500.0)
    with pytest.raises(ValueError, match="orders flucloxacillin at"):
        written_at_an_adults_dose({"medications": [{"drug_name": "flucloxacillin", "dosage": 250.0}]}, row)


def test_a_visit_ordering_no_such_drug_is_refused():
    row = AsADoseIsWritten("PT000000", 1, "flucloxacillin", 125.0, 500.0)
    with pytest.raises(ValueError, match="orders no flucloxacillin"):
        written_at_an_adults_dose({"medications": []}, row)


def test_an_author_already_an_adults_clinician_is_left_alone():
    visit = {"note": {"author_role": {"specialty": AN_ADULT_GENERALIST}}}
    assert credited_to_an_adults_clinician(visit) is False


def test_a_metric_is_found_by_its_panel_its_day_and_its_name():
    row = AsAResultIsRead("PT000000", 1, AN_ADMISSION_SCREEN, 1, "Creatinine", "71 umol/L",
                          "60-110 umol/L", False)
    visit = {"lab_results": [
        {"panel_name": AN_ADMISSION_SCREEN, "day": 3, "metrics": [{"name": "Creatinine"}]},
        {"panel_name": AN_ADMISSION_SCREEN, "day": 1,
         "metrics": [{"name": "Sodium"}, {"name": "Creatinine", "observed_value": "17 umol/L"}]}]}
    assert the_metric_in(visit, row)["observed_value"] == "17 umol/L"


def test_a_visit_without_the_metric_is_refused():
    row = AsAResultIsRead("PT000000", 1, AN_ADMISSION_SCREEN, 1, "Creatinine", "71 umol/L",
                          "60-110 umol/L", False)
    with pytest.raises(ValueError, match="no Creatinine"):
        read_against_an_adults_band({"lab_results": []}, row)


def test_a_result_already_read_against_the_adult_band_is_left_alone():
    row = AsAResultIsRead("PT000000", 1, AN_ADMISSION_SCREEN, 1, "Creatinine", "71 umol/L",
                          "60-110 umol/L", False)
    visit = {"lab_results": [{"panel_name": AN_ADMISSION_SCREEN, "day": 1, "metrics": [
        {"name": "Creatinine", "observed_value": "71 umol/L", "reference_range": "60-110 umol/L",
         "is_abnormal": False}]}]}
    assert read_against_an_adults_band(visit, row) is False


def test_every_result_row_reads_as_the_roster_says(chart):
    for row in AS_A_RESULT_IS_READ:
        metric = the_metric_in(the_visit_at(chart[row.mrn], row.at), row)
        assert (metric["observed_value"], metric["reference_range"], metric["is_abnormal"]) == (
            row.value, row.band, row.abnormal), f"{row.mrn} E{row.at} {row.metric}"
