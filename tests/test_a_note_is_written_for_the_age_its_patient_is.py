"""A note is written for the age its own patient is.

Covers `let_a_note_be_written_for_the_age_its_patient_is`: an eighty-one-year-old's two scabies
admissions written throughout for a two-year-old, and a three-and-a-half-year-old called two.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_note_be_written_for_the_age_its_patient_is import (
    AN_AGE_IS_STATED,
    AN_ADMISSION_SCREEN,
    AS_A_BODY_IS_MEASURED,
    COHORT_FILES,
    THE_COHORT_OF,
    it_is_the_patient_being_aged,
    it_is_wide_of_the_window,
    the_age_a_note_states,
    the_ages_a_visit_cannot_explain,
    the_years_before,
    AN_ADULT_GENERALIST,
    AS_A_DOSE_IS_WRITTEN,
    AS_A_HIGHLIGHT_READS,
    AS_A_RESULT_IS_READ,
    AS_THE_AUTHOR_IS_CREDITED,
    AS_THE_DIAGNOSIS_IS_NAMED,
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
    """Both cohorts' charts in one mapping, because the rosters span them."""
    held = {}
    for chart_file, _ in COHORT_FILES.values():
        held.update(json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))
    return held


@pytest.fixture(scope="module")
def records():
    """Both cohorts' patients by record number."""
    return {one["mrn_no"]: one
            for _, record_file in COHORT_FILES.values()
            for one in json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))}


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


def the_cohorts():
    """Every cohort's charts and the patients they belong to."""
    for chart_file, record_file in COHORT_FILES.values():
        yield (json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / record_file).read_text(encoding="utf-8")))


def test_no_note_states_an_age_its_own_visit_cannot_reach():
    left = [(one["mrn_no"],) + row for chart, records in the_cohorts() for one in records
            for row in the_ages_a_visit_cannot_explain(one, chart.get(one["mrn_no"]))]
    assert left == []


@pytest.mark.parametrize("header, offset, written", [
    (2, "-14 months", "Simple febrile seizure in a two-year-old."),
    (2, "-15 months", "The mother brought Winnie, a two-year-old, reporting a cough."),
    (81, "-9 months", "Ama, a two-year-old Ghanaian girl, was admitted."),
    (5, "-16 months", "The mother brings Theoneste, a two-year-old boy."),
])
def test_the_detector_catches_an_age_that_is_another_persons(header, offset, written):
    record = {"age": header, "mrn_no": "PT000000"}
    encounters = [{"metadata": {"event_index": 1, "date_offset": offset},
                   "note": {"note": {"assessment": written}}}]
    assert the_ages_a_visit_cannot_explain(record, encounters)


@pytest.mark.parametrize("at, stated", [(28.0, 29.0), (57.0, 58.0), (12.0, 13.0)])
def test_an_adult_note_rounding_the_whole_year_up_is_not_flagged(at, stated):
    assert it_is_wide_of_the_window(at, stated) is False


def test_the_detector_allows_a_note_to_round_down_to_the_year_reached():
    record = {"age": 2, "mrn_no": "PT000000"}
    encounters = [{"metadata": {"event_index": 1, "date_offset": "-4 months"},
                   "note": {"note": {"subjective": "Deqa, a 2-year-old girl, presents."}}}]
    assert the_ages_a_visit_cannot_explain(record, encounters) == []


@pytest.mark.parametrize("written", [
    "an eighty-six-year-old with hypertension",
    "honey may be given for cough as she is over one year old",
    "She is currently breastfeeding her 3-month-old infant",
    "Review most recent HbA1c (obtain if >3 months old)",
])
def test_the_four_guards_keep_the_detector_off_what_is_not_the_patient(written):
    found = [match for match in AN_AGE_IS_STATED.finditer(written)
             if it_is_the_patient_being_aged(written, match)]
    assert found == []


def test_a_compound_age_reads_as_the_whole_number():
    written = "Ama, an eighty-one-year-old Ghanaian woman"
    assert [match.group(0) for match in AN_AGE_IS_STATED.finditer(written)] == []


@pytest.mark.parametrize("offset, years", [("-12 months", 1.0), ("-2 years", 2.0),
                                           ("-52 weeks", 1.0), ("-365 days", 0.9993155373032169)])
def test_an_offset_is_read_in_years(offset, years):
    assert the_years_before(offset) == pytest.approx(years)


@pytest.mark.parametrize("written, years", [("a two-year-old", 2.0), ("a 16-month-old", 16 / 12),
                                            ("a ten-week-old", 10 / 52)])
def test_a_stated_age_is_read_in_years(written, years):
    match = next(AN_AGE_IS_STATED.finditer(written))
    assert the_age_a_note_states(match) == pytest.approx(years)


@pytest.mark.parametrize("row", AS_A_BODY_IS_MEASURED, ids=lambda row: row.mrn)
def test_a_measured_body_sits_inside_the_corpus_band_for_its_age(row, chart, records):
    patient = records[row.mrn]
    others = [one["height_cm"] for _, roster in the_cohorts() for one in roster
              if one.get("age") == patient.get("age") and one.get("sex") == patient.get("sex")
              and one.get("height_cm") and one["mrn_no"] != row.mrn]
    assert min(others) <= row.height_cm <= max(others), row.mrn
    assert the_visit_at(chart[row.mrn], row.at)["vitals"]["height_cm"] == row.height_cm


def test_the_pneumonia_plan_no_longer_monitors_a_diabetes_the_record_lacks(chart, records):
    plan = the_note_of(chart, "PT000522", 1)["plan"]
    assert "insulin" not in plan
    assert "6." not in plan and "5. Follow" in plan
    assert records["PT000522"]["medical_conditions"] == []


def test_the_infants_summary_reads_as_her_ward_note_does():
    patients = json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))
    item = next(one for record in patients if record["mrn_no"] == "EV000361"
                for one in record["expected_event_timeline"] if one["event_index"] == 1)
    assert "headache" not in item["encounter_summary"]
    assert "dysphasia" not in item["encounter_summary"]
    assert "drowsiness" in item["encounter_summary"]


def test_every_listed_record_is_filed_under_the_cohort_that_holds_it():
    for mrn, cohort in THE_COHORT_OF.items():
        chart_file, _ = COHORT_FILES[cohort]
        chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        assert mrn in chart, mrn


A_CHILDS_WORD = ("the child", "the infant", "the baby", "paediatric", "pediatric")
A_CHILDS_PROXY = "Adult child querying for an elderly parent"
AS_A_CHILDS_WORD_WAS_TAKEN_OFF = (
    ("PT000296", 10, "subjective"), ("PT000329", 7, "plan"), ("PT000358", 3, "plan"),
    ("PT000985", 1, "plan"), ("PT000998", 2, "post_discharge_plan"),
    ("EV000424", 2, "subjective"),
    ("EV000451", 1, "plan"), ("EV000451", 1, WHERE_THE_PLAN_SUMS_IT_UP),
)
# PT000999 is the one record here whose consultation type does hold an adult child, so "the child"
# would be the house word for its proxy -- but its summary used it for the patient, and had the
# patient's own parent reporting for a man of sixty.
AS_THE_SUMMARY_DESCRIBED_A_CHILD = ("PT000999", 1)


def _records(cohort):
    _, record_file = COHORT_FILES[cohort]
    return {record["mrn_no"]: record
            for record in json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))}


def _passage(mrn, at, field):
    cohort = THE_COHORT_OF[mrn]
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        record = _records(cohort)[mrn]
        item = next(one for one in record["expected_event_timeline"]
                    if one["event_index"] == at)
        return item.get(WHERE_THE_PLAN_SUMS_IT_UP) or ""
    return the_note_of(json.loads(
        (DATA_DIR / COHORT_FILES[cohort][0]).read_text(encoding="utf-8")), mrn, at)[field]


@pytest.mark.parametrize("mrn,at,field", AS_A_CHILDS_WORD_WAS_TAKEN_OFF)
def test_no_adults_passage_still_addresses_a_child(mrn, at, field):
    """Each of these records holds an adult, and none of them holds a child."""
    written = _passage(mrn, at, field).lower()
    for word in A_CHILDS_WORD:
        assert word not in written, (mrn, at, field, word)


@pytest.mark.parametrize("mrn,at,field", AS_A_CHILDS_WORD_WAS_TAKEN_OFF)
def test_every_record_a_childs_word_was_taken_off_holds_an_adult(mrn, at, field):
    """The age is what licenses the rewrite, so it is asserted rather than assumed."""
    record = _records(THE_COHORT_OF[mrn])[mrn]
    assert record["age"] >= 18, (mrn, record["age"])


@pytest.mark.parametrize("mrn,at,field", AS_A_CHILDS_WORD_WAS_TAKEN_OFF)
def test_no_record_a_childs_word_was_taken_off_has_an_adult_child_proxy(mrn, at, field):
    """Where the record does hold an adult child, "the child" is the house word for the proxy."""
    record = _records(THE_COHORT_OF[mrn])[mrn]
    assert record.get("consultation_type") != A_CHILDS_PROXY, mrn


def test_a_return_precaution_calls_a_fever_a_fever():
    """Thirty-six degrees is a normal temperature, so it cannot be the threshold to return at."""
    written = _passage("PT000998", 2, "post_discharge_plan")
    assert "36" not in written.split("lesions become purulent")[0]
    assert "38" in written


def test_the_bolus_follows_the_body_the_chart_weighed():
    """Twenty millilitres per kilogram of 57.7 kg is 1150 mL, not the 1000 of a fifty-kilo body."""
    chart = json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))
    visit = next(one for one in chart["EV000451"] if one["metadata"]["event_index"] == 1)
    stored = visit["vitals"]["weight_kg"]
    assert f"{round(stored * 20, -1):.0f}" == "1150"
    assert "approx 1150 mL" in visit["note"]["note"]["plan"]


def test_a_diagnosis_is_named_for_the_age_its_own_patient_is():
    """PT000370 is two, and her own assessment already calls her a toddler."""
    chart = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    visit = next(one for one in chart["PT000370"] if one["metadata"]["event_index"] == 7)
    named = [one["name"] for one in visit["metadata"]["diagnoses"]]
    assert named == ["Thinness (mild undernutrition) in a toddler"]
    assert "toddler" in visit["note"]["note"]["assessment"]
    assert _records("main")["PT000370"]["age"] < 4


def test_no_summary_of_hers_sends_a_two_year_old_to_school():
    """The plan's own copy of the diagnosis and its feeding programme follow the note."""
    summary = _passage("PT000370", 7, WHERE_THE_PLAN_SUMS_IT_UP)
    assert "school" not in summary.lower()
    assert "toddler" in summary


def test_the_youngest_body_this_sentence_is_written_on_is_not_called_an_older_adult():
    """One summary sentence is written on twelve bodies from thirty-eight to ninety-one.

    EV000116 is the other body under fifty, and its whole sentence belongs to
    `let_the_weight_category_be_the_one_the_index_names`, which has the index that denies the
    obesity beside the age.
    """
    assert _records("main")["PT000312"]["age"] < 50
    assert "older adult" not in _passage("PT000312", 1, WHERE_THE_PLAN_SUMS_IT_UP)


def test_no_summary_of_his_describes_the_patient_as_a_child():
    """He is sixty: his own note has him stung while working outside and weighs him at 59.6 kg."""
    mrn, at = AS_THE_SUMMARY_DESCRIBED_A_CHILD
    summary = _passage(mrn, at, WHERE_THE_PLAN_SUMS_IT_UP)
    for absent in ("the child", "feeding poorly", "pediatric", "paediatric", "his parent"):
        assert absent not in summary, (absent, summary)
    assert _records(THE_COHORT_OF[mrn])[mrn]["age"] >= 18


def test_his_summary_reads_his_paracetamol_against_the_body_his_chart_weighed():
    """The note judges the two tablets at 59.6 kg, and the summary now says so too."""
    mrn, at = AS_THE_SUMMARY_DESCRIBED_A_CHILD
    chart = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    visit = next(one for one in chart[mrn] if one["metadata"]["event_index"] == at)
    stored = visit["vitals"]["weight_kg"]
    assert f"{stored:g} kg" in _passage(mrn, at, WHERE_THE_PLAN_SUMS_IT_UP)


def test_the_diagnosis_roster_names_only_visits_the_cohort_holds():
    """A row naming a visit that has gone would silently stop renaming anything."""
    for mrn, at, was, instead in AS_THE_DIAGNOSIS_IS_NAMED:
        chart_file, _ = COHORT_FILES[THE_COHORT_OF[mrn]]
        chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        visit = next(one for one in chart[mrn] if one["metadata"]["event_index"] == at)
        named = [one["name"] for one in visit["metadata"]["diagnoses"]]
        assert instead in named, (mrn, at, instead)
        assert was not in named, (mrn, at, was)


# A clause instructing the patient about their own school attendance only fits a schoolchild.
A_SCHOOL_INSTRUCTION = re.compile(
    r"stay off school|stay away from school|refrain from (?:attending school|school attendance)"
    r"|avoid attendance at school|away from school|school support"
    r"|close contact with school (?:children|peers)|communal towels or school", re.I)
A_SCHOOL_AGE_IS = (3, 22)


@pytest.mark.parametrize("mrn", sorted(THE_COHORT_OF))
def test_no_record_this_pass_holds_sends_its_patient_to_a_school_it_has_left(mrn):
    """Eight hundred school clauses in the corpus; these are the records whose body denies one."""
    record = _records(THE_COHORT_OF[mrn])[mrn]
    age = record.get("age")
    if age is None or A_SCHOOL_AGE_IS[0] <= age <= A_SCHOOL_AGE_IS[1]:
        return
    chart_file, _ = COHORT_FILES[THE_COHORT_OF[mrn]]
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    written = json.dumps([visit.get("note") for visit in chart[mrn]], ensure_ascii=False)
    written += json.dumps(record.get("expected_event_timeline") or [], ensure_ascii=False)
    assert not A_SCHOOL_INSTRUCTION.search(written), (mrn, age)


def test_a_toddler_is_sent_to_the_setting_her_own_age_has():
    """The corpus writes "day care" for a two-year-old, and a school for nobody that age."""
    for field in ("plan",):
        assert "day care" in _passage("PT000370", 11, field)
    assert "day care" in _passage("PT000370", 11, WHERE_THE_PLAN_SUMS_IT_UP)
    assert _records("main")["PT000370"]["age"] < A_SCHOOL_AGE_IS[0]
