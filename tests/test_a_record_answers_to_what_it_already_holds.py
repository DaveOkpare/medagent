"""A record answers to what it already holds.

Covers `let_a_record_answer_to_what_it_already_holds`: fifteen records whose visit, header field or
figure the rest of the same record denies.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_record_answer_to_what_it_already_holds import (
    AN_ORDER_READS,
    AS_A_DIAGNOSIS_READS,
    AS_A_DIALYSIS_PATIENT_DECOMPENSATES,
    AS_A_HEADER_FIELD_READS,
    AS_A_RESULT_READS,
    AS_A_SUMMARY_READS,
    AS_THE_PASSAGE_READS,
    AS_THE_PROXY_IS_NAMED,
    DAYS_TO_THE_ANTENATAL_VISIT,
    RECORDS_THIS_PASS_SETTLES,
    WEEKS_AT_THE_ANTENATAL_VISIT,
    the_due_date_the_antenatal_visit_gives,
    ORDERS_WRITING_CALCITRIOL_IN_MILLIGRAMS,
    THE_CODE_AN_ACUTE_INJURY_CARRIES,
    THE_UNIT_CALCITRIOL_IS_DOSED_IN,
    WHERE_OBESITY_BEGINS,
    the_metric_in,
    the_plan_item_at,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"main": "patients.json", "eval": "patient_eval.json"}
# What a haemoglobin, a haematocrit and a cell count have to say about each other.
INDICES_AGREE_WITHIN = 0.3
A_WOMANS_HAEMOGLOBIN_TOPS_OUT_AT = 15.5


@functools.lru_cache(maxsize=None)
def charts(cohort):
    return json.loads((DATA_DIR / CHART_FILES[cohort]).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def headers(cohort):
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / RECORD_FILES[cohort]).read_text(encoding="utf-8"))}


def the_field(row):
    visit = the_visit_at(charts(row.cohort).get(row.mrn), row.at)
    assert visit is not None, f"{row.mrn} holds no visit {row.at}"
    return (visit.get("note") or {}).get("note", {})[row.field]


def figure_of_days(visit):
    """How many days before today a visit sits, read from the offset it states."""
    written = (visit.get("metadata") or {}).get("date_offset") or ""
    found = re.match(r"-?([\d.]+)\s*(day|week|month|year)", written.strip().lstrip("-"))
    if not found:
        return None
    scale = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}[found.group(2)]
    return float(found.group(1)) * scale


def figure(value):
    """The leading number of a result, as the panels write them."""
    found = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(found.group()) if found else None


def test_the_rosters_cover_the_records_the_docstring_counts():
    named = {row.mrn for row in AS_THE_PASSAGE_READS} | {row.mrn for row in AS_A_RESULT_READS}
    named |= {field.mrn for field in AS_A_HEADER_FIELD_READS}
    named |= {row.mrn for row in AS_A_SUMMARY_READS}
    named |= {row.mrn for row in AS_A_DIAGNOSIS_READS} | {row.mrn for row in AN_ORDER_READS}
    assert len(named) == RECORDS_THIS_PASS_SETTLES, sorted(named)


@pytest.mark.parametrize("row", AS_THE_PASSAGE_READS,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_each_passage_reads_the_new_way_only(row):
    written = the_field(row)
    assert row.instead in written
    assert row.was not in written


@pytest.mark.parametrize("row", AS_THE_PASSAGE_READS,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_no_passage_was_inserted_twice(row):
    """The trap this pass fell into: an anchor that survives its own replacement."""
    assert the_field(row).count(row.instead) == 1


@pytest.mark.parametrize("row", AS_A_RESULT_READS,
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.day}-{row.metric}")
def test_each_redrawn_result_is_in_place(row):
    visit = the_visit_at(charts(row.cohort).get(row.mrn), row.at)
    metric = the_metric_in(visit, row)
    assert metric is not None
    assert metric["observed_value"] == row.instead


def test_the_redrawn_count_holds_together_on_every_day():
    """A haemoglobin read off the haematocrit and off the cell count must give one answer."""
    visit = the_visit_at(charts("main")["PT000358"], 8)
    for panel in visit["lab_results"]:
        if panel.get("panel_name") != "Full Blood Count":
            continue
        held = {one["name"]: figure(one["observed_value"]) for one in panel["metrics"]}
        from_haematocrit = held["Haematocrit"] * held["Mean Cell Haemoglobin Concentration"] / 100
        from_cell_count = held["Red Blood Cell Count"] * held["Mean Cell Haemoglobin"] / 10
        assert abs(from_haematocrit - from_cell_count) <= INDICES_AGREE_WITHIN, panel["day"]
        assert abs(from_haematocrit - held["Hemoglobin"]) <= INDICES_AGREE_WITHIN, panel["day"]
        assert abs(held["Haematocrit"] / held["Red Blood Cell Count"] * 10
                   - held["Mean Cell Volume"]) <= INDICES_AGREE_WITHIN, panel["day"]


def test_her_enteric_fever_no_longer_opens_above_a_womans_band():
    """The reason it was redrawn, stated against her own two other admissions."""
    held = [figure(one["observed_value"])
            for visit in charts("main")["PT000358"]
            for panel in visit.get("lab_results") or ()
            for one in panel.get("metrics") or ()
            if re.fullmatch(r"H[ae]moglobin", one["name"])]
    assert held
    assert max(held) < A_WOMANS_HAEMOGLOBIN_TOPS_OUT_AT


@pytest.mark.parametrize("field", AS_A_HEADER_FIELD_READS,
                         ids=lambda field: f"{field.mrn}-{'.'.join(field.path)}")
def test_each_header_field_reads_what_the_visits_record(field):
    held = headers(field.cohort)[field.mrn]
    for step in field.path[:-1]:
        held = held[step]
    assert held[field.path[-1]] == field.instead


@pytest.mark.parametrize("row", AS_A_SUMMARY_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_summary_restates_the_note_that_moved(row):
    item = the_plan_item_at(headers(row.cohort)[row.mrn], row.at)
    assert item is not None
    assert item["encounter_summary"].count(row.instead) == 1


def test_the_due_date_her_antenatal_visit_gives_is_behind_both_attendances():
    """Why those two visits name a pregnancy and a delivery: her own visit dates them."""
    due = the_due_date_the_antenatal_visit_gives()
    assert due == DAYS_TO_THE_ANTENATAL_VISIT - (40 - WEEKS_AT_THE_ANTENATAL_VISIT) * 7
    written = the_visit_at(charts("main")["PT000011"], 6)["note"]["note"]["subjective"]
    assert f"at {WEEKS_AT_THE_ANTENATAL_VISIT} weeks gestation" in written
    # 213 days back is inside it, 183 days back is past it.
    assert 183 < due < 213


def test_no_visit_of_hers_remains_antenatal_after_that_delivery():
    """The header moved because nothing after the antenatal visit is antenatal."""
    later = [visit for visit in charts("main")["PT000011"]
             if (visit["metadata"].get("event_index") or 0) > 6]
    written = json.dumps([visit.get("note") for visit in later], ensure_ascii=False)
    assert not re.search(r"antenatal|fundal height|fetal heart|weeks gestation", written, re.I)


def test_her_record_now_names_the_baby_her_antenatal_visit_planned_for():
    plan = the_visit_at(charts("main")["PT000011"], 6)["note"]["note"]["plan"]
    assert "nevirapine" in plan and "early infant diagnosis" in plan.lower()
    assert "no children yet" not in json.dumps(headers("main")["PT000011"], ensure_ascii=False)


def test_the_diagnosing_visit_no_longer_continues_a_regimen_it_starts():
    visit = the_visit_at(charts("main")["PT001435"], 1)
    assert "diagnosed after comprehensive psychiatric evaluation" in visit["note"]["note"]["assessment"]
    assert "Continue current antipsychotic" not in visit["note"]["note"]["assessment"]
    assert [one["drug_name"] for one in visit["medications"]] == ["risperidone"]


def test_his_second_visit_counts_the_weeks_its_dates_give():
    """Nine weeks, not two: the visits sit at 185 and about 122 days."""
    written = the_visit_at(charts("main")["PT001435"], 2)["note"]["note"]["subjective"]
    assert "nine weeks ago" in written
    assert "two weeks ago" not in written


def test_the_proxy_at_both_his_visits_is_the_one_his_header_names():
    assert headers("main")["PT001435"]["consultation_type"] == AS_THE_PROXY_IS_NAMED
    written = json.dumps([visit.get("note") for visit in charts("main")["PT001435"]],
                         ensure_ascii=False)
    assert "neighbour" in written
    assert not re.search(r"\bThe mother\b|\bMother reports\b", written)


def test_his_weight_moved_by_the_gain_his_own_note_describes():
    first = the_visit_at(charts("main")["PT001435"], 1)["note"]["note"]["objective"]
    second = the_visit_at(charts("main")["PT001435"], 2)["note"]["note"]["objective"]
    assert "66.3 kg" in first
    assert "68.3 kg" in second
    assert "about two kilograms" in the_visit_at(
        charts("main")["PT001435"], 2)["note"]["note"]["subjective"]


def test_she_recalls_no_admission_her_record_does_not_hold():
    """Every reflux visit of hers is an outpatient appointment."""
    settings = {visit["metadata"]["setting"] for visit in charts("main")["PT000021"]
                if "reflux" in (visit["metadata"].get("linked_condition") or "").lower()
                or "oesophageal reflux" in json.dumps(visit["metadata"], ensure_ascii=False).lower()}
    assert settings == {"Outpatient Clinic"}, settings
    written = the_visit_at(charts("main")["PT000021"], 15)["note"]["note"]
    assert "discharge for GERD" not in written["subjective"]
    assert "at discharge" not in written["objective"]


def test_her_rehydration_prose_states_the_volume_her_visit_ordered():
    visit = the_visit_at(charts("main")["PT000021"], 16)
    ordered = [one for one in visit["medications"]
               if "rehydration" in one["drug_name"].lower()]
    assert [one["dosage"] for one in ordered] == [100.0]
    written = json.dumps(visit["note"], ensure_ascii=False).replace("\\u202f", " ")
    assert not re.search(r"rehydration salts 36\b", written, re.I)
    assert len(re.findall(r"rehydration salts 100\b", written, re.I)) == 2


def test_her_second_day_pressure_is_one_a_toddler_settles_at():
    written = the_visit_at(charts("main")["PT000021"], 13)["note"]["note"]["observations"]
    assert "72/70" not in written
    assert "94/58" in written


def test_her_return_precautions_are_things_her_mother_can_see():
    written = the_visit_at(charts("main")["PT000021"], 9)["note"]["note"]["plan"]
    assert "numbness spreads" not in written
    assert "floppier" in written


@pytest.mark.parametrize("at, held", [(3, 9.1), (11, 9.5)])
def test_his_record_measures_the_diabetes_his_tenth_visit_used_to_deny(at, held):
    """Why that sentence turned around: the HbA1c and the metformin are both his."""
    visit = the_visit_at(charts("eval")["EV000020"], at)
    measured = [figure(one["observed_value"]) for panel in visit.get("lab_results") or ()
                for one in panel.get("metrics") or () if one["name"] == "HbA1c"]
    assert measured == [held]
    assert "metformin" in [one["drug_name"].lower() for one in visit["medications"]]
    assert "no prior diagnosis of diabetes" not in json.dumps(charts("eval")["EV000020"],
                                                              ensure_ascii=False)


def test_no_visit_of_his_calls_the_control_stable_on_one_random_glucose():
    written = json.dumps([visit.get("note") for visit in charts("eval")["EV000020"]],
                         ensure_ascii=False)
    assert "currently stable glycaemic control" not in written
    assert "are currently controlled" not in written


def test_her_follow_up_continues_the_dose_her_first_visit_ordered():
    first = the_visit_at(charts("main")["PT000498"], 1)
    ordered = [(one["drug_name"], one["dosage"]) for one in first["medications"]]
    assert ("metformin", 1000.0) in ordered
    written = the_visit_at(charts("main")["PT000498"], 2)["note"]["note"]["plan"]
    assert "500" not in written.split("metformin")[1][:12]


def test_her_pyelonephritis_narrative_quotes_its_own_panels():
    """Every figure the narrative gives is one of that admission's readings."""
    visit = the_visit_at(charts("main")["PT000358"], 7)
    written = visit["note"]["note"]["hospital_course_narrative"].replace(" ", " ")
    held = {panel.get("panel_name"): {one["name"]: one["observed_value"]
                                      for one in panel.get("metrics") or ()}
            for panel in visit.get("lab_results") or ()}
    assert "4+ leukocyte esterase" in written
    assert ">261 WBC/hpf" in written
    assert "to 0.8 mmol/L" in written
    assert "48 h was 68 mg/L" in written
    assert "CRP down to 26 mg/L" in written
    assert "nitrofurantoin" not in written
    assert "improved (creatinine" not in written
    assert held["Urinalysis (Dipstick and Microscopy)"]["Leukocyte esterase"] == "4+"


def test_her_discharge_names_the_drug_her_plan_prescribes():
    written = the_visit_at(charts("main")["PT000358"], 7)["note"]["note"]
    assert "cefixime" in written["post_discharge_plan"]
    assert "cefixime" in written["hospital_course_narrative"]


@pytest.mark.parametrize("row", AS_A_DIAGNOSIS_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_renamed_illness_is_the_one_the_record_names(row):
    visit = the_visit_at(charts(row.cohort).get(row.mrn), row.at)
    named = [(one.get("name"), one.get("icd10_code"))
             for one in visit["metadata"].get("diagnoses") or ()]
    assert (row.name, row.code) in named, named
    assert row.was not in [one for one, _ in named]
    if row.acuity:
        assert visit["metadata"]["acuity"] == row.acuity


@pytest.mark.parametrize("row", AS_A_DIAGNOSIS_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_no_plan_item_still_highlights_the_illness_that_moved(row):
    item = the_plan_item_at(headers(row.cohort)[row.mrn], row.at)
    if item is None:
        return
    held = (item.get("key_highlights") or {}).get("diagnosis_highlights") or []
    # A visit may highlight another of its own diagnoses, which is not this row's to move.
    assert row.was not in held


def test_no_record_on_maintenance_dialysis_is_given_an_acute_kidney_injury():
    """The class: a kidney already replaced has no function left for an injury to take."""
    off = []
    for cohort in ("main", "eval"):
        for mrn, visits in charts(cohort).items():
            conditions = " ".join(headers(cohort)[mrn].get("medical_conditions") or ())
            if "dialysis" not in conditions.lower():
                continue
            # The visit that puts the patient on dialysis is the first to code it as such; an
            # injury before it is how a kidney reaches replacement, and one after it has nothing
            # left to injure.
            started = max((figure_of_days(one) for one in visits
                           if any(re.search(r"dialysis", held.get("name", ""), re.I)
                                  for held in one["metadata"].get("diagnoses") or ())),
                          default=None)
            for one in visits:
                codes = [held.get("icd10_code") for held in one["metadata"].get("diagnoses") or ()]
                if THE_CODE_AN_ACUTE_INJURY_CARRIES not in codes:
                    continue
                at = figure_of_days(one)
                if started is not None and at is not None and at > started:
                    continue          # before dialysis began, which is how a patient reaches it
                off.append((mrn, one["metadata"]["event_index"]))
    assert off == [], off


def test_the_four_decompensations_carry_the_name_their_eight_siblings_use():
    held = [one for mrn in ("PT000150", "PT000187", "PT000420")
            for one in charts("main")[mrn]
            for named in one["metadata"].get("diagnoses") or ()
            if named.get("name") == AS_A_DIALYSIS_PATIENT_DECOMPENSATES]
    assert len(held) == 4


def test_the_one_acute_injury_that_stays_is_the_one_before_its_dialysis():
    """PT000187's second visit is sixty-one days before the one that starts him on dialysis."""
    second = the_visit_at(charts("main")["PT000187"], 2)
    assert [one["name"] for one in second["metadata"]["diagnoses"]] == ["Acute kidney injury"]
    third = the_visit_at(charts("main")["PT000187"], 3)
    assert figure_of_days(second) > figure_of_days(third)


@pytest.mark.parametrize("row", AN_ORDER_READS, ids=lambda row: f"{row.mrn}-{row.at}")
def test_each_order_is_written_in_the_unit_its_drug_uses(row):
    visit = the_visit_at(charts(row.cohort).get(row.mrn), row.at)
    held = [one for one in visit["medications"] if row.drug in one["drug_name"].lower()]
    assert held
    assert all(one["dosage_unit"] == row.unit for one in held)


def test_no_calcitriol_order_in_the_corpus_is_written_in_milligrams():
    assert len(AN_ORDER_READS) == ORDERS_WRITING_CALCITRIOL_IN_MILLIGRAMS
    off = [(mrn, one["metadata"]["event_index"], order["dosage_unit"])
           for cohort in ("main", "eval")
           for mrn, visits in charts(cohort).items()
           for one in visits
           for order in one.get("medications") or ()
           if "calcitriol" in order["drug_name"].lower()
           and order.get("dosage_unit") != THE_UNIT_CALCITRIOL_IS_DOSED_IN]
    assert off == [], off


def test_his_body_mass_index_is_the_arithmetic_on_his_own_weight_and_height():
    """Why the words moved and the figures did not."""
    stated = []
    for one in charts("main")["PT000385"]:
        written = json.dumps(one.get("note") or {}, ensure_ascii=False)
        stated += [float(found) for found in re.findall(r"BMI (\d\d\.\d)", written)]
    assert stated
    assert max(stated) <= WHERE_OBESITY_BEGINS


def test_no_visit_of_his_calls_a_body_mass_index_of_twenty_nine_severe():
    written = json.dumps(charts("main")["PT000385"], ensure_ascii=False)
    assert "Severe obesity" not in written
    assert "markedly obese" not in written
    assert "Obesity, moderate" not in written


def test_her_admission_narrative_reads_its_own_pressure_and_pulse():
    written = the_visit_at(charts("main")["PT001298"], 1)["note"]["note"][
        "hospital_course_narrative"]
    assert "hypertensive at 120/76" not in written.replace("\u202f", " ")
    assert "tachycardic 85" not in written.replace("\u202f", " ")


def test_her_record_says_she_is_no_longer_pregnant_because_her_visits_do():
    assert headers("eval")["EV000165"]["pregnancy_status"].startswith("History of prior pregnancy")
    fourth = the_visit_at(charts("eval")["EV000165"], 4)
    assert "not currently preg" in fourth["note"]["note"]["subjective"]
    assert "Dysmenorrhea" in [one["name"] for one in fourth["metadata"]["diagnoses"]]


def test_her_zoster_summary_opens_where_her_visit_found_it():
    item = the_plan_item_at(headers("main")["PT000093"], 23)
    assert "around one eye" in item["encounter_summary"]
    assert "band on one side of the chest" not in item["encounter_summary"]


def test_his_leg_is_one_the_record_keeps():
    """Three records carrying that phrase carry the amputation; his carries asthma."""
    assert headers("main")["PT000585"]["medical_conditions"] == ["Asthma"]
    written = json.dumps(charts("main")["PT000585"], ensure_ascii=False)
    assert not re.search(r"irr(?:ecoverable|eversible) tissue loss", written, re.I)
    assert not re.search(r"amputat", written, re.I)


def test_her_thirteenth_visit_remembers_the_admission_three_months_before_it():
    thirteenth = the_visit_at(charts("main")["PT000209"], 13)["note"]["note"]
    assert "no hospitalisations since last visit" not in thirteenth["subjective"]
    assert "intensive-care stay" in thirteenth["subjective"]
    assert "moderate range" not in thirteenth["assessment"]
    twelfth = the_visit_at(charts("main")["PT000209"], 12)
    assert twelfth["length_of_stay_days"] == 5


def test_her_kidney_disease_is_staged_the_same_at_every_visit_that_stages_it():
    staged = {one["name"] for visit in charts("main")["PT000209"]
              for one in visit["metadata"].get("diagnoses") or ()
              if "idney" in one["name"] and "stage" in one["name"].lower()}
    assert all("5" in one for one in staged), staged
