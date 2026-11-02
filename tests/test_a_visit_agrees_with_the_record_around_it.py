"""A visit agrees with the record around it.

Covers `let_a_visit_agree_with_the_record_around_it`: PT000223's suppressed visit in the middle of a
treatment failure, and PT000297's diabetic visit in a record whose neuropathy is not diabetic.
"""

import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

from sampling.let_a_visit_agree_with_the_record_around_it import (
    AN_EVAL_RECORD,
    AS_A_SHELTERED_WORKING_LIFE,
    AS_A_WORKING_LIFE_IS_WRITTEN,
    AS_A_RESULT_IS_READ,
    AS_THE_HIGHLIGHT_READS,
    AS_THE_PASSAGE_READS,
    AS_THE_PROPHYLAXIS_IS_ORDERED,
    AS_A_CITATION_POINTS,
    AS_A_HEADER_FIELD_READS,
    AS_THE_SEGMENT_NAMES_IT,
    AS_THE_VISIT_IS_CODED,
    AS_VISIT_FOUR_DIAGNOSED_IT,
    A_NEUROPATHY_THE_RECORD_REGISTERS,
    AsAResultIsRead,
    AsTheRegimenIsWritten,
    coded_as_the_record_registers,
    ordered_beside_it,
    read_as_the_record_does,
    read_between_its_neighbours,
    the_metric_in,
    the_passage_holding,
    the_plan_item_at,
    pointed_at_the_visit_it_means,
    read_as_its_own_notes_do,
    the_quote_carried,
    the_topics_carried,
    the_visit_at,
    written_as_the_episode_is_treated,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# The failure readings that bracket PT000223's visit 14, as (event index, CD4, viral load).
AS_THE_EPISODE_READS = ((12, 142, 86000), (13, 145, 82000), (15, 141, 90000))


@pytest.fixture(scope="module")
def chart():
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records():
    return {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def seeds():
    return json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))


def the_figure_in(written):
    """The number in a reading, with any grouping comma removed."""
    return float(str(written).replace(",", "").split()[0])


@pytest.fixture(scope="module")
def eval_chart():
    return json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))


def test_every_passage_row_reads_the_new_way(chart, records, eval_chart):
    for row in AS_THE_PASSAGE_READS:
        if row.mrn.startswith(AN_EVAL_RECORD):
            holder, key = the_passage_holding(the_visit_at(eval_chart[row.mrn], row.at),
                                              None, row.field)
        else:
            holder, key = the_passage_holding(the_visit_at(chart[row.mrn], row.at),
                                              the_plan_item_at(records[row.mrn], row.at), row.field)
        written = str(holder.get(key) or "")
        assert row.instead in written, f"{row.mrn} E{row.at} {row.field}"
        assert row.was not in written, f"{row.mrn} E{row.at} {row.field}"


def test_every_result_row_reads_as_the_roster_says(chart):
    for row in AS_A_RESULT_IS_READ:
        metric = the_metric_in(the_visit_at(chart[row.mrn], row.at), row)
        assert (metric["observed_value"], metric["reference_range"], metric["is_abnormal"]) == (
            row.value, row.band, row.abnormal), f"{row.mrn} E{row.at} {row.metric}"


def test_the_suppressed_visit_now_sits_between_its_neighbours(chart):
    def reading(at, wanted):
        visit = the_visit_at(chart["PT000223"], at)
        return the_figure_in(next(
            one["observed_value"] for found in visit["lab_results"]
            for one in found["metrics"] if wanted in one["name"].lower()))
    counts = [reading(at, "cd4") for at, _, _ in AS_THE_EPISODE_READS]
    loads = [reading(at, "viral load") for at, _, _ in AS_THE_EPISODE_READS]
    assert min(counts) <= reading(14, "cd4") <= max(counts) + 10
    assert min(loads) <= reading(14, "viral load") <= max(loads)


def test_the_failure_visits_keep_their_own_readings(chart):
    for at, count, load in AS_THE_EPISODE_READS:
        visit = the_visit_at(chart["PT000223"], at)
        read = {one["name"]: one["observed_value"]
                for found in visit["lab_results"] for one in found["metrics"]}
        assert the_figure_in(read["CD4 count"]) == count
        assert the_figure_in(read["HIV-1 viral load"]) == load


def test_the_refill_visit_gives_the_third_drug_its_episode_gives(chart):
    given = {one["drug_name"].lower() for one in the_visit_at(chart["PT000223"], 14)["medications"]}
    assert "dolutegravir" in given
    assert "efavirenz" not in given


def test_the_refill_visit_carries_the_prophylaxis_its_episode_is_on(chart):
    ordered = next(one for one in the_visit_at(chart["PT000223"], 14)["medications"]
                   if one["drug_name"] == AS_THE_PROPHYLAXIS_IS_ORDERED["drug_name"])
    assert ordered == AS_THE_PROPHYLAXIS_IS_ORDERED


def test_the_neuropathy_visit_is_coded_as_the_record_registers_it(chart, records):
    visit = the_visit_at(chart["PT000297"], 12)
    assert visit["metadata"]["linked_condition"] == A_NEUROPATHY_THE_RECORD_REGISTERS
    assert visit["metadata"]["diagnoses"] == [AS_VISIT_FOUR_DIAGNOSED_IT]
    assert the_plan_item_at(records["PT000297"], 12)["linked_condition"] == (
        A_NEUROPATHY_THE_RECORD_REGISTERS)


def test_the_registered_condition_is_the_one_the_problem_list_holds(records):
    assert A_NEUROPATHY_THE_RECORD_REGISTERS in records["PT000297"]["medical_conditions"]


def test_the_neuropathy_visit_prescribes_no_diabetes_drug(chart):
    given = {one["drug_name"].lower() for one in the_visit_at(chart["PT000297"], 12)["medications"]}
    assert "metformin" not in given


def test_the_neuropathy_visits_glucose_sits_with_the_records_others(chart):
    others = [the_figure_in(one["observed_value"])
              for visit in chart["PT000297"] for found in visit.get("lab_results") or []
              for one in found.get("metrics") or []
              if one["name"] in ("Glucose", "Random glucose") and one["observed_value"] != "Negative"]
    assert max(others) < 7.8


def test_no_copy_of_the_neuropathy_visit_still_calls_it_diabetic(chart, records, seeds):
    for held in (chart["PT000297"], records["PT000297"], seeds["PT000297"],
                 json.loads((DATA_DIR / "past_session_summaries.json").read_text(
                     encoding="utf-8"))["PT000297"]):
        written = json.dumps(held, ensure_ascii=False)
        assert "Diabetic peripheral neuropathy" not in written
        assert "Diabetic Peripheral Neuropathy" not in written


def test_no_segment_of_that_record_still_asks_for_glycaemic_control(seeds):
    assert "tighter glycaemic control" not in json.dumps(seeds["PT000297"], ensure_ascii=False)


def test_every_highlight_row_reads_the_new_way(records):
    for row in AS_THE_HIGHLIGHT_READS:
        listed = (the_plan_item_at(records[row.mrn], row.at).get("key_highlights") or {})[row.kind]
        assert [one for one in listed if row.was in one] == []


def test_the_past_session_topics_match_their_segments(seeds):
    past = json.loads((DATA_DIR / "past_session_summaries.json").read_text(encoding="utf-8"))
    by_session = {one["session_id"]: one["topics"] for one in past["PT000297"]}
    for session in seeds["PT000297"]["sessions"]:
        named = [one["specific_condition_name"] for one in session["segments"]]
        if session["session_id"] in by_session:
            assert by_session[session["session_id"]] == named, session["session_id"]


def test_a_withdrawn_order_leaves_the_rest_of_the_list():
    visit = {"medications": [{"drug_name": "amitriptyline"}, {"drug_name": "metformin"}]}
    row = AsTheRegimenIsWritten("PT000000", 1, "metformin", None)
    assert written_as_the_episode_is_treated(visit, row) is True
    assert visit["medications"] == [{"drug_name": "amitriptyline"}]


def test_a_withdrawn_order_already_gone_is_left_alone():
    visit = {"medications": [{"drug_name": "amitriptyline"}]}
    row = AsTheRegimenIsWritten("PT000000", 1, "metformin", None)
    assert written_as_the_episode_is_treated(visit, row) is False


def test_a_replaced_order_takes_the_place_of_the_one_it_replaces():
    visit = {"medications": [{"drug_name": "Efavirenz"}]}
    row = AsTheRegimenIsWritten("PT000000", 1, "Efavirenz", {"drug_name": "dolutegravir"})
    assert written_as_the_episode_is_treated(visit, row) is True
    assert visit["medications"] == [{"drug_name": "dolutegravir"}]


def test_a_drug_already_ordered_is_not_ordered_twice():
    visit = {"medications": [dict(AS_THE_PROPHYLAXIS_IS_ORDERED)]}
    assert ordered_beside_it(visit, AS_THE_PROPHYLAXIS_IS_ORDERED) is False
    assert len(visit["medications"]) == 1


def test_a_visit_already_coded_as_registered_is_left_alone():
    naming = AS_THE_VISIT_IS_CODED[0]
    visit = {"metadata": {"linked_condition": A_NEUROPATHY_THE_RECORD_REGISTERS,
                          "diagnoses": [dict(AS_VISIT_FOUR_DIAGNOSED_IT)]}}
    assert coded_as_the_record_registers(visit, {}, naming) is False


def test_a_quote_already_carried_is_left_alone():
    held = {"sessions": [{"segments": [{"details": "Diagnosed with "
                                        + A_NEUROPATHY_THE_RECORD_REGISTERS}]}]}
    assert the_quote_carried(held, "PT000297") == 0


def test_topics_already_carried_are_left_alone():
    sessions = [{"topics": [A_NEUROPATHY_THE_RECORD_REGISTERS]}]
    assert the_topics_carried(sessions, AS_THE_SEGMENT_NAMES_IT[0]) == 0


def test_a_result_already_read_the_new_way_is_left_alone():
    row = AsAResultIsRead("PT000000", 1, "CD4 Count", "CD4 Count", "148 cells", "500-1500", True)
    visit = {"lab_results": [{"panel_name": "CD4 Count", "metrics": [
        {"name": "CD4 Count", "observed_value": "148 cells", "reference_range": "500-1500",
         "is_abnormal": True}]}]}
    assert read_between_its_neighbours(visit, row) is False


def test_a_visit_without_the_metric_is_refused():
    row = AsAResultIsRead("PT000000", 1, "CD4 Count", "CD4 Count", "148 cells", "500-1500", True)
    with pytest.raises(ValueError, match="no CD4 Count"):
        read_between_its_neighbours({"lab_results": []}, row)


def test_a_passage_holding_neither_reading_is_refused():
    row = AS_THE_PASSAGE_READS[0]
    with pytest.raises(ValueError, match="neither reading"):
        read_as_the_record_does({row.field: "nothing of the sort"}, row.field, row)


@pytest.mark.parametrize("row", AS_A_HEADER_FIELD_READS, ids=lambda row: row.mrn)
def test_every_header_field_reads_as_its_own_notes_do(records, chart, row):
    assert records[row.mrn][row.field] == row.instead
    said = json.dumps(chart[row.mrn], ensure_ascii=False)
    assert row.instead.lower() in said.lower(), row.mrn
    assert row.was.lower() not in said.lower(), row.mrn


def test_the_moved_occupation_still_satisfies_the_house_education_rule(records):
    from sampling.patient_biodata_coherence import education_for_occupation
    for row in AS_A_HEADER_FIELD_READS + AS_A_WORKING_LIFE_IS_WRITTEN:
        if row.field != "occupation":
            continue
        education = (records[row.mrn].get("sociocultural") or {}).get("education_level")
        assert education_for_occupation(row.instead, education) == education, row.mrn


@pytest.mark.parametrize("row", AS_A_CITATION_POINTS, ids=lambda row: f"{row.mrn}-{row.segment}")
def test_every_citation_points_at_the_visit_it_means(seeds, chart, row):
    segment = next(one for session in seeds[row.mrn]["sessions"]
                   if session["session_id"] == row.session
                   for one in session["segments"] if one["segment_id"] == row.segment)
    assert tuple(segment["linked_emr_event_indices"]) == row.instead
    # the illness the segment names is the one the visit it now cites records
    cited = the_visit_at(chart[row.mrn], row.instead[0])
    named = str(segment["specific_condition_name"]).lower()
    coded = json.dumps(cited["metadata"], ensure_ascii=False).lower()
    assert any(word in coded for word in named.split() if len(word) > 5), row.mrn


def test_the_kidney_is_not_staged_milder_than_the_visit_before_it(chart):
    staged = the_note_of_assessment(chart, "PT000007", 5)
    assert "mild stage" not in staged
    assert "stage 4" in staged


def test_the_ketoacidosis_rests_on_the_diabetes_the_record_registers(chart, records):
    assert records["PT001136"]["medical_conditions"] == ["Type 2 Diabetes Mellitus"]
    assert "Type 1" not in the_note_of_assessment(chart, "PT001136", 1)


def test_the_faint_is_not_argued_from_an_exertional_trigger(chart, records):
    assessed = the_note_of_assessment(chart, "PT000050", 9)
    assert "exertional trigger" not in assessed
    assert "vasovagal" in assessed.lower()
    summary = next(one["encounter_summary"] for one in records["PT000050"]["expected_event_timeline"]
                   if one["event_index"] == 9)
    assert "during exertion" not in summary


def test_the_young_kidney_is_not_blamed_on_a_hypertension_the_record_lacks(chart):
    assessed = the_note_of_assessment(chart, "PT000395", 10)
    assert "longstanding hypertension" not in assessed
    assert "undetermined cause" in assessed


def test_no_copy_of_the_follow_up_claims_a_urinary_infection(chart, records, seeds):
    for held in (chart["PT000369"], records["PT000369"], seeds["PT000369"]):
        written = json.dumps(held, ensure_ascii=False)
        assert "recovery from the urinary infection" not in written
        assert "since the urinary tract infection resolved" not in written


def test_a_header_field_already_read_the_new_way_is_left_alone():
    row = AS_A_HEADER_FIELD_READS[0]
    assert read_as_its_own_notes_do({row.field: row.instead}, row) is False


def test_a_header_field_reading_neither_value_is_refused():
    row = AS_A_HEADER_FIELD_READS[0]
    with pytest.raises(ValueError, match="reads"):
        read_as_its_own_notes_do({row.field: "Something else"}, row)


def test_a_citation_already_pointed_the_right_way_is_left_alone():
    row = AS_A_CITATION_POINTS[0]
    held = {"sessions": [{"session_id": row.session, "segments": [
        {"segment_id": row.segment, "linked_emr_event_indices": list(row.instead)}]}]}
    assert pointed_at_the_visit_it_means(held, row) is False


def test_a_citation_naming_neither_visit_is_refused():
    row = AS_A_CITATION_POINTS[0]
    held = {"sessions": [{"session_id": row.session, "segments": [
        {"segment_id": row.segment, "linked_emr_event_indices": [99]}]}]}
    with pytest.raises(ValueError, match="cites"):
        pointed_at_the_visit_it_means(held, row)


def test_a_segment_the_seeds_do_not_hold_is_refused():
    row = AS_A_CITATION_POINTS[0]
    with pytest.raises(ValueError, match="has no"):
        pointed_at_the_visit_it_means({"sessions": []}, row)


def the_note_of_assessment(chart, mrn, at):
    """One visit's assessment."""
    return ((the_visit_at(chart[mrn], at).get("note") or {}).get("note") or {})["assessment"]


@pytest.mark.parametrize("row", AS_A_WORKING_LIFE_IS_WRITTEN, ids=lambda row: row.mrn)
def test_every_working_life_row_reads_the_new_way(records, chart, row):
    """These rows answer to the problem list, not to the notes, so the notes need not say it."""
    assert records[row.mrn][row.field] == row.instead
    assert row.was.lower() not in json.dumps(chart[row.mrn], ensure_ascii=False).lower()


def test_the_two_down_syndrome_records_read_as_one_working_life(records, chart):
    """Five records carry Down syndrome; the occupation is what told two of them apart.

    PT000236 is an infant, PT000371 works at a supported employment program and PT000211 retired
    from a sheltered workshop. The other two were given an independent career while already
    carrying `has_disability`, so the career is the field that moved, not the condition.
    """
    for mrn in ("PT000200", "PT000031"):
        assert records[mrn]["occupation"] == AS_A_SHELTERED_WORKING_LIFE
        assert records[mrn]["has_disability"] is True
        assert "Down syndrome" in records[mrn]["medical_conditions"]
    for mrn in ("PT000211", "PT000371", "PT000236"):
        assert "Down syndrome" in records[mrn]["medical_conditions"]
    assert "government worker" not in json.dumps(chart["PT000200"], ensure_ascii=False)


def test_the_insulin_is_written_in_the_units_its_order_holds(chart):
    """Insulin is given in units, and the passages now state the ones PT000134's orders hold."""
    visit = the_visit_at(chart["PT000134"], 4)
    orders = [one for one in visit["medications"]
              if "glargine" in str(one.get("drug_name") or "").lower()]
    assert [(one["dosage"], one["dosage_unit"]) for one in orders] == [(8.0, "units")]
    written = json.dumps(visit["note"], ensure_ascii=False)
    assert "units" in written
    for metformin_text in ("1\u202fg BID", "1000\u202fmg twice daily", "gastrointestinal"):
        assert metformin_text not in written


def test_the_risperidone_change_runs_the_way_the_orders_do(chart):
    """The notes called an increase a reduction; the orders go 0.5 mg to 1 mg."""
    doses = []
    for at in (1, 2):
        visit = the_visit_at(chart["PT001435"], at)
        doses += [one["dosage"] for one in visit["medications"]
                  if "risperi" in str(one.get("drug_name") or "").lower()]
    assert doses == [0.5, 1.0]
    written = json.dumps(the_visit_at(chart["PT001435"], 2)["note"], ensure_ascii=False)
    assert "reduced the risperidone" not in written and "reduction in risperidone" not in written
    assert "raised the risperidone" in written


def test_no_schizophrenia_in_this_record_is_called_early_onset(chart, records):
    """Early onset means childhood or adolescence, and PT001435 is thirty-three."""
    assert records["PT001435"]["age"] >= 18
    written = json.dumps(chart["PT001435"], ensure_ascii=False)
    assert "early onset" not in written.lower() and "early\u2011onset" not in written.lower()


def test_a_viraemia_label_agrees_with_its_own_figure(chart):
    """840,000 IU/mL is a high-level viraemia, which is what the record that shares it calls."""
    for mrn, at in (("PT000273", 10), ("PT000210", 24)):
        written = json.dumps(the_visit_at(chart[mrn], at)["note"], ensure_ascii=False)
        if "840,000" in written:
            assert "high\u2011level viraemia" in written, mrn
            assert "low\u2011level viraemia" not in written, mrn


def test_a_hepatitis_b_load_of_fifteen_hundred_is_not_called_suppressed(chart):
    """PT000313's own visit 7 puts suppression under 20 IU/mL."""
    written = json.dumps(the_visit_at(chart["PT000313"], 20), ensure_ascii=False)
    assert "1,500 IU/mL" in written
    assert "virologically suppressed with a DNA load of 1,500" not in written
    assert "low\u2011level viraemia" in written


def test_the_dog_bite_is_recorded_on_the_part_it_bit(chart, records, seeds):
    """The chart has her bitten on the lower leg, so nothing else says face and hands."""
    for blob in (json.dumps(records["PT001234"], ensure_ascii=False),
                 json.dumps(seeds.get("PT001234") or {}, ensure_ascii=False),
                 json.dumps(chart["PT001234"], ensure_ascii=False)):
        assert "face and hands" not in blob
    assert "lower leg" in json.dumps(records["PT001234"], ensure_ascii=False)


def test_the_eval_assessment_lists_only_what_its_record_holds(eval_chart):
    """EV000380's conditions are asthma alone, and her header has her pregnant."""
    written = json.dumps(the_visit_at(eval_chart["EV000380"], 1)["note"], ensure_ascii=False)
    assert "chronic asthma and pregnancy" in written
    assert "HIV infection, type" not in written


def the_notes_of(visit):
    """One visit's note fields as a single string."""
    return json.dumps((visit.get("note") or {}).get("note") or {}, ensure_ascii=False)


def test_the_hepatitis_c_course_runs_one_way(chart):
    """No visit has her on antivirals before the visit that starts them."""
    first = the_notes_of(the_visit_at(chart["PT000298"], 1))
    assert "not yet on antiviral treatment" in first
    assert "adherent to a 12" not in first
    assert "treatment response" not in first
    started = the_notes_of(the_visit_at(chart["PT000298"], 9))
    assert "Initiated pangenotypic regimen" in started
    during = the_notes_of(the_visit_at(chart["PT000298"], 11))
    assert "continued sofosbuvir/daclatasvir" in during
    assert "initiated sofosbuvir/daclatasvir" not in during
    after = the_notes_of(the_visit_at(chart["PT000298"], 15))
    assert "twelve-week course" in after and "twenty-four week course" not in after


def test_every_edinburgh_score_is_called_by_the_band_it_falls_in(eval_chart):
    """Thirteen to fourteen is mild and fifteen to nineteen moderate, so 14 cannot outrank 16.

    The two consultations were uncrossed after this was measured, so the initial score of 16 now
    sits on the earlier visit and the follow-up score of 14 on the later one.
    """
    bands = {14: "mild", 16: "moderate"}
    for at, score in ((1, 16), (2, 14)):
        written = the_notes_of(the_visit_at(eval_chart["EV000309"], at))
        assert str(score) in written, at
        assert bands[score] in written, (at, score)
        wrong = "moderate" if bands[score] == "mild" else "mild"
        assert f"{wrong} postpartum" not in written and f"{wrong} severity" not in written, at


def test_a_single_visit_record_looks_back_at_nothing(eval_chart):
    """EV000228 holds one visit and its own subjective says it is her first illness."""
    assert len(eval_chart["EV000228"]) == 1
    written = the_notes_of(the_visit_at(eval_chart["EV000228"], 1))
    assert "first such illness" in written
    for looking_back in ("Repeat presentation", "Impression unchanged",
                         "unchanged since the last visit", "as previously prescribed"):
        assert looking_back not in written, looking_back


A_POTASSIUM_FORBIDS_AN_INHIBITOR_ABOVE = 5.5
A_FAILING_FILTRATION = 30.0
A_RENIN_BLOCKER = re.compile(r"lisinopril|enalapril|ramipril|captopril|losartan|valsartan|"
                             r"spironolacton", re.I)


def the_last_reading_before(visits, at, wanted):
    """The last figure of the newest panel at or before one visit that measures `wanted`."""
    readings = []
    for visit in visits:
        when = days_ago(visit["metadata"]["date_offset"])
        found = [the_figure_in(metric["observed_value"])
                 for panel in visit.get("lab_results") or []
                 for metric in panel.get("metrics") or []
                 if wanted in str(metric.get("name") or "").lower()
                 and re.match(r"\s*[\d.]", str(metric.get("observed_value") or ""))]
        if found:
            readings.append((when, found[-1]))
    when = days_ago(the_visit_at(visits, at)["metadata"]["date_offset"])
    after = sorted((one for one in readings if one[0] >= when), key=lambda one: one[0])
    return after[0][1] if after else None


def test_no_failing_kidney_is_given_a_drug_that_raises_its_potassium(chart):
    """An ACE inhibitor, ARB or aldosterone antagonist needs a kidney that can clear potassium."""
    left = []
    for mrn, visits in chart.items():
        for visit in visits:
            at = visit["metadata"]["event_index"]
            blockers = [str(one.get("drug_name")) for one in visit.get("medications") or []
                        if A_RENIN_BLOCKER.search(str(one.get("drug_name") or ""))]
            if not blockers:
                continue
            potassium = the_last_reading_before(visits, at, "potassium")
            filtration = the_last_reading_before(visits, at, "glomerular")
            if potassium is None or filtration is None:
                continue
            if potassium > A_POTASSIUM_FORBIDS_AN_INHIBITOR_ABOVE and filtration <= A_FAILING_FILTRATION:
                left.append((mrn, at, blockers, potassium, filtration))
    assert left == []


def test_the_two_orders_their_own_plans_already_refused_are_gone(chart):
    """Both plans said the inhibitor was held while the order went on giving it."""
    for mrn, at, phrase in (("PT000013", 15, "Hold ACE inhibitor (lisinopril) now"),
                            ("PT000034", 20, "hold ACE inhibitor today")):
        visit = the_visit_at(chart[mrn], at)
        assert phrase in json.dumps(visit["note"], ensure_ascii=False), (mrn, at)
        assert not [one for one in visit["medications"]
                    if "lisinopril" in str(one.get("drug_name") or "").lower()], (mrn, at)


def test_a_replaced_inhibitor_leaves_the_blood_pressure_treated(chart):
    """Each record that lost its inhibitor keeps a drug its own chart already gives it."""
    for mrn, at, dose in (("PT000420", 2, 5.0), ("PT000260", 7, 5.0), ("PT000182", 14, 10.0)):
        visit = the_visit_at(chart[mrn], at)
        amlodipine = [one for one in visit["medications"]
                      if str(one.get("drug_name")) == "amlodipine"]
        assert amlodipine, (mrn, at)
        assert amlodipine[0]["dosage"] == dose, (mrn, at)
        written = json.dumps(visit["note"], ensure_ascii=False)
        assert "lisinopril" not in written, (mrn, at)


A_THIRD_AGENT = re.compile(r"efavirenz|dolutegravir", re.I)
A_FAILING_VIRAL_LOAD = 1000.0


def the_viral_load_of(visit):
    """The viral load one visit measured, or `None`, with "<50" read as suppressed."""
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if "viral load" not in str(metric.get("name") or "").lower():
                continue
            written = str(metric.get("observed_value") or "")
            found = re.search(r"([\d,]+(?:\.\d+)?)", written)
            if found:
                return float(found.group(1).replace(",", ""))
    return None


def test_the_antiretroviral_third_agent_changes_once_and_at_the_failure(chart):
    """A regimen is replaced when it fails, and nobody is put back on one they failed."""
    history = []
    for visit in sorted(chart["PT000223"], key=lambda one: -days_ago(one["metadata"]["date_offset"])):
        third = {str(one.get("drug_name")).lower() for one in visit.get("medications") or []
                 if A_THIRD_AGENT.search(str(one.get("drug_name") or ""))}
        if third:
            history.append((visit["metadata"]["event_index"], sorted(third)[0],
                            the_viral_load_of(visit)))
    assert history, "no third agent found at all"
    changes = [(at, was, now) for (_, was, _), (at, now, _)
               in zip(history, history[1:]) if was != now]
    assert len(changes) == 1, changes
    at, was, now = changes[0]
    assert (was, now) == ("efavirenz", "dolutegravir"), changes
    failed = next(load for index, _, load in history if index == at)
    assert failed is not None and failed > A_FAILING_VIRAL_LOAD, (at, failed)
    # and the drug she failed never returns
    assert all(drug == "dolutegravir" for index, drug, _ in history
               if index >= at), history
