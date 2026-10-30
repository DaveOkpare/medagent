"""A visit agrees with the record around it.

Covers `let_a_visit_agree_with_the_record_around_it`: PT000223's suppressed visit in the middle of a
treatment failure, and PT000297's diabetic visit in a record whose neuropathy is not diabetic.
"""

import json
import pathlib

import pytest

from sampling.let_a_visit_agree_with_the_record_around_it import (
    AS_A_RESULT_IS_READ,
    AS_THE_HIGHLIGHT_READS,
    AS_THE_PASSAGE_READS,
    AS_THE_PROPHYLAXIS_IS_ORDERED,
    AS_THE_QUOTE_IS_CARRIED,
    AS_THE_REGIMEN_IS_WRITTEN,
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


def test_every_passage_row_reads_the_new_way(chart, records):
    for row in AS_THE_PASSAGE_READS:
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
