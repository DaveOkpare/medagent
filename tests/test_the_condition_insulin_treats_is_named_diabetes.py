"""EV000127's chronic condition is named for what his record treats him for.

Covers `let_the_condition_insulin_treats_be_named_diabetes`. His record registered "Metabolic
Syndrome" and then gave him long-term basal insulin, which nobody is put on for metabolic syndrome.
The name moved to type 2 diabetes across all four files that hold a word of his: the chart, the
planned timeline, the chat briefs and the pilot extract.

The tests carry both readings of the result. The hard ones are invariants: the old diagnosis and its
code appear in no field of his, every passage the pass rewrote is in place, and the plan prescribes
the insulin his chart actually orders. The soft one is the census of fields holding a changed
reading, which is recorded rather than asserted away so the figure in the pass's docstring stays
answerable to the corpus.

The cheapness of the rename is itself tested: no chat segment is about this condition and none links
the visit that carries it, which is why no brief was repointed and no difficulty moved.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.condition_profiles import profile_for
from data.corpus_files import DATA_DIR
from sampling.integrity_rules import age_within
from sampling.let_the_condition_insulin_treats_be_named_diabetes import (
    AS_A_PASSAGE_IS_REWRITTEN, AS_THE_NAME_IS_WRITTEN, FIELDS_WHOSE_READING_CHANGES,
    THE_CONDITION_IT_IS, THE_CONDITION_THAT_WAS, THE_PATIENT_BEING_RENAMED,
    WHERE_HIS_RECORD_IS_KEPT_BY_MRN, WHERE_HIS_RECORD_IS_LISTED, his_record_in,
    the_files_renamed, the_record_renamed, the_string_renamed)

EVERY_FILE_THAT_HOLDS_HIM = WHERE_HIS_RECORD_IS_KEPT_BY_MRN + WHERE_HIS_RECORD_IS_LISTED
THE_RECORDS = {
    filename: his_record_in(json.loads((DATA_DIR / filename).read_text(encoding="utf-8")))
    for filename in EVERY_FILE_THAT_HOLDS_HIM}
THE_OLD_DIAGNOSIS = re.compile(r"etabolic\s+syndrome", re.I)
# The code with its dot, because a booking slot id can hold the three characters on their own.
THE_OLD_CODE = re.compile(r"\bE88\.")
THE_VISIT_THAT_CARRIES_IT = 2
THE_CODE_IT_IS = "E11.9"
HIS_AGE = 84
# The insulin his chart orders at the visit, and the drug the planned summary used to name instead.
THE_DRUG_HIS_CHART_ORDERS = "insulin glargine"
THE_DRUG_NOTHING_ELSE_ORDERED = "metformin"
# Ten fields hold a reading the pass wrote, and one -- the pilot extract's copy of the visit 2 plan
# -- already read that way before the pass ran, so it was never rewritten.
FIELDS_HOLDING_A_NEW_READING = 11
# The segment briefs that recite his condition list, and so had to follow the rename.
HIS_BRIEFS_THAT_RECITE_HIS_CONDITIONS = 6
A_RECORD_WORTH_TRUSTING = 2000


def every_field_of(node):
    """Every string in one patient's record, however deeply it is nested."""
    if isinstance(node, dict):
        for value in node.values():
            yield from every_field_of(value)
    elif isinstance(node, list):
        for value in node:
            yield from every_field_of(value)
    elif isinstance(node, str):
        yield node


def the_visit_at(filename, at):
    """One visit of his chart, by the index its own metadata carries."""
    return next(event for event in THE_RECORDS[filename]
                if (event.get("metadata") or {}).get("event_index") == at)


def the_planned_visit_at(record, at):
    """One event of a planned timeline, by its own index."""
    return next(event for event in record["expected_event_timeline"]
                if event["event_index"] == at)


@pytest.mark.parametrize("filename", EVERY_FILE_THAT_HOLDS_HIM)
def test_the_audit_reads_his_record_rather_than_finding_none(filename):
    assert len(json.dumps(THE_RECORDS[filename])) >= A_RECORD_WORTH_TRUSTING


def test_the_rename_has_already_settled():
    """A second run finds nothing, which is what makes the pass idempotent."""
    assert the_files_renamed(dry_run=True) == {filename: 0
                                               for filename in EVERY_FILE_THAT_HOLDS_HIM}


@pytest.mark.parametrize("filename", EVERY_FILE_THAT_HOLDS_HIM)
def test_no_field_of_his_still_names_the_old_diagnosis(filename):
    assert [field for field in every_field_of(THE_RECORDS[filename])
            if THE_OLD_DIAGNOSIS.search(field)] == []


@pytest.mark.parametrize("filename", EVERY_FILE_THAT_HOLDS_HIM)
def test_no_field_of_his_still_carries_the_old_code(filename):
    assert [field for field in every_field_of(THE_RECORDS[filename])
            if THE_OLD_CODE.search(field)] == []


def test_his_registered_condition_is_the_one_his_insulin_treats():
    conditions = THE_RECORDS["patient_eval.json"]["medical_conditions"]
    assert THE_CONDITION_IT_IS in conditions
    assert THE_CONDITION_THAT_WAS not in conditions


def test_the_new_condition_is_one_the_schema_profiles_for_his_age():
    """A condition the schema does not profile would leave his visit ungraded."""
    profile = profile_for(THE_CONDITION_IT_IS)
    assert profile is not None
    assert age_within(HIS_AGE, profile) is True


def test_the_visit_that_carries_it_is_coded_for_it():
    event = the_visit_at("emr_eval.json", THE_VISIT_THAT_CARRIES_IT)
    assert event["metadata"]["linked_condition"] == THE_CONDITION_IT_IS
    diagnosis = event["metadata"]["diagnoses"][0]
    assert "type 2 diabetes" in diagnosis["name"].lower()
    assert diagnosis["icd10_code"] == THE_CODE_IT_IS


@pytest.mark.parametrize("filename", WHERE_HIS_RECORD_IS_LISTED)
def test_the_plan_names_the_condition_its_own_chart_names(filename):
    record = THE_RECORDS[filename]
    planned = the_planned_visit_at(record.get("patient") or record, THE_VISIT_THAT_CARRIES_IT)
    assert planned["linked_condition"] == THE_CONDITION_IT_IS
    highlights = planned["key_highlights"]["diagnosis_highlights"]
    assert [one for one in highlights if "type 2 diabetes" in one.lower()] == highlights


@pytest.mark.parametrize("row", AS_A_PASSAGE_IS_REWRITTEN, ids=lambda row: row.was[:40])
def test_every_rewritten_passage_is_already_in_his_record(row):
    """A row that has stopped matching would make the pass quietly do less than it says."""
    fields = [field for filename in EVERY_FILE_THAT_HOLDS_HIM
              for field in every_field_of(THE_RECORDS[filename])]
    assert any(row.instead in field for field in fields)
    assert not any(row.was in field for field in fields)


def test_the_census_of_fields_holding_a_new_reading_is_what_it_was_measured_to_be():
    counted = sum(1 for filename in EVERY_FILE_THAT_HOLDS_HIM
                  for field in every_field_of(THE_RECORDS[filename])
                  if any(row.instead in field for row in AS_A_PASSAGE_IS_REWRITTEN))
    assert counted == FIELDS_HOLDING_A_NEW_READING
    assert counted > FIELDS_WHOSE_READING_CHANGES


@pytest.mark.parametrize("filename", WHERE_HIS_RECORD_IS_LISTED)
def test_the_planned_visit_prescribes_the_insulin_its_chart_orders(filename):
    """Three places gave insulin glargine and one gave metformin, so the one lost."""
    record = THE_RECORDS[filename]
    planned = the_planned_visit_at(record.get("patient") or record, THE_VISIT_THAT_CARRIES_IT)
    written = planned["encounter_summary"] + " ".join(
        planned["key_highlights"]["medication_highlights"])
    assert THE_DRUG_HIS_CHART_ORDERS in written
    assert THE_DRUG_NOTHING_ELSE_ORDERED not in written


def test_the_chart_orders_the_insulin_the_plan_now_names():
    event = the_visit_at("emr_eval.json", THE_VISIT_THAT_CARRIES_IT)
    ordered = [str(order.get("drug_name")).lower() for order in event["medications"]]
    assert THE_DRUG_HIS_CHART_ORDERS in ordered
    assert THE_DRUG_NOTHING_ELSE_ORDERED not in ordered


@pytest.mark.parametrize("filename", EVERY_FILE_THAT_HOLDS_HIM)
def test_no_passage_still_calls_his_glycaemia_merely_impaired(filename):
    """A man on basal insulin does not have impaired fasting glucose; he has diabetes."""
    assert [field for field in every_field_of(THE_RECORDS[filename])
            if "impaired fasting glucose" in field.lower()] == []


def test_the_assessment_argues_from_the_figure_its_own_panel_holds():
    """The HbA1c the assessment reads against the diabetic target is the one in the panel."""
    event = the_visit_at("emr_eval.json", THE_VISIT_THAT_CARRIES_IT)
    panel = next(one for one in event["lab_results"] if "HbA1c" in one["panel_name"])
    stated = next(one for one in panel["metrics"] if one["name"] == "HbA1c")["observed_value"]
    assert stated.startswith("6.1")
    assert "6.1 %" in event["note"]["note"]["assessment"]


def test_no_chat_segment_is_about_the_renamed_condition():
    """Why the rename was cheap: nothing in his sessions is graded by this condition."""
    for session in THE_RECORDS["session_seeds_eval.json"]["sessions"]:
        for segment in session["segments"]:
            assert segment["specific_condition_name"] not in (THE_CONDITION_THAT_WAS,
                                                              THE_CONDITION_IT_IS)
            assert THE_VISIT_THAT_CARRIES_IT not in segment["linked_emr_event_indices"]


def test_his_briefs_list_the_conditions_his_record_registers():
    """The briefs recite his condition list, so a rename has to reach them too."""
    recited = ", ".join(THE_RECORDS["patient_eval.json"]["medical_conditions"])
    naming = [segment["details"]
              for session in THE_RECORDS["session_seeds_eval.json"]["sessions"]
              for segment in session["segments"] if recited in segment["details"]]
    assert len(naming) == HIS_BRIEFS_THAT_RECITE_HIS_CONDITIONS


def test_a_name_is_renamed_in_each_case_the_notes_write_it():
    assert the_string_renamed(THE_CONDITION_THAT_WAS) == THE_CONDITION_IT_IS
    assert the_string_renamed("Metabolic syndrome") == "Type 2 diabetes mellitus"
    assert the_string_renamed("a background of metabolic syndrome") == (
        "a background of type 2 diabetes")


def test_a_renamed_field_is_left_alone_on_a_second_reading():
    for row in AS_A_PASSAGE_IS_REWRITTEN:
        once = the_string_renamed(row.was)
        assert the_string_renamed(once) == once


def test_a_passage_is_rewritten_before_the_name_is_swapped_under_it():
    """The blanket rename alone would leave the visit arguing from the syndrome's criteria."""
    row = AS_A_PASSAGE_IS_REWRITTEN[0]
    assert the_string_renamed(row.was) == row.instead


def test_a_word_the_rename_has_no_business_in_is_left_alone():
    assert the_string_renamed("a cardiometabolic review") == "a cardiometabolic review"
    assert the_string_renamed("SLOT-F68E88") == "SLOT-F68E88"


def test_a_nested_record_is_counted_field_by_field():
    node = {"a": [THE_CONDITION_THAT_WAS, {"b": "metabolic syndrome"}], "c": "nothing of the sort"}
    renamed, moved = the_record_renamed(node)
    assert moved == 2
    assert renamed == {"a": [THE_CONDITION_IT_IS, {"b": "type 2 diabetes"}],
                       "c": "nothing of the sort"}


def test_the_name_is_never_replaced_by_something_holding_it():
    """A replacement containing the phrase it replaces would fire again on every run."""
    for was, instead in AS_THE_NAME_IS_WRITTEN:
        assert was not in instead


def test_a_file_that_does_not_hold_him_is_refused():
    with pytest.raises(KeyError):
        his_record_in({})
    with pytest.raises(KeyError):
        his_record_in([{"mrn_no": "PT000001"}])


def test_the_patient_being_renamed_is_in_the_eval_cohort():
    assert THE_PATIENT_BEING_RENAMED.startswith("EV")
