"""A reported operation follows the visit that arranged it.

Covers `let_a_reported_operation_follow_the_visit_that_arranged_it`. The checks read the chart
rather than the roster: the patient's problem list, the visit before the one carrying the sentence,
and the kind of note that carries it.
"""

import json
import pathlib

import pytest

from sampling.let_a_reported_operation_follow_the_visit_that_arranged_it import (
    REPORTED_WHERE_IT_WAS_ARRANGED,
    REPORTED_WHERE_IT_WAS_NOT_ARRANGED,
    the_sentence_for,
    the_visit_at,
    unreported,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
AN_OPERATION = ("wide local excision", "radical hysterectomy", "radical cystectomy")
# The note types whose fields hold an interval history. A day-by-day narrative does not.
AN_INTERVAL_HISTORY_SITS_IN = "Outpatient SOAP Note (Fresh/Outpatient visits)"
# Six left standing, four taken out: the whole class the generator's sentence reached.
# Five, since `let_a_note_agree_with_the_history_its_record_keeps` carried PT000489's claim back
# to the referral its plan arranged: a later visit readmits her with the tumour still there.
OPERATIONS_THE_CORPUS_REPORTS = 5


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


def the_text_of(visit):
    """Every free-text field of one visit's note, run together."""
    return " ".join(value for value in ((visit.get("note") or {}).get("note") or {}).values()
                    if isinstance(value, str))


def the_visit_before(chart, event_index):
    """The visit a note's "that visit" can only mean: the one before it in the plan."""
    earlier = [visit for visit in chart if visit["metadata"]["event_index"] < event_index]
    return max(earlier, key=lambda visit: visit["metadata"]["event_index"]) if earlier else None


# ---- the four it was taken out of --------------------------------------------------------------

@pytest.mark.parametrize("row", REPORTED_WHERE_IT_WAS_NOT_ARRANGED,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_no_visit_reports_an_operation_the_visit_before_it_did_not_arrange(row, charts):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    assert the_sentence_for(row.operation) not in the_text_of(visit)


@pytest.mark.parametrize("row", REPORTED_WHERE_IT_WAS_NOT_ARRANGED,
                         ids=lambda row: f"{row.mrn}-{row.event_index}")
def test_taking_the_sentence_out_leaves_the_paragraph_whole(row, charts):
    """It is appended, so what is left ends on a sentence of its own and no trailing space."""
    for written in ((the_visit_at(charts[row.mrn], row.event_index).get("note") or {})
                    .get("note") or {}).values():
        if isinstance(written, str) and written:
            assert written == written.rstrip(), row.mrn
            assert not written.endswith("margins.")


def test_the_near_drowning_had_no_cancer_to_operate_on(records, charts):
    """PT000870, the one record of the ten with nothing at all behind the sentence."""
    assert not [one for one in records["PT000870"]["medical_conditions"] if "cancer" in one.lower()]
    assert len(charts["PT000870"]) == 1
    assert the_visit_before(charts["PT000870"], 1) is None


def test_the_sentence_pointed_at_a_visit_that_arranged_nothing(charts):
    """PT000011's ninth visit follows a pneumonia; her excision belongs to the fifth and seventh."""
    before = the_visit_before(charts["PT000011"], 9)
    assert "cancer" not in str(before["metadata"].get("linked_condition") or "").lower()


@pytest.mark.parametrize("mrn,event_index", (("PT000306", 2), ("PT000434", 4)))
def test_a_day_by_day_narrative_is_not_where_an_interval_history_sits(mrn, event_index, charts):
    """Both notes record their own admission's days, and neither has a field for history."""
    visit = the_visit_at(charts[mrn], event_index)
    assert visit["note"]["note_type"] != AN_INTERVAL_HISTORY_SITS_IN


# ---- the six it stays on -----------------------------------------------------------------------

@pytest.mark.parametrize("mrn,event_index", REPORTED_WHERE_IT_WAS_ARRANGED)
def test_every_operation_still_reported_was_arranged_at_the_visit_before(mrn, event_index, charts):
    before = the_visit_before(charts[mrn], event_index)
    assert "cancer" in str(before["metadata"].get("linked_condition") or "").lower()


@pytest.mark.parametrize("mrn,event_index", REPORTED_WHERE_IT_WAS_ARRANGED)
def test_every_operation_still_reported_is_on_a_note_that_holds_a_history(mrn, event_index, charts):
    assert the_visit_at(charts[mrn], event_index)["note"]["note_type"] == AN_INTERVAL_HISTORY_SITS_IN


@pytest.mark.parametrize("mrn,event_index", REPORTED_WHERE_IT_WAS_ARRANGED)
def test_every_patient_still_reporting_one_has_the_cancer_it_was_for(mrn, event_index, records):
    assert [one for one in records[mrn]["medical_conditions"] if "cancer" in one.lower()]


def test_the_corpus_reports_only_the_operations_their_visits_arranged(charts):
    """The class, closed: the sentence is nowhere but on those six."""
    carried = [(mrn, visit["metadata"]["event_index"])
               for mrn, chart in charts.items() for visit in chart
               if any(the_sentence_for(operation) in the_text_of(visit)
                      for operation in AN_OPERATION)]
    assert sorted(carried) == sorted(REPORTED_WHERE_IT_WAS_ARRANGED)
    assert len(carried) == OPERATIONS_THE_CORPUS_REPORTS


# ---- the sentence itself -----------------------------------------------------------------------

def test_the_sentence_is_taken_out_of_whichever_field_holds_it():
    note = {"subjective": f"She feels well.{the_sentence_for('radical hysterectomy')}",
            "objective": "Vitals normal."}
    assert unreported(note, "radical hysterectomy") == ["subjective"]
    assert note == {"subjective": "She feels well.", "objective": "Vitals normal."}


def test_a_note_that_never_said_it_is_left_alone():
    note = {"subjective": "She feels well."}
    assert unreported(note, "radical hysterectomy") == []
    assert note == {"subjective": "She feels well."}


def test_a_note_naming_another_operation_is_left_alone():
    """The sentence is built from the operation, so one operation's row cannot take another's."""
    note = {"subjective": f"Seen today.{the_sentence_for('wide local excision')}"}
    assert unreported(note, "radical hysterectomy") == []


def test_taking_it_out_twice_changes_nothing():
    note = {"subjective": f"Seen today.{the_sentence_for('radical cystectomy')}"}
    unreported(note, "radical cystectomy")
    assert unreported(note, "radical cystectomy") == []


def test_a_chart_without_the_visit_gives_an_empty_visit(charts):
    """A roster row must not raise on a chart whose planned event was never written."""
    assert the_visit_at(charts["PT000870"], 99) == {}
    assert the_visit_at([], 1) == {}
