"""No conversation is required to read a chart its patient has none of.

Covers `let_no_chat_demand_a_record_the_patient_has_none_of`, and carries the audit itself: in
neither cohort does a chat-only patient's segment hold a chart-reading tool among its mandatory
tools, nor does any such brief still tell the assistant it will need to pull up a visit that does
not exist.

A hundred and thirteen patients are chat-only -- their entry in the chart file is an empty list --
and sixty-three segments belonging to forty-four of them demanded a chart read: sixty-three a
visit, two a lab result, two a prescription. None of those segments cited a visit, because there
was none to cite.

Fifty-two of those sessions still offer a chart read among their `supplementary_tools`, and that is
left alone on purpose: a supplementary tool is one the assistant may reach for rather than one the
ground truth demands, and that list is hand-held rather than derived. The figure is recorded here
so the decision is visible.
"""

import pathlib

import pytest

from data.corpus_files import read
from sampling.let_no_chat_demand_a_record_the_patient_has_none_of import (
    ALONG_THE_WAY,
    DEMANDS_DROPPED,
    PATIENTS_WHOSE_SEGMENTS_DEMAND_ONE,
    PATIENTS_WITH_NO_CHART,
    READS_THE_CHART,
    SEGMENTS_DEMANDING_A_CHART_READ,
    the_chart_reads_demanded_of,
    the_clause_dropped,
    the_record_settled,
    the_segment_settled,
)
from sampling.add_segment_details import _TOOL_LAY

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "session_seeds.json"),
           "eval": ("emr_eval.json", "session_seeds_eval.json")}
A_PATIENT_WORTH_TRUSTING = 100
# Offered rather than demanded, and held by hand rather than derived, so the pass leaves it. The
# count grew with the seventy-five chartless patients the relocation minted, each of whose sessions
# carries the supplementary offer its shape draws: a tool the assistant may reach for and find
# nothing behind is a different thing from one the ground truth says it must call.
SESSIONS_STILL_OFFERING_ONE_SUPPLEMENTARILY = 196
AS_THE_CLAUSE_READS = _TOOL_LAY["fetch_emr_visit"]


def the_chat_only_patients(cohort):
    """Every patient of one cohort whose chart file entry is empty, with their conversations."""
    emr_file, seed_file = COHORTS[cohort]
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    for mrn, record in seeds.items():
        if not emr.get(mrn):
            yield mrn, record


def the_chat_only_segments():
    """Every segment belonging to a patient with no chart, in either cohort."""
    for cohort in COHORTS:
        for mrn, record in the_chat_only_patients(cohort):
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    yield mrn, session, segment


def test_the_audit_reads_the_chat_only_patients_rather_than_finding_none():
    counted = sum(1 for cohort in COHORTS for _ in the_chat_only_patients(cohort))
    assert counted == PATIENTS_WITH_NO_CHART
    assert counted >= A_PATIENT_WORTH_TRUSTING


def test_no_chat_only_segment_demands_a_chart_read():
    demanding = [(mrn, session["session_id"], segment["segment_id"],
                  the_chart_reads_demanded_of(segment))
                 for mrn, session, segment in the_chat_only_segments()
                 if the_chart_reads_demanded_of(segment)]
    assert demanding == []


def test_no_chat_only_session_offers_a_chart_read_among_the_tools_it_needs():
    offering = [(mrn, session["session_id"])
                for cohort in COHORTS for mrn, record in the_chat_only_patients(cohort)
                for session in record.get("sessions") or ()
                if set(session.get("tool_list") or ()) & set(READS_THE_CHART)]
    assert offering == []


def test_no_chat_only_brief_still_says_it_will_pull_up_a_visit():
    saying = [(mrn, session["session_id"], segment["segment_id"])
              for mrn, session, segment in the_chat_only_segments()
              if AS_THE_CLAUSE_READS in str(segment.get("details") or "")]
    assert saying == []


def test_the_supplementary_offer_is_left_alone_on_purpose():
    """A supplementary tool is one the assistant may reach for, and the list is not derived."""
    counted = sum(1 for cohort in COHORTS for _, record in the_chat_only_patients(cohort)
                  for session in record.get("sessions") or ()
                  if set(session.get("supplementary_tools") or ()) & set(READS_THE_CHART))
    assert counted == SESSIONS_STILL_OFFERING_ONE_SUPPLEMENTARILY


def test_every_tool_the_pass_names_has_a_clause_the_briefs_use():
    for tool in READS_THE_CHART:
        assert tool in _TOOL_LAY


def test_the_census_is_what_it_was_measured_to_be():
    """The figures the docstring states, so a later reader can check them against the corpus."""
    assert SEGMENTS_DEMANDING_A_CHART_READ == 63
    assert PATIENTS_WHOSE_SEGMENTS_DEMAND_ONE == 44
    assert DEMANDS_DROPPED == 67
    assert DEMANDS_DROPPED >= SEGMENTS_DEMANDING_A_CHART_READ


def test_every_chat_only_segment_keeps_the_tools_that_read_the_patient():
    """A chat-only patient has a profile and a conversation history; it is the chart they lack."""
    counted = sum(1 for _, _, segment in the_chat_only_segments()
                  if {"get_user_data", "fetch_patient_profile"}
                  & set(segment.get("mandatory_tools") or ()))
    assert counted > 0


def _brief(*clauses):
    return ("Ada and the AI talk. Along the way, expect the assistant to need to: "
            + "; ".join(clauses) + ". The referral should land.")


def test_a_clause_is_dropped_once_and_then_refused():
    written = the_clause_dropped(
        _brief("record or update something on file", AS_THE_CLAUSE_READS,
               "record the triage decision it reaches"), AS_THE_CLAUSE_READS)
    assert written == _brief("record or update something on file",
                             "record the triage decision it reaches")
    with pytest.raises(ValueError, match="does not say"):
        the_clause_dropped(written, AS_THE_CLAUSE_READS)


def test_a_brief_with_no_such_sentence_is_refused():
    with pytest.raises(ValueError, match="does not say"):
        the_clause_dropped("Ada and the AI talk.", AS_THE_CLAUSE_READS)


def test_the_sentence_that_lists_the_tools_survives_the_drop():
    written = the_clause_dropped(_brief(AS_THE_CLAUSE_READS, "record the triage decision it reaches"),
                                 AS_THE_CLAUSE_READS)
    assert ALONG_THE_WAY.search(written) is not None


def test_a_segment_loses_the_tool_and_the_clause_together():
    segment = {"segment_id": "SEG-01",
               "mandatory_tools": ["update_user_data", "fetch_emr_visit", "retrieve_lab_result"],
               "details": _brief("record or update something on file", AS_THE_CLAUSE_READS,
                                 _TOOL_LAY["retrieve_lab_result"])}
    assert the_segment_settled(segment) == 2
    assert segment["mandatory_tools"] == ["update_user_data"]
    assert segment["details"] == _brief("record or update something on file")
    assert the_segment_settled(segment) == 0


def test_a_segment_demanding_nothing_of_the_chart_is_untouched():
    segment = {"segment_id": "SEG-01", "mandatory_tools": ["update_user_data"],
               "details": _brief("record or update something on file")}
    before = dict(segment)
    assert the_segment_settled(segment) == 0
    assert segment == before


def test_a_record_rebuilds_the_tool_list_of_the_session_it_changed():
    record = {"sessions": [
        {"session_id": "S-001", "segments": [{
            "segment_id": "SEG-01",
            "mandatory_tools": ["update_user_data", "fetch_emr_visit", "log_triage_outcome"],
            "details": _brief("record or update something on file", AS_THE_CLAUSE_READS,
                              "record the triage decision it reaches")}]},
        {"session_id": "S-002", "tool_list": ["get_user_data"], "segments": [{
            "segment_id": "SEG-01", "mandatory_tools": ["get_user_data"],
            "details": _brief("read back everything it has gleaned about the patient so far this"
                              " conversation")}]}]}
    assert the_record_settled(record) == {"segments": 1, "demands": 1}
    assert record["sessions"][0]["tool_list"] == ["update_user_data", "log_triage_outcome"]
    assert record["sessions"][1]["tool_list"] == ["get_user_data"]
    assert the_record_settled(record) == {"segments": 0, "demands": 0}


def test_a_later_session_is_offered_the_recall_the_first_one_cannot_have():
    """`rebuild_session_tool_list` offers recall to every session but a patient's earliest."""
    def session(session_id):
        return {"session_id": session_id, "segments": [{
            "segment_id": "SEG-01",
            "mandatory_tools": ["update_user_data", "fetch_emr_visit"],
            "details": _brief("record or update something on file", AS_THE_CLAUSE_READS)}]}

    record = {"sessions": [session("S-001"), session("S-002")]}
    the_record_settled(record)
    assert "recall_past_conversations" not in record["sessions"][0]["tool_list"]
    assert "recall_past_conversations" in record["sessions"][1]["tool_list"]
