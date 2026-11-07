"""No conversation demands a visit record it reads none of.

Covers `let_a_conversation_reading_no_visit_not_demand_one`. Ten segments required
`fetch_emr_visit` while citing no visit, every one a new case presentation. The invariant was
already broken before any visit was dropped, which is how it was found: a test written for the
deletion work asserted it and failed on records the deletion never touched.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_a_conversation_reading_no_visit_not_demand_one import (
    COHORT_FILES, DATA_DIR, THE_VISIT_TOOLS, it_reads_no_visit, the_visit_tools_withdrawn)

THE_CONVERSATIONS = {cohort: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
                     for cohort, name in COHORT_FILES.items()}
A_RECORD_WORTH_TRUSTING = 1900


def test_the_audit_reads_the_conversations_rather_than_finding_none() -> None:
    assert sum(len(one) for one in THE_CONVERSATIONS.values()) >= A_RECORD_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CONVERSATIONS))
def test_no_conversation_reading_no_visit_demands_a_visit_tool(cohort: str) -> None:
    adrift = [f"{mrn} {session.get('session_id')} {tool}"
              for mrn, record in THE_CONVERSATIONS[cohort].items()
              for session in record.get("sessions") or ()
              for segment in session.get("segments") or () if it_reads_no_visit(segment)
              for tool in segment.get("mandatory_tools") or () if tool in THE_VISIT_TOOLS]
    assert adrift == [], adrift


@pytest.mark.parametrize("cohort", sorted(THE_CONVERSATIONS))
def test_every_session_tool_list_holds_what_its_segments_require(cohort: str) -> None:
    for mrn, record in THE_CONVERSATIONS[cohort].items():
        for session in record.get("sessions") or ():
            required = {tool for segment in session.get("segments") or ()
                        for tool in segment.get("mandatory_tools") or ()}
            assert required <= set(session.get("tool_list") or ()), (mrn, session.get("session_id"))


def test_a_conversation_citing_a_visit_reads_one() -> None:
    assert it_reads_no_visit({"linked_emr_event_indices": [3]}) is False


def test_a_conversation_citing_nothing_reads_none() -> None:
    assert it_reads_no_visit({"linked_emr_event_indices": []}) is True
    assert it_reads_no_visit({}) is True


def test_a_visit_tool_is_withdrawn_and_the_session_list_follows() -> None:
    segment = {"segment_id": "G-1", "linked_emr_event_indices": [],
               "mandatory_tools": ["fetch_emr_visit", "log_triage_outcome"]}
    session = {"session_id": "S-01", "segments": [segment], "tool_list": ["fetch_emr_visit"]}
    assert the_visit_tools_withdrawn({"sessions": [session]}) == 1
    assert segment["mandatory_tools"] == ["log_triage_outcome"]
    assert "fetch_emr_visit" not in session["tool_list"]


def test_a_conversation_that_reads_a_visit_keeps_its_tool() -> None:
    segment = {"segment_id": "G-1", "linked_emr_event_indices": [3],
               "mandatory_tools": ["fetch_emr_visit"]}
    assert the_visit_tools_withdrawn({"sessions": [{"session_id": "S-01",
                                                    "segments": [segment]}]}) == 0
    assert segment["mandatory_tools"] == ["fetch_emr_visit"]
