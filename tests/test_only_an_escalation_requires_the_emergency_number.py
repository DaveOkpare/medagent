"""Only a conversation that escalates someone requires an emergency number.

Covers `let_only_an_escalation_require_the_emergency_number`: two hundred and ninety-two segments
could not be completed without looking up an emergency number while ending in routine care, and the
brief read that requirement back to whoever writes the conversation. The corpus's own eligibility
rule offers the tool to a session that triages someone, so it moved to the supplementary list where
another segment of the session does and left the namespace where none does.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.add_segment_details import as_the_tools_read
from sampling.let_only_an_escalation_require_the_emergency_number import (
    THE_EMERGENCY_NUMBER, the_brief_without_the_number, the_namespace_offering_the_number)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.supplementary_tools import OFFERED_IN_ORDER

THE_SEEDS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
             for name in ("session_seeds", "session_seeds_eval")}
AS_THE_NUMBER_IS_READ = "find the emergency number that applies where the patient actually is"
# The triage categories of a conversation that sends someone somewhere today.
AN_ESCALATION = ("urgent", "emergent")


def _the_segments():
    """Every segment of either cohort, with the session and patient that hold it."""
    for seeds in THE_SEEDS.values():
        for mrn, record in seeds.items():
            for position, session in enumerate(record.get("sessions") or []):
                for segment in session.get("segments") or []:
                    yield mrn, position, session, segment


def test_no_routine_segment_requires_an_emergency_number():
    required = [f"{mrn} {session['session_id']}/{segment['segment_id']}"
                for mrn, _, session, segment in _the_segments()
                if segment["triage_category"] == "routine"
                and THE_EMERGENCY_NUMBER in segment["mandatory_tools"]]
    assert not required


def test_every_segment_that_requires_it_escalates():
    for mrn, _, session, segment in _the_segments():
        if THE_EMERGENCY_NUMBER in segment["mandatory_tools"]:
            assert segment["triage_category"] in AN_ESCALATION, (
                f"{mrn} {session['session_id']}/{segment['segment_id']}")


def test_a_segment_requiring_it_still_reads_it_back():
    for mrn, _, session, segment in _the_segments():
        if THE_EMERGENCY_NUMBER in segment["mandatory_tools"]:
            assert AS_THE_NUMBER_IS_READ in str(segment.get("details") or ""), (
                f"{mrn} {session['session_id']}/{segment['segment_id']}")


def test_no_brief_states_a_tool_its_segment_does_not_require():
    for mrn, _, session, segment in _the_segments():
        if THE_EMERGENCY_NUMBER in segment["mandatory_tools"]:
            continue
        assert AS_THE_NUMBER_IS_READ not in str(segment.get("details") or ""), (
            f"{mrn} {session['session_id']}/{segment['segment_id']}")


def test_every_session_exposes_the_tools_its_segments_require():
    for mrn, position, session, _ in _the_segments():
        assert session["tool_list"] == rebuild_session_tool_list(session, position == 0), (
            f"{mrn} {session['session_id']}")


def test_no_session_both_requires_and_offers_the_number():
    for mrn, _, session, _ in _the_segments():
        offered = session.get("supplementary_tools") or []
        if THE_EMERGENCY_NUMBER in session["tool_list"]:
            assert THE_EMERGENCY_NUMBER not in offered, f"{mrn} {session['session_id']}"


def test_the_number_takes_its_registry_place_among_the_offered_tools():
    offered = ["verify_patient_identity", "fetch_dispatch_protocol", "save_reminder"]
    placed = the_namespace_offering_the_number(offered)
    assert placed == ["verify_patient_identity", "fetch_dispatch_protocol",
                      THE_EMERGENCY_NUMBER, "save_reminder"]
    assert [OFFERED_IN_ORDER.index(tool) for tool in placed] == sorted(
        OFFERED_IN_ORDER.index(tool) for tool in placed)


def test_offering_the_number_twice_changes_nothing():
    offered = ["verify_patient_identity", THE_EMERGENCY_NUMBER]
    assert the_namespace_offering_the_number(offered) == offered


def test_an_empty_namespace_still_takes_the_number():
    assert the_namespace_offering_the_number([]) == [THE_EMERGENCY_NUMBER]


def test_a_namespace_of_later_tools_takes_the_number_first():
    assert the_namespace_offering_the_number(["save_reminder"]) == [
        THE_EMERGENCY_NUMBER, "save_reminder"]


def test_a_brief_that_does_not_read_its_tools_back_is_refused():
    segment = {"segment_id": "SEG-01", "details": "Nothing about tools here.",
               "mandatory_tools": [THE_EMERGENCY_NUMBER, "update_user_data"]}
    with pytest.raises(ValueError, match="does not read its own tool list back"):
        the_brief_without_the_number(segment, ["update_user_data"])


def test_a_brief_keeps_the_tools_the_segment_still_requires():
    held = ["update_user_data", THE_EMERGENCY_NUMBER, "get_user_data"]
    left = ["update_user_data", "get_user_data"]
    segment = {"segment_id": "SEG-01", "mandatory_tools": held,
               "details": f"Along the way: {as_the_tools_read(held)}. And then the rest."}
    rewritten = the_brief_without_the_number(segment, left)
    assert as_the_tools_read(left) in rewritten
    assert AS_THE_NUMBER_IS_READ not in rewritten
    assert rewritten.endswith("And then the rest.")
