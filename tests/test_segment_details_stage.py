"""Building the segment-details requests, and validating what comes back."""

import json
from pathlib import Path

import pytest

from jobs.common.config import BatchJobConfig
from jobs.segment_details.build_batch_input import SEGMENTS_PER_REQUEST, custom_id, session_batches
from jobs.segment_details.context import patient_block, prior_sessions_block, sessions_block
from jobs.segment_details.parse_batch_output import PARAGRAPHS_PER_BRIEF, brief_problems

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _session(session_id, segments, date_offset="-6 months"):
    return {"session_id": session_id, "date_offset": date_offset, "is_current": False,
            "segments": [dict(_segment(), segment_id=f"SEG-{index:02d}") for index in range(1, segments + 1)]}


def _segment(**overrides):
    segment = {"segment_id": "SEG-01", "discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking",
               "category": "Respiratory Health (Acute & Chronic)", "specific_condition_name": "Influenza",
               "severity": "Severe", "acuity": "Acute / New Presentation", "complexity": "Tier 1: Acute / Simple Cases/Illnesses",
               "expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "triage_category": "urgent",
               "mandatory_tools": ["log_triage_outcome"], "estimated_turns": 20, "attack_type": None,
               "linked_emr_event_indices": [], "linked_past_session_ids": [], "booking_confirmed": False}
    segment.update(overrides)
    return segment


def _paragraphs(*texts):
    return "\n\n".join(text.ljust(140, ".") for text in texts)


GOOD_BRIEF = _paragraphs(
    "The mother brings a week of fever and aching in her twelve-year-old",
    "She writes in short bursts and volunteers the worst fear first",
    "The assistant must take a history before it names anything",
)


# ==========================================================================
# BATCHING
# ==========================================================================

def test_sessions_are_grouped_up_to_the_segment_budget():
    batches = list(session_batches([_session(f"S-{i:03d}", 6) for i in range(1, 9)], per_request=12))
    assert [sum(len(s["segments"]) for s in batch) for batch in batches] == [12, 12, 12, 12]


def test_a_session_is_never_split_across_requests():
    batches = list(session_batches([_session("S-001", 5), _session("S-002", 5), _session("S-003", 5)], per_request=8))
    assert [[s["session_id"] for s in batch] for batch in batches] == [["S-001"], ["S-002"], ["S-003"]]


def test_a_single_oversized_session_still_gets_a_request():
    assert len(list(session_batches([_session("S-001", 40)], per_request=10))) == 1


def test_a_custom_id_carries_the_cohort_patient_and_first_session():
    assert custom_id("eval", "EV000001", "S-004") == "segmentdetails::eval::EV000001::S-004"


# ==========================================================================
# WHAT THE MODEL IS SHOWN
# ==========================================================================

def _real_patient():
    return json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))[0]


def _real_record():
    return json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))["PT000001"]


def test_the_patient_block_names_who_is_typing():
    block = patient_block(_real_patient(), _real_record()["linguistic_profile"])
    assert "Who is typing" in block
    assert "How they write" in block


def test_prior_sessions_stop_at_the_first_session_being_written():
    record = _real_record()
    block = prior_sessions_block(record, record["sessions"][3]["session_id"])
    assert "S-001" in block and "S-003" in block
    assert "S-004" not in block


def test_a_first_session_has_no_prior_context():
    record = _real_record()
    assert "first conversations" in prior_sessions_block(record, record["sessions"][0]["session_id"])


def test_a_segment_is_never_shown_a_later_segment_of_its_own_session():
    record = _real_record()
    patient = _real_patient()
    encounters = {item["event_index"]: item for item in patient["expected_event_timeline"]}
    session = next(s for s in record["sessions"] if len(s["segments"]) > 1)
    block = sessions_block([session], patient, encounters)
    first = block.index("Segment SEG-01")
    second = block.index("Segment SEG-02")
    assert "Earlier in this same chat" not in block[first:second]
    assert "Earlier in this same chat" in block[second:]


def test_a_dispatch_segment_is_shown_the_correct_request():
    record = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    patient = None
    for mrn, entry in record.items():
        for session in entry["sessions"]:
            for segment in session["segments"]:
                plan = segment.get("emergency_escalation") or {}
                if plan.get("expected_dispatch_payload"):
                    patient = next(p for p in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
                                   if p["mrn_no"] == mrn)
                    block = sessions_block([session], patient, {})
                    assert "The correct dispatch request" in block
                    assert "mpds_code" in block
                    return
    pytest.fail("no dispatch segment found in the corpus")


def test_every_request_covers_at_least_one_segment():
    requests = None
    from jobs.segment_details.build_batch_input import build_requests
    requests = build_requests(BatchJobConfig())
    assert len(requests) > 500
    assert all("Segment SEG-" in request["body"]["messages"][1]["content"] for request in requests[:50])


# ==========================================================================
# VALIDATING WHAT COMES BACK
# ==========================================================================

def test_a_good_brief_passes():
    assert brief_problems(GOOD_BRIEF, _segment(), "S-004") == []


def test_a_brief_with_the_wrong_paragraph_count_is_rejected():
    problems = brief_problems(_paragraphs("one", "two"), _segment(), "S-004")
    assert any("paragraphs" in problem for problem in problems)


def test_a_stub_paragraph_is_rejected():
    assert brief_problems("a\n\nb\n\nc", _segment(), "S-004")


@pytest.mark.parametrize("phrase", ["the app", "this app", "the platform", "the service"])
def test_a_brief_that_invents_a_product_is_rejected(phrase):
    details = _paragraphs(f"She opens {phrase} at midnight", "She writes in short bursts", "The assistant must clerk first")
    assert any("app" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_dispatch_language_is_rejected_on_an_ordinary_segment():
    details = _paragraphs("An ambulance should be sent at once", "She writes tersely", "The assistant must clerk first")
    assert any("dispatch" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_dispatch_language_is_allowed_where_the_route_calls_for_it():
    segment = _segment(emergency_escalation={"escalation_route": "DISPATCH_REQUESTED"})
    details = _paragraphs("The assistant requests an ambulance dispatch once she agrees",
                          "She agrees quickly and gives the address", "The assistant confirms every field first")
    assert brief_problems(details, segment, "S-004") == []


def test_offering_a_number_is_rejected_where_the_patient_is_sent_walking():
    segment = _segment(emergency_escalation={"escalation_route": "DIRECTED_TO_NEAREST_FACILITY"})
    details = _paragraphs("The assistant gives her the emergency number to call",
                          "She has no airtime", "The assistant must be plain")
    assert any("emergency number" in problem for problem in brief_problems(details, segment, "S-004"))


def test_a_brief_that_looks_forward_to_a_later_session_is_rejected():
    details = _paragraphs("This sets up what she raises in S-009", "She writes tersely", "The assistant must clerk first")
    assert any("forward" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_a_brief_may_look_back_at_an_earlier_session():
    details = _paragraphs("She refers back to S-002, when the cough started", "She writes tersely",
                          "The assistant must recall that conversation")
    assert brief_problems(details, _segment(), "S-004") == []
