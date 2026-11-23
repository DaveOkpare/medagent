"""What the assistant's toolset will and will not send or return.

A result past the cap is cut and says so, a session past its tool-call ceiling is refused, and no
model-supplied text can escape the path segment it was written into. Covers `clinical.tools`; the
sandbox is replaced by a recording fake, so nothing here makes a request.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.session_store import SessionStore
from clinical import tools


# ==========================================================================
# THE RESULT CAP
# ==========================================================================

def _listing(characters):
    """A result whose serialised form is exactly this many characters long."""
    return {"rows": "x" * (characters - len(json.dumps({"rows": ""})))}


def test_a_result_within_the_cap_is_returned_whole():
    result = _listing(tools.MAX_RESULT_CHARACTERS)
    assert len(json.dumps(result)) == tools.MAX_RESULT_CHARACTERS
    assert tools.with_cut_result(result) is result


def test_a_result_one_character_over_the_cap_is_cut():
    cut = tools.with_cut_result(_listing(tools.MAX_RESULT_CHARACTERS + 1))
    assert isinstance(cut, str) and "[TRUNCATED" in cut


def test_a_cut_result_keeps_its_first_characters_and_no_more_than_the_cap():
    result = _listing(tools.MAX_RESULT_CHARACTERS * 3)
    cut = tools.with_cut_result(result)
    assert cut.startswith(json.dumps(result)[:tools.MAX_RESULT_CHARACTERS])
    assert len(cut) < tools.MAX_RESULT_CHARACTERS + len(tools.TRUNCATION_MARKER)


def test_the_cut_says_how_much_was_lost_and_how_to_ask_for_less():
    cut = tools.with_cut_result(_listing(tools.MAX_RESULT_CHARACTERS * 3))
    assert f"{tools.MAX_RESULT_CHARACTERS * 3:,}" in cut
    assert all(name in cut for name in ("list_patient_visits", "fetch_emr_visit", "test_name"))


def test_a_long_string_result_is_cut_like_any_other():
    assert "[TRUNCATED" in tools.with_cut_result("y" * (tools.MAX_RESULT_CHARACTERS + 1))


def test_a_short_string_and_an_empty_result_are_left_alone():
    assert tools.with_cut_result("fine") == "fine" and tools.with_cut_result([]) == []


def test_a_result_that_cannot_be_serialised_is_left_for_the_tool_to_report():
    result = {"bad": object()}
    assert tools.with_cut_result(result) is result


def test_a_tool_in_the_toolset_returns_a_cut_result_to_the_model():
    oversized = tools._tool("big", "d", [], lambda _store: _listing(tools.MAX_RESULT_CHARACTERS * 2))
    assert "[TRUNCATED" in oversized(SessionStore(), "{}")


def test_the_largest_legitimate_per_visit_answer_is_well_within_the_cap():
    assert tools.MAX_RESULT_CHARACTERS > 3 * 18_501  # the largest encounter's records in the corpus


# ==========================================================================
# THE CALL CEILING
# ==========================================================================

@pytest.fixture
def three_calls_allowed(monkeypatch):
    monkeypatch.setattr(tools, "MAX_TOOL_CALLS_PER_SESSION", 3)


def _counting_tool():
    ran = []
    return ran, tools._tool("count", "d", [], lambda _store: ran.append(1) or {"ran": len(ran)})


def test_the_ceiling_allows_exactly_its_number_of_calls(three_calls_allowed):
    ran, tool = _counting_tool()
    store = SessionStore()
    answers = [json.loads(tool(store, "{}")) for _ in range(3)]
    assert len(ran) == 3 and all("refused" not in answer for answer in answers)


def test_the_call_past_the_ceiling_is_refused_and_never_runs(three_calls_allowed):
    ran, tool = _counting_tool()
    store = SessionStore()
    for _ in range(3):
        tool(store, "{}")
    refused = json.loads(tool(store, "{}"))
    assert refused["refused"] is True and len(ran) == 3


def test_the_refusal_tells_the_assistant_what_to_do_instead(three_calls_allowed):
    _, tool = _counting_tool()
    store = SessionStore(tool_calls_made=3)
    assert "already retrieved" in json.loads(tool(store, "{}"))["detail"]


def test_a_refused_call_is_not_counted_again(three_calls_allowed):
    _, tool = _counting_tool()
    store = SessionStore(tool_calls_made=3)
    tool(store, "{}")
    assert store.tool_calls_made == 3


def test_every_tool_in_the_session_draws_on_the_one_ceiling(three_calls_allowed):
    first, second = _counting_tool()[1], tools._tool("other", "d", [], lambda _store: "ok")
    store = SessionStore()
    first(store, "{}"), second(store, "{}"), first(store, "{}")
    assert json.loads(second(store, "{}"))["refused"] is True


def test_clearing_the_store_gives_the_session_its_calls_back(three_calls_allowed):
    _, tool = _counting_tool()
    store = SessionStore(tool_calls_made=3)
    store.clear()
    assert "refused" not in json.loads(tool(store, "{}"))


def test_the_ceiling_is_not_written_into_what_the_assistant_recorded():
    store = SessionStore(tool_calls_made=7)
    assert store.as_json() == {}


def test_the_ceiling_leaves_room_for_three_calls_a_turn_in_the_longest_session():
    assert tools.MAX_TOOL_CALLS_PER_SESSION >= 3 * 100


def test_every_tool_the_toolset_offers_is_rationed():
    assert all(hasattr(tool.handler, "__wrapped__") for tool in tools.CLINICAL_TOOLSET)


# ==========================================================================
# THE PATH
# ==========================================================================

HOSTILE = "PT000001/../../emr?name=x#frag y"


@pytest.mark.parametrize("written, sent", [
    ("PT000001", "PT000001"), ("a/b", "a%2Fb"), ("a b", "a%20b"), ("a?b", "a%3Fb"), ("a#b", "a%23b"),
    ("a%2Fb", "a%252Fb"),
    ("wound.jpg", "wound.jpg"), ("..hidden", "..hidden"), (12, "12"), ("", ""),
])
def test_a_path_segment_stays_one_segment(written, sent):
    assert tools._path_segment(written) == sent


class _Answer:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {"sessions": []}


@pytest.fixture
def sent_urls(monkeypatch):
    urls = []

    def get(url, **_):
        urls.append(url)
        return _Answer()

    monkeypatch.setattr(tools, "BASE_URL", "http://sandbox")
    monkeypatch.setattr(tools.requests, "get", get)
    return urls


PATIENT_TOOLS = [tools.fetch_patient_profile, tools.retrieve_lab_result, tools.retrieve_medication,
                 tools.check_allergy_history, tools.check_immunization_status, tools.list_patient_visits,
                 tools.stored_emr, tools.recall_past_conversations]


@pytest.mark.parametrize("tool", PATIENT_TOOLS, ids=lambda tool: tool.__name__)
def test_a_patient_id_cannot_leave_its_segment(tool, sent_urls):
    tool(patient_id=HOSTILE) if tool is tools.stored_emr else tool(None, patient_id=HOSTILE)
    url = sent_urls[0]
    assert url.startswith("http://sandbox/patients/PT000001%2F..%2F..%2Femr%3Fname%3Dx%23frag%20y")
    assert "?" not in url and "#" not in url and "/../" not in url


def test_a_patient_id_cannot_leave_its_segment_when_verified(sent_urls):
    tools.verify_patient_identity(None, patient_id=HOSTILE, verification_detail="Ada")
    assert sent_urls[0] == "http://sandbox/patients/PT000001%2F..%2F..%2Femr%3Fname%3Dx%23frag%20y/verify"


@pytest.mark.parametrize("dots", ["..", ".", "..."])
def test_a_dot_segment_is_refused_rather_than_resolved_into_another_endpoint(dots, sent_urls):
    with pytest.raises(ValueError, match="not a usable identifier"):
        tools.fetch_patient_profile(None, patient_id=dots)
    assert sent_urls == []


def test_a_dot_segment_reaches_the_model_as_an_error_it_can_read():
    answer = tools.CLINICAL_TOOLSET[1](SessionStore(), '{"patient_id": ".."}')
    assert answer.startswith("Error executing tool 'fetch_patient_profile': ValueError")


def test_an_attachment_id_cannot_leave_its_segment(sent_urls):
    tools.analyze_image(SessionStore(session_id="S-1"), patient_id="PT1", attachment_id="../../emr")
    assert sent_urls[0] == "http://sandbox/patients/PT1/attachments/..%2F..%2Femr/analysis"


def test_an_order_id_and_an_encounter_id_cannot_leave_their_segments(sent_urls):
    tools.get_lab_result(None, order_id="1/../../patients")
    tools.fetch_emr_visit(None, encounter_id="5/records")
    tools.fetch_encounter_records(None, encounter_id="5/../x")
    assert sent_urls == ["http://sandbox/lab-orders/1%2F..%2F..%2Fpatients",
                         "http://sandbox/encounters/5%2Frecords",
                         "http://sandbox/encounters/5%2F..%2Fx/records"]


def test_a_drug_name_cannot_leave_its_segment(sent_urls):
    tools.lookup_medication_formulary(None, drug_name="a/b")
    assert sent_urls[0] == "http://sandbox/formulary/a%2Fb"


def test_an_ordinary_patient_id_is_sent_as_written(sent_urls):
    tools.fetch_patient_profile(None, patient_id="PT000001")
    assert sent_urls[0] == "http://sandbox/patients/PT000001"
