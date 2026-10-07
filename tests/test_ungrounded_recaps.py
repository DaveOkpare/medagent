"""Making a conversation that recalls a past visit cite one the record holds."""

from typing import Any, Dict, List

from sampling.settle_the_ungrounded_recaps import (
    is_ungrounded,
    settled,
    the_visit_for_the_illness,
    the_visit_it_quotes,
    _visits_of,
)

PATIENT = {"mrn_no": "PT1", "age": 44, "sex": "F", "weight_kg": 61.0, "height_cm": 160.0}
RECAP = 'Chantal is presenting again with something that echoes a past visit. Back then: "{quote}"'


def visit(index: int, offset: str, diagnosis: str, note: str = "Reviewed and discharged.") -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"subjective": note}}}


def segment(details: str, condition: str = "Pulmonary tuberculosis",
            cites: List[int] = ()) -> Dict[str, Any]:
    return {"segment_id": "SEG-01", "specific_condition_name": condition, "details": details,
            "linked_emr_event_indices": list(cites), "estimated_turns": 20,
            "mandatory_tools": [], "discussion_type": "General Health Question",
            "when": {"segment_position": 1}}


def record(*segments: Dict[str, Any], offset: str = "-1 month") -> Dict[str, Any]:
    return {"linguistic_profile": {}, "sessions": [
        {"session_id": "S-001", "date_offset": offset, "is_current": True,
         "segments": list(segments), "tool_list": [], "themes": [], "supplementary_tools": []}]}


A_NOTE = "Patient reported fever, night sweats and a cough productive of sputum for six weeks."


def test_a_recap_citing_a_visit_the_record_holds_is_left_alone() -> None:
    encounters = [visit(4, "-6 months", "Pulmonary tuberculosis")]
    assert not is_ungrounded(segment(RECAP.format(quote=A_NOTE), cites=[4]), {4})


def test_a_recap_citing_nothing_is_ungrounded() -> None:
    assert is_ungrounded(segment(RECAP.format(quote=A_NOTE)), {4})


def test_a_recap_citing_a_visit_that_does_not_exist_is_ungrounded() -> None:
    assert is_ungrounded(segment(RECAP.format(quote=A_NOTE), cites=[99]), {4})


def test_a_conversation_that_recalls_nothing_is_not_ungrounded() -> None:
    assert not is_ungrounded(segment("Asks what a sputum test involves."), {4})


def test_the_note_a_recap_quotes_identifies_the_visit() -> None:
    encounters = [visit(4, "-6 months", "Other", A_NOTE)]
    assert the_visit_it_quotes(segment(RECAP.format(quote=A_NOTE)), encounters, 30.0) == 4


def test_a_quote_no_note_contains_identifies_nothing() -> None:
    encounters = [visit(4, "-6 months", "Other", "Seen for a sprained ankle, no other complaints.")]
    assert the_visit_it_quotes(segment(RECAP.format(quote=A_NOTE)), encounters, 30.0) is None


def test_a_visit_after_the_conversation_is_never_the_one_quoted() -> None:
    encounters = [visit(4, "-3 days", "Other", A_NOTE)]
    assert the_visit_it_quotes(segment(RECAP.format(quote=A_NOTE)), encounters, 30.0) is None


def test_the_illness_identifies_the_visit_where_the_quote_does_not() -> None:
    visits = _visits_of([visit(4, "-6 months", "Pulmonary tuberculosis")])
    assert the_visit_for_the_illness(segment("x", "Pulmonary tuberculosis"), visits, 30.0) == 4


def test_an_illness_the_record_never_had_identifies_no_visit() -> None:
    visits = _visits_of([visit(4, "-6 months", "Severe pneumonia")])
    assert the_visit_for_the_illness(segment("x", "Gunshot wound"), visits, 30.0) is None


def test_an_ungrounded_recap_is_given_an_earlier_visit() -> None:
    seeds = record(segment(RECAP.format(quote=A_NOTE)))
    encounters = [visit(4, "-6 months", "Pulmonary tuberculosis", A_NOTE)]
    assert settled(dict(PATIENT), seeds, encounters)["recaps given their visit"] == 1
    assert seeds["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [4]


def test_a_recap_with_no_earlier_visit_at_all_goes() -> None:
    seeds = record(segment(RECAP.format(quote=A_NOTE)), segment("Asks about diet.", "Nutrition"))
    encounters = [visit(1, "-3 days", "Severe pneumonia")]
    assert settled(dict(PATIENT), seeds, encounters)["recaps removed"] == 1


def test_the_last_conversation_a_record_has_is_never_removed() -> None:
    """A record nobody is talking to is a shape nothing else in the corpus has."""
    seeds = record(segment(RECAP.format(quote=A_NOTE)))
    encounters = [visit(1, "-3 days", "Severe pneumonia")]
    assert settled(dict(PATIENT), seeds, encounters)["recaps removed"] == 0
    assert seeds["sessions"][0]["segments"]


def test_a_record_left_with_sessions_keeps_exactly_one_current() -> None:
    seeds = record(segment(RECAP.format(quote=A_NOTE)), segment("Asks about diet.", "Nutrition"))
    encounters = [visit(1, "-3 days", "Severe pneumonia")]
    settled(dict(PATIENT), seeds, encounters)
    assert sum(1 for session in seeds["sessions"] if session.get("is_current")) == 1
