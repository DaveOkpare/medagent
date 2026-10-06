"""Moving a conversation that recaps a visit it precedes."""

from typing import Any, Dict, List

from sampling.let_the_chat_follow_the_visit import settled, the_visit_recapped

ILLNESS = "Pulmonary tuberculosis"


def encounter(index: int, offset: str, diagnosis: str = ILLNESS) -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]}}


def segment(details: str, condition: str = ILLNESS) -> Dict[str, Any]:
    return {"segment_id": "G-1", "specific_condition_name": condition, "details": details}


def record(offset: str, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"sessions": [{"session_id": "S-01", "date_offset": offset, "segments": segments}]}


def test_a_chat_recapping_a_later_visit_is_moved_to_follow_it() -> None:
    seeds = record("-200 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    assert settled(seeds, [encounter(4, "-100 days")]) == [("S-01", 200.0, 99.0)]
    assert seeds["sessions"][0]["date_offset"] == "-99 days"


def test_the_moved_chat_is_made_to_cite_the_visit_it_recaps() -> None:
    seeds = record("-200 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    settled(seeds, [encounter(4, "-100 days")])
    assert seeds["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [4]


def test_a_chat_that_already_follows_its_visit_is_left_where_it_is() -> None:
    seeds = record("-50 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    assert settled(seeds, [encounter(4, "-100 days")]) == []
    assert seeds["sessions"][0]["date_offset"] == "-50 days"


def test_a_chat_recapping_nothing_is_left_alone() -> None:
    seeds = record("-200 days", [segment("Asks what a sputum test involves.")])
    assert settled(seeds, [encounter(4, "-100 days")]) == []


def test_a_chat_that_already_cites_a_visit_is_left_alone() -> None:
    carries = segment("Presenting again after the clinic. Back then: sputum positive.")
    carries["linked_emr_event_indices"] = [4]
    assert settled(record("-200 days", [carries]), [encounter(4, "-100 days")]) == []


def test_a_recap_of_another_illness_entirely_matches_no_visit() -> None:
    asked = segment("Presenting again after the clinic. Back then: it was sore.",
                    "Plantar fasciitis of the left heel")
    assert the_visit_recapped(asked, 200.0, [(100.0, {"pulmonary", "tuberculosis"}, 4)]) is None


def test_a_recap_naming_no_illness_matches_no_visit() -> None:
    assert the_visit_recapped(segment("Presenting again.", ""), 200.0,
                              [(100.0, {"pulmonary", "tuberculosis"}, 4)]) is None


def test_the_chat_is_moved_just_past_the_first_visit_of_that_illness() -> None:
    """The smallest move that makes the recap possible, and it cites what it is then recapping."""
    seeds = record("-300 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    assert settled(seeds, [encounter(4, "-200 days"), encounter(7, "-100 days")]) == [("S-01", 300.0, 199.0)]
    assert seeds["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [4]


def test_a_record_with_no_visits_moves_nothing() -> None:
    seeds = record("-200 days", [segment("Presenting again. Back then: sputum positive.")])
    assert settled(seeds, []) == []


def test_a_chat_with_no_parseable_date_is_passed_over() -> None:
    seeds = record("", [segment("Presenting again. Back then: sputum positive.")])
    assert settled(seeds, [encounter(4, "-100 days")]) == []
