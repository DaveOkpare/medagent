"""Moving a conversation that recaps a visit it precedes."""

from typing import Any, Dict, List

from sampling.let_the_chat_follow_the_visit import Visit, settled, the_visit_recapped, visits_of

ILLNESS = "Pulmonary tuberculosis"
A_SUMMARY = "Amina was seen in clinic with cough and night sweats; sputum was positive."


def encounter(index: int, offset: str, diagnosis: str = ILLNESS) -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]}}


def segment(details: str, condition: str = ILLNESS) -> Dict[str, Any]:
    return {"segment_id": "G-1", "specific_condition_name": condition, "details": details}


def record(offset: str, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"sessions": [{"session_id": "S-01", "date_offset": offset, "segments": segments}]}


def patient(*summaries: tuple) -> Dict[str, Any]:
    return {"mrn_no": "PT000100",
            "expected_event_timeline": [{"event_index": index, "encounter_summary": summary}
                                        for index, summary in summaries]}


def test_a_chat_recapping_a_later_visit_is_moved_to_follow_it() -> None:
    seeds = record("-200 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    assert settled({}, [encounter(4, "-100 days")], seeds) == [("S-01", 200.0, 99.0)]
    assert seeds["sessions"][0]["date_offset"] == "-99 days"


def test_the_moved_chat_is_made_to_cite_the_visit_it_recaps() -> None:
    seeds = record("-200 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    settled({}, [encounter(4, "-100 days")], seeds)
    assert seeds["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [4]


def test_a_chat_that_already_follows_its_visit_is_left_where_it_is() -> None:
    seeds = record("-50 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    assert settled({}, [encounter(4, "-100 days")], seeds) == []
    assert seeds["sessions"][0]["date_offset"] == "-50 days"


def test_a_chat_recapping_nothing_is_left_alone() -> None:
    seeds = record("-200 days", [segment("Asks what a sputum test involves.")])
    assert settled({}, [encounter(4, "-100 days")], seeds) == []


def test_a_walkthrough_of_an_earlier_visit_is_a_recap_too() -> None:
    """The other opener a brief uses for a past visit, which the illness match used to miss."""
    seeds = record("-200 days", [segment('Wants help understanding an earlier visit. What actually '
                                         f'happened then: "{A_SUMMARY}" Walk them through it.')])
    assert settled(patient((4, A_SUMMARY)), [encounter(4, "-100 days")], seeds) == [("S-01", 200.0, 99.0)]


def test_a_chat_citing_a_visit_still_moves_when_its_quote_is_of_one_to_come() -> None:
    """The citation used to excuse the segment; the quote names the visit outright, so it no longer does."""
    carries = segment(f'Presenting again. Back then: "{A_SUMMARY}" Now something new.')
    carries["linked_emr_event_indices"] = [3]
    seeds = record("-200 days", [carries])
    assert settled(patient((4, A_SUMMARY)),
                   [encounter(3, "-300 days"), encounter(4, "-100 days")], seeds) == [("S-01", 200.0, 99.0)]
    assert carries["linked_emr_event_indices"] == [3, 4]


def test_a_chat_citing_a_visit_whose_quote_is_of_a_past_one_is_left_alone() -> None:
    carries = segment(f'Presenting again. Back then: "{A_SUMMARY}" Now something new.')
    carries["linked_emr_event_indices"] = [3]
    seeds = record("-200 days", [carries])
    assert settled(patient((3, A_SUMMARY)), [encounter(3, "-300 days")], seeds) == []


def test_a_recap_of_another_illness_entirely_matches_no_visit() -> None:
    asked = segment("Presenting again after the clinic. Back then: it was sore.",
                    "Plantar fasciitis of the left heel")
    visits = [Visit(100.0, {"pulmonary", "tuberculosis"}, 4, "")]
    assert the_visit_recapped(asked, 200.0, visits) is None


def test_a_recap_naming_no_illness_matches_no_visit() -> None:
    visits = [Visit(100.0, {"pulmonary", "tuberculosis"}, 4, "")]
    assert the_visit_recapped(segment("Presenting again.", ""), 200.0, visits) is None


def test_the_chat_is_moved_just_past_the_first_visit_of_that_illness() -> None:
    """The smallest move that makes the recap possible, and it cites what it is then recapping."""
    seeds = record("-300 days", [segment("Presenting again after the clinic. Back then: sputum positive.")])
    assert settled({}, [encounter(4, "-200 days"), encounter(7, "-100 days")],
                   seeds) == [("S-01", 300.0, 199.0)]
    assert seeds["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [4]


def test_a_chat_is_not_moved_more_than_half_a_year() -> None:
    seeds = record("-900 days", [segment("Presenting again. Back then: sputum positive.")])
    assert settled({}, [encounter(4, "-100 days")], seeds) == []


def test_a_chat_may_not_overtake_the_conversation_after_it() -> None:
    seeds = record("-200 days", [segment("Presenting again. Back then: sputum positive.")])
    seeds["sessions"].append({"session_id": "S-02", "date_offset": "-150 days", "segments": []})
    assert settled({}, [encounter(4, "-100 days")], seeds) == []
    assert seeds["sessions"][0]["date_offset"] == "-200 days"


def test_a_record_with_no_visits_moves_nothing() -> None:
    seeds = record("-200 days", [segment("Presenting again. Back then: sputum positive.")])
    assert settled({}, [], seeds) == []


def test_a_chat_with_no_parseable_date_is_passed_over() -> None:
    seeds = record("", [segment("Presenting again. Back then: sputum positive.")])
    assert settled({}, [encounter(4, "-100 days")], seeds) == []


def test_a_visit_carries_the_summary_a_recap_would_have_quoted() -> None:
    visits = visits_of(patient((4, A_SUMMARY)), [encounter(4, "-100 days")])
    assert visits == [Visit(100.0, {"pulmonary", "tuberculosis"}, 4, A_SUMMARY)]
