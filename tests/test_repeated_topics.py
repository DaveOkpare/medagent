"""Giving each conversation about one visit a different question to ask of it."""

from collections import Counter

from data.presentation_axes import FACETS, facet_of
from sampling.vary_repeated_topics import repeated_topics, vary_topics, with_facet


def test_the_facet_is_written_into_the_brief():
    settled = with_facet("A walkthrough of the visit.", "what the tablets are for")
    assert settled == "A walkthrough of the visit. This conversation's angle on that visit is " \
                      "what the tablets are for."


def test_running_again_does_not_leave_two_facets():
    once = with_facet("A walkthrough.", "what the tablets are for")
    twice = with_facet(once, "why it is no better")
    assert twice.count("This conversation's angle") == 1
    assert "why it is no better" in twice


def test_consecutive_conversations_move_through_the_condition():
    chosen = [facet_of(position, "PT1", "4") for position in range(len(FACETS))]
    assert len(set(chosen)) == len(FACETS)


def test_the_run_starts_in_the_same_place_every_time():
    assert facet_of(0, "PT1", "4") == facet_of(0, "PT1", "4")


def test_two_visits_do_not_start_at_the_same_facet():
    starts = {facet_of(0, "PT1", str(index)) for index in range(1, 20)}
    assert len(starts) > 1


def _seed(*links: list[int]) -> dict:
    return {"sessions": [{"session_id": f"S-{number:03d}", "date_offset": f"-{number} months",
                          "segments": [{"segment_id": "SEG-01", "linked_emr_event_indices": linked,
                                        "details": f"Brief {number}."}]}
                         for number, linked in enumerate(links, start=1)]}


def test_a_visit_cited_once_is_left_alone():
    seed = _seed([4])
    assert vary_topics("PT1", seed, Counter()) == 0
    assert seed["sessions"][0]["segments"][0]["details"] == "Brief 1."


def test_a_visit_cited_twice_gives_each_conversation_its_own_angle():
    seed = _seed([4], [4])
    assert vary_topics("PT1", seed, Counter()) == 2
    angles = [segment["details"] for session in seed["sessions"] for segment in session["segments"]]
    assert angles[0] != angles[1]


def test_the_conversations_are_ordered_by_when_they_happened():
    seed = _seed([4], [4], [4])
    ordered = repeated_topics(seed)[4]
    assert [segment["details"] for segment in ordered] == ["Brief 3.", "Brief 2.", "Brief 1."]
