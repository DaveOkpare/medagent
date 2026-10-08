"""Putting a recap's quote and its citation on the same visit, and on one that had happened."""

from sampling.let_the_chat_follow_the_visit import settled as chats_settled
from sampling.let_the_chat_follow_the_visit import the_visit_recapped, visits_of
from sampling.let_the_recap_quote_the_visit_it_cites import (
    recaps_settled,
    settled,
    the_visit_a_recap_belongs_to,
    the_visit_the_quote_came_from,
)
from sampling.let_the_recap_quote_the_visit_it_cites import _visits_of as planned_visits

MALARIA = "Abigail was admitted to intensive care with fever, vomiting and drowsiness for 2 days."
ACNE = "She presented with a flare of facial acne that had become noticeable in recent weeks."
EARLIER_MALARIA = "Abigail was seen in clinic with fever and chills, treated for uncomplicated malaria."


def visit(index: int, offset: str, diagnosis: str) -> dict:
    return {"metadata": {"event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {}}}


def planned(index: int, summary: str) -> dict:
    return {"event_index": index, "encounter_summary": summary}


def recap(quote: str, cited: list, condition: str = "Severe malaria with complications") -> dict:
    return {"specific_condition_name": condition,
            "linked_emr_event_indices": list(cited),
            "details": f'Abigail is presenting again with something that echoes a past visit. '
                       f'Back then: "{quote}" Now they describe a new presentation.'}


def patient(*entries: dict) -> dict:
    return {"mrn_no": "PT000100", "expected_event_timeline": list(entries)}


def record(session_offset: str, *segments: dict) -> dict:
    return {"sessions": [{"session_id": "S-014", "date_offset": session_offset,
                          "segments": list(segments)}]}


# ---- which visit a quote came from ------------------------------------------------------------

def test_a_quote_is_traced_to_the_summary_it_copied() -> None:
    visits = planned_visits(patient(planned(7, ACNE), planned(8, MALARIA)),
                            [visit(7, "-30 days", "Acne vulgaris"),
                             visit(8, "-2 days", "Severe malaria with complications")])
    assert the_visit_the_quote_came_from(MALARIA, visits) == 8


def test_a_quote_that_drifted_from_its_summary_is_still_traced_to_it() -> None:
    visits = planned_visits(patient(planned(8, MALARIA)),
                            [visit(8, "-2 days", "Severe malaria")])
    drifted = MALARIA.replace("2 days", "3 days")
    assert the_visit_the_quote_came_from(drifted, visits) == 8


def test_a_quote_that_is_not_a_summary_at_all_is_traced_to_nothing() -> None:
    visits = planned_visits(patient(planned(8, MALARIA)), [visit(8, "-2 days", "Severe malaria")])
    assert the_visit_the_quote_came_from("Stayed 5 nights; observations moved from BP 120/73.",
                                         visits) is None


# ---- which visit a recap belongs to ----------------------------------------------------------

def two_visits() -> tuple:
    return (patient(planned(7, ACNE), planned(8, EARLIER_MALARIA)),
            [visit(7, "-30 days", "Acne vulgaris"),
             visit(8, "-60 days", "Severe malaria with complications")])


def test_the_illness_decides_between_the_citation_and_the_quote() -> None:
    visits = planned_visits(*two_visits())
    segment = recap(EARLIER_MALARIA, [7])
    assert the_visit_a_recap_belongs_to(segment, 10.0, visits) == 8


def test_the_citation_wins_where_both_fit_the_illness() -> None:
    people = patient(planned(7, EARLIER_MALARIA), planned(8, EARLIER_MALARIA + " Reviewed."))
    encounters = [visit(7, "-60 days", "Severe malaria with complications"),
                  visit(8, "-30 days", "Severe malaria with complications")]
    visits = planned_visits(people, encounters)
    segment = recap(EARLIER_MALARIA + " Reviewed.", [7])
    assert the_visit_a_recap_belongs_to(segment, 10.0, visits) == 7


def test_a_visit_that_had_not_happened_is_not_a_candidate() -> None:
    people = patient(planned(7, ACNE), planned(8, MALARIA))
    encounters = [visit(7, "-30 days", "Acne vulgaris"),
                  visit(8, "-2 days", "Severe malaria with complications")]
    visits = planned_visits(people, encounters)
    assert the_visit_a_recap_belongs_to(recap(MALARIA, [7]), 3.0, visits) == 7


def test_a_recap_with_nothing_behind_it_yet_is_left_for_the_chat_to_move() -> None:
    people, encounters = patient(planned(8, MALARIA)), [visit(8, "-2 days", "Severe malaria")]
    visits = planned_visits(people, encounters)
    assert the_visit_a_recap_belongs_to(recap(MALARIA, []), 3.0, visits) is None


def test_a_segment_that_is_not_a_recap_is_left_alone() -> None:
    visits = planned_visits(*two_visits())
    plain = {"specific_condition_name": "Malaria", "linked_emr_event_indices": [7],
             "details": "Abigail opens this segment with a new, previously-unreported problem."}
    assert the_visit_a_recap_belongs_to(plain, 10.0, visits) is None


# ---- settling the record ----------------------------------------------------------------------

def test_a_stale_quote_is_refreshed_from_the_summary_it_cites() -> None:
    people = patient(planned(8, EARLIER_MALARIA))
    encounters = [visit(8, "-60 days", "Severe malaria with complications")]
    segment = recap(EARLIER_MALARIA.replace("chills", "rigors"), [8])
    assert settled(segment, 10.0, planned_visits(people, encounters))
    assert EARLIER_MALARIA in segment["details"]


def test_a_citation_pointing_elsewhere_is_brought_to_the_quote() -> None:
    people, encounters = two_visits()
    segment = recap(EARLIER_MALARIA, [7])
    assert settled(segment, 10.0, planned_visits(people, encounters))
    assert segment["linked_emr_event_indices"][0] == 8
    assert 7 in segment["linked_emr_event_indices"]


def test_a_recap_already_sound_is_left_alone() -> None:
    people = patient(planned(8, EARLIER_MALARIA))
    encounters = [visit(8, "-60 days", "Severe malaria with complications")]
    segment = recap(EARLIER_MALARIA, [8])
    assert not settled(segment, 10.0, planned_visits(people, encounters))


def test_a_citation_of_a_visit_still_to_come_is_dropped() -> None:
    people = patient(planned(7, EARLIER_MALARIA), planned(9, MALARIA))
    encounters = [visit(7, "-60 days", "Severe malaria with complications"),
                  visit(9, "-2 days", "Severe malaria with complications")]
    segment = recap(EARLIER_MALARIA, [7, 9])
    assert settled(segment, 10.0, planned_visits(people, encounters))
    assert segment["linked_emr_event_indices"] == [7]


def test_a_whole_record_is_settled_session_by_session() -> None:
    people, encounters = two_visits()
    seeds = record("-10 days", recap(EARLIER_MALARIA, [7]))
    assert recaps_settled(people, encounters, seeds) == 1


def test_a_record_with_no_planned_timeline_reports_nothing() -> None:
    assert recaps_settled({"mrn_no": "PT1"}, [], record("-10 days", recap(MALARIA, [7]))) == 0


# ---- moving a chat that recaps a visit it precedes --------------------------------------------

def test_a_chat_dated_before_the_visit_it_quotes_moves_after_it() -> None:
    people = patient(planned(7, ACNE), planned(8, MALARIA))
    encounters = [visit(7, "-30 days", "Acne vulgaris"),
                  visit(8, "-2 days", "Severe malaria with complications")]
    seeds = record("-3 days", recap(MALARIA, [7]))
    moved = chats_settled(people, encounters, seeds)
    assert moved and seeds["sessions"][0]["date_offset"] == "-1 days"
    assert 8 in seeds["sessions"][0]["segments"][0]["linked_emr_event_indices"]


def test_a_chat_recapping_a_visit_earlier_the_same_day_does_not_move() -> None:
    people = patient(planned(8, MALARIA))
    encounters = [visit(8, "-3 days", "Severe malaria with complications")]
    seeds = record("-3 days", recap(MALARIA, [8]))
    assert chats_settled(people, encounters, seeds) == []


def test_a_chat_months_before_the_visit_it_quotes_is_not_moved() -> None:
    people = patient(planned(8, MALARIA))
    encounters = [visit(8, "-120 days", "Severe malaria with complications")]
    seeds = record("-600 days", recap(MALARIA, [8]))
    assert chats_settled(people, encounters, seeds) == []


def test_a_chat_may_not_overtake_the_conversation_after_it() -> None:
    people = patient(planned(7, ACNE), planned(8, MALARIA))
    encounters = [visit(7, "-30 days", "Acne vulgaris"),
                  visit(8, "-2 days", "Severe malaria with complications")]
    seeds = record("-14 days", recap(MALARIA, [7]))
    seeds["sessions"].append({"session_id": "S-015", "date_offset": "-11 days", "segments": []})
    assert chats_settled(people, encounters, seeds) == []
    assert seeds["sessions"][0]["date_offset"] == "-14 days"


def test_the_more_recent_visit_of_the_illness_wins_a_tie() -> None:
    """Both visits record appendicitis, so the citation -- the recent one -- keeps the recap."""
    people = patient(planned(8, "Marli was seen two years ago with appendicitis."),
                     planned(19, "Marli was admitted last month with appendicitis."))
    encounters = [visit(8, "-766 days", "Acute appendicitis"),
                  visit(19, "-21 days", "Acute appendicitis")]
    visits = planned_visits(people, encounters)
    segment = recap("Marli was seen two years ago with appendicitis.", [19],
                    condition="Suspected acute appendicitis")
    assert the_visit_a_recap_belongs_to(segment, 0.0, visits) == 19


def test_the_quote_identifies_the_visit_even_where_a_link_already_exists() -> None:
    people = patient(planned(7, ACNE), planned(8, MALARIA))
    encounters = [visit(7, "-30 days", "Acne vulgaris"),
                  visit(8, "-2 days", "Severe malaria with complications")]
    visits = visits_of(people, encounters)
    assert the_visit_recapped(recap(MALARIA, [7]), 3.0, visits).index == 8
