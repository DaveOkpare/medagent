"""Pointing a conversation's links at the visits it is actually about."""

from typing import Any, Dict, List

import pytest

from data.corpus_files import read
from sampling.let_the_link_point_at_the_right_visit import (
    A_NEW_PRESENTATION,
    it_is_a_visit_for,
    it_reads_one_visit,
    it_records_the_illness,
    reaches_back_for_the_last_time,
    A_VISIT_IS_CITED_BY_AT_MOST,
    as_a_new_presentation,
    how_many_segments_cite_each_visit,
    past_sessions_that_are_earlier,
    settled,
    stands_on_its_own,
    the_nearest_fitting,
    the_nearest_sharing_its_words,
    citing_as_it_did,
    themes_following_its_segments,
    visits_of,
    what_each_segment_cites,
    with_room_to_answer,
)
from sampling.what_a_chat_topic_is_coded_as import learned_from

A_PRESENTATION = "New Presentation Contextually Grounded in a Past EMR Visit/Admission"
A_WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"


def visit(index: int, months: float, *coded: tuple) -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": f"-{months:g} months",
                         "diagnoses": [{"name": name, "icd10_code": code} for name, code in coded]}}


def segment(topic: str, *linked: int, kind: str = A_PRESENTATION, **fields: Any) -> Dict[str, Any]:
    held = {"segment_id": "SEG-01", "specific_condition_name": topic, "discussion_type": kind,
            "linked_emr_event_indices": list(linked), "linked_past_session_ids": [],
            "details": "Amara is presenting again with something that echoes a past visit. "
                       "Persona guardrails for this segment: Amara is Cooperative."}
    held.update(fields)
    return held


def session(name: str, months: float, *segments: Dict[str, Any]) -> Dict[str, Any]:
    return {"session_id": name, "date_offset": f"-{months:g} months",
            "themes": [str(s.get("discussion_type")) for s in segments],
            "segments": list(segments)}


def record(*sessions: Dict[str, Any]) -> Dict[str, Any]:
    return {"sessions": list(sessions)}


TYPHOID = learned_from([({"PT0": {"sessions": [{"segments": [
    {"specific_condition_name": "Typhoid fever", "linked_emr_event_indices": [i]}
    for i in range(1, 7)]}]}},
    {"PT0": [visit(i, 60 - i, ("Typhoid fever", "A01.0")) for i in range(1, 7)]})])


# ---- reading the record --------------------------------------------------------------------------


def test_a_visit_with_no_date_is_not_one_links_can_be_judged_against() -> None:
    assert visits_of([{"metadata": {"event_index": 1, "date_offset": ""}}]) == {}


def test_the_nearest_fitting_visit_is_the_most_recent_one() -> None:
    held = visits_of([visit(1, 40, ("Typhoid fever", "A01.0")),
                      visit(2, 3, ("Enteric fever", "A01.4"))])
    assert the_nearest_fitting("Typhoid fever", held, TYPHOID) == 2


def test_a_record_with_no_fitting_visit_offers_none() -> None:
    held = visits_of([visit(1, 3, ("Acute Conjunctivitis", "H10.9"))])
    assert the_nearest_fitting("Typhoid fever", held, TYPHOID) is None


def test_a_visit_naming_the_problem_is_found_when_the_codes_do_not() -> None:
    held = visits_of([visit(1, 3, ("Typhoid fever, unusual coding", "R50.9"))])
    assert the_nearest_sharing_its_words("Typhoid fever", held) == 1


def test_a_visit_already_answering_for_as_many_as_it_can_has_no_room() -> None:
    held = visits_of([visit(1, 3, ("Typhoid fever", "A01.0"))])
    busy = record(session("S-001", 1, *[segment("Typhoid fever", 1)
                                        for _ in range(A_VISIT_IS_CITED_BY_AT_MOST)]))
    assert with_room_to_answer(held, busy) == {}


def test_citations_are_counted_once_per_segment_however_many_links_it_holds() -> None:
    held = record(session("S-001", 1, segment("Typhoid fever", 1, 2)))
    assert how_many_segments_cite_each_visit(held) == {1: 1, 2: 1}


# ---- the corrections -----------------------------------------------------------------------------


def test_a_link_nowhere_near_the_topic_is_pointed_at_a_fitting_visit() -> None:
    visits = [visit(1, 3, ("Acute Conjunctivitis", "H10.9")),
              visit(2, 4, ("Typhoid fever", "A01.0"))]
    held = record(session("S-001", 1, segment("Typhoid fever", 1)))
    took = settled(held, visits, TYPHOID)
    assert took["pointed elsewhere"] == 1
    assert held["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [2]


def test_a_link_nowhere_near_and_nothing_fitting_leaves_the_segment_alone() -> None:
    visits = [visit(1, 3, ("Acute Conjunctivitis", "H10.9"))]
    held = record(session("S-001", 1, segment("Typhoid fever", 1)))
    took = settled(held, visits, TYPHOID)
    assert took["left standing alone"] == 1
    settled_segment = held["sessions"][0]["segments"][0]
    assert settled_segment["linked_emr_event_indices"] == []
    assert settled_segment["discussion_type"] == A_NEW_PRESENTATION


def test_a_visit_recording_the_illness_is_never_nowhere_near_it() -> None:
    """The codes read an acute pyelonephritis as a different illness from a urinary infection."""
    coded = visit(1, 5, ("Acute pyelonephritis", "N10"))
    coded["metadata"]["linked_condition"] = "Urinary Tract Infection"
    assert it_records_the_illness("Urinary Tract Infection", coded)


def test_a_visit_merely_mentioning_the_illness_is_not_a_visit_for_it() -> None:
    """Every visit on a multimorbid record lists the patient's other problems."""
    sepsis = visit(1, 11, ("Sepsis due to opportunistic infection", "A41.9"),
                   ("Acute kidney injury, unspecified", "N17.9"))
    sepsis["metadata"]["linked_condition"] = "HIV/AIDS (on Antiretroviral Therapy)"
    assert it_records_the_illness("Chronic Kidney Disease", sepsis)
    assert not it_is_a_visit_for("Chronic Kidney Disease", sepsis)


def test_a_visit_filed_under_nothing_is_read_by_what_it_coded() -> None:
    assert it_is_a_visit_for("Typhoid fever", visit(1, 4, ("Typhoid fever", "A01.0")))


def test_only_a_presentation_reaches_back_for_the_last_time() -> None:
    assert reaches_back_for_the_last_time(segment("Typhoid fever", 1))
    assert not reaches_back_for_the_last_time(segment("Typhoid fever", 1, kind=A_WALKTHROUGH))


def test_the_two_kinds_that_exist_to_read_one_visit_are_known() -> None:
    assert it_reads_one_visit(segment("Typhoid fever", 1, kind=A_WALKTHROUGH))
    assert not it_reads_one_visit(segment("Typhoid fever", 1))


def test_a_walkthrough_with_nothing_fitting_keeps_the_visit_it_walks_through() -> None:
    """Taking its citation away would leave the conversation with no subject at all."""
    visits = [visit(1, 3, ("Acute Conjunctivitis", "H10.9"))]
    held = record(session("S-001", 1, segment("Typhoid fever", 1, kind=A_WALKTHROUGH)))
    took = settled(held, visits, TYPHOID)
    assert took["left standing alone"] == 0
    kept = held["sessions"][0]["segments"][0]
    assert kept["linked_emr_event_indices"] == [1]
    assert kept["discussion_type"] == A_WALKTHROUGH


def test_a_walkthroughs_stale_citation_is_the_question_rather_than_the_background() -> None:
    visits = [visit(1, 40, ("Typhoid fever", "A01.0")),
              visit(2, 4, ("Enteric fever", "A01.4"))]
    held = record(session("S-001", 1, segment("Typhoid fever", 1, kind=A_WALKTHROUGH)))
    assert settled(held, visits, TYPHOID)["brought forward"] == 0
    assert held["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [1]


def test_a_stale_citation_is_not_moved_onto_a_visit_that_only_mentions_the_illness() -> None:
    nearer = visit(2, 4, ("Enteric fever", "A01.4"))
    nearer["metadata"]["linked_condition"] = "Chronic Kidney Disease"
    visits = [visit(1, 40, ("Typhoid fever", "A01.0")), nearer]
    held = record(session("S-001", 1, segment("Typhoid fever", 1)))
    assert settled(held, visits, TYPHOID)["brought forward"] == 0
    assert held["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [1]


def test_a_dispatch_keeps_a_link_it_would_otherwise_have_lost() -> None:
    """A dispatch citing nothing beside a visit that records its problem is the worse thing to
    say, so the link this pass mistrusts stays."""
    visits = [visit(1, 0.2, ("Typhoid fever with perforation", "A01.0"))]
    held = record(session("S-001", 0, segment("Typhoid fever", 1, severity="Life Threatening",
                                              expected_outcome="EMERGENCY_DISPATCH")))
    settled(held, visits, TYPHOID)
    assert held["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [1]


def test_a_presentation_reaching_past_the_last_time_is_brought_forward() -> None:
    visits = [visit(1, 40, ("Typhoid fever", "A01.0")),
              visit(2, 4, ("Enteric fever", "A01.4"))]
    held = record(session("S-001", 1, segment("Typhoid fever", 1)))
    took = settled(held, visits, TYPHOID)
    assert took["brought forward"] == 1
    assert held["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [2]


def test_a_citation_inside_the_year_is_left_where_it_is() -> None:
    visits = [visit(1, 6, ("Typhoid fever", "A01.0")),
              visit(2, 4, ("Enteric fever", "A01.4"))]
    held = record(session("S-001", 1, segment("Typhoid fever", 1)))
    assert settled(held, visits, TYPHOID)["brought forward"] == 0


def test_a_visit_answering_for_one_question_over_and_over_is_spread() -> None:
    visits = [visit(1, 5, ("Typhoid fever", "A01.0")),
              visit(2, 4, ("Enteric fever", "A01.4"))]
    held = record(session("S-001", 3, segment("Typhoid fever", 1)),
                  session("S-002", 2, segment("Typhoid fever", 1)),
                  session("S-003", 1, segment("Typhoid fever", 1)))
    assert settled(held, visits, TYPHOID)["spread off one visit"] == 1
    assert held["sessions"][2]["segments"][0]["linked_emr_event_indices"] == [2]


def test_a_visit_cited_for_different_reasons_keeps_every_citation() -> None:
    """A patient asking about neuropathy today and the drug that caused it tomorrow is right to
    cite the one visit twice."""
    visits = [visit(1, 5, ("Typhoid fever", "A01.0")),
              visit(2, 4, ("Enteric fever", "A01.4"))]
    held = record(session("S-001", 3, segment("Typhoid fever", 1)),
                  session("S-002", 2, segment("Typhoid fever", 1, kind=A_WALKTHROUGH)),
                  session("S-003", 1, segment("Typhoid fever", 1)))
    assert settled(held, visits, TYPHOID)["spread off one visit"] == 0


def test_a_past_session_dated_the_same_day_is_not_in_the_past() -> None:
    held = record(session("S-001", 4), session("S-002", 4))
    held["sessions"][1]["segments"] = [segment("Typhoid fever", linked_past_session_ids=["S-001"])]
    assert past_sessions_that_are_earlier(held) == 1
    assert held["sessions"][1]["segments"][0]["linked_past_session_ids"] == []


def test_a_past_session_that_is_earlier_is_kept() -> None:
    held = record(session("S-001", 6), session("S-002", 4))
    held["sessions"][1]["segments"] = [segment("Typhoid fever", linked_past_session_ids=["S-001"])]
    assert past_sessions_that_are_earlier(held) == 0


# ---- what a segment standing on its own says -----------------------------------------------------


def test_a_segment_standing_alone_opens_its_own_problem() -> None:
    held = segment("Typhoid fever", 1, 2)
    stands_on_its_own(held)
    assert held["linked_emr_event_indices"] == []
    assert "previously-unreported problem: Typhoid fever" in held["details"]
    assert "echoes a past visit" not in held["details"]


def test_the_speaker_and_the_persona_notes_survive_the_rewrite() -> None:
    written = as_a_new_presentation(
        "Amara's parent, speaking on Amara's behalf, is presenting again with a thing. "
        "Persona guardrails for this segment: Amara is Anxious.", "Typhoid fever")
    assert written.startswith("Amara's parent, speaking on Amara's behalf,")
    assert "Persona guardrails for this segment: Amara is Anxious." in written


def test_a_scene_with_no_persona_notes_is_still_rewritten() -> None:
    written = as_a_new_presentation("Amara opens this segment with a thing.", "Typhoid fever")
    assert "previously-unreported problem: Typhoid fever" in written


def test_a_recast_segment_takes_its_session_theme_with_it() -> None:
    held = session("S-001", 1, segment("Typhoid fever", 1))
    stands_on_its_own(held["segments"][0])
    themes_following_its_segments(held)
    assert held["themes"] == [A_NEW_PRESENTATION]


def test_a_record_with_no_sessions_settles_without_complaint() -> None:
    assert sum(settled({}, [], TYPHOID).values()) == 0


# ---- a record that will not settle ---------------------------------------------------------------


def test_a_record_that_goes_round_in_a_circle_keeps_what_it_arrived_with() -> None:
    """Spreading a citation off an over-used visit frees that visit to be the nearest fitting one
    again, and the two corrections hand it back and forth. Which state the record landed in would
    then depend on how many times the pass had been run."""
    visits = [visit(1, 30, ("Typhoid fever", "A01.0")), visit(2, 20, ("Enteric fever", "A01.4")),
              visit(3, 10, ("Typhoid fever", "A01.0"))]
    held = record(session("S-001", 9, segment("Typhoid fever", 1)),
                  session("S-002", 8, segment("Typhoid fever", 1)),
                  session("S-003", 7, segment("Typhoid fever", 1)),
                  session("S-004", 6, segment("Typhoid fever", 1)))
    settled(held, visits, TYPHOID)
    once = what_each_segment_cites(held)
    settled(held, visits, TYPHOID)
    assert what_each_segment_cites(held) == once, "a second pass changed what the first settled"


def test_a_record_can_be_put_back_to_a_state_it_held() -> None:
    held = record(session("S-001", 1, segment("Typhoid fever", 1, 2)))
    was = what_each_segment_cites(held)
    held["sessions"][0]["segments"][0]["linked_emr_event_indices"] = [7]
    citing_as_it_did(held, was)
    assert what_each_segment_cites(held) == was


def test_what_a_record_cites_is_one_comparable_value() -> None:
    held = record(session("S-001", 1, segment("Typhoid fever", 1)))
    assert what_each_segment_cites(held) == what_each_segment_cites(held)
    assert isinstance(what_each_segment_cites(held), tuple)


# ---- the invariants, asserted against the stored cohorts -----------------------------------------

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("emr.json", "session_seeds.json"), ("emr_eval.json", "session_seeds_eval.json"))


@pytest.fixture(scope="module")
def stored() -> List[tuple]:
    return [(read(DATA_DIR / emr),
             read(DATA_DIR / seeds))
            for emr, seeds in COHORTS]


def test_no_conversation_cites_a_past_session_that_is_not_past(stored: List[tuple]) -> None:
    for _, seeds in stored:
        for mrn, held in seeds.items():
            when = {str(s.get("session_id")): s.get("date_offset") for s in held.get("sessions") or []}
            for session_held in held.get("sessions") or []:
                asked = session_held.get("date_offset")
                for segment_held in session_held.get("segments") or []:
                    for past in segment_held.get("linked_past_session_ids") or []:
                        assert when.get(str(past)) != asked, f"{mrn} {session_held['session_id']}"


def test_no_link_points_at_a_visit_the_record_does_not_hold(stored: List[tuple]) -> None:
    for emr, seeds in stored:
        for mrn, held in seeds.items():
            known = set(visits_of(emr.get(mrn) or []))
            for session_held in held.get("sessions") or []:
                for segment_held in session_held.get("segments") or []:
                    linked = segment_held.get("linked_emr_event_indices") or []
                    assert not set(linked) - known, f"{mrn} cites {set(linked) - known}"
                    assert len(linked) == len(set(linked)), f"{mrn} cites one visit twice"
