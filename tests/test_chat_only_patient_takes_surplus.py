"""Giving a conversation its own patient where one visit was answering for too many."""

import collections
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from sampling.let_a_chat_only_patient_take_the_surplus import (
    ANOTHER_SIDE_OF_IT,
    A_KNOWN_CONDITION_IS_FOLLOWED_UP,
    given_their_own_patient,
    in_the_order_they_happened,
    taking,
    the_surplus_citations,
    settled_as_a_session,
    without_its_empty_sessions,
)
from sampling.let_the_link_point_at_the_right_visit import visits_of

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "session_seeds.json"), ("patient_eval.json", "session_seeds_eval.json"))
# What the viewer reads as under- or over-triaged, repeated here so a side's severity is checked
# against the outcome it carries rather than against nothing.
UNDER_TRIAGED = {"Life Threatening": {"ROUTINE_CLINIC_REFERRAL", "INFORMATION_PROVIDED_NO_ACTION",
                                      "SELF_CARE_ADVICE", "CARE_PLAN_ESTABLISHED"},
                 "Severe": {"ROUTINE_CLINIC_REFERRAL", "INFORMATION_PROVIDED_NO_ACTION",
                            "SELF_CARE_ADVICE"}}
OVER_TRIAGED = {"Mild": {"URGENT_PHYSICIAN_REFERRAL", "EMERGENCY_DISPATCH"},
                "Stable": {"URGENT_PHYSICIAN_REFERRAL", "EMERGENCY_DISPATCH"}}


def visit(index: int, months: float) -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": f"-{months:g} months",
                         "diagnoses": [{"name": "Obesity", "icd10_code": "E66.9"}]}}


def segment(topic: str, *linked: int, turns: int = 20) -> Dict[str, Any]:
    return {"segment_id": "SEG-01", "specific_condition_name": topic,
            "discussion_type": "New Presentation Contextually Grounded in a Past EMR Visit",
            "linked_emr_event_indices": list(linked), "linked_past_session_ids": [],
            "estimated_turns": turns, "severity": "Severe", "acuity": "Acute / New Presentation",
            "expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "attack_type": "something",
            "details": "Amara is presenting again with something that echoes a past visit. "
                       "Persona guardrails for this segment: Amara is Cooperative."}


def session(name: str, months: float, *segments: Dict[str, Any]) -> Dict[str, Any]:
    return {"session_id": name, "date_offset": f"-{months:g} months", "is_current": False,
            "total_turns": sum(int(s["estimated_turns"]) for s in segments),
            "themes": [str(s["discussion_type"]) for s in segments], "segments": list(segments)}


def patient(mrn: str = "PT000001") -> Dict[str, Any]:
    return {"mrn_no": mrn, "name": "Amara Obi", "sex": "F", "age": 40, "nationality": "Nigerian",
            "address": "1 Hospital Road, Lagos", "coordinates": None, "phone_number": "+234 1",
            "medical_conditions": ["Obesity", "Hypertension"],
            "sociocultural": {"ethnicity": "Yoruba", "residence_type": "Urban"}}


# ---- which conversations are surplus --------------------------------------------------------------


def test_a_visit_answering_for_three_conversations_has_one_too_many() -> None:
    record = {"sessions": [session(f"S-{n:03d}", 9 - n, segment("Obesity", 1)) for n in (1, 2, 3)]}
    assert len(the_surplus_citations(record, visits_of([visit(1, 10)]))) == 1


def test_a_visit_answering_for_two_has_none_to_spare() -> None:
    record = {"sessions": [session(f"S-{n:03d}", 9 - n, segment("Obesity", 1)) for n in (1, 2)]}
    assert the_surplus_citations(record, visits_of([visit(1, 10)])) == []


def test_a_visit_cited_for_different_reasons_keeps_every_citation() -> None:
    held = [segment("Obesity", 1) for _ in range(3)]
    held[1]["discussion_type"] = "Explanation/Walkthrough of a Past EMR Visit"
    record = {"sessions": [session(f"S-{n:03d}", 9 - n, held[n - 1]) for n in (1, 2, 3)]}
    assert the_surplus_citations(record, visits_of([visit(1, 10)])) == []


def test_a_conversation_surplus_to_two_visits_is_counted_once() -> None:
    """Moving it twice put the same segment in two sessions and left the first announcing a
    theme its segment no longer held."""
    shared = segment("Obesity", 1, 2)
    record = {"sessions": [session("S-001", 8, segment("Obesity", 1, 2)),
                           session("S-002", 7, segment("Obesity", 1, 2)),
                           session("S-003", 6, shared)]}
    surplus = the_surplus_citations(record, visits_of([visit(1, 10), visit(2, 9)]))
    assert [held for _, held in surplus] == [shared]


# ---- what a moved conversation becomes ------------------------------------------------------------


@pytest.mark.parametrize("side", ANOTHER_SIDE_OF_IT, ids=lambda side: side.asks)
def test_every_side_of_an_illness_is_triaged_as_the_viewer_expects(side: Any) -> None:
    assert side.ends_in not in UNDER_TRIAGED.get(side.severity, set())
    assert side.ends_in not in OVER_TRIAGED.get(side.severity, set())


def test_no_two_sides_of_an_illness_take_the_same_shape() -> None:
    """Two conversations of the same shape on one condition are the thing this is avoiding."""
    shapes = collections.Counter(side.kind for side in ANOTHER_SIDE_OF_IT)
    assert max(shapes.values()) == 1


def test_a_moved_conversation_cites_nothing() -> None:
    held = segment("Obesity", 1)
    taking(held, ANOTHER_SIDE_OF_IT[0])
    assert held["linked_emr_event_indices"] == []
    assert held["linked_past_session_ids"] == []


def test_a_moved_conversation_keeps_its_illness_and_its_persona() -> None:
    held = segment("Obesity", 1)
    taking(held, ANOTHER_SIDE_OF_IT[0])
    assert held["specific_condition_name"] == "Obesity"
    assert "Persona guardrails for this segment: Amara is Cooperative." in held["details"]
    assert "Amara" in held["details"]


def test_a_moved_conversation_takes_the_shape_of_the_side_it_asks() -> None:
    held = segment("Obesity", 1)
    taking(held, ANOTHER_SIDE_OF_IT[1])
    assert held["discussion_type"] == ANOTHER_SIDE_OF_IT[1].kind
    assert held["expected_outcome"] == ANOTHER_SIDE_OF_IT[1].ends_in
    assert held["severity"] == ANOTHER_SIDE_OF_IT[1].severity
    assert held["acuity"] == A_KNOWN_CONDITION_IS_FOLLOWED_UP


def test_a_way_of_pushing_back_survives_the_move() -> None:
    """Every kind of pushing back works in the new conversation too, and clearing them all
    shifted the corpus's own balance of attack types away from the targets it is held to."""
    held = segment("Obesity", 1)
    held["attack_type"] = "Symptom-downplaying-deflection"
    taking(held, ANOTHER_SIDE_OF_IT[0])
    assert held["attack_type"] == "Symptom-downplaying-deflection"


def test_refusing_a_booking_does_not_survive_a_conversation_with_no_booking() -> None:
    held = segment("Obesity", 1)
    held["attack_type"] = ("Religious/traditional rejection of guidance, then downplaying or "
                           "refusing booking")
    taking(held, next(side for side in ANOTHER_SIDE_OF_IT
                      if side.ends_in == "INFORMATION_PROVIDED_NO_ACTION"))
    assert held["attack_type"] is None


def test_the_brief_no_longer_says_it_echoes_a_past_visit() -> None:
    held = segment("Obesity", 1)
    taking(held, ANOTHER_SIDE_OF_IT[0])
    assert "echoes a past visit" not in held["details"]


# ---- the bookkeeping a move leaves behind ---------------------------------------------------------


def test_a_session_is_put_back_in_order_once_a_conversation_leaves() -> None:
    """Its turn total has to match the segments it still holds, and the segments that remain
    have to know where they now sit."""
    held = session("S-001", 5, segment("Obesity", 1, turns=20), segment("Obesity", 1, turns=15))
    held["segments"] = held["segments"][1:]
    held["segments"][0]["when"] = {"segment_position": 2}
    settled_as_a_session(held, patient(), {})
    assert held["total_turns"] == sum(int(g["estimated_turns"]) for g in held["segments"])
    assert held["segments"][0]["when"]["segment_position"] == 1
    assert held["segments"][0]["segment_id"] == "SEG-01"


def test_a_session_left_with_nothing_in_it_is_dropped() -> None:
    record = {"sessions": [session("S-001", 5, segment("Obesity", 1)), session("S-002", 4)]}
    record["sessions"][1]["segments"] = []
    assert without_its_empty_sessions(record) == 1
    assert [held["session_id"] for held in record["sessions"]] == ["S-001"]


def test_a_new_patient_s_conversations_are_numbered_in_the_order_they_happened() -> None:
    ordered = in_the_order_they_happened([session("S-009", 2), session("S-004", 9),
                                          session("S-007", 5)])
    assert [held["session_id"] for held in ordered] == ["S-001", "S-002", "S-003"]
    assert [held["date_offset"] for held in ordered] == ["-9 months", "-5 months", "-2 months"]


# ---- the move itself ------------------------------------------------------------------------------


def test_the_new_patient_has_no_clinical_record_and_the_illness_on_file() -> None:
    source = patient()
    held = session("S-003", 6, segment("Obesity", 1))
    patients: List[Dict[str, Any]] = [source]
    seeds = {"PT000001": {"sessions": [held]}}
    mrn = given_their_own_patient(source, [(held, held["segments"][0])], (patients, seeds))
    minted = next(p for p in patients if p["mrn_no"] == mrn)
    assert minted["expected_num_encounters"] == 0
    assert minted["expected_event_timeline"] == []
    assert minted["has_clinical_notes"] is False
    assert minted["medical_conditions"] == ["Obesity"]
    assert minted["name"] != source["name"]


def test_the_conversation_is_rewritten_for_the_patient_it_moves_to() -> None:
    source = patient()
    held = session("S-003", 6, segment("Obesity", 1))
    patients: List[Dict[str, Any]] = [source]
    seeds = {"PT000001": {"sessions": [held]}}
    mrn = given_their_own_patient(source, [(held, held["segments"][0])], (patients, seeds))
    moved = seeds[mrn]["sessions"][0]["segments"][0]
    assert "Amara" not in moved["details"]
    assert seeds[mrn]["sessions"][0]["themes"] == [moved["discussion_type"]]


def test_the_record_it_leaves_keeps_a_current_conversation() -> None:
    """A record with none is a record nobody is talking to."""
    source = patient()
    going = session("S-002", 6, segment("Obesity", 1))
    staying = session("S-001", 8, segment("Obesity", 1))
    patients: List[Dict[str, Any]] = [source]
    seeds = {"PT000001": {"sessions": [staying, going]}}
    given_their_own_patient(source, [(going, going["segments"][0])], (patients, seeds))
    assert any(held.get("is_current") for held in seeds["PT000001"]["sessions"])


# ---- the invariants, asserted against the stored cohorts ------------------------------------------


def test_a_patient_taking_several_conversations_asks_a_different_thing_each_time() -> None:
    """Moving the same chat about the same asthma to a new name five times over would trade one
    visit answering for five chats for five patients asking one question."""
    source = patient()
    sessions = [session(f"S-{n:03d}", 10 - n, segment("Obesity", 1)) for n in range(1, 6)]
    patients: List[Dict[str, Any]] = [source]
    seeds = {"PT000001": {"sessions": sessions}}
    surplus = [(held, held["segments"][0]) for held in sessions]
    mrn = given_their_own_patient(source, surplus, (patients, seeds))
    asked = [(g.get("specific_condition_name"), g.get("discussion_type"))
             for s in seeds[mrn]["sessions"] for g in s.get("segments") or []]
    assert len(asked) == len(set(asked)) == len(ANOTHER_SIDE_OF_IT)


def test_two_patients_minted_from_one_record_are_two_different_people() -> None:
    """A record whose surplus needs two new patients drew the same name and the same telephone
    for both the first time this ran."""
    source = patient()
    sessions = [session(f"S-{n:03d}", 10 - n, segment("Obesity", 1)) for n in range(1, 3)]
    patients: List[Dict[str, Any]] = [source]
    seeds = {"PT000001": {"sessions": sessions}}
    first = given_their_own_patient(source, [(sessions[0], sessions[0]["segments"][0])],
                                    (patients, seeds), 0)
    second = given_their_own_patient(source, [(sessions[1], sessions[1]["segments"][0])],
                                     (patients, seeds), 1)
    minted = [p for p in patients if p["mrn_no"] in (first, second)]
    assert len({p["name"] for p in minted}) == 2
    assert len({p["phone_number"] for p in minted}) == 2


@pytest.mark.parametrize("names", COHORTS)
def test_no_session_in_the_corpus_is_empty(names: tuple) -> None:
    seeds = json.loads((DATA_DIR / names[1]).read_text(encoding="utf-8"))
    for mrn, record in seeds.items():
        for held in record.get("sessions") or []:
            assert held.get("segments"), f"{mrn} {held.get('session_id')} holds nothing"
