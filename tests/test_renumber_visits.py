"""Renumbering a record by date: what moves, what is carried with it, and what is left alone."""

from sampling.renumber_visits_by_date import renumber, settled_order


def visit(index: int, offset: str, diagnosis: str = "Malaria") -> dict:
    """One encounter at one offset."""
    return {"metadata": {"mrn_no": "PT000001", "event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"subjective": f"visit {index}"}}}


def patient(*indices: int) -> dict:
    """A biodata entry whose planned timeline names those visits."""
    return {"mrn_no": "PT000001",
            "expected_event_timeline": [{"event_index": index, "encounter_summary": f"planned {index}"}
                                        for index in indices]}


def seed(*links: list) -> dict:
    """A seed holding one segment per set of cited visits."""
    return {"sessions": [{"session_id": "S-001",
                          "segments": [{"segment_id": f"SEG-{place:02d}", "linked_emr_event_indices": list(cited)}
                                       for place, cited in enumerate(links, start=1)]}]}


def cited(held: dict) -> list:
    """What each segment cites, in order."""
    return [segment["linked_emr_event_indices"] for segment in held["sessions"][0]["segments"]]


# ---- the order the dates ask for ------------------------------------------------------------------


def test_a_visit_dated_before_the_one_it_follows_takes_its_place():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    assert settled_order(events) == {1: 1, 2: 3, 3: 2}


def test_a_record_already_in_order_is_numbered_as_it_stands():
    events = [visit(1, "-9 months"), visit(2, "-7 months"), visit(3, "-2 months")]
    assert settled_order(events) == {1: 1, 2: 2, 3: 3}


def test_two_visits_on_one_day_keep_the_order_the_record_gave_them():
    events = [visit(1, "-4 months"), visit(2, "-4 months")]
    assert settled_order(events) == {1: 1, 2: 2}


def test_offsets_a_day_apart_are_one_day_and_are_not_reordered():
    """A record written in months cannot order two visits a day apart."""
    events = [visit(1, "-2 years"), visit(2, "-24 months")]
    assert settled_order(events) == {1: 1, 2: 2}


def test_the_gap_a_deleted_visit_leaves_is_closed():
    events = [visit(1, "-9 months"), visit(3, "-7 months"), visit(4, "-2 months")]
    assert settled_order(events) == {1: 1, 3: 2, 4: 3}


def test_a_single_visit_is_visit_one():
    assert settled_order([visit(3, "-2 months")]) == {3: 1}


def test_a_record_with_no_visits_has_nothing_to_number():
    assert settled_order([]) == {}


# ---- what moves with the numbers ------------------------------------------------------------------


def test_the_record_is_reordered_and_renumbered_together():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    assert renumber(patient(1, 2, 3), events, None) == 2
    assert [event["metadata"]["event_index"] for event in events] == [1, 2, 3]
    assert [event["metadata"]["date_offset"] for event in events] == ["-9 months", "-7 months", "-2 months"]


def test_the_planned_timeline_follows_the_record():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    held = patient(1, 2, 3)
    renumber(held, events, None)
    planned = held["expected_event_timeline"]
    assert [item["event_index"] for item in planned] == [1, 2, 3]
    assert [item["encounter_summary"] for item in planned] == ["planned 1", "planned 3", "planned 2"]


def test_a_conversation_still_cites_the_visit_it_was_about():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    held = seed([2])
    renumber(patient(1, 2, 3), events, held)
    assert cited(held) == [[3]]


def test_a_conversation_citing_several_visits_carries_all_of_them():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    held = seed([2, 3], [1])
    renumber(patient(1, 2, 3), events, held)
    assert cited(held) == [[2, 3], [1]]


def test_a_patient_holding_no_conversations_is_no_trouble():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    assert renumber(patient(1, 2, 3), events, None) == 2


def test_a_record_already_in_order_is_left_untouched():
    events = [visit(1, "-9 months"), visit(2, "-7 months"), visit(3, "-2 months")]
    held = seed([2])
    assert renumber(patient(1, 2, 3), events, held) == 0
    assert cited(held) == [[2]]


def test_renumbering_twice_changes_nothing_more():
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    held, conversations = patient(1, 2, 3), seed([2])
    renumber(held, events, conversations)
    assert renumber(held, events, conversations) == 0
    assert cited(conversations) == [[3]]


def test_a_plan_naming_a_visit_the_record_does_not_hold_is_left_alone():
    """Nothing can be remapped safely while the plan and the record disagree about what exists."""
    events = [visit(1, "-9 months"), visit(2, "-2 months"), visit(3, "-7 months")]
    assert renumber(patient(1, 2, 3, 9), events, None) == 0
    assert [event["metadata"]["event_index"] for event in events] == [1, 2, 3]
