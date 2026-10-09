"""Giving a repeated once-in-a-lifetime illness to a second patient, who has it once."""

from typing import Any, Dict, List

from sampling.share_out_the_illnesses_that_strike_once import (
    A_RELAPSE_IS_WITHIN_DAYS,
    THE_ILLNESSES_THAT_STRIKE_ONCE,
    episodes_of,
    is_licensed,
    the_episodes_that_move,
)

GBS, LICENCE_FOR_GBS = THE_ILLNESSES_THAT_STRIKE_ONCE["Guillain-Barre syndrome"]
MENINGITIS, LICENCE_FOR_MENINGITIS = THE_ILLNESSES_THAT_STRIKE_ONCE["meningococcal meningitis"]


def visit(index: int, offset: str, diagnosis: str, note: str = "") -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"plan": note}}, "vitals": {"weight_kg": 62.0}}


def chats(*segments: Dict[str, Any]) -> Dict[str, Any]:
    return {"sessions": [{"session_id": "S-01", "date_offset": "-1000 days",
                          "segments": list(segments)}]}


# ---- counting the episodes --------------------------------------------------------------------

def test_a_single_episode_is_one_episode() -> None:
    assert len(episodes_of(GBS, [visit(1, "-2 years", "Guillain-Barre syndrome")])) == 1


def test_two_episodes_years_apart_are_two() -> None:
    encounters = [visit(1, "-5 years", "Guillain-Barre syndrome"),
                  visit(2, "-1 year", "Guillain-Barre syndrome")]
    assert len(episodes_of(GBS, encounters)) == 2


def test_two_visits_inside_two_months_are_one_illness_relapsing() -> None:
    encounters = [visit(1, "-90 days", "Meningococcal meningitis"),
                  visit(2, "-52 days", "Meningococcal meningitis")]
    assert len(episodes_of(MENINGITIS, encounters)) == 1


def test_a_relapse_is_counted_from_the_episode_before_it() -> None:
    """Three visits a fortnight apart are one illness, not two episodes and a relapse."""
    encounters = [visit(1, "-120 days", "Meningococcal meningitis"),
                  visit(2, "-80 days", "Meningococcal meningitis"),
                  visit(3, "-40 days", "Meningococcal meningitis")]
    assert len(episodes_of(MENINGITIS, encounters)) == 1


def test_the_episodes_are_oldest_first() -> None:
    encounters = [visit(1, "-1 year", "Guillain-Barre syndrome"),
                  visit(2, "-5 years", "Guillain-Barre syndrome")]
    assert [episode.event_index for episode in episodes_of(GBS, encounters)] == [2, 1]


def test_a_visit_with_no_date_is_no_episode() -> None:
    assert episodes_of(GBS, [visit(1, "", "Guillain-Barre syndrome")]) == []


# ---- what licenses a repeat -------------------------------------------------------------------

def test_a_reported_splenectomy_licenses_a_second_meningitis() -> None:
    encounters = [visit(1, "-200 days", "Splenic laceration",
                        note="Splenectomy and jejunal repair were completed."),
                  visit(2, "-90 days", "Meningococcal meningitis")]
    episode = episodes_of(MENINGITIS, encounters)[0]
    assert is_licensed(episode, LICENCE_FOR_MENINGITIS, encounters)


def test_asking_for_the_work_up_does_not_license_anything() -> None:
    """Every one of these records asks for the complement work-up and none reports its answer."""
    encounters = [visit(1, "-90 days", "Meningococcal meningitis",
                        note="Recurrence warrants evaluation for complement pathway deficiency, "
                             "functional asplenia or a skull-base defect.")]
    episode = episodes_of(MENINGITIS, encounters)[0]
    assert not is_licensed(episode, LICENCE_FOR_MENINGITIS, encounters)


def test_a_licence_recorded_after_the_episode_does_not_cover_it() -> None:
    encounters = [visit(1, "-200 days", "Meningococcal meningitis"),
                  visit(2, "-100 days", "Splenic laceration",
                        note="Splenectomy was completed.")]
    episode = episodes_of(MENINGITIS, encounters)[0]
    assert not is_licensed(episode, LICENCE_FOR_MENINGITIS, encounters)


def test_nothing_licenses_a_second_guillain_barre() -> None:
    encounters = [visit(1, "-200 days", "Guillain-Barre syndrome",
                        note="Chronic inflammatory demyelinating polyneuropathy considered.")]
    episode = episodes_of(GBS, encounters)[0]
    assert not is_licensed(episode, LICENCE_FOR_GBS, encounters)


# ---- which episodes leave ---------------------------------------------------------------------

def test_one_episode_moves_nothing() -> None:
    encounters = [visit(1, "-2 years", "Guillain-Barre syndrome")]
    assert the_episodes_that_move({}, encounters, {}) == []


def test_the_surplus_moves_and_the_most_recent_stays() -> None:
    encounters = [visit(1, "-5 years", "Guillain-Barre syndrome"),
                  visit(2, "-1 year", "Guillain-Barre syndrome")]
    leaving = the_episodes_that_move({}, encounters, {})
    assert [episode.event_index for episode in leaving] == [1]


def test_a_licensed_episode_stays_even_where_it_is_not_the_most_recent() -> None:
    encounters = [visit(1, "-500 days", "Splenic laceration", note="Splenectomy was completed."),
                  visit(2, "-400 days", "Meningococcal meningitis"),
                  visit(3, "-100 days", "Meningococcal meningitis")]
    leaving = the_episodes_that_move({}, encounters, {})
    assert [episode.event_index for episode in leaving] == [3]


def test_a_relapse_pair_stays_together() -> None:
    encounters = [visit(1, "-90 days", "Meningococcal meningitis"),
                  visit(2, "-52 days", "Meningococcal meningitis")]
    assert the_episodes_that_move({}, encounters, {}) == []


def test_an_episode_a_conversation_sent_them_to_stays() -> None:
    sent = {"segment_id": "G-1", "specific_condition_name": "Guillain-Barre syndrome",
            "escalation_action": "EMERGENCY_DISPATCH", "details": "Called an ambulance."}
    encounters = [visit(1, "-1000 days", "Guillain-Barre syndrome"),
                  visit(2, "-100 days", "Guillain-Barre syndrome")]
    leaving = the_episodes_that_move({}, encounters, chats(sent))
    assert [episode.event_index for episode in leaving] == [2]


def test_two_different_once_only_illnesses_are_counted_apart() -> None:
    encounters = [visit(1, "-5 years", "Guillain-Barre syndrome"),
                  visit(2, "-1 year", "Meningococcal meningitis")]
    assert the_episodes_that_move({}, encounters, {}) == []


def test_each_illness_sheds_its_own_surplus() -> None:
    encounters = [visit(1, "-6 years", "Guillain-Barre syndrome"),
                  visit(2, "-5 years", "Meningococcal meningitis"),
                  visit(3, "-2 years", "Guillain-Barre syndrome"),
                  visit(4, "-1 year", "Meningococcal meningitis")]
    leaving = the_episodes_that_move({}, encounters, {})
    assert sorted(episode.event_index for episode in leaving) == [1, 2]


def test_the_relapse_window_is_the_one_the_table_states() -> None:
    assert A_RELAPSE_IS_WITHIN_DAYS == 60.0
