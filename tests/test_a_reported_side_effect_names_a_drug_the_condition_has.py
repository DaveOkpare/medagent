"""A patient reporting a side effect of a medicine their condition has none of.

Covers `let_a_reported_side_effect_name_a_drug_the_condition_has`. The surplus pass deals its five
sides of an illness out by position, so the side effect lands on whatever topic is next and asserts
a drug the patient is taking. Three of the eighteen it landed on have no drug: two name a screening
process and the third is a structural lesion.
"""

from functools import lru_cache
from typing import Any, Dict

from data.corpus_files import DATA_DIR, read
from sampling.let_a_reported_side_effect_name_a_drug_the_condition_has import (
    AS_A_SIDE_EFFECT_IS_REPORTED,
    AS_THE_ROOM_IS_WRITTEN,
    it_reports_a_side_effect,
    settled,
    the_conversation_at,
    the_room_written_as,
)

# Every conversation written with the side effect, which the fifteen with a drug behind them keep.
CONVERSATIONS_REPORTING_A_SIDE_EFFECT = 18
THE_PERSONA_NOTES_OPEN = "Persona guardrails for this segment:"


def _loaded(name: str) -> Dict[str, Any]:
    return read(DATA_DIR / f"{name}.json")


@lru_cache(maxsize=1)
def every_conversation() -> tuple:
    """Every conversation in both cohorts, read once for the module."""
    held = []
    for seed_file in ("session_seeds", "session_seeds_eval"):
        for mrn, record in _loaded(seed_file).items():
            for session in record.get("sessions") or []:
                held.extend((mrn, one) for one in session.get("segments") or [])
    return tuple(held)


def a_conversation(named: str, details: str) -> Dict[str, Any]:
    return {"specific_condition_name": named, "details": details}


def test_a_scene_naming_the_medicine_is_recognised() -> None:
    named = "Vitiligo"
    assert it_reports_a_side_effect(a_conversation(
        named, f"Amara {AS_A_SIDE_EFFECT_IS_REPORTED.format(named=named)} and wants to know."))


def test_a_scene_naming_another_condition_medicine_is_not_this_ones() -> None:
    assert not it_reports_a_side_effect(a_conversation(
        "Vitiligo", f"Amara {AS_A_SIDE_EFFECT_IS_REPORTED.format(named='Obesity')} and wants."))


def test_a_scene_about_something_else_entirely_is_not_one() -> None:
    assert not it_reports_a_side_effect(a_conversation(
        "Vitiligo", "Amara brings up Vitiligo out of general curiosity."))


def test_a_conversation_with_no_details_reports_nothing() -> None:
    assert not it_reports_a_side_effect({"specific_condition_name": "Vitiligo"})


def test_the_speaker_survives_the_rewrite() -> None:
    written = the_room_written_as("Amara's parent, speaking on Amara's behalf, is reporting "
                                  "something. More.", "{who} is presenting bleeding.")
    assert written.startswith("Amara's parent, speaking on Amara's behalf, is presenting")


def test_the_persona_notes_survive_the_rewrite() -> None:
    details = f"Amara is reporting something. {THE_PERSONA_NOTES_OPEN} Amara is Anxious."
    written = the_room_written_as(details, "{who} is presenting bleeding.")
    assert written.endswith(f"{THE_PERSONA_NOTES_OPEN} Amara is Anxious.")


def test_a_scene_with_no_persona_notes_gains_none() -> None:
    written = the_room_written_as("Amara is reporting something.", "{who} is presenting bleeding.")
    assert THE_PERSONA_NOTES_OPEN not in written


def test_a_row_pointing_past_the_end_of_a_record_finds_nothing() -> None:
    assert the_conversation_at({"PT000661": {"sessions": []}}, AS_THE_ROOM_IS_WRITTEN[0]) == {}


def test_a_row_pointing_past_the_end_of_a_session_finds_nothing() -> None:
    assert the_conversation_at({"PT000661": {"sessions": [{"segments": []}]}},
                              AS_THE_ROOM_IS_WRITTEN[0]) == {}


def test_a_record_the_roster_does_not_name_is_settled_without_complaint() -> None:
    assert settled("train", {}) == 0


def test_no_conversation_reports_a_side_effect_of_a_medicine_it_has_none_of() -> None:
    for row in AS_THE_ROOM_IS_WRITTEN:
        seed_file = "session_seeds" if row.cohort == "train" else "session_seeds_eval"
        held = the_conversation_at(_loaded(seed_file), row)
        assert held.get("specific_condition_name") == row.named, row.mrn
        assert not it_reports_a_side_effect(held), row.mrn


def test_each_rewritten_scene_keeps_its_persona_notes() -> None:
    for row in AS_THE_ROOM_IS_WRITTEN:
        seed_file = "session_seeds" if row.cohort == "train" else "session_seeds_eval"
        held = the_conversation_at(_loaded(seed_file), row)
        assert THE_PERSONA_NOTES_OPEN in str(held.get("details")), row.mrn


def test_a_screening_process_is_no_longer_prescribed_for() -> None:
    held = the_conversation_at(_loaded("session_seeds"), AS_THE_ROOM_IS_WRITTEN[1])
    assert "the medicine for" not in str(held.get("details"))
    assert "red flags" in str(held.get("details"))


def test_the_pass_settles_in_one_run() -> None:
    seeds = _loaded("session_seeds")
    assert settled("train", seeds) == 0


def test_the_census_of_side_effects_is_what_it_was_measured_to_be() -> None:
    counted = sum(1 for _, one in every_conversation() if it_reports_a_side_effect(one))
    assert counted == CONVERSATIONS_REPORTING_A_SIDE_EFFECT - len(AS_THE_ROOM_IS_WRITTEN)
