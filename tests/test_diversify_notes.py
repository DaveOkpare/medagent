"""Rewriting the notes that repeat an earlier one: style assignment, reply parsing, and what is refused."""

import json

import pytest

from sampling.diversify_notes import (
    EMPHASES,
    SCENARIOS,
    STRUCTURES,
    VOICES,
    _completion_text,
    _folded,
    _names_for,
    _parsed,
    _rejection,
    _stored,
    _style_for,
)

FIELDS = ("subjective", "objective", "assessment", "plan")
ORDER = {"drug_name": "amoxicillin", "dosage": 500.0, "dosage_unit": "mg",
         "route": "oral", "frequency": "three times daily", "duration": "5 days"}


def encounter(note: dict, orders: tuple = (ORDER,)) -> dict:
    return {"metadata": {}, "medications": list(orders), "note": {"note": note}}


def sound_note() -> dict:
    return {"subjective": "Cough and fever for three days, no breathlessness, eating normally.",
            "objective": "Febrile at 38.4 C, chest clear on both sides, saturations 98 per cent.",
            "assessment": "Community-acquired pneumonia, mild, no features needing admission.",
            "plan": "amoxicillin 500 mg oral three times daily, 5 days. Review in 48 hours."}


# ---- a documentation style per rewrite ------------------------------------------------------------


def test_each_of_a_patients_rewrites_gets_a_different_style():
    styles = [_style_for("PT000123", position) for position in range(5)]
    assert len(set(styles)) == len(styles)


def test_the_style_of_a_given_rewrite_is_stable():
    assert _style_for("PT000123", 2) == _style_for("PT000123", 2)


def test_two_patients_do_not_share_a_starting_style():
    assert _style_for("PT000123", 0) != _style_for("PT000124", 0)


def test_a_style_names_one_option_from_each_axis():
    structure, scenario, emphasis, voice = _style_for("EV000007", 3)
    assert (structure in STRUCTURES and scenario in SCENARIOS
            and emphasis in EMPHASES and voice in VOICES)


# ---- reading the reply ----------------------------------------------------------------------------


def test_the_reply_is_read_out_of_the_batch_envelope():
    answer = {"custom_id": "x", "response": {"body": {"choices": [{"message": {"content": "{\"a\": 1}"}}]}}}
    assert _completion_text(answer) == '{"a": 1}'


def test_a_reply_that_is_all_thinking_and_no_answer_reads_as_empty():
    answer = {"response": {"body": {"choices": [{"message": {"reasoning_content": "thinking..."}}]}}}
    assert _completion_text(answer) == ""


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Here is the note:\n{"a": 1}\nHope that helps.',
])
def test_json_is_found_however_it_is_wrapped(text):
    assert _parsed(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", "no braces here", "{not json at all"])
def test_a_reply_without_usable_json_is_none(text):
    assert _parsed(text) is None


# ---- what is refused into the record --------------------------------------------------------------


def test_a_sound_rewrite_is_accepted():
    assert _rejection(sound_note(), {"fields": FIELDS}, encounter(sound_note())) is None


def test_a_rewrite_that_renames_a_field_is_refused():
    rewrite = sound_note()
    rewrite["impression"] = rewrite.pop("assessment")
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(sound_note())) == "fields differ"


def test_a_rewrite_that_empties_a_field_the_original_had_is_refused():
    rewrite = sound_note() | {"plan": "   "}
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(sound_note())) == \
        "empties a field the original had filled"


@pytest.mark.parametrize("left_as", ["", "   ", "None", None])
def test_a_field_the_original_left_unfilled_may_stay_unfilled(left_as):
    """An operative log on a visit with no operation is not a field the rewrite has to invent."""
    original = sound_note() | {"plan": "None"}
    rewrite = sound_note() | {"plan": left_as}
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(original, orders=())) is None


@pytest.mark.parametrize(("written", "kept"), [("  a plan  ", "a plan"), ("", "None"), (None, "None")])
def test_an_unfilled_rewrite_keeps_what_the_original_held(written, kept):
    assert _stored(written, "None") == kept


# ---- the corpus's own typography --------------------------------------------------------------------


def test_a_drug_named_with_a_typographic_hyphen_still_counts_as_recorded():
    """The corpus writes clinical text with non-breaking hyphens, so comparisons fold them."""
    rewrite = sound_note() | {"plan": "co\u2011trimoxazole 960 mg oral once daily, long-term."}
    order = {"drug_name": "co-trimoxazole", "dosage": 960.0, "dosage_unit": "mg",
             "route": "oral", "frequency": "once daily", "duration": "long-term"}
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(sound_note(), orders=(order,))) is None


def test_folding_leaves_plain_text_alone():
    assert _folded("co-trimoxazole 960 mg") == "co-trimoxazole 960 mg"


def test_a_combination_product_may_be_named_by_any_of_its_parts():
    names = _names_for("rifampicin/isoniazid/pyrazinamide/ethambutol")
    assert "rifampicin" in names and "ethambutol" in names


def test_a_single_drug_is_named_by_itself():
    assert _names_for("amoxicillin") == ("amoxicillin",)


def test_a_rewrite_that_drops_an_order_is_refused():
    rewrite = sound_note() | {"plan": "Reassurance and review in 48 hours."}
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(sound_note())) == "drops the order for amoxicillin"


def test_a_rewrite_that_loses_most_of_the_note_is_refused():
    rewrite = {field: "amoxicillin." for field in FIELDS}
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(sound_note())) == \
        "much shorter than the note it replaces"


def test_a_rewrite_that_brings_the_companion_back_is_refused():
    rewrite = sound_note()
    rewrite["subjective"] = "Attended with a friend, who reports cough and fever for three days. " + rewrite["subjective"]
    assert _rejection(rewrite, {"fields": FIELDS}, encounter(sound_note())) == \
        "reintroduces a companion from the chat"
