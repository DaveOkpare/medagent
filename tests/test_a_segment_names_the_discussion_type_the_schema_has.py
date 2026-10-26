"""Calling a conversation's discussion type by the one name the schema has for it.

`DiscussionType` has eight members and the corpus used nine strings: three hundred and twenty-five
segments read "Explanation/Walkthrough of a Past EMR Visit (what happened, what it meant, what the
plan was)" where the schema and the other seventeen hundred walkthroughs read "(what happened, what
it means)".

A spelling nothing matches is not cosmetic. `derive_mandatory_tools` looks the type up in a table
keyed by the schema's values and raises on anything else, so one unmatched value in three hundred
and twenty-five segments muted `fix_session_integrity`'s derived-field audit for all sixteen
thousand seven hundred.
"""

import json
import pathlib

import pytest

from sampling.conversation import _BASE_TOOLS_PER_DISCUSSION_TYPE, derive_mandatory_tools
from sampling.let_a_segment_name_the_discussion_type_the_schema_has import (
    AS_THE_DISCUSSION_TYPE_IS_NAMED,
    THE_SCHEMAS_OWN,
    the_name_the_schema_has,
)
from schema.conversations import DiscussionType

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
SEED_FILES = ("session_seeds.json", "session_seeds_eval.json")


def _sessions(seed_file):
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    for mrn, record in seeds.items():
        for session in record.get("sessions") or ():
            yield mrn, session


def test_the_schemas_own_names_are_the_schemas():
    assert THE_SCHEMAS_OWN == {member.value for member in DiscussionType}


def test_a_name_the_schema_has_is_left_alone():
    for said in THE_SCHEMAS_OWN:
        assert the_name_the_schema_has(said) == ""


def test_a_name_the_schema_does_not_have_is_replaced_by_one_it_does():
    for said, instead in AS_THE_DISCUSSION_TYPE_IS_NAMED.items():
        assert said not in THE_SCHEMAS_OWN, said
        assert instead in THE_SCHEMAS_OWN, instead
        assert the_name_the_schema_has(said) == instead


def test_a_name_nobody_wrote_down_is_not_guessed_at():
    assert the_name_the_schema_has("Something else entirely") == ""
    assert the_name_the_schema_has(None) == ""


def test_every_name_the_schema_has_can_be_looked_up_for_its_tools():
    """The lookup `derive_mandatory_tools` reads is what made an unmatched name fatal."""
    for said in THE_SCHEMAS_OWN:
        assert said in _BASE_TOOLS_PER_DISCUSSION_TYPE, said


@pytest.mark.parametrize("seed_file", SEED_FILES)
def test_every_segment_names_a_discussion_type_the_schema_has(seed_file):
    strange = [f"{mrn} {session['session_id']} {segment['segment_id']}: "
               f"{segment.get('discussion_type')!r}"
               for mrn, session in _sessions(seed_file)
               for segment in session.get("segments") or ()
               if segment.get("discussion_type") not in THE_SCHEMAS_OWN]
    assert not strange, strange[:6]


@pytest.mark.parametrize("seed_file", SEED_FILES)
def test_every_session_theme_names_a_discussion_type_the_schema_has(seed_file):
    strange = [f"{mrn} {session['session_id']}: {theme!r}"
               for mrn, session in _sessions(seed_file)
               for theme in session.get("themes") or ()
               if theme not in THE_SCHEMAS_OWN]
    assert not strange, strange[:6]


@pytest.mark.parametrize("seed_file", SEED_FILES)
def test_every_sessions_themes_name_something_its_segments_discuss(seed_file):
    adrift = [f"{mrn} {session['session_id']}" for mrn, session in _sessions(seed_file)
              if (themes := set(session.get("themes") or ()))
              and (types := {segment.get("discussion_type")
                             for segment in session.get("segments") or ()})
              and not themes & types]
    assert not adrift, adrift[:6]


@pytest.mark.parametrize("seed_file", SEED_FILES)
def test_the_tools_of_every_segment_can_be_derived(seed_file):
    """An unmatched discussion type raised here, which muted the whole derived-field audit."""
    for mrn, session in _sessions(seed_file):
        for segment in session.get("segments") or ():
            assert segment["discussion_type"] in _BASE_TOOLS_PER_DISCUSSION_TYPE, \
                f"{mrn} {session['session_id']} {segment['segment_id']}"
