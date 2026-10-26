"""Keeping each conversation about something the patient's own record can account for.

A conversation that cites no visit, names an illness the record holds nowhere, and is graded
severely enough to demand a referral no later visit shows is a conversation about somebody else.
These are the records read by hand for it, with the fields the corpus derives from the rest kept
derived: the outcome follows from the topic, the severity and the discussion type.
"""

import json
import pathlib
import re

import pytest

from data.condition_profiles import CONDITION_PROFILES
from sampling.conversation import derive_expected_outcome
from sampling.let_a_conversation_belong_to_this_record import (
    AS_THE_CONVERSATION_STANDS,
    _the_segment,
)
from schema.base import derive_triage_category

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"


@pytest.fixture(scope="module")
def corpus():
    seeds = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    return seeds, emr, patients


@pytest.mark.parametrize("row", AS_THE_CONVERSATION_STANDS, ids=lambda row: f"{row[0]}-{row[1]}-{row[2]}")
def test_every_hand_read_conversation_is_still_in_the_corpus(row, corpus):
    seeds, _, _ = corpus
    mrn, session_id, segment_id, _ = row
    _, segment = _the_segment(seeds, mrn, session_id, segment_id)
    assert segment is not None, f"{mrn} {session_id} {segment_id} is gone from the corpus"


@pytest.mark.parametrize("row", AS_THE_CONVERSATION_STANDS, ids=lambda row: f"{row[0]}-{row[1]}-{row[2]}")
def test_every_topic_written_here_is_one_the_corpus_profiles(row, corpus):
    seeds, _, _ = corpus
    mrn, session_id, segment_id, stands = row
    named = stands.get("specific_condition_name")
    if named is None:
        pytest.skip("this row changes the grading, not the topic")
    assert named in CONDITION_PROFILES, f"{named!r} has no clinical plausibility profile"
    _, segment = _the_segment(seeds, mrn, session_id, segment_id)
    assert segment["specific_condition_name"] == named


@pytest.mark.parametrize("row", AS_THE_CONVERSATION_STANDS, ids=lambda row: f"{row[0]}-{row[1]}-{row[2]}")
def test_each_corrected_conversation_ends_where_its_own_fields_send_it(row, corpus):
    seeds, _, _ = corpus
    mrn, session_id, segment_id, _ = row
    _, segment = _the_segment(seeds, mrn, session_id, segment_id)
    outcome = derive_expected_outcome(segment)
    assert segment["expected_outcome"] == outcome.value
    assert segment["triage_category"] == derive_triage_category(outcome).value


def test_one_man_does_not_carry_two_neurodegenerative_diseases(corpus):
    seeds, emr, patients = corpus
    mrn = "PT000715"
    written = json.dumps([emr[mrn], seeds[mrn], patients[mrn]], ensure_ascii=False)
    assert "lzheimer" not in written, "the dementia and the Parkinson's are the same illness here"
    assert "Parkinson" in written


def test_the_infant_in_a_record_is_born_before_the_visits_that_mention_it(corpus):
    _, emr, _ = corpus
    visits = {one["metadata"]["event_index"]: one for one in emr["PT000335"]}
    postpartum = visits[3]["note"]["note"]["subjective"]
    weeks = re.search(r"well (\w+) weeks after delivery", postpartum)
    assert weeks and weeks.group(1) == "seven", "the delivery must precede the visits that breastfeed"
    for index in (1, 2):
        body = json.dumps(visits[index]["note"]["note"], ensure_ascii=False)
        assert "infant" in body


@pytest.mark.parametrize("absent", ["Rheumatoid Arthritis", "Hepatitis B'", "rheumatoid"])
def test_a_record_does_not_discuss_an_illness_it_holds_nowhere(absent, corpus):
    seeds, emr, _ = corpus
    mrn = "PT000289"
    written = json.dumps([seeds[mrn], emr[mrn]], ensure_ascii=False)
    assert absent not in written
