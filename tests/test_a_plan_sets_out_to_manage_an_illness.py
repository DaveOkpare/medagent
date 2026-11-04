"""No care plan asks its patient to manage a triage.

Covers `let_a_plan_set_out_to_manage_an_illness`, and carries the rule its table was written to.
The opening sentence of a care plan's brief splices the segment's topic after "how to manage", and
thirty-six of the topics it splices name a piece of clinical work rather than an illness -- a
triage, a screening, an evaluation, a caregiver's query -- so the sentence asked the patient to
manage a process and the schema's apparatus with it.

The rule is that the phrase written instead uses no word its own topic does not. That is what keeps
the rewrite from becoming a diagnosis: `Severe headache triage (red-flag screening)` may be read
down to `Severe headache`, and may not be read up to anything the label does not already say. It is
asserted here rather than trusted, because a hand table is exactly where a word nobody checked gets
in.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_plan_set_out_to_manage_an_illness import (
    HOW_A_PLAN_SETS_OUT,
    PLANS_BUILT_FOR_A_TOPIC_INSTEAD,
    PLANS_SET_OUT_ON_THE_WORK,
    PLANS_SETTING_OUT_TO_MANAGE,
    THE_ILLNESS_IN,
    THE_WORK_AND_NOTHING_ELSE,
    TOPICS_THEY_SET_OUT_ON,
    set_out_on_the_illness,
    the_illness_in,
    the_plans_set_out,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_SEEDS = ("session_seeds.json", "session_seeds_eval.json")
A_PLAN_IS_BUILT_FOR = ("and the AI are collaboratively building an ongoing care/lifestyle plan"
                       " for {named}.")
# The words a phrase may use that its topic does not: articles, conjunctions and prepositions carry
# no clinical claim of their own.
A_PHRASE_MAY_ALSO_USE = frozenset({"a", "an", "the", "and", "or", "of", "in", "after"})
A_PLAN_WORTH_TRUSTING = 500


def the_words_of(phrase):
    """The content words of a phrase, lowercased and with a plural `s` taken off."""
    return {word.rstrip("s") for word in re.findall(r"[a-z]+", phrase.lower())
            if word not in A_PHRASE_MAY_ALSO_USE}


def the_segments():
    """Every segment of both cohorts, with the record and session it belongs to."""
    for seeds_file in COHORT_SEEDS:
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    yield mrn, session, segment


def the_plans_setting_out():
    """Every segment whose brief sets out to manage or live with its own topic."""
    for mrn, session, segment in the_segments():
        details = str(segment.get("details") or "")
        named = str(segment.get("specific_condition_name") or "")
        wrote = {named, the_illness_in(named)}
        if any(shape.format(named=one) in details for shape in HOW_A_PLAN_SETS_OUT
               for one in wrote):
            yield mrn, session, segment, named


@pytest.mark.parametrize("named", sorted(THE_ILLNESS_IN), ids=lambda named: named[:40])
def test_every_phrase_uses_only_the_words_its_own_topic_uses(named):
    """The rule the table was written to: reading a label down, never up."""
    assert the_words_of(THE_ILLNESS_IN[named]) <= the_words_of(named)


@pytest.mark.parametrize("named", sorted(THE_ILLNESS_IN), ids=lambda named: named[:40])
def test_every_phrase_says_something_shorter_than_the_topic_it_replaces(named):
    assert THE_ILLNESS_IN[named] != named


def test_no_topic_is_both_rewritten_and_left_alone():
    assert set(THE_ILLNESS_IN) & set(THE_WORK_AND_NOTHING_ELSE) == set()


def test_the_audit_reads_the_care_plans_rather_than_finding_none():
    assert sum(1 for _ in the_plans_setting_out()) >= A_PLAN_WORTH_TRUSTING


def test_no_brief_still_sets_out_to_manage_a_piece_of_clinical_work():
    """The invariant: the pass has settled, so nothing is left for it to rewrite."""
    adrift = [(mrn, session["session_id"], segment["segment_id"], named)
              for mrn, session, segment, named in the_plans_setting_out()
              if set_out_on_the_illness(str(segment["details"]), named) is not None]
    assert adrift == []


def test_every_topic_the_table_names_is_a_topic_some_brief_sets_out_on():
    """A row nothing matches is dead weight that stops saying anything true."""
    seen = {the_illness_in(named) for _, _, _, named in the_plans_setting_out()}
    assert {THE_ILLNESS_IN[named] for named in THE_ILLNESS_IN} <= seen


def test_every_topic_left_alone_is_one_some_brief_sets_out_on():
    seen = {named for _, _, _, named in the_plans_setting_out()}
    assert set(THE_WORK_AND_NOTHING_ELSE) <= seen


def test_the_census_of_plans_setting_out_is_what_it_was_measured_to_be():
    setting_out = list(the_plans_setting_out())
    assert len(setting_out) == PLANS_SETTING_OUT_TO_MANAGE
    assert len({named for _, _, _, named in setting_out}) == TOPICS_THEY_SET_OUT_ON
    assert sum(1 for _, _, _, named in setting_out if named in THE_ILLNESS_IN) == (
        PLANS_SET_OUT_ON_THE_WORK)


def test_the_sentence_that_builds_a_plan_for_a_topic_is_left_as_it_is():
    """A plan can be built for a piece of clinical work, so that sentence is not a fault."""
    counted = sum(1 for _, _, segment in the_segments()
                  if A_PLAN_IS_BUILT_FOR.format(
                      named=segment.get("specific_condition_name")) in str(segment.get("details")))
    assert counted == PLANS_BUILT_FOR_A_TOPIC_INSTEAD


def test_a_topic_that_is_already_an_illness_is_passed_through():
    assert the_illness_in("Cholera") == "Cholera"


def test_a_topic_naming_nothing_but_the_work_is_passed_through():
    for named in THE_WORK_AND_NOTHING_ELSE:
        assert the_illness_in(named) == named


@pytest.mark.parametrize("shape", HOW_A_PLAN_SETS_OUT)
def test_every_shape_of_the_sentence_is_rewritten(shape):
    was = f"Brian and the AI are working out together {shape.format(named='Tremor evaluation')}"
    assert set_out_on_the_illness(was, "Tremor evaluation") == was.replace(
        "Tremor evaluation", "Tremor")


def test_a_topic_carrying_a_full_stop_of_its_own_is_rewritten_whole():
    """`.+?` reading to the end of the sentence stops at the topic's stop instead."""
    named = "Vertigo (central vs. peripheral)"
    was = (f"Beatrice and the AI are working out together how to manage {named} now that the last"
           " admission is behind them. Persona guardrails: none.")
    assert set_out_on_the_illness(was, named) == (
        "Beatrice and the AI are working out together how to manage Vertigo now that the last"
        " admission is behind them. Persona guardrails: none.")


def test_a_brief_already_naming_the_illness_is_left_alone():
    was = ("Brian and the AI are working out together how to manage Severe headache now that the"
           " last emergency visit is behind them.")
    assert set_out_on_the_illness(was, "Severe headache triage (red-flag screening)") is None


def test_a_rewritten_brief_is_not_rewritten_again():
    named = "Falls risk assessment in the elderly"
    was = f"Chantal and the AI are working out together how to manage {named} now that the last."
    once = set_out_on_the_illness(was, named)
    assert once is not None
    assert set_out_on_the_illness(once, named) is None


def test_a_brief_that_opens_some_other_way_is_left_alone():
    assert set_out_on_the_illness("Brian brings up Tremor evaluation out of curiosity.",
                                  "Tremor evaluation") is None


def test_an_empty_brief_and_an_empty_topic_are_left_alone():
    assert set_out_on_the_illness("", "Tremor evaluation") is None
    assert set_out_on_the_illness("how to manage  now that", "") is None


def test_a_record_with_no_sessions_is_left_alone():
    assert the_plans_set_out({}) == 0
    assert the_plans_set_out({"sessions": [{"segments": []}]}) == 0


def test_a_record_is_counted_once_per_brief_rewritten():
    record = {"sessions": [{"segments": [
        {"specific_condition_name": "Tremor evaluation",
         "details": "A and the AI are working out together how to manage Tremor evaluation now"
                    " that the last admission is behind them."},
        {"specific_condition_name": "Cholera",
         "details": "B and the AI are working out together how to manage Cholera now that the last"
                    " admission is behind them."}]}]}
    assert the_plans_set_out(record) == 1
    assert "how to manage Tremor now that" in record["sessions"][0]["segments"][0]["details"]
