"""Every session says whether it is an eval item.

Covers `let_every_eval_session_say_it_is_one`, and carries both the invariant and the refusal: every
session of both cohorts now holds `is_eval`, and the thirteen are scored by a
corpus-wide re-score, which is what makes every graded session's score comparable again.

The key-set census is here too. A misspelled or absent key is invisible to every clinical check, so
the shapes are swept rather than the values.
"""

import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_every_eval_session_say_it_is_one import (
    AS_THE_SESSION_IS_FLAGGED, SEED_FILES, THE_FIELD_THE_FLAG_FOLLOWS, WHERE_THE_FLAG_IS,
    flagged, the_flag_its_siblings_hold, the_session_of)

THE_SEEDS = {cohort: read(DATA_DIR / filename)
             for cohort, filename in SEED_FILES.items()}
A_SESSION_WORTH_TRUSTING = 8000
# The graded sessions of the eval cohort, so a re-score read against an empty corpus fails.
EVERY_GRADED_SESSION = 1558
# The shapes the corpus holds beside the full one, which are deliberate and are counted here so a
# new straggler shows up: a train session carrying a difficulty the train cohort does not grade on,
# a train session with no supplementary tools, and an eval history session, which is not graded.
# The thirteen are scored now, by a corpus-wide re-score, and keep only the supplementary tools
# that are never rebuilt. The 139 are history sessions, which are not graded at all.
# Two train sessions now carry the key: a booking their patient declined stays reachable as a supplementary tool.
AS_A_SHAPE_IS_HELD = {"train": {("difficulty",): 100, ("supplementary_tools",): 29},
                      "eval": {("difficulty", "difficulty_score"): 139,
                               ("supplementary_tools",): 13}}
EVERY_ROW = [(cohort, row) for cohort, rows in AS_THE_SESSION_IS_FLAGGED.items() for row in rows]


def the_sessions_of(cohort):
    """Every session of one cohort's seeds, with the patient it belongs to."""
    for mrn, block in THE_SEEDS[cohort].items():
        for session in block.get("sessions") or []:
            yield mrn, session


def test_the_audit_reads_the_sessions_rather_than_finding_none():
    counted = sum(1 for cohort in THE_SEEDS for _ in the_sessions_of(cohort))
    assert counted >= A_SESSION_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_session_says_whether_it_is_an_eval_item(cohort):
    silent = [(mrn, session.get("session_id")) for mrn, session in the_sessions_of(cohort)
              if WHERE_THE_FLAG_IS not in session]
    assert silent == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_record_mixes_the_flag(cohort):
    """The rule the thirteen values were read from: a record is an eval record or it is not."""
    mixed = [mrn for mrn, block in THE_SEEDS[cohort].items()
             if len({session[WHERE_THE_FLAG_IS] for session in block["sessions"]
                     if WHERE_THE_FLAG_IS in session}) > 1]
    assert mixed == []


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_session_already_carries_the_flag(cohort, row):
    session = the_session_of(THE_SEEDS[cohort][row.mrn], row.session_id)
    assert flagged(session, row) is False
    assert session[WHERE_THE_FLAG_IS] is row.it_is_an_eval_item


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_flag_written_is_the_one_its_own_siblings_hold(cohort, row):
    assert the_flag_its_siblings_hold(THE_SEEDS[cohort][row.mrn]) is row.it_is_an_eval_item


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_flag_written_sits_where_the_other_sessions_carry_it(cohort, row):
    fields = list(the_session_of(THE_SEEDS[cohort][row.mrn], row.session_id))
    between = fields[fields.index(THE_FIELD_THE_FLAG_FOLLOWS) + 1:fields.index(WHERE_THE_FLAG_IS)]
    assert between in ([], ["difficulty", "difficulty_score"])


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_census_of_session_shapes_is_what_it_was_measured_to_be(cohort):
    """A key that is absent is invisible to every check that reads its value."""
    shapes = Counter(tuple(sorted(session)) for _, session in the_sessions_of(cohort))
    full = max(shapes, key=lambda shape: shapes[shape])
    held = {tuple(sorted(set(full) ^ set(shape))): count for shape, count in shapes.items()
            if shape != full}
    assert held == AS_A_SHAPE_IS_HELD[cohort]


def test_the_difficulty_bands_are_contiguous_and_do_not_overlap():
    """Which is why a band cannot be assigned without a score on the same scale."""
    spans = {}
    for _, session in the_sessions_of("eval"):
        if "difficulty" in session:
            scores = spans.setdefault(session["difficulty"], [])
            scores.append(session["difficulty_score"])
    ordered = sorted((min(scores), max(scores), label) for label, scores in spans.items())
    assert len(ordered) == 4
    for (_, higher, _), (lower, _, _) in zip(ordered, ordered[1:]):
        assert lower >= higher


def test_every_stored_difficulty_score_is_the_one_todays_corpus_gives():
    """This was the refusal's premise, inverted: a corpus-wide re-score made them comparable."""
    from sampling.let_every_graded_session_be_scored_on_todays_corpus import (
        THE_PLACES_A_SCORE_CARRIES)
    from sampling.select_benchmark_sessions import build_corpus_frequencies, score_session

    records = {one["mrn_no"]: one for one in
               read(DATA_DIR / "patient_eval.json")}
    conditions, categories = build_corpus_frequencies(THE_SEEDS["eval"])
    adrift = []
    scored = 0
    for mrn, session in the_sessions_of("eval"):
        if "difficulty_score" not in session:
            continue
        scored += 1
        recomputed = score_session(mrn, session, records[mrn], conditions, categories,
                                   sum(conditions.values()), sum(categories.values()))["score"]
        if round(recomputed, THE_PLACES_A_SCORE_CARRIES) != session["difficulty_score"]:
            adrift.append((mrn, session["session_id"], session["difficulty_score"], recomputed))
    assert adrift == []
    # Without this the check passes on a corpus that stores no score at all.
    assert scored >= EVERY_GRADED_SESSION


def test_a_flag_is_written_once_and_then_left_alone():
    row = AS_THE_SESSION_IS_FLAGGED["eval"][0]
    session = {"session_id": row.session_id, THE_FIELD_THE_FLAG_FOLLOWS: [], "themes": []}
    assert flagged(session, row) is True
    assert list(session) == ["session_id", THE_FIELD_THE_FLAG_FOLLOWS, WHERE_THE_FLAG_IS, "themes"]
    assert flagged(session, row) is False


def test_a_flag_goes_at_the_end_where_the_field_it_follows_is_gone():
    row = AS_THE_SESSION_IS_FLAGGED["eval"][0]
    session = {"session_id": row.session_id, "themes": []}
    assert flagged(session, row) is True
    assert list(session) == ["session_id", "themes", WHERE_THE_FLAG_IS]


def test_siblings_that_disagree_answer_nothing():
    assert the_flag_its_siblings_hold({"sessions": [{WHERE_THE_FLAG_IS: True},
                                                    {WHERE_THE_FLAG_IS: False}]}) is None
    assert the_flag_its_siblings_hold({"sessions": [{}]}) is None
    assert the_flag_its_siblings_hold({"sessions": [{WHERE_THE_FLAG_IS: True}]}) is True
