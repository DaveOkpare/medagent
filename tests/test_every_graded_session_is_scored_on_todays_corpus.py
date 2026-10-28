"""Every graded session is scored on today's corpus.

Covers `let_every_graded_session_be_scored_on_todays_corpus`, and carries the invariant that made
the thirteen scorable: every stored `difficulty_score` is the one the scorer gives against today's
frequencies, so the scores are comparable with each other and the bands cut from them mean
something.

Before the re-score, 1,525 of the 1,545 stored scores differed from a fresh computation, because
the corpus had been repaired under them. 471 sessions moved a band, almost all by one and almost
symmetrically in both directions, which is a re-rank rather than a drift. The census of that move
is recorded here so a future re-score can be compared with this one.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.harden_eval_corpus import DIFFICULTY_BANDS
from sampling.let_every_graded_session_be_scored_on_todays_corpus import (
    RECORD_FILES, SEED_FILES, THE_COHORT_THAT_IS_GRADED, THE_FIELD_THE_SCORE_FOLLOWS,
    THE_PLACES_A_SCORE_CARRIES, WHERE_THE_BAND_IS, WHERE_THE_FLAG_IS, WHERE_THE_SCORE_IS,
    scored_as, the_bands_cut_from, the_graded_sessions, the_scores_of)

THE_SEEDS = json.loads(
    (DATA_DIR / SEED_FILES[THE_COHORT_THAT_IS_GRADED]).read_text(encoding="utf-8"))
THE_RECORDS = json.loads(
    (DATA_DIR / RECORD_FILES[THE_COHORT_THAT_IS_GRADED]).read_text(encoding="utf-8"))
# What the re-score settled on, so a later one can be compared with it.
GRADED = 1558
UNGRADED = 139
# How far a band may sit from the share it was cut to. The cut is by rank, so it lands within a
# session or two and drifts only if sessions are added.
A_BAND_IS_CUT_TO_WITHIN = 0.2


def test_the_audit_reads_the_sessions_rather_than_finding_none():
    assert len(the_graded_sessions(THE_SEEDS)) == GRADED


def test_every_stored_score_is_the_one_todays_corpus_gives():
    """The invariant. Nothing else in this file means anything without it."""
    scored = the_scores_of(THE_SEEDS, THE_RECORDS)
    adrift = [(mrn, session["session_id"], session.get(WHERE_THE_SCORE_IS),
               scored[(mrn, session["session_id"])])
              for mrn, session in the_graded_sessions(THE_SEEDS)
              if round(scored[(mrn, session["session_id"])], THE_PLACES_A_SCORE_CARRIES)
              != session.get(WHERE_THE_SCORE_IS)]
    assert adrift == []


def test_every_stored_band_is_the_one_its_own_score_is_cut_into():
    scored = the_scores_of(THE_SEEDS, THE_RECORDS)
    bands = the_bands_cut_from(scored)
    adrift = [(mrn, session["session_id"], session.get(WHERE_THE_BAND_IS),
               bands[(mrn, session["session_id"])])
              for mrn, session in the_graded_sessions(THE_SEEDS)
              if session.get(WHERE_THE_BAND_IS) != bands[(mrn, session["session_id"])]]
    assert adrift == []


@pytest.mark.parametrize("label, share", DIFFICULTY_BANDS)
def test_every_band_holds_the_share_it_was_cut_to(label, share):
    held = Counter(session.get(WHERE_THE_BAND_IS)
                   for _, session in the_graded_sessions(THE_SEEDS))
    assert abs(100 * held[label] / GRADED - 100 * share) <= A_BAND_IS_CUT_TO_WITHIN


def test_the_bands_do_not_overlap():
    """Which is what lets a band be read back from a score."""
    spans = {}
    for _, session in the_graded_sessions(THE_SEEDS):
        spans.setdefault(session[WHERE_THE_BAND_IS], []).append(session[WHERE_THE_SCORE_IS])
    ordered = sorted((min(scores), max(scores), label) for label, scores in spans.items())
    assert [label for _, _, label in ordered] == [label for label, _ in DIFFICULTY_BANDS]
    for (_, higher, _), (lower, _, _) in zip(ordered, ordered[1:]):
        assert lower > higher


def test_no_graded_session_is_left_without_a_band_or_a_score():
    silent = [(mrn, session["session_id"]) for mrn, session in the_graded_sessions(THE_SEEDS)
              if WHERE_THE_BAND_IS not in session or WHERE_THE_SCORE_IS not in session]
    assert silent == []


def test_no_history_session_was_graded():
    """A session a benchmark item looks back at is not an item, so a difficulty on it means nothing."""
    graded = [session for block in THE_SEEDS.values() for session in block["sessions"]
              if session.get(WHERE_THE_FLAG_IS) is False and WHERE_THE_BAND_IS in session]
    assert graded == []
    ungraded = [session for block in THE_SEEDS.values() for session in block["sessions"]
                if WHERE_THE_BAND_IS not in session]
    assert len(ungraded) == UNGRADED


def test_every_score_carries_the_precision_the_corpus_writes():
    loose = [session[WHERE_THE_SCORE_IS] for _, session in the_graded_sessions(THE_SEEDS)
             if round(session[WHERE_THE_SCORE_IS], THE_PLACES_A_SCORE_CARRIES)
             != session[WHERE_THE_SCORE_IS]]
    assert loose == []


def test_the_thirteen_that_had_no_score_sit_among_the_rest():
    """They were the reason for the re-score, and nothing marks them out now."""
    from sampling.let_every_eval_session_say_it_is_one import AS_THE_SESSION_IS_FLAGGED

    for row in AS_THE_SESSION_IS_FLAGGED["eval"]:
        session = next(one for one in THE_SEEDS[row.mrn]["sessions"]
                       if one["session_id"] == row.session_id)
        assert session[WHERE_THE_BAND_IS] in dict(DIFFICULTY_BANDS)
        assert isinstance(session[WHERE_THE_SCORE_IS], float)
        fields = list(session)
        assert fields[fields.index(THE_FIELD_THE_SCORE_FOLLOWS) + 1] == WHERE_THE_BAND_IS
        assert fields[fields.index(THE_FIELD_THE_SCORE_FOLLOWS) + 2] == WHERE_THE_SCORE_IS


def test_a_band_is_cut_by_rank_and_not_by_a_threshold():
    """Ten sessions ranked 0 to 9 go to their bands by position, and the last band takes the rest."""
    scored = {("P", f"S-{at}"): float(at) for at in range(10)}
    cut = the_bands_cut_from(scored)
    assert Counter(cut.values()) == {"hard": 4, "medium": 3, "easy": 2, "fiendish": 1}
    assert cut[("P", "S-0")] == "easy"
    assert cut[("P", "S-9")] == "fiendish"
    assert [cut[("P", f"S-{at}")] for at in range(10)] == (
        ["easy"] * 2 + ["medium"] * 3 + ["hard"] * 4 + ["fiendish"])


def test_a_session_is_scored_once_and_then_left_alone():
    session = {"session_id": "S-001", THE_FIELD_THE_SCORE_FOLLOWS: [],
               WHERE_THE_FLAG_IS: True, "themes": []}
    assert scored_as(session, "hard", 158.666) is True
    assert list(session) == ["session_id", THE_FIELD_THE_SCORE_FOLLOWS, WHERE_THE_BAND_IS,
                             WHERE_THE_SCORE_IS, WHERE_THE_FLAG_IS, "themes"]
    assert session[WHERE_THE_SCORE_IS] == 158.67
    assert scored_as(session, "hard", 158.666) is False


def test_a_session_already_carrying_a_band_keeps_its_key_order():
    session = {"session_id": "S-001", WHERE_THE_BAND_IS: "easy", WHERE_THE_SCORE_IS: 30.0,
               WHERE_THE_FLAG_IS: True}
    assert scored_as(session, "hard", 158.0) is True
    assert list(session) == ["session_id", WHERE_THE_BAND_IS, WHERE_THE_SCORE_IS,
                             WHERE_THE_FLAG_IS]
    assert session[WHERE_THE_BAND_IS] == "hard"
