"""Every eval session's difficulty is labelled and scored together, or neither.

Covers the composition section of `audit_eval_cohort`, which used to stop at a `KeyError` on the
hundred and fifty-two sessions added after the cohort was last re-scored, so nothing below it ran.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR

THE_SEEDS = json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8"))
# The bands harden_eval_corpus cut, read off the sessions it labelled.
THE_BANDS = {"easy": (24.0, 57.5), "medium": (57.5, 117.0), "hard": (116.0, 204.0),
             "fiendish": (204.0, 381.0)}
A_SESSION_WORTH_TRUSTING = 1500


def the_sessions():
    """Every session of the eval cohort, with the record it belongs to."""
    for mrn, record in THE_SEEDS.items():
        for session in record.get("sessions") or []:
            yield mrn, session


def test_the_audit_reads_the_sessions_rather_than_finding_none():
    assert len(list(the_sessions())) >= A_SESSION_WORTH_TRUSTING


def test_no_session_is_labelled_without_being_scored():
    half = [(mrn, session.get("session_id"), session.get("difficulty"),
             session.get("difficulty_score"))
            for mrn, session in the_sessions()
            if ("difficulty" in session) != ("difficulty_score" in session)]
    assert half == []


def test_every_label_sits_in_the_band_it_was_cut_from():
    adrift = [(mrn, session.get("session_id"), session["difficulty"],
               session["difficulty_score"])
              for mrn, session in the_sessions() if "difficulty" in session
              for low, high in [THE_BANDS[session["difficulty"]]]
              if not low <= session["difficulty_score"] <= high]
    assert adrift == []


@pytest.mark.parametrize("label", sorted(THE_BANDS))
def test_every_band_holds_sessions_of_its_own(label):
    assert any(session.get("difficulty") == label for _, session in the_sessions())
