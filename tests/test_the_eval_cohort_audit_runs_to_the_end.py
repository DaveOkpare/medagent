"""Every eval session's difficulty is labelled and scored together, or neither.

Covers the composition section of `audit_eval_cohort`, which used to stop at a `KeyError` on the
hundred and fifty-two sessions added after the cohort was last re-scored, so nothing below it ran.

It also pins what that section now reports. Its first four figures were graded against the build
spec -- 50 to 100 patients, 250 to 500 encounters and sessions, and a three-band 10/30/60
difficulty split -- and the cohort has grown past all of them on purpose, so the section printed
four by-design facts as problems. The counts are printed plainly now, and the only thing graded is
each band against the share `harden_eval_corpus` cut it to.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read

THE_SEEDS = read(DATA_DIR / "session_seeds_eval.json")
# The four labels, easiest first. They are cut by rank to fixed shares of 15/30/35/20, so what a
# label means is where it sits in the order and not any score, and a rescore of the corpus moves
# every boundary a little: an earlier version of this test pinned the cut points and had to be
# edited whenever a pass ran, five times. The property that holds is that the order is kept.
THE_LABELS_EASIEST_FIRST = ("easy", "medium", "hard", "fiendish")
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


def _the_scores_by_label():
    held = {label: [] for label in THE_LABELS_EASIEST_FIRST}
    for _, session in the_sessions():
        if "difficulty" in session:
            held[session["difficulty"]].append(session["difficulty_score"])
    return held


def test_no_label_scores_below_an_easier_one():
    """A session labelled harder never scores lower than one labelled easier."""
    held = _the_scores_by_label()
    for easier, harder in zip(THE_LABELS_EASIEST_FIRST, THE_LABELS_EASIEST_FIRST[1:]):
        assert max(held[easier]) <= min(held[harder]), (easier, harder)


@pytest.mark.parametrize("label", THE_LABELS_EASIEST_FIRST)
def test_every_band_holds_sessions_of_its_own(label):
    assert any(session.get("difficulty") == label for _, session in the_sessions())


def test_the_composition_section_grades_nothing_the_cohort_outgrew():
    """A target the corpus was built past is not a finding, and reading it as one hides the rest."""
    written = (ROOT / "src" / "sampling" / "audit_eval_cohort.py").read_text(encoding="utf-8")
    composition = written.split("5. Cohort composition")[1]
    for retired in ("target 50-100", "target 250-500", "target 10/30/60"):
        assert retired not in composition


@pytest.mark.parametrize("label, share", [("easy", 0.15), ("medium", 0.30), ("hard", 0.35),
                                          ("fiendish", 0.20)])
def test_every_band_holds_the_share_it_was_cut_to(label, share):
    """The one figure the section still grades, against the table that cuts it."""
    from sampling.audit_eval_cohort import A_BAND_IS_CUT_TO_WITHIN

    labelled = [session["difficulty"] for _, session in the_sessions()
                if "difficulty" in session]
    held = 100 * labelled.count(label) / len(labelled)
    assert abs(held - 100 * share) <= A_BAND_IS_CUT_TO_WITHIN


def test_the_bands_are_read_from_the_table_that_cuts_them():
    """The shares above are the owner's, so a change there has to reach this test."""
    from sampling.harden_eval_corpus import DIFFICULTY_BANDS

    assert dict(DIFFICULTY_BANDS) == {"easy": 0.15, "medium": 0.30, "hard": 0.35, "fiendish": 0.20}


def test_the_only_ungraded_sessions_are_the_history_a_benchmark_item_looks_back_at():
    """A graded session with no difficulty would be one somebody forgot; there are none left."""
    ungraded = [session for _, session in the_sessions() if "difficulty" not in session]
    assert len(ungraded) == 139
    assert [session for session in ungraded if session.get("is_eval")] == []
    assert sum(1 for session in ungraded if session.get("is_eval") is False) == 139

