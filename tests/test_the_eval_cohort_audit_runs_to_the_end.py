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
# The bands the corpus-wide re-score cut, read off the sessions it labelled. They moved when every
# graded session was scored again on today's frequencies, which is what made them comparable.
# The cut points the cohort's own ranking produces, with a tenth of tolerance either side: the
# labels are cut by rank to fixed shares, so rescoring the corpus moves these a little. They moved
# again when eighteen recast conversations stopped expecting a care plan and four stopped running a
# thread they had nothing to act on, both of which the score reads. And once more when ten day
# visits the record could not place were dropped: the eval score reads corpus-wide condition and
# category frequencies, so losing four conversations re-scored sixty sessions by hundredths. The
# shares are still cut to 15/30/35/20 exactly, so every label is the one its rank gives; what moved
# is the score at one boundary, and it moved once more when fifteen dispatches were re-topicked
# onto the illness their own bed recorded: the top of hard now reads 196.05 against a fiendish
# floor of 196.48. It moved a last time when the care plans, the motives and the facilities were
# corrected: the bottom of hard now reads 122.79 against a medium ceiling of 122.76.
THE_BANDS = {"easy": (24.2, 67.9), "medium": (67.8, 122.9), "hard": (122.7, 196.1),
             "fiendish": (196.4, 377.8)}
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

