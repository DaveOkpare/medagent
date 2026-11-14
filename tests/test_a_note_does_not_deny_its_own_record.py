"""A note does not deny the episode its own record recorded.

Covers `let_a_note_not_deny_its_own_record`: four denials of a first episode in charts that hold
an earlier one, and the visit in each chart that holds it.
"""

import pathlib

import pytest

from data.corpus_files import read
from sampling.let_a_note_not_deny_its_own_record import AS_A_DENIAL_IS_SETTLED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
THE_PATIENTS_OWN_ACCOUNT = "subjective"


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("row", [row for rows in AS_A_DENIAL_IS_SETTLED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_denial_the_record_refutes_is_gone(row):
    """The sentence is gone, and the visit that refuted it is still there to refute it."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    charts = the_charts(cohort)
    event = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    assert row.said not in event["note"][ "note"][THE_PATIENTS_OWN_ACCOUNT]
    assert any(one["metadata"]["event_index"] == row.recorded_at for one in charts[row.mrn])


@pytest.mark.parametrize("row", [row for rows in AS_A_DENIAL_IS_SETTLED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_what_is_left_still_reads_as_a_sentence(row):
    """Removing a sentence leaves no double space and no space before a full stop."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][THE_PATIENTS_OWN_ACCOUNT]
    assert "  " not in said
    assert " ." not in said
    assert said == said.strip()
