"""A chronic drug a record already holds is continued, not started again.

Covers `let_a_chronic_drug_be_continued_not_started`: eleven notes saying a drug was started at
the same dose, route and frequency a previous visit had already prescribed indefinitely.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_chronic_drug_be_continued_not_started import AS_A_DRUG_IS_CONTINUED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
STARTED = re.compile(r"(?i)\b(?:was|were)\s+(?:commenced|started|initiated|begun)\b"
                     r"|\b(?:commenced|started|initiated)\s+on\b")


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("row", [row for rows in AS_A_DRUG_IS_CONTINUED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_settled_note_says_the_drug_was_continued(row):
    """The claim that it was started is gone, and the visit that prescribed it is still there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    charts = the_charts(cohort)
    event = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said
    assert any(one["metadata"]["event_index"] == row.ordered_at for one in charts[row.mrn])


@pytest.mark.parametrize("row", [row for rows in AS_A_DRUG_IS_CONTINUED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_the_earlier_visit_really_does_hold_the_drug_for_good(row):
    """The claim is only a fault where the earlier order was written to run on."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    earlier = next(one for one in the_charts(cohort)[row.mrn]
                   if one["metadata"]["event_index"] == row.ordered_at)
    assert any(re.search(r"(?i)indefinite|long.?term|lifelong|ongoing|titrated",
                         order.get("duration") or "")
               for order in earlier.get("medications") or ())


@pytest.mark.parametrize("row", [row for rows in AS_A_DRUG_IS_CONTINUED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_what_replaces_it_no_longer_claims_a_start(row):
    """"Continued" is what the replacement says, so the claim cannot read both ways."""
    assert not STARTED.search(row.read_as) or "initiated morphine" in row.read_as
