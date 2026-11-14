"""A note's claim about a standing fact answers to the record that holds it.

Covers `let_a_standing_drug_claim_answer_to_the_orders`: six claims about what a patient is
taking, or has had all along, each refuted by the orders, the vitals or the problem list.
"""

import pathlib

import pytest

from data.corpus_files import read
from sampling.let_a_standing_drug_claim_answer_to_the_orders import AS_A_CLAIM_IS_SETTLED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


@pytest.mark.parametrize("row", [row for rows in AS_A_CLAIM_IS_SETTLED.values() for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_settled_claim_reads_as_the_record_does(row):
    """The claim the record refutes is gone, and what replaces it is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    if row.read_as:
        assert row.read_as in said


def test_no_diabetic_is_said_to_be_on_nothing_where_the_record_put_him_on_something():
    """PT000435's first visit ordered metformin and a statin, both long-term."""
    charts = the_charts("train")
    visit = next(one for one in charts["PT000435"] if one["metadata"]["event_index"] == 15)
    assert "No medications currently" not in visit["note"]["note"]["subjective"]
    first = next(one for one in charts["PT000435"] if one["metadata"]["event_index"] == 1)
    assert {order["drug_name"] for order in first["medications"]} >= {"metformin",
                                                                      "atorvastatin"}


def test_no_cognitive_decline_is_claimed_where_the_problem_list_has_none():
    """EV000065 names it in one field of twenty visits, on a list of seven conditions."""
    charts = the_charts("eval")
    said = " ".join(value for one in charts["EV000065"]
                    for value in (one["note"]["note"] or {}).values()
                    if isinstance(value, str))
    assert "baseline cognitive decline" not in said
    assert "masked by neurocognitive decline" not in said
