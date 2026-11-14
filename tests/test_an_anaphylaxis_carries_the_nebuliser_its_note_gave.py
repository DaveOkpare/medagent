"""An anaphylaxis carries the nebuliser its own note says it gave.

Covers `let_an_anaphylaxis_carry_the_nebuliser_its_note_gave`: thirteen visits whose shared
management recital names a nebulised salbutamol none of them ordered, and the age the corpus
splits that dose on.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_an_anaphylaxis_carry_the_nebuliser_its_note_gave import (
    AS_A_NEBULISER_IS_OWED,
    THE_ADULT_AGE_YEARS,
    WHAT_AN_ADULT_TAKES_MG,
    WHAT_A_CHILD_TAKES_MG,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
A_RECITED_NEBULISER = re.compile(r"(?i)nebuli[sz]ed salbutamol")
# A plan may hold the nebuliser in reserve, and three notes do: "Consider nebulised salbutamol
# 5 mg if potassium remains >6", "nebulised salbutamol as needed", "give nebulised salbutamol
# 2.5 mg if wheeze develops". A drug held against a contingency is owed no order.
HELD_IN_RESERVE = re.compile(r"(?i)\bconsider|\bif\b|as needed|\bshould\b|\bmay\b|\bprn\b")
# A full stop between two digits is a decimal point. Reading "2.5 mg" as a sentence end cut
# PT000942's clause before the "if wheeze develops" that governs it.
A_SENTENCE_ENDS = re.compile(r"(?<!\d)\.(?!\d)|[;\n\u2022]")
THE_SCHEDULE_THE_CORPUS_WRITES = "every 20 minutes for 3 doses then 4-hourly"


def the_sentence_around(said: str, at: int) -> str:
    """The sentence a match sits in, which is what a conditional governs."""
    opens = max((found.end() for found in A_SENTENCE_ENDS.finditer(said[:at])), default=0)
    closes = A_SENTENCE_ENDS.search(said, at)
    return said[opens: closes.start() if closes else len(said)]


def the_cohort(cohort: str):
    """Read one cohort's charts and the ages its profiles carry."""
    charts, records = (read(DATA_DIR / name)
                       for name in COHORTS[cohort])
    return charts, {one["mrn_no"]: one.get("age") for one in records}


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_every_recited_nebuliser_is_in_the_orders(cohort):
    """A note that says it nebulised salbutamol, rather than considering it, has the order."""
    charts, _ages = the_cohort(cohort)
    missing = []
    for mrn, series in charts.items():
        for event in series:
            body = (event.get("note") or {}).get("note") or {}
            given = [found for said in body.values() if isinstance(said, str)
                     for found in A_RECITED_NEBULISER.finditer(said)
                     if not HELD_IN_RESERVE.search(the_sentence_around(said, found.start()))]
            if not given:
                continue
            if not any("salbutamol" in (order.get("drug_name") or "").lower()
                       for order in event.get("medications") or ()):
                missing.append(f"{mrn} e{event['metadata']['event_index']}")
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_the_nebuliser_dose_is_the_one_its_age_takes(cohort):
    """5 mg from eighteen, 2.5 mg below it, with no exception in the corpus's own 75 orders."""
    charts, ages = the_cohort(cohort)
    wrong = []
    for mrn, series in charts.items():
        age = ages.get(mrn)
        for event in series:
            for order in event.get("medications") or ():
                if order.get("duration") != THE_SCHEDULE_THE_CORPUS_WRITES or age is None:
                    continue
                takes = (WHAT_AN_ADULT_TAKES_MG if age >= THE_ADULT_AGE_YEARS
                         else WHAT_A_CHILD_TAKES_MG)
                if order.get("dosage") != takes:
                    wrong.append(f"{mrn} e{event['metadata']['event_index']} age {age} "
                                 f"takes {order['dosage']} mg, not {takes}")
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("cohort", sorted(AS_A_NEBULISER_IS_OWED))
def test_the_roster_is_the_class_that_was_measured(cohort):
    """Every visit the roster names is still there and carries exactly one such order."""
    charts, _ages = the_cohort(cohort)
    for mrn, at in AS_A_NEBULISER_IS_OWED[cohort]:
        event = next(one for one in charts[mrn] if one["metadata"]["event_index"] == at)
        nebulisers = [order for order in event["medications"]
                      if order.get("duration") == THE_SCHEDULE_THE_CORPUS_WRITES]
        assert len(nebulisers) == 1, f"{mrn} e{at} has {len(nebulisers)}"
