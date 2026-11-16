"""Each drug is spelled the one way its own orders prefer.

Covers `let_a_drug_be_spelled_one_way`: the five drugs the corpus wrote two ways, the spelling each
one's own majority chose, and the guard that only the capital moved.
"""

import functools
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_drug_be_spelled_one_way import (
    AND_IN_EVAL,
    AS_THE_DRUG_IS_SPELLED,
    CHART_FILES,
    DRUGS_WRITTEN_TWO_WAYS_IN_TRAIN,
    ORDERS_RESPELLED,
    only_the_capital_changed,
    the_spelling_preferred,
    the_spelling_settled,
    the_spellings_in,
)


@functools.lru_cache(maxsize=2)
def the_charts(cohort):
    return read(ROOT / "src" / "data" / CHART_FILES[cohort])


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_drug_in_either_cohort_is_written_two_ways(cohort):
    two_ways = {drug: dict(counted) for drug, counted in the_spellings_in(the_charts(cohort)).items()
                if len(counted) > 1}
    assert two_ways == {}


@pytest.mark.parametrize("drug,preferred", sorted(AS_THE_DRUG_IS_SPELLED.items()))
def test_each_drug_reads_as_the_roster_settles_it(drug, preferred):
    written = Counter()
    for cohort in CHART_FILES:
        for spelling, count in the_spellings_in(the_charts(cohort)).get(drug, Counter()).items():
            written[spelling] += count
    assert set(written) == {preferred}, dict(written)


@pytest.mark.parametrize("drug,preferred", sorted(AS_THE_DRUG_IS_SPELLED.items()))
def test_each_preferred_spelling_names_the_same_drug(drug, preferred):
    assert only_the_capital_changed(drug, preferred)


def test_the_roster_is_the_size_the_audit_reported():
    assert len(AS_THE_DRUG_IS_SPELLED) == DRUGS_WRITTEN_TWO_WAYS_IN_TRAIN
    assert AND_IN_EVAL == 0
    assert ORDERS_RESPELLED == 38


def test_a_drug_the_pass_has_no_opinion_on_is_left_alone():
    assert the_spelling_preferred("doxycycline") == "doxycycline"
    assert the_spelling_preferred("Tenofovir disoproxil fumarate") == "Tenofovir disoproxil fumarate"


def test_the_majority_chose_each_spelling_rather_than_a_rule():
    """Four take the capital and one takes the lower case, which no single rule would give."""
    capitalised = [one for one in AS_THE_DRUG_IS_SPELLED.values() if one[:1].isupper()]
    lower = [one for one in AS_THE_DRUG_IS_SPELLED.values() if not one[:1].isupper()]
    assert len(capitalised) == 4
    assert lower == ["dolutegravir"]


def test_a_settled_visit_is_not_respelled_twice():
    for cohort in CHART_FILES:
        for events in the_charts(cohort).values():
            for event in events:
                assert the_spelling_settled(event) == 0


def test_a_respelling_that_would_change_the_drug_is_refused():
    assert not only_the_capital_changed("lamivudine", "zidovudine")


def test_an_order_whose_drug_is_not_on_the_roster_is_untouched():
    event = {"metadata": {"mrn_no": "PT000000"},
             "medications": [{"drug_name": "doxycycline"}, {"drug_name": "Lamivudine"}]}
    assert the_spelling_settled(event) == 0
    assert [one["drug_name"] for one in event["medications"]] == ["doxycycline", "Lamivudine"]


def test_an_order_in_the_minority_spelling_is_written_to_the_majority():
    event = {"metadata": {"mrn_no": "PT000000"}, "medications": [{"drug_name": "lamivudine"}]}
    assert the_spelling_settled(event) == 1
    assert event["medications"][0]["drug_name"] == "Lamivudine"
