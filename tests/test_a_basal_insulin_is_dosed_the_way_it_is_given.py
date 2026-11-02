"""A basal insulin is dosed the way a basal insulin is given.

A hundred and sixty passages in twenty-two records prescribed insulin glargine as an oral tablet of
five hundred milligrams twice daily, on a ladder of milligram doses that belongs to metformin. Every
one of those records orders the drug in units once daily, so the order settled each passage.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_a_basal_insulin_be_dosed_the_way_it_is_given import (
    AS_THE_DOSE_IS_WRITTEN,
    AS_THE_LADDER_READS,
    AS_THE_ROUTE_READS,
    A_RUNG_OF_THE_LADDER,
    THE_DRUG,
    the_dose_this_visit_orders,
    the_doses_settled,
    the_ladder_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
# What glargine must never be: a milligram dose, an oral route, or a twice-daily schedule.
NOT_HOW_IT_IS_GIVEN = re.compile(
    r"\bmg\b|\bg\b|tablet|\bPO\b|orally|twice daily|BID|TID|with meals|gastrointestinal", re.I)
ITS_OWN_DOSE = re.compile(rf"{THE_DRUG}\b[^,;.\n]{{0,45}}", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _every_mention():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                body = (encounter.get("note") or {}).get("note") or {}
                for field, written in body.items():
                    if isinstance(written, str) and THE_DRUG in written.lower():
                        yield mrn, (encounter.get("metadata") or {}).get("event_index"), \
                            field, written


def test_no_passage_doses_the_drug_in_milligrams():
    for mrn, at, field, written in _every_mention():
        assert not AS_THE_DOSE_IS_WRITTEN.search(written), (mrn, at, field)


def test_no_passage_gives_it_by_mouth_or_twice_a_day():
    for mrn, at, field, written in _every_mention():
        for mention in ITS_OWN_DOSE.finditer(written):
            its_own = re.split(r"\band\b", mention.group(0))[0]
            assert not NOT_HOW_IT_IS_GIVEN.search(its_own), (mrn, at, field, its_own)


def test_every_order_is_in_units_once_daily():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if THE_DRUG not in str(order.get("drug_name") or "").lower():
                        continue
                    assert order.get("dosage_unit") == "units", mrn
                    assert order.get("frequency") == "once daily", mrn


def test_every_moved_sentence_reads_the_way_its_record_gives_it():
    for row in AS_THE_LADDER_READS + AS_THE_ROUTE_READS:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at, row.field)
        assert row.was not in written, (row.mrn, row.at, row.field)


def test_no_moved_sentence_contains_the_passage_it_replaced():
    """A replacement holding its own anchor would move again on every run."""
    for row in AS_THE_LADDER_READS + AS_THE_ROUTE_READS:
        assert row.was not in row.instead, (row.mrn, row.at, row.field)


def test_a_settled_record_moves_nothing():
    for row in AS_THE_LADDER_READS + AS_THE_ROUTE_READS:
        assert the_ladder_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            assert the_doses_settled(encounters) == 0, mrn


def test_the_dose_read_is_the_most_recent_one_ordered():
    encounters = [
        {"metadata": {"event_index": 1},
         "medications": [{"drug_name": "insulin glargine", "dosage": 8.0}]},
        {"metadata": {"event_index": 2}, "medications": []},
        {"metadata": {"event_index": 3},
         "medications": [{"drug_name": "insulin glargine", "dosage": 10.0}]},
    ]
    assert the_dose_this_visit_orders(encounters, 1) == 8
    assert the_dose_this_visit_orders(encounters, 2) == 8
    assert the_dose_this_visit_orders(encounters, 3) == 10


def test_a_record_dosing_it_in_milligrams_and_ordering_none_is_refused():
    encounters = [{"metadata": {"event_index": 1},
                   "note": {"note": {"plan": "Continue insulin glargine 500 mg PO BID."}}}]
    with pytest.raises(ValueError, match="no order says in what"):
        the_doses_settled(encounters)


def test_every_rewritten_escalation_names_a_rung_of_its_own_ladder():
    """An escalation target is the next rung up from the dose its visit ordered."""
    a_target = re.compile(r"to (\d+) units")
    for row in AS_THE_LADDER_READS:
        named = a_target.search(row.instead)
        if not named:
            continue
        ordered = the_dose_this_visit_orders(_cohort(row.cohort)[row.mrn], row.at)
        rise = int(named.group(1)) - ordered
        assert rise in (0, A_RUNG_OF_THE_LADDER), (row.mrn, row.at, ordered, named.group(1))
