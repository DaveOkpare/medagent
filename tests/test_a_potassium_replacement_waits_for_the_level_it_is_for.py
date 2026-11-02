"""A potassium replacement waits for the level that calls for it.

Three orders in diabetic emergencies were told to run "until" the serum potassium fell below five,
which is the level that starts replacement rather than the one that stops it.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_potassium_replacement_wait_for_the_level_it_is_for import (
    AS_THE_GATE_READS,
    AS_THE_PASSAGE_READS,
    ORDERS_SAYING_THE_REVERSE,
    THE_DRUG,
    THE_ORDERS_THAT_WAIT,
    VISITS_GIVING_IT_AT_A_RAISED_LEVEL_AND_LEFT,
    the_duration_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
GIVES_POTASSIUM = re.compile(r"potassium chloride|\bKCl\b", re.IGNORECASE)
# A replacement told to run until the level falls is reversed: a falling level is why it is given.
RUNS_UNTIL_IT_FALLS = re.compile(r"until[^<>]{0,24}(?:\bK\+?\b|potassium)[^<>]{0,10}<\s*5",
                                 re.IGNORECASE)
A_RAISED_LEVEL = 5.5
A_FIGURE = re.compile(r"\s*(\d+(?:\.\d+)?)")


def _cohort(cohort):
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _orders():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if GIVES_POTASSIUM.search(str(order.get("drug_name") or "")):
                        yield mrn, encounter, order


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def test_no_potassium_order_runs_until_its_level_falls():
    for mrn, encounter, order in _orders():
        assert not RUNS_UNTIL_IT_FALLS.search(str(order.get("duration") or "")), \
            (mrn, (encounter.get("metadata") or {}).get("event_index"), order.get("duration"))


def test_every_moved_order_waits_for_the_level_instead():
    for row in THE_ORDERS_THAT_WAIT:
        held = [order for order in _the_visit(row).get("medications") or ()
                if str(order.get("drug_name") or "").lower() == THE_DRUG]
        assert held, row.mrn
        assert any(one.get("duration") == AS_THE_GATE_READS for one in held), row.mrn
        assert not any(one.get("duration") == row.was for one in held), row.mrn


def test_the_sentence_that_gives_the_dose_carries_the_gate():
    for row in AS_THE_PASSAGE_READS:
        body = (_the_visit(row).get("note") or {}).get("note") or {}
        written = str(body.get(row.field) or "")
        assert row.instead in written, row.mrn
        assert row.was not in written, row.mrn


def test_a_settled_order_moves_nothing():
    for row in THE_ORDERS_THAT_WAIT:
        assert the_duration_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn
    for row in AS_THE_PASSAGE_READS:
        assert the_passage_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn


def test_a_visit_without_the_order_is_left_alone():
    row = THE_ORDERS_THAT_WAIT[0]
    encounters = [{"metadata": {"event_index": row.at}, "medications": []}]
    assert the_duration_settled(encounters, row) == 0


def test_a_field_holding_neither_reading_is_refused():
    row = AS_THE_PASSAGE_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: "Rehydrate and monitor."}}}]
    with pytest.raises(ValueError, match="does not hold"):
        the_passage_settled(encounters, row)


def test_the_visits_giving_it_at_a_raised_level_are_the_ones_measured():
    """Those left carry the gate in their plans and a duration that does not contradict it."""
    counted = 0
    for mrn, encounter, order in _orders():
        levels = [A_FIGURE.match(str(metric.get("observed_value")))
                  for panel in encounter.get("lab_results") or ()
                  for metric in panel.get("metrics") or ()
                  if re.fullmatch(r"\s*(serum\s+)?potassium\s*", str(metric.get("name") or ""),
                                  re.IGNORECASE)
                  and "mmol" in str(metric.get("observed_value"))
                  + str(metric.get("reference_range"))]
        levels = [float(one.group(1)) for one in levels if one]
        if levels and max(levels) >= A_RAISED_LEVEL:
            counted += 1
    assert counted == VISITS_GIVING_IT_AT_A_RAISED_LEVEL_AND_LEFT + ORDERS_SAYING_THE_REVERSE - 1


def test_the_census_counts_every_order():
    assert len(THE_ORDERS_THAT_WAIT) == ORDERS_SAYING_THE_REVERSE
    assert len({(row.mrn, row.at) for row in THE_ORDERS_THAT_WAIT}) == ORDERS_SAYING_THE_REVERSE
