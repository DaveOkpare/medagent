"""An acute stroke keeps the pressure its penumbra needs.

Eight acute stroke plans drove the systolic below 140 in the first day, one of them by titrating an
intravenous infusion to get there. The six visits that already left the pressure permissive gave
the wording.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_an_acute_stroke_keep_the_pressure_it_needs import (
    AS_THE_TARGET_READS,
    VISITS_DRIVING_IT_DOWN,
    VISITS_LEAVING_THE_PRESSURE_PERMISSIVE,
    the_target_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
AN_INFARCT = re.compile(r"(ischaemic|ischemic) stroke|cerebral infarct", re.I)
# A target this low in the first day is the fault; the permissive figures are 180 and above.
A_TARGET_BELOW_THE_PENUMBRAS_NEED = re.compile(
    r"(maintain|aim|target|titration to target)[^.\n;]{0,40}"
    r"(systolic|SBP|BP)[^.\n;]{0,20}[<]\s*1[34]0", re.I)
LEAVES_IT_PERMISSIVE = re.compile(r"permissive|220/120|220 mmHg|<\s*18[05]|<\s*180", re.I)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _every_acute_infarct():
    for cohort in COHORTS:
        for mrn, encounters in _cohort(cohort).items():
            for encounter in encounters:
                metadata = encounter.get("metadata") or {}
                named = " ".join(one.get("name", "") for one in metadata.get("diagnoses") or ())
                if not AN_INFARCT.search(named):
                    continue
                if not str(metadata.get("acuity") or "").startswith("Acute"):
                    continue
                body = (encounter.get("note") or {}).get("note") or {}
                yield mrn, metadata.get("event_index"), body


def test_every_moved_plan_leaves_the_pressure_permissive():
    for row in AS_THE_TARGET_READS:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at)
        assert row.was not in written, (row.mrn, row.at)
        assert LEAVES_IT_PERMISSIVE.search(row.instead), (row.mrn, row.at)


def test_no_moved_plan_still_drives_the_systolic_down():
    for row in AS_THE_TARGET_READS:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert not A_TARGET_BELOW_THE_PENUMBRAS_NEED.search(row.instead), (row.mrn, row.at)
        assert row.instead in written


def test_the_infusion_is_held_rather_than_titrated_to_a_low_target():
    row = next(one for one in AS_THE_TARGET_READS if one.mrn == "PT001102")
    written = ((_the_visit(row).get("note") or {}).get("note") or {})["plan"]
    assert "hold the IV labetalol infusion unless" in written
    assert "titration to target systolic" not in written


def test_a_settled_plan_moves_nothing():
    for row in AS_THE_TARGET_READS:
        assert the_target_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)


def test_a_field_holding_neither_reading_is_refused():
    row = AS_THE_TARGET_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {row.field: "Admitted for monitoring."}}}]
    with pytest.raises(ValueError, match="does not say"):
        the_target_settled(encounters, row)


def test_a_visit_without_the_field_is_refused():
    row = AS_THE_TARGET_READS[0]
    encounters = [{"metadata": {"event_index": row.at}, "note": {"note": {}}}]
    with pytest.raises(ValueError, match="has no plan"):
        the_target_settled(encounters, row)


def test_the_census_counts_the_visits_that_were_driving_it_down():
    assert len({(row.mrn, row.at) for row in AS_THE_TARGET_READS}) == VISITS_DRIVING_IT_DOWN


def test_the_permissive_visits_are_the_ones_measured():
    """Those left are an acute haemorrhage, routine monitoring and secondary prevention."""
    permissive = {(mrn, at) for mrn, at, body in _every_acute_infarct()
                  if any(LEAVES_IT_PERMISSIVE.search(str(written))
                         for written in body.values() if isinstance(written, str))}
    assert len(permissive) >= VISITS_LEAVING_THE_PRESSURE_PERMISSIVE
