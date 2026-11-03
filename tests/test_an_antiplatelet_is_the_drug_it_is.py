"""The antiplatelet an arterial event is treated with is the drug the corpus names.

Seventeen orders gave paracetamol to a patient having a heart attack, an unstable angina or an
ischaemic stroke, on a schedule -- a loading dose then 75 mg daily, or a fortnight then clopidogrel
-- that belongs to aspirin and to no analgesic, in visits that ordered no antiplatelet at all.
"""

import functools
import json
import pathlib
import re

import pytest

from sampling.let_an_antiplatelet_be_the_drug_it_is import (
    ORDERS_NAMING_THE_WRONG_DRUG,
    THE_DOSE_THE_CORPUS_WRITES,
    THE_DRUG_AN_ARTERIAL_EVENT_NEEDS,
    THE_SCHEDULES_AN_ANTIPLATELET_RUNS_ON,
    is_an_antiplatelets_schedule,
    the_wrong_drug_is_ordered,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
AN_ARTERIAL_EVENT = re.compile(r"myocardial infarction|unstable angina|ischaemic stroke", re.I)
# The visits whose antiplatelet was ordered under the wrong name.
WHOSE_ANTIPLATELET_WAS_RENAMED = (
    ("main", "PT000043", 14), ("main", "PT000182", 26), ("main", "PT000272", 7),
    ("main", "PT000325", 5), ("main", "PT000325", 8), ("main", "PT000797", 1),
    ("main", "PT000834", 1), ("eval", "EV000008", 15), ("eval", "EV000069", 8),
    ("eval", "EV000171", 14), ("eval", "EV000185", 19), ("eval", "EV000185", 20),
    ("eval", "EV000216", 25), ("eval", "EV000417", 1), ("eval", "EV000417", 2),
    ("eval", "EV000446", 1), ("eval", "EV000478", 1),
)


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(cohort, mrn, at):
    return next(one for one in _cohort(cohort)[mrn]
                if (one.get("metadata") or {}).get("event_index") == at)


def test_the_roster_is_the_whole_class():
    """The visits named are every visit in the corpus that held such an order."""
    assert len(WHOSE_ANTIPLATELET_WAS_RENAMED) == ORDERS_NAMING_THE_WRONG_DRUG


def test_no_order_anywhere_runs_an_analgesic_on_an_antiplatelets_schedule():
    """The fault the pass was written for is gone from both cohorts."""
    left = [(cohort, mrn, encounter["metadata"]["event_index"])
            for cohort in COHORTS
            for mrn, encounters in _cohort(cohort).items()
            for encounter in encounters
            for order in encounter.get("medications") or ()
            if is_an_antiplatelets_schedule(order)]
    assert left == []


@pytest.mark.parametrize("cohort,mrn,at", WHOSE_ANTIPLATELET_WAS_RENAMED)
def test_each_renamed_visit_now_orders_the_antiplatelet(cohort, mrn, at):
    """Each visit orders aspirin at the dose both house rows are written at."""
    orders = [order for order in _the_visit(cohort, mrn, at).get("medications") or ()
              if order["drug_name"] == THE_DRUG_AN_ARTERIAL_EVENT_NEEDS]
    assert len(orders) == 1
    assert orders[0]["dosage"] == THE_DOSE_THE_CORPUS_WRITES
    assert orders[0]["duration"] in THE_SCHEDULES_AN_ANTIPLATELET_RUNS_ON


@pytest.mark.parametrize("cohort,mrn,at", WHOSE_ANTIPLATELET_WAS_RENAMED)
def test_each_renamed_visit_is_an_arterial_event(cohort, mrn, at):
    """The repair is only ever right because of what the visit was treating."""
    named = " ".join(one["name"] for one in _the_visit(cohort, mrn, at)["metadata"]["diagnoses"])
    assert AN_ARTERIAL_EVENT.search(named), named


@pytest.mark.parametrize("cohort,mrn,at", WHOSE_ANTIPLATELET_WAS_RENAMED)
def test_no_renamed_visit_still_prescribes_the_analgesic_in_prose(cohort, mrn, at):
    """A note naming the old drug would leave the order contradicting its own plan."""
    body = (_the_visit(cohort, mrn, at).get("note") or {}).get("note") or {}
    written = " ".join(value for value in body.values() if isinstance(value, str))
    assert "paracetamol" not in written.lower()


def test_an_analgesic_on_its_own_schedule_is_left_alone():
    """The rule is the schedule, so paracetamol given for pain is never touched."""
    kept = [order
            for cohort in COHORTS
            for encounters in _cohort(cohort).values()
            for encounter in encounters
            for order in encounter.get("medications") or ()
            if "paracetamol" in (order.get("drug_name") or "").lower()]
    assert len(kept) > 1000
    assert not any(is_an_antiplatelets_schedule(order) for order in kept)


def test_the_stroke_summary_names_one_drug_throughout():
    """The sentence the repair was derived from now reads one way in every record."""
    named = set()
    for name in ("patients.json", "patient_eval.json", "session_seeds.json",
                 "session_seeds_eval.json"):
        text = (DATA_DIR / name).read_text(encoding="utf-8")
        named |= {one.lower() for one in
                  re.findall(r"oral intake,\s*([A-Za-z]+)[  ]*\d*[  ]*m?g?"
                             r"[  ]*once haemorrhage excluded", text)}
    assert named == {THE_DRUG_AN_ARTERIAL_EVENT_NEEDS}


def test_the_finder_reports_nothing_on_a_settled_chart():
    """What makes the pass settle: a corrected chart yields no visits."""
    assert list(the_wrong_drug_is_ordered(_cohort("main")["PT000043"])) == []
