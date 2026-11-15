"""A visit that reports a CT, a blood gas, a culture or a troponin was not seen at a health centre.

Covers `let_a_visit_be_seen_where_its_tests_can_be_run`: the tier moves and the rest of the visit,
tests and setting included, stays where it was.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_visit_be_seen_where_its_tests_can_be_run import (
    A_DISTRICT_HOSPITAL, A_PRIMARY_HEALTH_CENTRE, EMR_FILES, is_seen_where_it_cannot_be_run, settled)

THE_RECORDS = {cohort: read(DATA_DIR / name) for cohort, name in EMR_FILES.items()}


def _visit(tier, labs=(), imaging=()):
    return {"note": {"author_role": {"facility_tier": tier}}, "lab_results": list(labs),
            "imaging_results": list(imaging)}


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_primary_health_centre_reports_a_test_it_cannot_run(cohort):
    held = [(mrn, visit["metadata"]["event_index"])
            for mrn, visits in THE_RECORDS[cohort].items() for visit in visits
            if is_seen_where_it_cannot_be_run(visit)]
    assert held == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_health_centres_are_still_most_of_the_visits(cohort):
    tiers = [((visit.get("note") or {}).get("author_role") or {}).get("facility_tier")
             for visits in THE_RECORDS[cohort].values() for visit in visits]
    assert tiers.count(A_PRIMARY_HEALTH_CENTRE) > len(tiers) / 4


@pytest.mark.parametrize("report", [
    {"imaging": [{"modality": "Magnetic Resonance Imaging (MRI)"}]},
    {"imaging": [{"modality": "CT scan of the head"}]},
    {"labs": [{"test_name": "Arterial Blood Gas"}]},
    {"labs": [{"test_name": "Blood Culture"}]},
    {"labs": [{"test_name": "Cardiac Troponin I"}]},
])
def test_each_of_the_four_is_one_a_health_centre_cannot_run(report):
    assert is_seen_where_it_cannot_be_run(
        _visit(A_PRIMARY_HEALTH_CENTRE, report.get("labs", ()), report.get("imaging", ())))


def test_a_health_centre_running_a_malaria_test_is_left_where_it_was():
    assert not is_seen_where_it_cannot_be_run(
        _visit(A_PRIMARY_HEALTH_CENTRE, [{"test_name": "Malaria RDT"}]))


def test_a_district_hospital_reporting_a_scan_is_left_where_it_was():
    assert not is_seen_where_it_cannot_be_run(
        _visit(A_DISTRICT_HOSPITAL, imaging=[{"modality": "CT"}]))


def test_the_tier_moves_and_the_tests_stay():
    visit = _visit(A_PRIMARY_HEALTH_CENTRE, [{"test_name": "Blood Culture"}])
    assert settled([visit, _visit(A_PRIMARY_HEALTH_CENTRE)]) == 1
    assert visit["note"]["author_role"]["facility_tier"] == A_DISTRICT_HOSPITAL
    assert visit["lab_results"] == [{"test_name": "Blood Culture"}]
