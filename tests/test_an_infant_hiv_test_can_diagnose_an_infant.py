"""An infant's HIV test is one that can tell the child's blood from the mother's."""

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import read
from sampling.let_an_infant_hiv_test_be_one_that_can_diagnose_an_infant import (
    AN_ABSENCE_READS,
    AN_ANTIBODY_IS_NAMED,
    AS_THE_NOTE_SHOULD_READ,
    COHORT_FILES,
    IT_TESTS_FOR_HIV,
    MATERNAL_ANTIBODY_PERSISTS_MONTHS,
    OF_THOSE_IN_THE_EVAL_COHORT,
    OF_THOSE_IN_THE_TRAIN_COHORT,
    PANELS_AN_INFANT_CANNOT_BE_DIAGNOSED_BY,
    PASSAGES_READING_THE_TEST_BACK,
    THE_VIROLOGICAL_METRIC,
    THE_VIROLOGICAL_PANEL,
    it_tests_an_infant_for_antibody,
    months_old_at,
    settled,
    the_virological_test,
)

DATA_DIR = ROOT / "data"
# The nine, and the age in months each one was taken at.
THE_INFANTS_TESTED = (("PT000080", 1, 0.4), ("PT000326", 1, 0.1), ("PT000351", 3, 0.7),
                      ("PT000370", 7, 15.1), ("PT000370", 8, 15.1), ("PT000552", 1, 5.1),
                      ("EV000086", 4, 10.8), ("EV000086", 5, 11.8), ("EV000361", 1, 15.1))
A_CORPUS_WORTH_TRUSTING = 1900
AN_AGE_TOLERANCE_MONTHS = 0.3


@lru_cache(maxsize=1)
def _the_corpus() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Every patient and every chart, keyed by MRN."""
    people: Dict[str, Any] = {}
    charts: Dict[str, Any] = {}
    for patients_file, emr_file in COHORT_FILES:
        people.update({p["mrn_no"]: p for p in read(DATA_DIR / patients_file)})
        charts.update(read(DATA_DIR / emr_file))
    return people, charts


def _every_panel() -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Every lab panel in both cohorts, with the patient and visit holding it."""
    people, charts = _the_corpus()
    for mrn, events in charts.items():
        for visit in events:
            for panel in visit.get("lab_results") or []:
                yield mrn, visit, panel


def _the_visit(mrn: str, at: int) -> Dict[str, Any]:
    """One visit of one chart, by its own index."""
    _, charts = _the_corpus()
    return next(visit for visit in charts[mrn]
                if (visit.get("metadata") or {}).get("event_index") == at)


def test_the_audit_reads_the_charts_rather_than_finding_none():
    _, charts = _the_corpus()
    assert len(charts) >= A_CORPUS_WORTH_TRUSTING


@pytest.mark.parametrize("mrn,at,months", THE_INFANTS_TESTED)
def test_each_infant_was_the_age_the_census_says(mrn, at, months):
    people, _ = _the_corpus()
    held = months_old_at(people[mrn], _the_visit(mrn, at))
    assert abs(held - months) <= AN_AGE_TOLERANCE_MONTHS
    assert held < MATERNAL_ANTIBODY_PERSISTS_MONTHS


@pytest.mark.parametrize("mrn,at,months", THE_INFANTS_TESTED)
def test_each_infant_now_has_the_virological_test(mrn, at, months):
    panels = [p for p in _the_visit(mrn, at).get("lab_results") or []
              if IT_TESTS_FOR_HIV.search(str(p.get("panel_name") or ""))]
    assert panels, (mrn, at)
    for panel in panels:
        assert panel["panel_name"] == THE_VIROLOGICAL_PANEL
        for metric in panel["metrics"]:
            assert metric["name"] == THE_VIROLOGICAL_METRIC
            assert metric["observed_value"] == AN_ABSENCE_READS
            assert metric["reference_range"] == AN_ABSENCE_READS


def test_no_child_under_eighteen_months_is_tested_for_antibody_anywhere():
    people, _ = _the_corpus()
    left = [(mrn, panel.get("panel_name")) for mrn, visit, panel in _every_panel()
            if months_old_at(people[mrn], visit) < MATERNAL_ANTIBODY_PERSISTS_MONTHS
            and it_tests_an_infant_for_antibody(panel)]
    assert left == []


def test_the_rapid_test_is_left_alone_wherever_the_age_allows_one():
    """The corpus's other rapid tests are on people old enough for one, and they stay."""
    people, _ = _the_corpus()
    kept = sum(1 for mrn, visit, panel in _every_panel()
               if months_old_at(people[mrn], visit) >= MATERNAL_ANTIBODY_PERSISTS_MONTHS
               and it_tests_an_infant_for_antibody(panel))
    assert kept > PANELS_AN_INFANT_CANNOT_BE_DIAGNOSED_BY


def test_no_note_still_reads_the_test_back_as_a_rapid_antibody_one():
    _, charts = _the_corpus()
    for mrn, was, _instead in AS_THE_NOTE_SHOULD_READ:
        for visit in charts[mrn]:
            written = ((visit.get("note") or {}).get("note") or {})
            for said in written.values():
                assert not isinstance(said, str) or was not in said, (mrn, was)


def test_every_corrected_passage_reads_as_the_roster_says():
    _, charts = _the_corpus()
    for mrn, _was, instead in AS_THE_NOTE_SHOULD_READ:
        found = any(isinstance(said, str) and instead in said
                    for visit in charts[mrn]
                    for said in (((visit.get("note") or {}).get("note") or {})).values())
        assert found, (mrn, instead)


def test_the_pass_settles_on_both_cohorts():
    people, charts = _the_corpus()
    for mrn, person in people.items():
        assert settled(person, charts.get(mrn) or []) == 0


def test_the_census_counts_the_panels_and_the_passages():
    assert len(THE_INFANTS_TESTED) == PANELS_AN_INFANT_CANNOT_BE_DIAGNOSED_BY
    assert OF_THOSE_IN_THE_TRAIN_COHORT + OF_THOSE_IN_THE_EVAL_COHORT == (
        PANELS_AN_INFANT_CANNOT_BE_DIAGNOSED_BY)
    assert len(AS_THE_NOTE_SHOULD_READ) == PASSAGES_READING_THE_TEST_BACK


def test_a_panel_naming_a_virological_assay_is_not_an_antibody_test():
    assert not it_tests_an_infant_for_antibody(
        {"panel_name": "HIV Viral Load", "metrics": [{"name": "HIV-1 RNA Viral Load"}]})


def test_a_panel_about_something_else_entirely_is_left_alone():
    assert not it_tests_an_infant_for_antibody(
        {"panel_name": "Hepatitis B Serology", "metrics": [{"name": "HBsAg antibody"}]})


def test_a_panel_with_no_metrics_at_all_is_refused():
    assert not it_tests_an_infant_for_antibody({"panel_name": "Full Blood Count"})


def test_the_rewrite_leaves_every_other_field_of_the_panel_where_it_was():
    panel = {"specimen": "Whole Blood / Serum", "panel_name": "HIV Rapid Test",
             "indication": "rule out HIV", "day": 1,
             "metrics": [{"name": "HIV-1/2 antibody", "observed_value": "Non-reactive",
                          "reference_range": "Non-reactive", "is_abnormal": False}]}
    the_virological_test(panel)
    assert panel["specimen"] == "Whole Blood / Serum"
    assert panel["indication"] == "rule out HIV"
    assert panel["day"] == 1
    assert panel["metrics"][0]["is_abnormal"] is False


def test_a_metric_that_is_not_the_antibody_keeps_its_own_name():
    panel = {"panel_name": "HIV Rapid Test",
             "metrics": [{"name": "HIV-1/2 antibody", "observed_value": "Non-reactive"},
                         {"name": "Haemoglobin", "observed_value": "11.2 g/dL"}]}
    the_virological_test(panel)
    assert [m["name"] for m in panel["metrics"]] == [THE_VIROLOGICAL_METRIC, "Haemoglobin"]
    assert panel["metrics"][1]["observed_value"] == "11.2 g/dL"


@pytest.mark.parametrize("months,inside", [(0.0, True), (17.9, True), (18.0, False), (30.0, False)])
def test_the_age_boundary_is_eighteen_months(months, inside):
    patient = {"age": months / 12.0}
    visit = {"metadata": {"date_offset": "-0 days"}}
    assert (months_old_at(patient, visit) < MATERNAL_ANTIBODY_PERSISTS_MONTHS) is inside


def test_the_antibody_pattern_matches_the_metric_the_corpus_writes():
    assert AN_ANTIBODY_IS_NAMED.search("HIV-1/2 antibody")
    assert not AN_ANTIBODY_IS_NAMED.search(THE_VIROLOGICAL_METRIC)
