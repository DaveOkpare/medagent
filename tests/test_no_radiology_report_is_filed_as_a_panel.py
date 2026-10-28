"""No radiology report is filed as a laboratory panel.

Covers `let_a_radiology_report_be_filed_as_a_study`, and carries the invariant it established: in
neither cohort is a panel of `lab_results` named for an imaging study. Forty-one were, every one of
them with the specimen "Whole Blood / Serum".

The reading that justified dropping twenty-two of them is asserted here too: each dropped report's
own words are still accounted for by a study of the same visit, so the relocation lost nothing.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_radiology_report_be_filed_as_a_study import (
    AS_A_FINDING_IS_CARRIED_OVER, AS_A_REPORT_IS_A_DUPLICATE, AS_A_REPORT_IS_RELOCATED,
    CHART_FILES, THE_MODALITY_A_FILM_IS_TAKEN_WITH, THE_SITE_A_CHEST_FILM_NAMES,
    THE_VIEW_A_CHEST_FILM_IS_TAKEN_IN, carried_over, relocated, the_duplicate_dropped,
    the_panel_reporting, the_study_of, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_STUDY_RATHER_THAN_A_SPECIMEN = re.compile(
    r"x[‐‑-]?ray|radiograph|ultrasound|ultrasonogra|tomograph|\bMRI\b|echocardiog|"
    r"endoscop|\bCT\b", re.I)
A_WORD = re.compile(r"[a-z]{4,}")
# Words a report and the study beside it may word differently without differing.
AS_THE_SAME_FINDING_IS_WORDED = {"venous": "vascular", "dilation": "diameter",
                                 "resolution": "clear", "involving": "extending",
                                 "reduction": "reduced", "oedema": "congestion"}
# Words that join a finding to its reading rather than naming one.
AS_A_WORD_CARRIES_NO_FINDING = {"with", "consistent", "compatible", "showed", "demonstrates",
                                "other", "than", "this", "that", "from", "were", "into"}
A_PANEL_WORTH_TRUSTING = 10000
EVERY_RELOCATION = [(cohort, row) for cohort, rows in AS_A_REPORT_IS_RELOCATED.items()
                    for row in rows]
EVERY_DUPLICATE = [(cohort, row) for cohort, rows in AS_A_REPORT_IS_A_DUPLICATE.items()
                   for row in rows]
EVERY_CARRY_OVER = [(cohort, row) for cohort, rows in AS_A_FINDING_IS_CARRIED_OVER.items()
                    for row in rows]


def the_panels_of(cohort):
    """Every lab panel of one chart, with the patient and visit it was drawn at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            for panel in event.get("lab_results") or []:
                yield mrn, (event.get("metadata") or {}).get("event_index"), panel


def test_the_audit_reads_the_panels_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _ in the_panels_of(cohort))
    assert counted >= A_PANEL_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_lab_panel_is_named_for_an_imaging_study(cohort):
    misfiled = [(mrn, at, panel["panel_name"]) for mrn, at, panel in the_panels_of(cohort)
                if A_STUDY_RATHER_THAN_A_SPECIMEN.search(panel["panel_name"])]
    assert misfiled == []


@pytest.mark.parametrize("cohort, row", EVERY_RELOCATION, ids=lambda row: getattr(row, "mrn", row))
def test_every_relocated_film_is_filed_as_the_corpus_files_a_chest_film(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    study = the_study_of(event, row.report)
    assert study is not None
    assert study["modality"] == THE_MODALITY_A_FILM_IS_TAKEN_WITH
    assert study["anatomical_site"] == THE_SITE_A_CHEST_FILM_NAMES
    assert study["view"] == THE_VIEW_A_CHEST_FILM_IS_TAKEN_IN
    assert study["day"] == row.day
    assert study["clinical_impression"] == row.impression
    assert study["indication"]


@pytest.mark.parametrize("cohort, row", EVERY_RELOCATION, ids=lambda row: getattr(row, "mrn", row))
def test_every_relocated_film_falls_inside_the_stay_it_was_taken_on(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    assert 1 <= row.day <= event["length_of_stay_days"]


@pytest.mark.parametrize("cohort, row", EVERY_RELOCATION, ids=lambda row: getattr(row, "mrn", row))
def test_an_impression_is_a_conclusion_and_not_a_copy_of_the_findings(cohort, row):
    """A copied impression is its own fault, so the ones written here have to read differently."""
    assert row.impression.lower() not in row.report.lower()
    assert row.report.lower() not in row.impression.lower()


def test_no_visit_files_two_films_on_one_day():
    """PT000357's visit 13 filed a baseline and a follow-up both on day four."""
    for cohort, rows in AS_A_REPORT_IS_RELOCATED.items():
        for mrn, at in {(row.mrn, row.at) for row in rows}:
            event = the_visit_at(THE_CHARTS[cohort][mrn], at)
            days = [study["day"] for study in event["imaging_results"]
                    if study["modality"] == THE_MODALITY_A_FILM_IS_TAKEN_WITH]
            assert len(days) == len(set(days))


@pytest.mark.parametrize("cohort, row", EVERY_DUPLICATE, ids=lambda row: getattr(row, "mrn", row))
def test_every_dropped_report_is_still_accounted_for_by_a_study_of_its_visit(cohort, row):
    """Dropping a duplicate must not lose a word of what the film showed."""
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    written = " ".join(f"{study.get('description')} {study.get('clinical_impression')}"
                       for study in event["imaging_results"]).lower()
    for word in A_WORD.findall(row.report.lower()):
        if word in AS_A_WORD_CARRIES_NO_FINDING:
            continue
        assert word in written or AS_THE_SAME_FINDING_IS_WORDED.get(word, word) in written


@pytest.mark.parametrize("cohort, row", EVERY_CARRY_OVER, ids=lambda row: getattr(row, "mrn", row))
def test_every_carried_finding_is_now_in_the_study_that_was_missing_it(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    assert the_study_of(event, row.instead) is not None
    assert the_study_of(event, row.was) is None


@pytest.mark.parametrize("cohort, row", EVERY_CARRY_OVER, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_carry_over_is_already_written(cohort, row):
    assert carried_over(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_DUPLICATE, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_duplicate_is_already_dropped(cohort, row):
    assert the_duplicate_dropped(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_RELOCATION, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_film_is_already_filed_as_a_study(cohort, row):
    assert relocated(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


def test_a_report_is_found_by_its_own_words_and_only_on_a_single_metric_panel():
    event = {"lab_results": [{"panel_name": "Chest X-ray",
                              "metrics": [{"observed_value": "Clear lung fields"}]},
                             {"panel_name": "Full Blood Count",
                              "metrics": [{"observed_value": "Clear lung fields"},
                                          {"observed_value": "9 g/dL"}]}]}
    found = the_panel_reporting(event, "Clear lung fields")
    assert found["panel_name"] == "Chest X-ray"
    assert the_panel_reporting(event, "nothing of the sort") is None


def test_a_report_with_no_study_of_its_own_day_is_not_dropped():
    row = AS_A_REPORT_IS_A_DUPLICATE["train"][0]
    event = {"lab_results": [{"panel_name": "Abdominal Ultrasound", "day": 2,
                              "metrics": [{"observed_value": row.report}]}],
             "imaging_results": [{"day": 1, "description": "something else"}]}
    with pytest.raises(ValueError, match="records no study of day"):
        the_duplicate_dropped(event, row)


def test_a_film_is_filed_once_and_then_left_alone():
    row = AS_A_REPORT_IS_RELOCATED["train"][0]
    event = {"lab_results": [{"panel_name": "Chest X-ray", "day": 1,
                              "indication": "Baseline chest assessment",
                              "metrics": [{"observed_value": row.report}]}]}
    assert relocated(event, row) is True
    assert event["lab_results"] == []
    assert event["imaging_results"][0]["description"] == row.report
    assert relocated(event, row) is False
    assert len(event["imaging_results"]) == 1


def test_a_study_that_does_not_read_the_old_way_is_refused():
    row = AS_A_FINDING_IS_CARRIED_OVER["train"][0]
    with pytest.raises(ValueError, match="no study of day"):
        carried_over({"imaging_results": [{"day": row.day, "description": "something else"}]}, row)
