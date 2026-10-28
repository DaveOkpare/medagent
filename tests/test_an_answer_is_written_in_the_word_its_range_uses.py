"""No result answers with a dash where its range answers with a word.

Covers `let_an_answer_be_written_in_the_word_its_range_uses`, and carries the audit itself: in
neither cohort is a result judged against "Negative" written as a dash, so every dipstick line in
the corpus can be read against the range beside it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_an_answer_be_written_in_the_word_its_range_uses import (
    COHORT_FILES, answered, the_answer_its_range_uses)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in COHORT_FILES.items()}
A_NEGATIVE_WORTH_TRUSTING = {"train": 4000, "eval": 1000}


def the_results_of(cohort):
    """Every reading in one chart, with the patient and visit it was drawn at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    yield mrn, at, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_negatives_rather_than_finding_none(cohort):
    read = [metric for _, _, metric in the_results_of(cohort)
            if str(metric.get("reference_range") or "").strip().lower() == "negative"]
    assert len(read) >= A_NEGATIVE_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_result_answers_with_a_dash_where_its_range_answers_with_a_word(cohort):
    dashed = [(mrn, at, metric.get("name"), metric.get("observed_value"))
              for mrn, at, metric in the_results_of(cohort)
              if the_answer_its_range_uses(metric) is not None]
    assert dashed == []


@pytest.mark.parametrize("dash", ["-", "--", "–", " - "])
def test_a_dash_of_an_answer_is_read_however_it_is_drawn(dash):
    assert the_answer_its_range_uses(
        {"observed_value": dash, "reference_range": "Negative"}) == "Negative"


def test_an_answer_takes_the_case_its_own_range_is_written_in():
    assert the_answer_its_range_uses(
        {"observed_value": "-", "reference_range": "negative"}) == "negative"


def test_a_sensitivity_that_does_not_apply_is_left_alone():
    assert the_answer_its_range_uses(
        {"observed_value": "N/A", "reference_range": "Not applicable"}) is None
    assert the_answer_its_range_uses(
        {"observed_value": "-", "reference_range": "Not applicable"}) is None


def test_a_culture_still_pending_is_left_alone():
    assert the_answer_its_range_uses(
        {"observed_value": "Pending", "reference_range": "No growth"}) is None


def test_a_figure_is_not_a_dash():
    assert the_answer_its_range_uses(
        {"observed_value": "1.015", "reference_range": "Negative"}) is None


def test_a_dash_against_a_band_is_left_alone():
    assert the_answer_its_range_uses(
        {"observed_value": "-", "reference_range": "1.005-1.030"}) is None


def test_an_answer_written_is_the_range_s_own_word():
    metric = {"observed_value": "-", "reference_range": "Negative", "is_abnormal": False}
    assert answered(metric) == "a dipstick answer written in its range's own word"
    assert metric == {"observed_value": "Negative", "reference_range": "Negative",
                      "is_abnormal": False}


def test_an_answer_already_written_is_left_alone():
    assert answered({"observed_value": "Negative", "reference_range": "Negative"}) is None
