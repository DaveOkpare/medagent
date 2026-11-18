"""A well-child visit is diagnosed with what it was for.

Covers `let_a_well_child_visit_be_diagnosed_with_what_it_was_for`: no visit in the corpus is without a
coded diagnosis, and PT000189's well-child visit carries the codes its note describes.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_well_child_visit_be_diagnosed_with_what_it_was_for import (
    AS_THE_VISIT_IS_DIAGNOSED, CHART_FILES, PATIENT_FILES, AsTheVisitIsDiagnosed, _the_event_at,
    the_visit_diagnosed)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
THE_PATIENTS = {cohort: {p["mrn_no"]: p for p in read(DATA_DIR / name)}
                for cohort, name in PATIENT_FILES.items()}
THE_ROWS = [(cohort, row) for cohort, rows in AS_THE_VISIT_IS_DIAGNOSED.items() for row in rows]
A_ROW = AsTheVisitIsDiagnosed("PT1", 1, ({"name": "A", "icd10_code": "Z00.1"},), ("a",))


def _event(diagnoses):
    return {"metadata": {"event_index": 1, "diagnoses": diagnoses}}


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_visit_is_without_a_coded_diagnosis(cohort):
    bare = [(mrn, event["metadata"]["event_index"]) for mrn, events in THE_CHARTS[cohort].items()
            for event in events if not event["metadata"]["diagnoses"]]
    assert bare == []


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_a_row_visit_carries_its_diagnoses(cohort, row):
    event = _the_event_at(THE_CHARTS[cohort][row.mrn], row)
    assert event["metadata"]["diagnoses"] == list(row.diagnoses)


@pytest.mark.parametrize("cohort, row", THE_ROWS)
def test_a_row_visit_has_its_timeline_highlight(cohort, row):
    entry = next(e for e in THE_PATIENTS[cohort][row.mrn]["expected_event_timeline"]
                 if e["event_index"] == row.event_index)
    assert entry["key_highlights"]["diagnosis_highlights"] == list(row.highlight)


def test_a_well_child_visit_is_coded_with_the_corpus_codes():
    codes = {diagnosis["icd10_code"] for _, row in THE_ROWS for diagnosis in row.diagnoses}
    assert codes == {"Z00.1", "Z23"}


def test_a_visit_with_no_diagnosis_is_given_the_rows():
    event = _event([])
    assert the_visit_diagnosed(event, A_ROW) is True
    assert event["metadata"]["diagnoses"] == [{"name": "A", "icd10_code": "Z00.1"}]


def test_a_visit_that_has_a_diagnosis_is_left_alone():
    event = _event([{"name": "Otitis", "icd10_code": "H66.9"}])
    assert the_visit_diagnosed(event, A_ROW) is False
    assert event["metadata"]["diagnoses"][0]["name"] == "Otitis"


def test_a_diagnosis_is_written_as_a_copy_of_the_row():
    event = _event([])
    the_visit_diagnosed(event, A_ROW)
    event["metadata"]["diagnoses"][0]["name"] = "changed"
    assert A_ROW.diagnoses[0]["name"] == "A"


def test_a_row_for_a_missing_visit_is_refused():
    with pytest.raises(ValueError, match="No event 1"):
        _the_event_at([], A_ROW)
