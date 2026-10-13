"""The benchmark holds a pregnancy carried on a failing kidney; the training half does not."""

import json
import re
from pathlib import Path

import pytest

from data.derived_results import filtration_rate
from sampling.let_the_kidney_follow_the_pregnancy_that_damaged_it import (
    NO_LONGER_PREGNANT,
    STAGE_4,
    STAGE_5,
    THE_RATE_AT_EACH_VISIT,
    WHOSE_RECORD,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_FIGURE = re.compile(r"^\s*(\d+(?:\.\d+)?)")
UMOL_PER_MG = 88.4
AN_ANTENATAL_CLAIM = re.compile(r"fetal movement|fundal height|weeks gestation|until delivery",
                                re.I)


@pytest.fixture(scope="module")
def her():
    """Her record, visits and conversations."""
    patient = next(one for one in
                   json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))
                   if one["mrn_no"] == WHOSE_RECORD)
    return (patient,
            json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))[WHOSE_RECORD],
            json.loads((DATA_DIR / "session_seeds_eval.json").read_text(
                encoding="utf-8"))[WHOSE_RECORD])


def _visit(visits, event):
    return next(one for one in visits
                if int((one.get("metadata") or {}).get("event_index") or 0) == event)


def _creatinine(visit):
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if "reatinin" in str(metric.get("name") or ""):
                written = str(metric.get("observed_value") or "")
                found = A_FIGURE.match(written)
                if found:
                    value = float(found.group(1))
                    return value * UMOL_PER_MG if "mg" in written.lower() else value
    return None


def _named(visit):
    return [str(one.get("name") or "")
            for one in (visit.get("metadata") or {}).get("diagnoses") or []]


def test_she_entered_the_pregnancy_in_stage_four(her):
    _patient, visits, _seed = her
    assert STAGE_4 in _named(_visit(visits, 1))
    assert STAGE_4 in _named(_visit(visits, 2))


def test_she_is_in_failure_at_the_review_after_it(her):
    _patient, visits, _seed = her
    assert STAGE_5 in _named(_visit(visits, 3))


def test_the_kidney_only_ever_gets_worse(her):
    _patient, visits, _seed = her
    held = [_creatinine(_visit(visits, event)) for event in (1, 3)]
    assert all(one is not None for one in held)
    assert held == sorted(held)


def test_each_figure_gives_the_rate_the_record_means(her):
    """Written from one rate through the corpus's own equation, so the two agree by construction."""
    patient, visits, _seed = her
    for event, rate in THE_RATE_AT_EACH_VISIT.items():
        creatinine = _creatinine(_visit(visits, event))
        if creatinine is None:
            continue
        computed = filtration_rate(creatinine, float(patient["age"]), str(patient["sex"]))
        assert computed is not None
        assert abs(computed - rate) <= 1.5, f"ev{event}"


def test_the_review_is_no_longer_an_antenatal_visit(her):
    """It was dated eleven months after the birth and still scanned a fetus."""
    _patient, visits, _seed = her
    written = json.dumps((_visit(visits, 3).get("note") or {}).get("note") or {},
                         ensure_ascii=False)
    assert not AN_ANTENATAL_CLAIM.search(written)


def test_the_review_is_not_a_copy_of_the_first_visit(her):
    _patient, visits, _seed = her
    first = (_visit(visits, 1).get("note") or {}).get("note") or {}
    third = (_visit(visits, 3).get("note") or {}).get("note") or {}
    assert first.get("assessment") != third.get("assessment")
    assert _creatinine(_visit(visits, 1)) != _creatinine(_visit(visits, 3))


def test_she_is_not_recorded_as_still_pregnant(her):
    patient, _visits, _seed = her
    assert patient["pregnancy_status"] == NO_LONGER_PREGNANT


def test_her_problem_list_names_the_disease_and_leaves_the_staging_to_the_visits(her):
    """A stage on the list is read as true at every visit, which would put her in failure before
    the pregnancy that caused it."""
    patient, _visits, _seed = her
    listed = patient.get("medical_conditions") or []
    assert "Chronic kidney disease" in listed
    assert not any(re.search(r"stage\s*[345]", one, re.I) for one in listed)


def test_the_visit_and_the_plan_for_it_name_the_same_problem(her):
    patient, visits, _seed = her
    planned = {int(one.get("event_index") or 0): one
               for one in patient.get("expected_event_timeline") or []}
    recorded = (_visit(visits, 3).get("metadata") or {}).get("linked_condition")
    assert planned[3].get("linked_condition") == recorded == STAGE_5


def test_the_conversation_walks_through_what_the_visit_found(her):
    _patient, _visits, seed = her
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if 3 in (segment.get("linked_emr_event_indices") or []):
                assert segment.get("specific_condition_name") == STAGE_5
