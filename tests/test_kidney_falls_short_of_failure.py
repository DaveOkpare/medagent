"""One woman's kidney is the disease her record supports, and her virus is diagnosed once."""

import json
import re
from pathlib import Path

import pytest

from sampling.let_the_kidney_fall_short_of_failure import (
    IS_STAGED,
    THE_RATE_AT_EACH_READING,
    WAS_STAGED,
    WHOSE_KIDNEY,
    every_reading_in,
)
from sampling.let_the_virus_belong_to_a_life_it_fits import (
    WHAT_IT_CODES,
    WHOSE_RECORD,
    WHO_IT_BELONGS_TO,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_FIGURE = re.compile(r"^\s*(\d+(?:\.\d+)?)")
UMOL_PER_MG = 88.4
# A rate under this is failure, the stage that ends in dialysis or a transplant.
IN_FAILURE_BELOW = 15.0


@pytest.fixture(scope="module")
def corpus():
    """The training cohort's patients and visits."""
    return ({one["mrn_no"]: one for one in
             json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))},
            json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")))


def _umol(written):
    found = A_FIGURE.match(str(written or ""))
    if not found:
        return None
    value = float(found.group(1))
    return value * UMOL_PER_MG if "mg" in str(written).lower() else value


def test_her_kidney_is_no_longer_staged_as_failure(corpus):
    patients, emr = corpus
    assert IS_STAGED in (patients[WHOSE_KIDNEY].get("medical_conditions") or [])
    assert WAS_STAGED not in (patients[WHOSE_KIDNEY].get("medical_conditions") or [])
    for encounter in emr[WHOSE_KIDNEY]:
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
            assert diagnosis.get("name") != WAS_STAGED


def test_her_creatinine_is_a_course_rather_than_one_number(corpus):
    """The same figure was written at twelve visits across three years."""
    _patients, emr = corpus
    held = [_umol(metric.get("observed_value"))
            for encounter in emr[WHOSE_KIDNEY]
            for metric, _panel in every_reading_in(encounter)]
    held = [one for one in held if one is not None]
    assert len(set(round(one) for one in held)) >= len(held) // 2


def test_only_the_intensive_care_admission_reaches_failure(corpus):
    """A figure that means dialysis belongs to an acute injury, not to three settled years."""
    _patients, emr = corpus
    for encounter in emr[WHOSE_KIDNEY]:
        event = int(((encounter.get("metadata") or {}).get("event_index")) or 0)
        for position, (metric, _panel) in enumerate(every_reading_in(encounter)):
            wanted = THE_RATE_AT_EACH_READING.get(event)
            if wanted is None:
                continue
            rate = wanted[min(position, len(wanted) - 1)]
            if rate < IN_FAILURE_BELOW:
                assert event == 3, f"ev{event} reaches failure"


def test_no_visit_of_hers_contradicts_the_next_by_a_normal_kidney(corpus):
    """One visit said 5.3 mg/dL and the visit beside it said 87 umol/L in the same month."""
    _patients, emr = corpus
    staged = [(int(((e.get("metadata") or {}).get("event_index")) or 0), _umol(m.get("observed_value")))
              for e in emr[WHOSE_KIDNEY] for m, _p in every_reading_in(e)]
    after_the_injury = [value for event, value in staged if event >= 7 and value is not None]
    assert after_the_injury
    assert min(after_the_injury) > 120.0


def test_her_virus_is_diagnosed_once(corpus):
    _patients, emr = corpus
    coded = [diagnosis.get("name")
             for encounter in emr[WHOSE_RECORD]
             for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []
             if "HIV" in str(diagnosis.get("name"))]
    assert coded == ["HIV infection, newly diagnosed"]


def _his_record(patients, emr):
    """The patient built to carry the moved visit, and that visit."""
    mrn = next(one for one, held in patients.items()
               if held.get("name") == WHO_IT_BELONGS_TO["name"])
    return mrn, patients[mrn], emr[mrn]


def test_the_advanced_virus_belongs_to_somebody_it_fits(corpus):
    patients, emr = corpus
    _mrn, his, visits = _his_record(patients, emr)
    assert his["weight_kg"] == WHO_IT_BELONGS_TO["weight_kg"]
    assert his["age"] == WHO_IT_BELONGS_TO["age"]
    assert his["sex"] == WHO_IT_BELONGS_TO["sex"]
    assert any(diagnosis.get("name") == WHAT_IT_CODES
               for encounter in visits
               for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or [])


def test_the_moved_note_states_his_body_and_not_hers(corpus):
    patients, emr = corpus
    _mrn, _his, visits = _his_record(patients, emr)
    for encounter in visits:
        vitals = encounter.get("vitals") or {}
        if "weight_kg" in vitals:
            assert vitals["weight_kg"] == WHO_IT_BELONGS_TO["weight_kg"]
        written = json.dumps((encounter.get("note") or {}).get("note") or {}, ensure_ascii=False)
        assert "85.0 kg" not in written
        assert "CD4 486" not in written
        assert "BMI ≈ 33" not in written


def test_the_moved_assessment_is_numbered_without_gaps(corpus):
    patients, emr = corpus
    _mrn, _his, visits = _his_record(patients, emr)
    written = (((visits[0].get("note") or {}).get("note")) or {}).get("assessment") or ""
    numbered = [int(found) for found in re.findall(r"^(\d+)\.", written, re.M)]
    assert numbered == list(range(1, len(numbered) + 1))
