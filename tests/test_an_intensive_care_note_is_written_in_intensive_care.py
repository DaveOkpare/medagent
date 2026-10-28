"""No visit records a setting its own note is not written in.

Covers `let_an_intensive_care_note_be_written_in_intensive_care`, and carries the audit itself:
in neither cohort does a visit's note type sit under a care setting the corpus's own table calls
implausible for it, and the record's metadata and the plan's copy of it agree.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.audit_emr_content import _IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING
from sampling.let_an_intensive_care_note_be_written_in_intensive_care import (
    AS_THE_SETTING_IS_RECORDED, COHORT_FILES, recorded, the_visit_at)

THE_RECORDS = {cohort: json.loads((DATA_DIR / seeds).read_text(encoding="utf-8"))
               for cohort, (seeds, _) in COHORT_FILES.items()}
THE_CHARTS = {cohort: json.loads((DATA_DIR / chart).read_text(encoding="utf-8"))
              for cohort, (_, chart) in COHORT_FILES.items()}
A_VISIT_WORTH_TRUSTING = {"train": 7000, "eval": 2000}


def the_visits_of(cohort):
    """Every visit of one cohort, with the plan entry that names its setting."""
    chart = THE_CHARTS[cohort]
    for patient in THE_RECORDS[cohort]:
        for entry in patient.get("expected_event_timeline") or []:
            event = the_visit_at(chart.get(patient["mrn_no"]) or [], entry.get("event_index"))
            if event is not None:
                yield patient["mrn_no"], entry, event


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_visits_rather_than_finding_none(cohort):
    assert len(list(the_visits_of(cohort))) >= A_VISIT_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_note_sits_under_a_setting_it_is_implausible_for(cohort):
    implausible = [(mrn, entry.get("event_index"), entry.get("care_setting"),
                    (event.get("note") or {}).get("note_type"))
                   for mrn, entry, event in the_visits_of(cohort)
                   if (event.get("note") or {}).get("note_type")
                   in _IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING.get(str(entry.get("care_setting")), set())]
    assert implausible == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_plan_names_the_setting_its_record_does(cohort):
    adrift = [(mrn, entry.get("event_index"), entry.get("care_setting"),
               (event.get("metadata") or {}).get("setting"))
              for mrn, entry, event in the_visits_of(cohort)
              if entry.get("care_setting") != (event.get("metadata") or {}).get("setting")]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_SETTING_IS_RECORDED))
def test_every_measured_setting_already_reads_the_one_its_note_is_written_in(cohort):
    chart, records = THE_CHARTS[cohort], THE_RECORDS[cohort]
    by_record = {patient["mrn_no"]: patient for patient in records}
    assert all(recorded(the_visit_at(chart.get(row.mrn) or [], row.at),
                        by_record[row.mrn], row) is False
               for row in AS_THE_SETTING_IS_RECORDED[cohort])


def test_a_visit_recording_neither_setting_is_refused():
    row = AS_THE_SETTING_IS_RECORDED["train"][0]
    event = {"metadata": {"event_index": row.at, "setting": "Outpatient Clinic"}}
    with pytest.raises(ValueError, match="is recorded in"):
        recorded(event, {"expected_event_timeline": []}, row)


def test_the_plan_follows_the_setting_the_record_moves_to():
    row = AS_THE_SETTING_IS_RECORDED["train"][0]
    event = {"metadata": {"event_index": row.at, "setting": row.was}}
    patient = {"expected_event_timeline": [{"event_index": row.at, "care_setting": row.was}]}
    assert recorded(event, patient, row) is True
    assert patient["expected_event_timeline"][0]["care_setting"] == row.instead


def test_an_inpatient_note_is_plausible_in_the_emergency_department():
    """Fifty-one of these are stays a patient was admitted to, not discharges from the ED."""
    assert "Inpatient Note" not in _IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING["Emergency Department"]


def test_a_visit_a_chart_does_not_hold_is_not_found():
    assert the_visit_at([{"metadata": {"event_index": 1}}], 2) is None
