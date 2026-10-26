"""Keeping every note in the shape the kind of note it declares itself to be actually takes.

A note names its type and then carries a body of named fields. The corpus has five types and five
shapes: an outpatient SOAP note is a subjective, an objective, an assessment and a plan; a hospital
discharge summary is an admission and a discharge diagnosis, a course narrative, a discharge
condition and a plan for after it; and an inpatient, ICU or operative note is a reason, daily
notes, an assessment, an operative log and the observations.

Fourteen notes declared one type and carried another's body -- eleven discharge summaries, two ICU
daily progress notes and an inpatient note, all four-field SOAP notes over a five-day admission
whose observation chart ran from day one to discharge. Each was written again in its own shape.
"""

import json
import pathlib

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")
A_SOAP_NOTE = frozenset({"subjective", "objective", "assessment", "plan"})
A_DISCHARGE_SUMMARY = frozenset({"admission_diagnosis", "discharge_diagnosis",
                                 "hospital_course_narrative", "discharge_condition",
                                 "post_discharge_plan"})
AN_INPATIENT_NOTE = frozenset({"reason", "daily_notes", "assessment", "operative_log",
                               "observations"})
THE_SHAPE_EACH_TYPE_TAKES = {
    "Outpatient SOAP Note (Fresh/Outpatient visits)": A_SOAP_NOTE,
    "Hospital Discharge Summary": A_DISCHARGE_SUMMARY,
    "Inpatient Note": AN_INPATIENT_NOTE,
    "ICU Daily Progress Note": AN_INPATIENT_NOTE,
    "Surgical / Operative Procedure Note": AN_INPATIENT_NOTE,
}


def _notes(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        for encounter in encounters:
            note = encounter.get("note") or {}
            if isinstance(note.get("note"), dict):
                yield f"{mrn} E{encounter['metadata']['event_index']}", note


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_note_carries_the_body_its_type_takes(emr_file):
    wrong = []
    for where, note in _notes(emr_file):
        wanted = THE_SHAPE_EACH_TYPE_TAKES.get(note["note_type"])
        assert wanted is not None, f"{where}: unknown note type {note['note_type']!r}"
        if set(note["note"]) != wanted:
            wrong.append(f"{where} ({note['note_type']}): {sorted(note['note'])}")
    assert not wrong, wrong[:5]


# A stay with no operation in it writes "None" in the operative log, and thirty-two of them leave
# it blank instead. That is the corpus's own way of saying the same thing, so it is allowed here;
# every other field has to be written.
AN_OPERATION_MAY_NOT_HAVE_HAPPENED = "operative_log"


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_field_a_note_carries_is_left_empty(emr_file):
    empty = [f"{where} {field}" for where, note in _notes(emr_file)
             for field, written in note["note"].items()
             if field != AN_OPERATION_MAY_NOT_HAVE_HAPPENED and not str(written or "").strip()]
    assert not empty, empty[:5]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_a_note_that_narrates_a_stay_is_not_filed_as_a_fresh_outpatient_visit(emr_file):
    outpatient = []
    for where, note in _notes(emr_file):
        if note["note_type"] != "Outpatient SOAP Note (Fresh/Outpatient visits)":
            continue
        if set(note["note"]) != A_SOAP_NOTE:
            outpatient.append(where)
    assert not outpatient, outpatient[:5]
