"""The sandbox serves the held-out cohort's records as well as the train cohort's."""

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from data.corpus_files import read
from sandbox import db
from schema.EMR import EMRTimelineEvent as EMRTimelineEventModel
from schema.patients import PatientBiodata

EVAL_RECORD = "EV000241"


def test_the_patients_to_load_hold_both_cohorts():
    mrns = {patient["mrn_no"] for patient in db._every_patient()}
    assert any(mrn.startswith("PT") for mrn in mrns) and any(mrn.startswith("EV") for mrn in mrns)


def test_the_records_to_load_hold_both_cohorts():
    charts = db._every_chart()
    assert any(mrn.startswith("PT") for mrn in charts) and any(mrn.startswith("EV") for mrn in charts)


def test_no_record_number_is_in_both_cohorts():
    train = {patient["mrn_no"] for patient in read(db.DATA_DIR / "patients.json")}
    held_out = {patient["mrn_no"] for patient in read(db.DATA_DIR / db.EVAL_PATIENTS_FILE)}
    assert not train & held_out


def test_an_eval_patient_and_visit_load_and_are_found_by_record_number():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    record = next(patient for patient in db._every_patient() if patient["mrn_no"] == EVAL_RECORD)
    with Session(engine) as session:
        session.add(db._patient_row(PatientBiodata.model_validate(record), {}, db.ANCHOR))
        session.commit()
        patient = session.exec(select(db.Patient).where(db.Patient.mrn_no == EVAL_RECORD)).one()
        for event in db._every_chart()[EVAL_RECORD]:
            session.add(db._emr_row(EMRTimelineEventModel.model_validate(event), patient, {}, db.ANCHOR))
        session.commit()
        assert len(session.exec(select(db.EMRTimelineEvent)).all()) == len(db._every_chart()[EVAL_RECORD]) > 0
