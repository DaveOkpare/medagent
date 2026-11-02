"""A ward note is written in the shape the ward's own notes are written in.

Ten childbirth visits on the Inpatient Ward carried an outpatient SOAP note. Their timelines also
highlighted six haemoglobins their visits did not hold and credited four caesareans' oxytocin to a
shoulder.
"""

import json
import pathlib
import re

from data.lab_values import outside_range
from sampling.let_a_ward_note_be_written_in_the_wards_own_shape import (
    AN_OUTPATIENT_NOTE,
    AS_A_HAEMOGLOBIN_IS_HIGHLIGHTED,
    AS_A_WARD_NOTE_IS_SHAPED,
    AS_THE_HAEMOGLOBIN_IS_HIGHLIGHTED,
    AS_THE_PANEL_READS,
    AS_THE_WARD_NOTE_READS,
    AT_A_CAESAREAN,
    AT_A_VAGINAL_BIRTH,
    A_WARD_NOTE,
    WARD_VISITS_ON_AN_OUTPATIENT_NOTE,
    WHERE_THE_HAEMOGLOBIN_IS,
    WHOSE_OXYTOCIN_IS_AT_DELIVERY,
    the_highlighted_haemoglobin_settled,
    the_note_settled,
    the_oxytocin_highlight_settled,
    the_panel_haemoglobin_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
WHERE_THE_WARD_IS = "Inpatient Ward"
A_HIGHLIGHTED_HAEMOGLOBIN = re.compile(r"Haemoglobin ([\d.]+) g/dL after the birth")


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_visit(cohort, mrn, at):
    _, emr = _cohort(cohort)
    return next(one for one in emr[mrn]
                if (one.get("metadata") or {}).get("event_index") == at)


def _the_patient(cohort, mrn):
    patients, _ = _cohort(cohort)
    return next(one for one in patients if str(one["mrn_no"]) == mrn)


def _the_highlights(cohort, mrn, at):
    planned = next((one for one in _the_patient(cohort, mrn).get("expected_event_timeline") or ()
                    if one.get("event_index") == at), None)
    return (planned or {}).get("key_highlights") or {}


def test_no_ward_visit_carries_an_outpatient_note():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                if (encounter.get("metadata") or {}).get("setting") != WHERE_THE_WARD_IS:
                    continue
                assert (encounter.get("note") or {}).get("note_type") != AN_OUTPATIENT_NOTE, mrn


def test_every_moved_note_holds_the_wards_shape():
    for row in AS_THE_WARD_NOTE_READS:
        note = _the_visit(row.cohort, row.mrn, row.at).get("note") or {}
        assert note.get("note_type") == A_WARD_NOTE, row.mrn
        assert tuple(note["note"]) == AS_A_WARD_NOTE_IS_SHAPED, row.mrn
        for field in AS_A_WARD_NOTE_IS_SHAPED:
            assert note["note"][field] == getattr(row, field), (row.mrn, field)


def test_every_moved_note_keeps_what_its_timeline_highlights():
    for row in AS_THE_WARD_NOTE_READS:
        written = " ".join(getattr(row, field) for field in AS_A_WARD_NOTE_IS_SHAPED)
        for highlight in _the_highlights(row.cohort, row.mrn, row.at).get("note_highlights") or ():
            figure = re.search(r"\d+", str(highlight))
            if figure:
                assert figure.group() in written, (row.mrn, highlight)


def test_no_two_moved_notes_share_a_course():
    courses = [row.hospital_course_narrative for row in AS_THE_WARD_NOTE_READS]
    assert len(set(courses)) == len(courses)


def test_every_highlighted_haemoglobin_is_the_one_its_panel_measured():
    for row in AS_THE_WARD_NOTE_READS:
        highlights = _the_highlights(row.cohort, row.mrn, row.at).get("lab_highlights") or ()
        said = next((A_HIGHLIGHTED_HAEMOGLOBIN.search(str(one)) for one in highlights
                     if A_HIGHLIGHTED_HAEMOGLOBIN.search(str(one))), None)
        if not said:
            continue
        measured = [metric["observed_value"]
                    for panel in _the_visit(row.cohort, row.mrn, row.at).get("lab_results") or ()
                    for metric in panel.get("metrics") or ()
                    if str(metric.get("name")) == WHERE_THE_HAEMOGLOBIN_IS]
        assert measured and measured[0].startswith(said.group(1)), (row.mrn, said.group(1),
                                                                    measured)


def test_the_moved_panel_reads_what_its_note_asserts():
    for row in AS_THE_PANEL_READS:
        measured = [metric for panel in _the_visit(row.cohort, row.mrn, row.at)
                    .get("lab_results") or ()
                    for metric in panel.get("metrics") or ()
                    if str(metric.get("name")) == WHERE_THE_HAEMOGLOBIN_IS]
        assert measured, row.mrn
        assert measured[0]["observed_value"] == row.instead, row.mrn
        assert bool(measured[0]["is_abnormal"]) == \
            outside_range(row.instead, str(measured[0].get("reference_range"))), row.mrn


def test_a_caesareans_oxytocin_is_not_credited_to_a_shoulder():
    caesareans = {(mrn, at) for _, mrn, at in WHOSE_OXYTOCIN_IS_AT_DELIVERY}
    for row in AS_THE_WARD_NOTE_READS:
        highlights = _the_highlights(row.cohort, row.mrn, row.at).get("medication_highlights") or ()
        wanted = AT_A_CAESAREAN if (row.mrn, row.at) in caesareans else AT_A_VAGINAL_BIRTH
        unwanted = AT_A_VAGINAL_BIRTH if (row.mrn, row.at) in caesareans else AT_A_CAESAREAN
        if wanted not in highlights and unwanted not in highlights:
            continue
        assert wanted in highlights, (row.mrn, list(highlights))
        assert unwanted not in highlights, (row.mrn, list(highlights))


def test_a_caesarean_is_what_its_own_diagnoses_call_it():
    for cohort, mrn, at in WHOSE_OXYTOCIN_IS_AT_DELIVERY:
        named = [str(one.get("name")) for one in
                 (_the_visit(cohort, mrn, at).get("metadata") or {}).get("diagnoses") or ()]
        assert any("caesarean" in one.lower() for one in named), mrn


def test_a_settled_note_moves_nothing():
    for row in AS_THE_WARD_NOTE_READS:
        _, emr = _cohort(row.cohort)
        assert the_note_settled(emr[row.mrn], row) == 0, row.mrn
    for row in AS_THE_HAEMOGLOBIN_IS_HIGHLIGHTED:
        assert the_highlighted_haemoglobin_settled(
            _the_patient(row.cohort, row.mrn), row) == 0, row.mrn
    for row in AS_THE_PANEL_READS:
        _, emr = _cohort(row.cohort)
        assert the_panel_haemoglobin_settled(emr[row.mrn], row) == 0, row.mrn
    for cohort, mrn, at in WHOSE_OXYTOCIN_IS_AT_DELIVERY:
        assert the_oxytocin_highlight_settled(_the_patient(cohort, mrn), at) == 0, mrn


def test_a_visit_with_no_such_highlight_is_left_alone():
    row = AS_THE_HAEMOGLOBIN_IS_HIGHLIGHTED[0]
    patient = {"expected_event_timeline": [{"event_index": row.at, "key_highlights":
                                            {"lab_highlights": ["Full Blood Count"]}}]}
    assert the_highlighted_haemoglobin_settled(patient, row) == 0
    assert the_oxytocin_highlight_settled(patient, row.at) == 0


def test_the_highlight_is_written_the_way_the_corpus_writes_it():
    assert AS_A_HAEMOGLOBIN_IS_HIGHLIGHTED.format(figure="9.2") == \
        "Haemoglobin 9.2 g/dL after the birth"


def test_the_census_counts_every_visit():
    assert len(AS_THE_WARD_NOTE_READS) == WARD_VISITS_ON_AN_OUTPATIENT_NOTE
    assert len({(row.mrn, row.at) for row in AS_THE_WARD_NOTE_READS}) == \
        WARD_VISITS_ON_AN_OUTPATIENT_NOTE
