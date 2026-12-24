"""Bringing pipeline records and the evaluation cohort into the review corpus; temporary folders only."""

import json
from pathlib import Path

import pytest
from review_export.cli import bundles_on_disk, export_bundles, selected_patient_ids
from review_export.corpus import EVAL_RUBRICS_FILENAME, RUBRICS_FILENAME, Cohort, Corpus
from review_export.pipeline_records import copy_pipeline_records, refusal_reason


def write_record(folder: Path, patient_id: str = "EV1", session_id: str = "S-001", **overrides) -> Path:
    record = {"schema_version": 1, "patient_id": patient_id, "session_id": session_id, **overrides}
    path = folder / f"{patient_id}_{session_id}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_a_record_of_an_exported_patient_is_copied_unchanged(tmp_path):
    source, out = tmp_path / "run", tmp_path / "corpus"
    source.mkdir()
    original = write_record(source)
    result = copy_pipeline_records(source, ["EV1"], out)
    assert result.copied == 1 and result.skipped == []
    assert (out / original.name).read_bytes() == original.read_bytes()


def test_a_record_of_another_patient_is_left_behind_with_a_note(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    write_record(source, patient_id="EV2")
    result = copy_pipeline_records(source, ["EV1"], tmp_path / "corpus")
    assert result.copied == 0
    assert result.skipped == ["EV2_S-001.json: its patient is not in this export"]


@pytest.mark.parametrize("overrides, reason", [
    ({"schema_version": 2}, "schema_version 1 expected"),
    ({"session_id": "S-009"}, "its name does not match its patient and session"),
])
def test_a_record_with_the_wrong_version_or_name_is_refused(tmp_path, overrides, reason):
    path = write_record(tmp_path, **overrides)
    if "session_id" in overrides:
        path = path.rename(tmp_path / "EV1_S-001.json")
    assert refusal_reason(path, {"EV1"}) == reason


def test_a_file_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "EV1_S-001.json"
    path.write_text("{oops", encoding="utf-8")
    assert refusal_reason(path, {"EV1"}) == "not valid JSON"


def test_a_file_that_is_not_an_object_is_refused(tmp_path):
    path = tmp_path / "EV1_S-001.json"
    path.write_text("[1]", encoding="utf-8")
    assert refusal_reason(path, {"EV1"}) == "schema_version 1 expected"


def test_a_copied_record_replaces_the_sample_of_the_same_session(tmp_path):
    source, out = tmp_path / "run", tmp_path / "corpus"
    source.mkdir()
    out.mkdir()
    (out / "EV1_S-001.json").write_text('{"sample": true}', encoding="utf-8")
    write_record(source, run={"run_id": "REAL"})
    copy_pipeline_records(source, ["EV1"], out)
    assert json.loads((out / "EV1_S-001.json").read_text(encoding="utf-8"))["run"]["run_id"] == "REAL"


def test_an_empty_folder_copies_nothing_and_creates_nothing(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    result = copy_pipeline_records(source, ["EV1"], tmp_path / "corpus")
    assert result.copied == 0
    assert not (tmp_path / "corpus").exists()


def test_a_missing_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No pipeline records folder"):
        copy_pipeline_records(tmp_path / "nope", ["EV1"], tmp_path / "corpus")


def test_each_cohort_reads_its_own_rubric_file():
    assert Cohort.MAIN.rubrics_file == RUBRICS_FILENAME
    assert Cohort.EVAL.rubrics_file == EVAL_RUBRICS_FILENAME


class StubCorpus:
    """Just enough of a corpus for exporting two bundles."""

    def __init__(self, cohort: Cohort, patient_ids: list[str]) -> None:
        self.cohort = cohort
        self._ids = patient_ids

    def source_for(self, patient_id: str):
        from review_export.bundle import PatientSource
        return PatientSource(
            patient={"mrn_no": patient_id, "name": patient_id, "age": "30", "sex": "F", "expected_event_timeline": []},
            encounters=[], seeds={"sessions": []}, media_findings=[], brief_rewrites={}, rubrics={},
            cohort=self.cohort.label)


def test_exporting_the_evaluation_cohort_keeps_the_main_patients_in_the_index(tmp_path):
    out = tmp_path / "patients"
    export_bundles(StubCorpus(Cohort.MAIN, ["PT1"]), ["PT1"], out)  # type: ignore[arg-type]
    export_bundles(StubCorpus(Cohort.EVAL, ["EV1"]), ["EV1"], out)  # type: ignore[arg-type]
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert [row["patient_id"] for row in index["patients"]] == ["EV1", "PT1"]
    assert [bundle["patient_id"] for bundle in bundles_on_disk(out)] == ["EV1", "PT1"]


def test_the_evaluation_cohort_falls_back_to_the_pilot_patients_when_it_has_no_rubrics():
    from argparse import Namespace
    corpus = Corpus(cohort=Cohort.EVAL, patients={}, encounters={}, seeds={}, media_findings={}, brief_rewrites={}, rubrics={})
    ids = selected_patient_ids(Namespace(patients=None, all=False), corpus)
    assert ids and all(patient_id.startswith("EV") for patient_id in ids)
    assert len(ids) == len(set(ids))


def test_the_main_cohort_with_no_rubrics_selects_nobody():
    from argparse import Namespace
    corpus = Corpus(cohort=Cohort.MAIN, patients={}, encounters={}, seeds={}, media_findings={}, brief_rewrites={}, rubrics={})
    assert selected_patient_ids(Namespace(patients=None, all=False), corpus) == []
